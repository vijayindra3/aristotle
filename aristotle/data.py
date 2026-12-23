"""Pascal VOC as a PyTorch dataset in the format Hugging Face's RT-DETR expects.

RT-DETR takes a fixed-size image scaled to 0-1 (no mean/std normalisation, the same as
RTDetrImageProcessor's defaults) and, for training, a list of dicts with
``class_labels`` and ``boxes``. The boxes are *normalised* (cx, cy, w, h), i.e. fractions of
the image width and height. Everything here works on plain PIL images and numpy so it can be
tested without downloading a model.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from .voc import VocAnnotation, VocObject, image_path, load_annotations

DEFAULT_SIZE = 640


# --- box helpers -------------------------------------------------------------------------


def xyxy_to_norm_cxcywh(boxes: np.ndarray, width: float, height: float) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    out = np.empty_like(b)
    out[:, 0] = (b[:, 0] + b[:, 2]) / 2 / width
    out[:, 1] = (b[:, 1] + b[:, 3]) / 2 / height
    out[:, 2] = (b[:, 2] - b[:, 0]) / width
    out[:, 3] = (b[:, 3] - b[:, 1]) / height
    return out


def norm_cxcywh_to_xyxy(boxes: np.ndarray, width: float, height: float) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    out = np.empty_like(b)
    out[:, 0] = (b[:, 0] - b[:, 2] / 2) * width
    out[:, 1] = (b[:, 1] - b[:, 3] / 2) * height
    out[:, 2] = (b[:, 0] + b[:, 2] / 2) * width
    out[:, 3] = (b[:, 1] + b[:, 3] / 2) * height
    return out


# --- augmentation ------------------------------------------------------------------------


def hflip(image: Image.Image, boxes: np.ndarray) -> tuple[Image.Image, np.ndarray]:
    w = image.width
    flipped = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    b = boxes.copy()
    b[:, [0, 2]] = w - boxes[:, [2, 0]]
    return flipped, b


def random_crop(
    image: Image.Image,
    boxes: np.ndarray,
    labels: np.ndarray,
    rng: random.Random,
    min_scale: float = 0.6,
    min_visible: float = 0.4,
) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    """Crop a random window of 60-100% of each side. Boxes are clipped; a box is dropped when
    less than ``min_visible`` of its area survives. If every box would be lost, the crop is
    skipped, so an image is never turned into an empty training example by augmentation."""
    w, h = image.size
    cw = int(w * rng.uniform(min_scale, 1.0))
    ch = int(h * rng.uniform(min_scale, 1.0))
    x0 = rng.randint(0, w - cw)
    y0 = rng.randint(0, h - ch)

    shifted = boxes - np.array([x0, y0, x0, y0], dtype=np.float32)
    clipped = shifted.copy()
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0, cw)
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0, ch)

    def area(b):
        return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)

    with np.errstate(divide="ignore", invalid="ignore"):
        visible = np.where(area(shifted) > 0, area(clipped) / area(shifted), 0.0)
    keep = (visible >= min_visible) & (area(clipped) > 1)
    if not keep.any():
        return image, boxes, labels
    return image.crop((x0, y0, x0 + cw, y0 + ch)), clipped[keep], labels[keep]


def colour_jitter(image: Image.Image, rng: random.Random, strength: float = 0.25) -> Image.Image:
    for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        image = enhancer(image).enhance(1 + rng.uniform(-strength, strength))
    return image


# --- sample construction -----------------------------------------------------------------


def image_to_tensor(image: Image.Image, size: int = DEFAULT_SIZE) -> torch.Tensor:
    """Resize to size x size (RT-DETR is trained with a plain resize, no letterbox) and scale to 0-1."""
    arr = np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
    return torch.from_numpy(arr / 255.0).permute(2, 0, 1).contiguous()


def make_sample(
    image: Image.Image,
    boxes: np.ndarray,
    labels: np.ndarray,
    size: int = DEFAULT_SIZE,
    train: bool = False,
    rng: random.Random | None = None,
) -> dict:
    rng = rng or random.Random()
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    image = image.convert("RGB")

    if train:
        if len(boxes) and rng.random() < 0.5:
            image, boxes, labels = random_crop(image, boxes, labels, rng)
        if rng.random() < 0.5:
            image, boxes = hflip(image, boxes)
        image = colour_jitter(image, rng)

    w, h = image.size
    return {
        "pixel_values": image_to_tensor(image, size),
        "labels": {
            "class_labels": torch.from_numpy(labels),
            "boxes": torch.from_numpy(np.clip(xyxy_to_norm_cxcywh(boxes, w, h), 0.0, 1.0)),
        },
        "orig_size": (w, h),
    }


def collate(batch: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "labels": [b["labels"] for b in batch],
        "orig_size": [b["orig_size"] for b in batch],
    }


# --- the dataset -------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    year: str
    split: str


TRAIN_SOURCES = (Source("2007", "trainval"), Source("2012", "trainval"))
TEST_SOURCES = (Source("2007", "test"),)


class VocDetection(Dataset):
    """VOC images with their objects.

    ``include_difficult`` only matters for training; evaluation (``aristotle.metrics``) always
    ignores difficult objects.
    """

    def __init__(
        self,
        root: str | Path,
        sources=TRAIN_SOURCES,
        train: bool = False,
        size: int = DEFAULT_SIZE,
        include_difficult: bool = True,
        limit: int | None = None,
        seed: int = 0,
    ):
        self.root = Path(root)
        self.train = train
        self.size = size
        self.include_difficult = include_difficult
        self.rng = random.Random(seed)
        self.items: list[tuple[str, str, VocAnnotation]] = []
        for src in sources:
            for ann in load_annotations(self.root, split=src.split, year=src.year, limit=limit):
                self.items.append((src.year, ann.image_id, ann))

    def __len__(self) -> int:
        return len(self.items)

    def annotation(self, index: int) -> VocAnnotation:
        return self.items[index][2]

    def __getitem__(self, index: int) -> dict:
        year, image_id, ann = self.items[index]
        objects: list[VocObject] = [o for o in ann.objects if self.include_difficult or not o.difficult]
        image = Image.open(image_path(self.root, image_id, year))
        boxes = np.array([o.box for o in objects], dtype=np.float32).reshape(-1, 4)
        labels = np.array([o.label for o in objects], dtype=np.int64)
        sample = make_sample(image, boxes, labels, self.size, self.train, self.rng)
        sample["image_id"] = image_id
        return sample
