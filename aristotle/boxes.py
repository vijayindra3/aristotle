"""Bounding box helpers.

All boxes are float arrays of shape (N, 4) in xyxy order (x1, y1, x2, y2).
The same letterbox rules are implemented in TypeScript in app/src/ml/boxes.ts,
so a box produced on the phone and one produced here map back identically.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def as_boxes(boxes) -> np.ndarray:
    """Return boxes as a float64 array of shape (N, 4), including for empty input."""
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.size == 0:
        return arr.reshape(0, 4)
    return arr.reshape(-1, 4)


def box_area(boxes) -> np.ndarray:
    b = as_boxes(boxes)
    width = np.clip(b[:, 2] - b[:, 0], 0, None)
    height = np.clip(b[:, 3] - b[:, 1], 0, None)
    return width * height


def iou_matrix(a, b) -> np.ndarray:
    """Pairwise IoU between every box in a and every box in b."""
    a = as_boxes(a)
    b = as_boxes(b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def iou(box_a, box_b) -> float:
    return float(iou_matrix([box_a], [box_b])[0, 0])


def cxcywh_to_xyxy(boxes) -> np.ndarray:
    b = as_boxes(boxes)
    out = np.empty_like(b)
    out[:, 0] = b[:, 0] - b[:, 2] / 2
    out[:, 1] = b[:, 1] - b[:, 3] / 2
    out[:, 2] = b[:, 0] + b[:, 2] / 2
    out[:, 3] = b[:, 1] + b[:, 3] / 2
    return out


def clip_boxes(boxes, width: float, height: float) -> np.ndarray:
    b = as_boxes(boxes).copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, width)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, height)
    return b


@dataclass(frozen=True)
class Letterbox:
    """How an image was scaled and padded to fit a square model input."""

    scale: float
    pad_x: int
    pad_y: int
    src_width: int
    src_height: int
    size: int


def letterbox_params(src_width: int, src_height: int, size: int = 640) -> Letterbox:
    if src_width <= 0 or src_height <= 0:
        raise ValueError("image dimensions must be positive")
    scale = min(size / src_width, size / src_height)
    new_w = round(src_width * scale)
    new_h = round(src_height * scale)
    return Letterbox(
        scale=scale,
        pad_x=(size - new_w) // 2,
        pad_y=(size - new_h) // 2,
        src_width=src_width,
        src_height=src_height,
        size=size,
    )


def boxes_to_letterbox(boxes, lb: Letterbox) -> np.ndarray:
    """Map boxes in source-image pixels into model-input pixels."""
    b = as_boxes(boxes).copy()
    b[:, [0, 2]] = b[:, [0, 2]] * lb.scale + lb.pad_x
    b[:, [1, 3]] = b[:, [1, 3]] * lb.scale + lb.pad_y
    return b


def boxes_from_letterbox(boxes, lb: Letterbox) -> np.ndarray:
    """Map boxes from model-input pixels back to source-image pixels, clipped to the image."""
    b = as_boxes(boxes).copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - lb.pad_x) / lb.scale
    b[:, [1, 3]] = (b[:, [1, 3]] - lb.pad_y) / lb.scale
    return clip_boxes(b, lb.src_width, lb.src_height)
