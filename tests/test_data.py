import random

import numpy as np
import pytest
import torch
from PIL import Image

from aristotle.data import (
    TEST_SOURCES, VocDetection, collate, hflip, image_to_tensor, make_sample,
    norm_cxcywh_to_xyxy, random_crop, xyxy_to_norm_cxcywh,
)


def test_box_format_round_trip():
    boxes = np.array([[10, 20, 110, 220]], dtype=np.float32)
    norm = xyxy_to_norm_cxcywh(boxes, 200, 400)
    assert norm[0].tolist() == pytest.approx([0.3, 0.3, 0.5, 0.5])
    assert norm_cxcywh_to_xyxy(norm, 200, 400)[0].tolist() == pytest.approx(boxes[0].tolist())


def test_hflip_mirrors_boxes_and_pixels():
    img = Image.new("RGB", (100, 50))
    img.putpixel((0, 0), (255, 0, 0))
    flipped, boxes = hflip(img, np.array([[10, 5, 30, 25]], dtype=np.float32))
    assert boxes[0].tolist() == [70, 5, 90, 25]
    assert flipped.getpixel((99, 0)) == (255, 0, 0)


def test_random_crop_keeps_boxes_inside_the_new_image():
    rng = random.Random(1)
    img = Image.new("RGB", (200, 200))
    boxes = np.array([[20, 20, 180, 180]], dtype=np.float32)
    for _ in range(50):
        out, b, lab = random_crop(img, boxes, np.array([3]), rng)
        assert len(b) == len(lab) >= 1
        assert (b >= 0).all() and (b[:, [0, 2]] <= out.width).all() and (b[:, [1, 3]] <= out.height).all()


def test_random_crop_never_returns_an_empty_example():
    rng = random.Random(0)
    img = Image.new("RGB", (100, 100))
    boxes = np.array([[0, 0, 4, 4]], dtype=np.float32)  # tiny box, easily cropped away
    for _ in range(100):
        _, b, _ = random_crop(img, boxes, np.array([0]), rng, min_scale=0.3)
        assert len(b) == 1


def test_image_to_tensor_range_and_shape():
    t = image_to_tensor(Image.new("RGB", (30, 60), (255, 128, 0)), 64)
    assert t.shape == (3, 64, 64) and t.dtype == torch.float32
    assert t[0].max().item() == pytest.approx(1.0)
    assert t[1, 0, 0].item() == pytest.approx(128 / 255)


def test_make_sample_labels_are_normalised():
    s = make_sample(Image.new("RGB", (200, 100)), np.array([[0, 0, 100, 100]]), np.array([5]), size=32)
    assert s["labels"]["boxes"][0].tolist() == pytest.approx([0.25, 0.5, 0.5, 1.0])
    assert s["labels"]["class_labels"].tolist() == [5]
    assert s["orig_size"] == (200, 100)


def test_make_sample_handles_images_without_objects():
    s = make_sample(Image.new("RGB", (50, 50)), np.zeros((0, 4)), np.zeros(0), size=16, train=True)
    assert s["labels"]["boxes"].shape == (0, 4)


def test_training_augmentation_keeps_labels_valid():
    rng = random.Random(3)
    img = Image.new("RGB", (120, 80), (90, 90, 90))
    for _ in range(40):
        s = make_sample(img, np.array([[10, 10, 90, 60]]), np.array([2]), size=32, train=True, rng=rng)
        boxes = s["labels"]["boxes"]
        assert ((boxes >= 0) & (boxes <= 1)).all()
        assert len(boxes) == len(s["labels"]["class_labels"]) == 1


def _write_jpeg(voc_root, name, size):
    d = voc_root / "VOC2007" / "JPEGImages"
    d.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (120, 80, 40)).save(d / f"{name}.jpg")


def test_dataset_reads_voc_and_can_drop_difficult(voc_root):
    _write_jpeg(voc_root, "000001", (500, 375))
    _write_jpeg(voc_root, "000002", (640, 480))
    ds = VocDetection(voc_root, TEST_SOURCES, size=64)
    assert len(ds) == 2
    first = ds[0]
    assert first["image_id"] == "000001"
    assert len(first["labels"]["class_labels"]) == 2  # dog + difficult person

    no_difficult = VocDetection(voc_root, TEST_SOURCES, size=64, include_difficult=False)
    assert len(no_difficult[0]["labels"]["class_labels"]) == 1


def test_collate_stacks_images_and_keeps_labels_as_a_list(voc_root):
    _write_jpeg(voc_root, "000001", (500, 375))
    _write_jpeg(voc_root, "000002", (640, 480))
    ds = VocDetection(voc_root, TEST_SOURCES, size=64)
    batch = collate([ds[0], ds[1]])
    assert batch["pixel_values"].shape == (2, 3, 64, 64)
    assert len(batch["labels"]) == 2 and batch["orig_size"] == [(500, 375), (640, 480)]
