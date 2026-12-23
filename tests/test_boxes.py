import numpy as np
import pytest

from aristotle.boxes import (
    boxes_from_letterbox, boxes_to_letterbox, box_area, clip_boxes, cxcywh_to_xyxy,
    iou, iou_matrix, letterbox_params,
)


def test_iou_identical_and_disjoint():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_iou_half_overlap_is_one_third():
    # intersection 5x10 = 50, union 100 + 100 - 50 = 150
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)


def test_iou_zero_area_boxes_do_not_divide_by_zero():
    assert iou([5, 5, 5, 5], [5, 5, 5, 5]) == 0.0


def test_iou_matrix_shape_and_empty_inputs():
    m = iou_matrix([[0, 0, 1, 1], [0, 0, 2, 2]], [[0, 0, 1, 1]])
    assert m.shape == (2, 1)
    assert iou_matrix([], [[0, 0, 1, 1]]).shape == (0, 1)
    assert iou_matrix([[0, 0, 1, 1]], []).shape == (1, 0)


def test_box_area_ignores_inverted_boxes():
    assert box_area([[0, 0, 4, 5], [4, 4, 2, 2]]).tolist() == [20.0, 0.0]


def test_cxcywh_to_xyxy():
    assert cxcywh_to_xyxy([[50, 50, 20, 40]]).tolist() == [[40.0, 30.0, 60.0, 70.0]]


def test_clip_boxes():
    clipped = clip_boxes([[-5, -5, 700, 500]], 640, 480)
    assert clipped.tolist() == [[0.0, 0.0, 640.0, 480.0]]


def test_letterbox_landscape():
    lb = letterbox_params(1280, 720, 640)
    assert lb.scale == 0.5
    assert (lb.pad_x, lb.pad_y) == (0, 140)


def test_letterbox_portrait():
    lb = letterbox_params(480, 640, 640)
    assert lb.scale == 1.0
    assert (lb.pad_x, lb.pad_y) == (80, 0)


def test_letterbox_rejects_bad_size():
    with pytest.raises(ValueError):
        letterbox_params(0, 100)


@pytest.mark.parametrize("size", [(1280, 720), (480, 640), (640, 640), (333, 517)])
def test_letterbox_round_trip(size):
    lb = letterbox_params(*size)
    original = np.array([[size[0] * 0.1, size[1] * 0.2, size[0] * 0.6, size[1] * 0.7]])
    back = boxes_from_letterbox(boxes_to_letterbox(original, lb), lb)
    assert np.allclose(back, original)


def test_from_letterbox_clips_to_image():
    lb = letterbox_params(1280, 720, 640)  # padding is rows 0-139 and 500-639
    back = boxes_from_letterbox([[0, 0, 640, 640]], lb)
    assert back.tolist() == [[0.0, 0.0, 1280.0, 720.0]]
