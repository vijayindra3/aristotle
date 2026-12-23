import pytest

from aristotle.nms import class_aware_nms, nms


def test_keeps_higher_scoring_of_two_overlapping_boxes():
    boxes = [[0, 0, 10, 10], [1, 1, 11, 11]]
    assert nms(boxes, [0.6, 0.9], iou_thr=0.45) == [1]


def test_keeps_disjoint_boxes_sorted_by_score():
    boxes = [[0, 0, 10, 10], [50, 50, 60, 60]]
    assert nms(boxes, [0.3, 0.8]) == [1, 0]


def test_empty_input():
    assert nms([], []) == []


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        nms([[0, 0, 1, 1]], [0.5, 0.5])


def test_class_aware_keeps_overlapping_boxes_with_different_labels():
    boxes = [[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10]]
    scores = [0.9, 0.8, 0.7]
    labels = [1, 1, 2]
    assert class_aware_nms(boxes, scores, labels) == [0, 2]
