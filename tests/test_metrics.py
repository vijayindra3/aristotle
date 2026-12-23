import numpy as np
import pytest

from aristotle.metrics import ClassResult, average_precision, mean_average_precision, voc_ap

BOX = (0.0, 0.0, 10.0, 10.0)
OTHER = (100.0, 100.0, 110.0, 110.0)


def test_voc_ap_perfect_both_variants():
    recall = np.array([0.5, 1.0])
    precision = np.array([1.0, 1.0])
    assert voc_ap(recall, precision, True) == pytest.approx(1.0)
    assert voc_ap(recall, precision, False) == pytest.approx(1.0)


def test_false_positive_ranked_first_halves_ap():
    gts = {"a": [(BOX, False)]}
    dets = [("a", 0.9, OTHER), ("a", 0.8, BOX)]
    assert average_precision(dets, gts).ap == pytest.approx(0.5)


def test_duplicate_detection_counts_as_false_positive():
    gts = {"a": [(BOX, False), (OTHER, False)]}
    dets = [("a", 0.9, BOX), ("a", 0.8, BOX), ("a", 0.7, OTHER)]
    # precision after each det: 1, 1/2, 2/3; recall: .5, .5, 1
    expected = (6 * 1.0 + 5 * (2 / 3)) / 11
    assert average_precision(dets, gts).ap == pytest.approx(expected)


def test_difficult_objects_are_ignored():
    gts = {"a": [(BOX, True), (OTHER, False)]}
    dets = [("a", 0.9, BOX), ("a", 0.8, OTHER)]
    result = average_precision(dets, gts)
    assert result.num_gt == 1
    assert result.ap == pytest.approx(1.0)


def test_detection_in_image_without_ground_truth_is_false_positive():
    gts = {"a": [(BOX, False)]}
    dets = [("b", 0.99, BOX), ("a", 0.5, BOX)]
    assert average_precision(dets, gts).ap == pytest.approx(0.5)


def test_overlap_below_threshold_is_a_miss():
    gts = {"a": [(BOX, False)]}
    shifted = (6.0, 0.0, 16.0, 10.0)  # IoU 4/16 = 0.25
    assert average_precision([("a", 0.9, shifted)], gts, iou_thr=0.5).ap == 0.0


def test_no_ground_truth_gives_zero_and_reports_no_gt():
    result = average_precision([("a", 0.9, BOX)], {})
    assert result == ClassResult(ap=0.0, num_gt=0, num_detections=1)


def test_no_detections_gives_zero_ap():
    assert average_precision([], {"a": [(BOX, False)]}).ap == 0.0


def test_area_metric_matches_hand_calculation():
    gts = {"a": [(BOX, False), (OTHER, False)]}
    dets = [("a", 0.9, BOX), ("a", 0.8, (50.0, 50.0, 60.0, 60.0)), ("a", 0.7, OTHER)]
    # precision 1, 1/2, 2/3 at recall .5, .5, 1 -> envelope 1, 2/3, 2/3
    # area = 0.5 * 1 + 0.5 * 2/3
    result = average_precision(dets, gts, use_07_metric=False)
    assert result.ap == pytest.approx(0.5 + 0.5 * 2 / 3)


def test_mean_ap_skips_classes_without_ground_truth():
    per_class = {
        0: ClassResult(ap=1.0, num_gt=3, num_detections=3),
        1: ClassResult(ap=0.0, num_gt=0, num_detections=5),
        2: ClassResult(ap=0.5, num_gt=2, num_detections=2),
    }
    assert mean_average_precision(per_class) == pytest.approx(0.75)
    assert mean_average_precision({}) == 0.0
