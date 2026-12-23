import numpy as np
import pytest

from aristotle.wbf import weighted_boxes_fusion


def fuse(boxes, scores, labels, **kw):
    return weighted_boxes_fusion(boxes, scores, labels, **kw)


def test_two_models_agreeing_keep_mean_score():
    b, s, l = fuse(
        [[[0, 0, 10, 10]], [[0, 0, 10, 10]]], [[0.8], [0.6]], [[3], [3]]
    )
    assert b.tolist() == [[0.0, 0.0, 10.0, 10.0]]
    assert s[0] == pytest.approx(0.7)
    assert l.tolist() == [3]


def test_box_found_by_one_of_two_models_is_halved():
    _, s, _ = fuse([[[0, 0, 10, 10]], []], [[0.8], []], [[1], []])
    assert s[0] == pytest.approx(0.4)


def test_fused_coordinates_are_score_weighted():
    b, s, _ = fuse(
        [[[0, 0, 10, 10]], [[2, 0, 12, 10]]], [[0.75], [0.25]], [[0], [0]]
    )
    assert b[0] == pytest.approx([0.5, 0.0, 10.5, 10.0])
    assert s[0] == pytest.approx(0.5)  # mean 0.5 * min(2, 2) / 2


def test_different_labels_never_merge():
    b, _, l = fuse(
        [[[0, 0, 10, 10]], [[0, 0, 10, 10]]], [[0.9], [0.9]], [[1], [2]]
    )
    assert len(b) == 2
    assert sorted(l.tolist()) == [1, 2]


def test_boxes_below_iou_threshold_stay_separate():
    b, _, _ = fuse(
        [[[0, 0, 10, 10]], [[8, 0, 18, 10]]], [[0.9], [0.9]], [[1], [1]], iou_thr=0.55
    )
    assert len(b) == 2


def test_skip_box_thr_drops_weak_boxes():
    b, _, _ = fuse([[[0, 0, 10, 10], [50, 50, 60, 60]]], [[0.9, 0.05]], [[1, 1]], skip_box_thr=0.1)
    assert len(b) == 1


def test_three_models_one_cluster():
    boxes = [[[0, 0, 10, 10]]] * 3
    _, s, _ = fuse(boxes, [[0.9], [0.8], [0.7]], [[1], [1], [1]])
    assert s[0] == pytest.approx(0.8)  # mean 0.8 * min(3, 3) / 3


def test_two_boxes_from_same_model_cannot_inflate_score_past_model_count():
    boxes = [[[0, 0, 10, 10], [0, 0, 10, 10]], []]
    _, s, _ = fuse(boxes, [[0.9, 0.9], []], [[1, 1], []])
    assert s[0] == pytest.approx(0.9 * min(2, 2) / 2)


def test_conf_type_max():
    _, s, _ = fuse(
        [[[0, 0, 10, 10]], [[0, 0, 10, 10]]], [[0.9], [0.5]], [[1], [1]], conf_type="max"
    )
    assert s[0] == pytest.approx(0.9)


def test_model_weights_scale_scores():
    _, s, _ = fuse([[[0, 0, 10, 10]], []], [[0.5], []], [[1], []], weights=[2, 1])
    # box score 0.5 * 2 = 1.0, one of two models: 1.0 * 1 / (2 + 1)
    assert s[0] == pytest.approx(1.0 / 3)


def test_results_sorted_by_score():
    _, s, _ = fuse([[[0, 0, 5, 5], [20, 20, 30, 30]]], [[0.3, 0.9]], [[1, 1]])
    assert s.tolist() == sorted(s.tolist(), reverse=True)


def test_empty_input_returns_empty_arrays():
    b, s, l = fuse([[], []], [[], []], [[], []])
    assert b.shape == (0, 4) and s.shape == (0,) and l.shape == (0,)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"conf_type": "median"},
        {"weights": [1]},
        {"weights": [1, -1]},
    ],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        fuse([[[0, 0, 1, 1]], [[0, 0, 1, 1]]], [[0.5], [0.5]], [[0], [0]], **kwargs)


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        fuse([[[0, 0, 1, 1]]], [[0.5, 0.4]], [[0]])
