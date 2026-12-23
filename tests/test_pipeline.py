import numpy as np
import pytest

from aristotle.classes import VOC_CLASSES
from aristotle.pipeline import Detections, evaluate, fuse
from aristotle.voc import VocAnnotation, VocObject

DOG = VOC_CLASSES.index("dog")
CAT = VOC_CLASSES.index("cat")


def det(box, score, label):
    return Detections(np.array([box], dtype=float), np.array([score]), np.array([label]))


def annotations():
    return [
        VocAnnotation("a", 200, 100, [VocObject(DOG, (10, 10, 110, 90), False)]),
        VocAnnotation("b", 200, 100, [VocObject(CAT, (50, 20, 150, 80), False)]),
    ]


def test_fuse_of_identical_detections_keeps_box_and_score():
    d = det((10, 10, 110, 90), 0.8, DOG)
    fused = fuse([d, d], 200, 100)
    assert fused.boxes[0].tolist() == pytest.approx([10, 10, 110, 90])
    assert fused.scores[0] == pytest.approx(0.8)
    assert fused.labels.tolist() == [DOG]


def test_fuse_penalises_detection_only_one_model_found():
    fused = fuse([det((10, 10, 110, 90), 0.8, DOG), Detections()], 200, 100)
    assert fused.scores[0] == pytest.approx(0.4)


def test_perfect_detections_give_map_one():
    preds = {
        "a": det((10, 10, 110, 90), 0.9, DOG),
        "b": det((50, 20, 150, 80), 0.9, CAT),
    }
    result = evaluate(annotations(), preds)
    assert result.mean_ap == pytest.approx(1.0)
    assert set(result.per_class) == {"dog", "cat"}
    assert result.num_images == 2


def test_missing_detections_score_zero():
    assert evaluate(annotations(), {}).mean_ap == 0.0


def test_wrong_label_is_not_rewarded():
    preds = {"a": det((10, 10, 110, 90), 0.9, CAT), "b": det((50, 20, 150, 80), 0.9, DOG)}
    assert evaluate(annotations(), preds).mean_ap == 0.0


def test_fusion_can_beat_a_single_noisy_model():
    good = {"a": det((10, 10, 110, 90), 0.9, DOG), "b": det((50, 20, 150, 80), 0.9, CAT)}
    # a second model that hallucinates a confident dog in image b
    noisy_b = Detections(
        np.array([[50, 20, 150, 80], [0, 0, 20, 20]], dtype=float),
        np.array([0.6, 0.95]),
        np.array([CAT, DOG]),
    )
    single = evaluate(annotations(), {"a": good["a"], "b": noisy_b}).mean_ap
    fused = {
        "a": fuse([good["a"], good["a"]], 200, 100),
        "b": fuse([good["b"], noisy_b], 200, 100),
    }
    # single noisy model: dog AP 0.5, cat AP 1.0 -> 0.75. Fused: the lone hallucination is halved
    # and ranks below the real dog, so dog AP rises to 1.0.
    assert single == pytest.approx(0.75)
    assert evaluate(annotations(), fused).mean_ap == pytest.approx(1.0)
