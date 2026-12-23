import numpy as np
import pytest
import torch

from aristotle.classes import VOC_CLASSES
from aristotle.model import decode_outputs, pick_device, to_voc_labels
from aristotle.pipeline import Detections


def logits_for(entries, queries=6, classes=20):
    """Logits that sigmoid to ~0 everywhere except the given (query, class, probability) cells."""
    logits = torch.full((1, queries, classes), -12.0)
    for q, c, p in entries:
        logits[0, q, c] = float(np.log(p / (1 - p)))
    return logits


def boxes_for(queries=6):
    b = torch.zeros(1, queries, 4)
    b[0, :, :] = torch.tensor([0.5, 0.5, 0.2, 0.2])
    return b


def test_decode_picks_best_query_class_pairs():
    boxes = boxes_for()
    boxes[0, 2] = torch.tensor([0.25, 0.5, 0.5, 1.0])
    dets = decode_outputs(logits_for([(2, 7, 0.9), (4, 3, 0.6)]), boxes, [(200, 100)], conf=0.5)[0]
    assert dets.labels.tolist() == [7, 3]
    assert dets.scores == pytest.approx([0.9, 0.6], abs=1e-4)
    assert dets.boxes[0].tolist() == pytest.approx([0, 0, 100, 100])


def test_decode_applies_confidence_threshold_and_top_k():
    logits = logits_for([(0, 1, 0.9), (1, 2, 0.7), (2, 3, 0.2)])
    assert len(decode_outputs(logits, boxes_for(), [(10, 10)], conf=0.5)[0]) == 2
    assert len(decode_outputs(logits, boxes_for(), [(10, 10)], conf=0.1, top_k=1)[0]) == 1


def test_one_query_can_report_two_classes():
    dets = decode_outputs(logits_for([(0, 1, 0.9), (0, 2, 0.8)]), boxes_for(), [(10, 10)], conf=0.5)[0]
    assert sorted(dets.labels.tolist()) == [1, 2]


def test_decode_clips_boxes_to_the_image():
    boxes = boxes_for()
    boxes[0, 0] = torch.tensor([0.95, 0.5, 0.4, 0.4])
    dets = decode_outputs(logits_for([(0, 0, 0.9)]), boxes, [(100, 100)], conf=0.5)[0]
    assert dets.boxes[0][2] == 100.0


def test_decode_with_no_detections():
    dets = decode_outputs(logits_for([]), boxes_for(), [(10, 10)], conf=0.5)[0]
    assert len(dets) == 0 and dets.boxes.shape == (0, 4)


def test_zero_shot_label_mapping_by_name():
    coco = {0: "person", 1: "airplane", 2: "toaster", 3: "couch"}
    dets = Detections(np.zeros((4, 4)), np.array([0.9, 0.8, 0.7, 0.6]), np.array([0, 1, 2, 3]))
    mapped = to_voc_labels(dets, coco)
    assert mapped.labels.tolist() == [VOC_CLASSES.index("person"), VOC_CLASSES.index("aeroplane"), VOC_CLASSES.index("sofa")]
    assert mapped.scores.tolist() == [0.9, 0.8, 0.6]


def test_pick_device_returns_a_usable_device():
    assert pick_device("cpu").type == "cpu"
    assert pick_device().type in {"cpu", "cuda", "mps"}
