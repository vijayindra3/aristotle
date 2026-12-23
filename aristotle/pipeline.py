"""Glue between detectors, fusion and the VOC evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .classes import VOC_CLASSES
from .metrics import ClassResult, average_precision, mean_average_precision
from .voc import VocAnnotation
from .wbf import weighted_boxes_fusion


@dataclass
class Detections:
    """Detections for one image. Boxes are xyxy pixels, labels are VOC class ids."""

    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    scores: np.ndarray = field(default_factory=lambda: np.zeros(0))
    labels: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))

    def __len__(self) -> int:
        return len(self.scores)


def top_k(dets: Detections, k: int) -> Detections:
    """Keep the k highest-scoring detections."""
    order = np.argsort(-dets.scores, kind="stable")[:k]
    return Detections(dets.boxes[order], dets.scores[order], dets.labels[order])


def fuse(
    per_model: list[Detections],
    width: int,
    height: int,
    weights=None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.001,
    conf_type: str = "avg",
) -> Detections:
    """Fuse several models' detections for one image with weighted boxes fusion."""
    scale = np.array([width, height, width, height], dtype=np.float64)
    boxes, scores, labels = weighted_boxes_fusion(
        [d.boxes / scale for d in per_model],
        [d.scores for d in per_model],
        [d.labels for d in per_model],
        weights=weights,
        iou_thr=iou_thr,
        skip_box_thr=skip_box_thr,
        conf_type=conf_type,
    )
    return Detections(boxes * scale, scores, labels)


@dataclass
class EvalResult:
    mean_ap: float
    per_class: dict[str, float]
    num_images: int


def evaluate(
    annotations: list[VocAnnotation],
    detections_by_image: dict[str, Detections],
    iou_thr: float = 0.5,
    use_07_metric: bool = True,
) -> EvalResult:
    """Score detections against VOC ground truth. Images with no detections count as misses."""
    gts: dict[int, dict[str, list]] = {c: {} for c in range(len(VOC_CLASSES))}
    dets: dict[int, list] = {c: [] for c in range(len(VOC_CLASSES))}

    for ann in annotations:
        for obj in ann.objects:
            gts[obj.label].setdefault(ann.image_id, []).append((obj.box, obj.difficult))

        d = detections_by_image.get(ann.image_id)
        if d is None:
            continue
        for box, score, label in zip(d.boxes, d.scores, d.labels):
            dets[int(label)].append((ann.image_id, float(score), tuple(box)))

    per_class: dict[int, ClassResult] = {
        c: average_precision(dets[c], gts[c], iou_thr, use_07_metric) for c in range(len(VOC_CLASSES))
    }
    return EvalResult(
        mean_ap=mean_average_precision(per_class),
        per_class={VOC_CLASSES[c]: r.ap for c, r in per_class.items() if r.num_gt > 0},
        num_images=len(annotations),
    )
