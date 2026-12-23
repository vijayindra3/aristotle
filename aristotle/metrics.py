"""Average precision following the Pascal VOC protocol.

Detections are matched to ground truth greedily in order of confidence.
Boxes marked "difficult" are neither rewarded nor penalised.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boxes import iou_matrix


def voc_ap(recall: np.ndarray, precision: np.ndarray, use_07_metric: bool = True) -> float:
    """Area under the precision/recall curve.

    use_07_metric=True is the 11-point interpolation used for VOC2007 results.
    """
    recall = np.asarray(recall, dtype=np.float64)
    precision = np.asarray(precision, dtype=np.float64)

    if use_07_metric:
        ap = 0.0
        for t in np.arange(0.0, 1.1, 0.1):
            mask = recall >= t
            p = precision[mask].max() if mask.any() else 0.0
            ap += p / 11.0
        return float(ap)

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    changes = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changes + 1] - mrec[changes]) * mpre[changes + 1]))


@dataclass
class ClassResult:
    ap: float
    num_gt: int
    num_detections: int


def average_precision(
    detections: list[tuple[str, float, tuple[float, float, float, float]]],
    ground_truths: dict[str, list[tuple[tuple[float, float, float, float], bool]]],
    iou_thr: float = 0.5,
    use_07_metric: bool = True,
) -> ClassResult:
    """AP for one class.

    detections: (image_id, score, xyxy box) for every detection of this class.
    ground_truths: image_id -> [(xyxy box, difficult), ...] for this class.
    """
    num_gt = sum(1 for objs in ground_truths.values() for _, difficult in objs if not difficult)
    if num_gt == 0:
        return ClassResult(ap=0.0, num_gt=0, num_detections=len(detections))

    ordered = sorted(detections, key=lambda d: -d[1])
    used = {img: np.zeros(len(objs), dtype=bool) for img, objs in ground_truths.items()}

    tp: list[int] = []
    fp: list[int] = []
    for image_id, _score, box in ordered:
        objs = ground_truths.get(image_id, [])
        if not objs:
            tp.append(0)
            fp.append(1)
            continue

        gt_boxes = np.asarray([o[0] for o in objs], dtype=np.float64)
        overlaps = iou_matrix([box], gt_boxes)[0]
        j = int(np.argmax(overlaps))

        if overlaps[j] >= iou_thr:
            if objs[j][1]:  # difficult: ignore
                continue
            if not used[image_id][j]:
                used[image_id][j] = True
                tp.append(1)
                fp.append(0)
            else:
                tp.append(0)
                fp.append(1)
        else:
            tp.append(0)
            fp.append(1)

    if not tp:
        return ClassResult(ap=0.0, num_gt=num_gt, num_detections=len(detections))

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / num_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, np.finfo(np.float64).eps)
    return ClassResult(
        ap=voc_ap(recall, precision, use_07_metric),
        num_gt=num_gt,
        num_detections=len(detections),
    )


def mean_average_precision(per_class: dict[int, ClassResult]) -> float:
    """Mean of AP over classes that actually appear in the ground truth."""
    values = [r.ap for r in per_class.values() if r.num_gt > 0]
    return float(np.mean(values)) if values else 0.0
