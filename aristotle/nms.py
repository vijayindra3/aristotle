"""Non-maximum suppression."""

from __future__ import annotations

import numpy as np

from .boxes import as_boxes, iou_matrix


def nms(boxes, scores, iou_thr: float = 0.45) -> list[int]:
    """Greedy NMS. Returns indices of kept boxes, highest score first."""
    b = as_boxes(boxes)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(b) != len(s):
        raise ValueError("boxes and scores must have the same length")

    order = np.argsort(-s, kind="stable")
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        overlaps = iou_matrix(b[i : i + 1], b[order[1:]])[0]
        order = order[1:][overlaps <= iou_thr]
    return keep


def class_aware_nms(boxes, scores, labels, iou_thr: float = 0.45) -> list[int]:
    """NMS applied separately to each label. Result is sorted by score, highest first."""
    b = as_boxes(boxes)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    lab = np.asarray(labels).reshape(-1)
    if not (len(b) == len(s) == len(lab)):
        raise ValueError("boxes, scores and labels must have the same length")

    kept: list[int] = []
    for label in np.unique(lab):
        idx = np.flatnonzero(lab == label)
        for k in nms(b[idx], s[idx], iou_thr):
            kept.append(int(idx[k]))
    kept.sort(key=lambda i: -s[i])
    return kept
