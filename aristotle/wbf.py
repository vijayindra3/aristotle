"""Weighted boxes fusion (Solovyev et al., 2021, https://arxiv.org/abs/1910.13302).

Instead of discarding overlapping boxes like NMS, WBF merges them: each
cluster of same-label boxes becomes one box whose coordinates are the
score-weighted average of its members. A box that several models agree on
keeps a high score; a box only one model found is down-weighted.
"""

from __future__ import annotations

import numpy as np

from .boxes import as_boxes, iou


def _fuse_cluster(scores: list[float], boxes: list[np.ndarray]) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    b = np.asarray(boxes, dtype=np.float64)
    total = s.sum()
    if total <= 0:
        return b.mean(axis=0)
    return (s[:, None] * b).sum(axis=0) / total


def weighted_boxes_fusion(
    boxes_list,
    scores_list,
    labels_list,
    weights=None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0,
    conf_type: str = "avg",
):
    """Fuse predictions from several models.

    boxes_list[m] is an (N, 4) xyxy array from model m, scores_list[m] and
    labels_list[m] are its confidences and integer labels. Returns
    (boxes, scores, labels) sorted by score, highest first.

    conf_type:
      "avg": mean member score, scaled by how many models contributed.
             fused = mean(scores) * min(n_models, cluster_size) / sum(weights)
      "max": highest member score divided by the largest model weight.
    """
    n_models = len(boxes_list)
    if not (n_models == len(scores_list) == len(labels_list)):
        raise ValueError("boxes_list, scores_list and labels_list must have one entry per model")
    if conf_type not in ("avg", "max"):
        raise ValueError(f"unknown conf_type {conf_type!r}")

    w = np.ones(n_models) if weights is None else np.asarray(weights, dtype=np.float64)
    if len(w) != n_models:
        raise ValueError("weights must have one entry per model")
    if np.any(w <= 0):
        raise ValueError("model weights must be positive")

    entries: list[tuple[int, float, np.ndarray]] = []
    for m in range(n_models):
        b = as_boxes(boxes_list[m])
        s = np.asarray(scores_list[m], dtype=np.float64).reshape(-1)
        lab = np.asarray(labels_list[m]).reshape(-1)
        if not (len(b) == len(s) == len(lab)):
            raise ValueError(f"model {m}: boxes, scores and labels differ in length")
        for k in range(len(b)):
            if s[k] < skip_box_thr:
                continue
            entries.append((int(lab[k]), float(s[k] * w[m]), b[k]))

    out_boxes: list[np.ndarray] = []
    out_scores: list[float] = []
    out_labels: list[int] = []

    for label in sorted({e[0] for e in entries}):
        group = sorted((e for e in entries if e[0] == label), key=lambda e: -e[1])
        clusters: list[dict] = []
        for _, score, box in group:
            best, best_iou = -1, iou_thr
            for ci, cluster in enumerate(clusters):
                overlap = iou(cluster["fused"], box)
                if overlap > best_iou:
                    best, best_iou = ci, overlap
            if best == -1:
                clusters.append({"scores": [score], "boxes": [box], "fused": box.copy()})
            else:
                cluster = clusters[best]
                cluster["scores"].append(score)
                cluster["boxes"].append(box)
                cluster["fused"] = _fuse_cluster(cluster["scores"], cluster["boxes"])

        for cluster in clusters:
            scores = np.asarray(cluster["scores"])
            if conf_type == "avg":
                conf = scores.mean() * min(n_models, len(scores)) / w.sum()
            else:
                conf = scores.max() / w.max()
            out_boxes.append(cluster["fused"])
            out_scores.append(float(conf))
            out_labels.append(label)

    if not out_boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)

    order = np.argsort(-np.asarray(out_scores), kind="stable")
    return (
        np.asarray(out_boxes)[order],
        np.asarray(out_scores)[order],
        np.asarray(out_labels, dtype=int)[order],
    )
