"""Loading RT-DETR from Hugging Face and turning its raw output into detections."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .classes import COCO_CLASSES, VOC_CLASSES, coco_names_to_voc_ids
from .data import DEFAULT_SIZE, image_to_tensor, norm_cxcywh_to_xyxy
from .pipeline import Detections, fuse

DEFAULT_CHECKPOINT = "PekingU/rtdetr_r18vd"  # COCO-pretrained, Apache-2.0, ResNet-18 backbone


def pick_device(preferred: str | None = None) -> torch.device:
    """CUDA on NVIDIA machines, Metal (MPS) on Apple Silicon, otherwise the CPU."""
    if preferred and preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_detector(checkpoint: str | Path = DEFAULT_CHECKPOINT, voc_head: bool = True):
    """Load an RT-DETR checkpoint from the Hugging Face Hub or a local folder.

    With ``voc_head=True`` the classification layers are re-created for the 20 VOC classes
    (the pretrained COCO head has 80, so those weights are dropped and learned during
    fine-tuning). Use ``voc_head=False`` to keep a checkpoint's own labels, for example the
    COCO model for the zero-shot baseline.
    """
    from transformers import RTDetrForObjectDetection

    if voc_head:
        return RTDetrForObjectDetection.from_pretrained(
            str(checkpoint),
            num_labels=len(VOC_CLASSES),
            id2label=dict(enumerate(VOC_CLASSES)),
            label2id={c: i for i, c in enumerate(VOC_CLASSES)},
            ignore_mismatched_sizes=True,
        )
    return RTDetrForObjectDetection.from_pretrained(str(checkpoint))


def decode_outputs(
    logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    sizes: list[tuple[int, int]],
    conf: float = 0.05,
    top_k: int = 100,
) -> list[Detections]:
    """RT-DETR's post-processing.

    RT-DETR scores each (query, class) pair independently with a sigmoid, so the detections are
    the ``top_k`` best pairs over the whole ``queries x classes`` grid, and there is no NMS
    step. ``sizes`` are the original (width, height) per image.
    """
    probs = logits.float().sigmoid()
    batch, queries, classes = probs.shape
    out: list[Detections] = []
    for b in range(batch):
        flat = probs[b].reshape(-1)
        k = min(top_k, flat.numel())
        scores, idx = flat.topk(k)
        keep = scores >= conf
        scores, idx = scores[keep], idx[keep]
        query = idx // classes
        labels = idx % classes
        w, h = sizes[b]
        boxes = norm_cxcywh_to_xyxy(pred_boxes[b][query].float().cpu().numpy(), w, h)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        out.append(Detections(boxes.astype(np.float64), scores.cpu().numpy().astype(np.float64), labels.cpu().numpy()))
    return out


@torch.no_grad()
def predict(
    model,
    images: list[Image.Image],
    device: torch.device,
    size: int = DEFAULT_SIZE,
    conf: float = 0.05,
    top_k: int = 100,
    tta: bool = False,
    fusion_iou: float = 0.55,
) -> list[Detections]:
    """Detect objects in a batch of PIL images, returning boxes in each image's own pixels.

    With ``tta=True`` the image is also run mirrored and the two sets of boxes are merged with
    weighted boxes fusion (the same ensembling idea as combining two detectors, but with one
    model, so there is only one set of weights to ship).
    """
    model.eval()
    sizes = [im.size for im in images]
    batch = torch.stack([image_to_tensor(im, size) for im in images]).to(device)
    out = model(pixel_values=batch)
    dets = decode_outputs(out.logits, out.pred_boxes, sizes, conf, top_k)
    if not tta:
        return dets

    flipped = model(pixel_values=batch.flip(-1))
    flipped_dets = decode_outputs(flipped.logits, flipped.pred_boxes, sizes, conf, top_k)
    fused = []
    for d, f, (w, h) in zip(dets, flipped_dets, sizes):
        f_boxes = f.boxes.copy()
        f_boxes[:, [0, 2]] = w - f.boxes[:, [2, 0]]  # mirror back
        fused.append(fuse([d, Detections(f_boxes, f.scores, f.labels)], w, h, skip_box_thr=conf, iou_thr=fusion_iou))
    return fused


def to_voc_labels(dets: Detections, id2label: dict[int, str]) -> Detections:
    """Re-map a COCO-labelled model's detections onto VOC classes by name; other classes are dropped.

    This is what makes the pretrained COCO checkpoint usable as a zero-shot baseline.
    """
    mapping = coco_names_to_voc_ids(id2label)
    keep = np.array([int(label) in mapping for label in dets.labels], dtype=bool)
    return Detections(
        dets.boxes[keep], dets.scores[keep], np.array([mapping[int(l)] for l in dets.labels[keep]], dtype=int)
    )
