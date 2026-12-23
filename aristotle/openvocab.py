"""Find things in a photo from words, including objects outside the 20 VOC classes (OWLv2).

    python -m aristotle.openvocab photo.jpg "red bicycle, coffee cup, street sign" --save found.jpg
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from PIL import Image

from .boxes import clip_boxes, cxcywh_to_xyxy
from .model import pick_device
from .nms import class_aware_nms
from .pipeline import Detections, top_k

DEFAULT_MODEL = "google/owlv2-base-patch16-ensemble"  # Apache-2.0
MAX_QUERIES = 20
MAX_QUERY_CHARS = 60


def parse_queries(text: str) -> list[str]:
    """'red bicycle, Cup,, red bicycle' -> ['red bicycle', 'Cup']  (comma separated, no empties or repeats)."""
    seen: list[str] = []
    for part in (text or "").split(","):
        q = " ".join(part.split())
        if q and q.lower() not in [s.lower() for s in seen]:
            seen.append(q)
    if not seen:
        raise ValueError("Type at least one thing to look for, separated by commas.")
    if len(seen) > MAX_QUERIES:
        raise ValueError(f"Too many items ({len(seen)}); the limit is {MAX_QUERIES}.")
    if any(len(q) > MAX_QUERY_CHARS for q in seen):
        raise ValueError(f"Each item must be under {MAX_QUERY_CHARS} characters.")
    return seen


def decode_owl(
    logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    image_size: tuple[int, int],
    threshold: float = 0.2,
    padded_square: bool = True,
    nms_iou: float = 0.3,
    keep: int = 100,
) -> Detections:
    """Turn OWL's raw output for ONE image into detections.

    ``logits`` is (patches, queries) and ``pred_boxes`` is (patches, 4) as centre-x, centre-y, w, h
    in 0..1. OWLv2 pads the picture to a square before predicting, so its boxes are fractions of the
    longer side, not of the picture; OWL-ViT v1 (``padded_square=False``) squashes the picture instead.
    The label of each detection is the index of the query that matched.
    """
    width, height = image_size
    scores = torch.sigmoid(logits.float()).cpu().numpy()
    boxes = cxcywh_to_xyxy(pred_boxes.float().cpu().numpy())
    scale = np.array([max(width, height)] * 4 if padded_square else [width, height, width, height], dtype=np.float64)
    boxes = clip_boxes(boxes * scale, width, height)

    patch, query = np.nonzero(scores >= threshold)
    b, s, lab = boxes[patch], scores[patch, query], query
    ok = ((b[:, 2] - b[:, 0]) > 1) & ((b[:, 3] - b[:, 1]) > 1)
    b, s, lab = b[ok], s[ok], lab[ok]
    if not len(s):
        return Detections()
    kept = class_aware_nms(b, s, lab, nms_iou)
    return top_k(Detections(b[kept], s[kept], lab[kept].astype(int)), keep)


def load_open_vocab(model_id: str = DEFAULT_MODEL, device: torch.device | None = None):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = device or pick_device()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
    return model, processor, "owlv2" in model_id.lower()


@torch.no_grad()
def find(model, processor, padded_square: bool, image: Image.Image, queries: list[str], device, threshold: float = 0.2) -> Detections:
    rgb = image.convert("RGB")
    inputs = processor(text=[queries], images=rgb, return_tensors="pt").to(device)
    out = model(**inputs)
    return decode_owl(out.logits[0], out.pred_boxes[0], rgb.size, threshold, padded_square)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("queries", help="comma separated, e.g. 'red bicycle, coffee cup'")
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--save", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    from .draw import draw_detections
    from .explain import explain_scene

    queries = parse_queries(args.queries)
    device = pick_device(args.device)
    model, processor, padded = load_open_vocab(args.model, device)
    image = Image.open(args.image)
    dets = find(model, processor, padded, image, queries, device, args.threshold)
    print(explain_scene(dets, queries, *image.size, min_score=args.threshold))
    if args.save:
        draw_detections(image, dets, queries, args.threshold).save(args.save)
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
