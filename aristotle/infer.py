"""Describe a picture from the command line.

    python -m aristotle.infer photo.jpg --checkpoint runs/voc/best --save annotated.jpg --ocr
"""

from __future__ import annotations

import argparse

from PIL import Image

from .classes import VOC_CLASSES
from .draw import draw_detections
from .explain import explain_scene, explain_text
from .model import DEFAULT_CHECKPOINT, load_detector, pick_device, predict


def read_text(image: Image.Image) -> str:
    """OCR through EasyOCR (optional extra: pip install -r requirements-ocr.txt)."""
    try:
        import easyocr
        import numpy as np
    except ImportError as e:  # pragma: no cover - depends on the optional extra
        raise SystemExit("OCR needs EasyOCR: pip install -r requirements-ocr.txt") from e
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return " ".join(reader.readtext(np.asarray(image.convert("RGB")), detail=0))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Hub id or a folder saved by train.py (default: the COCO-pretrained RT-DETR, no training needed)")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--tta", action="store_true")
    p.add_argument("--ocr", action="store_true")
    p.add_argument("--save", default=None, help="write the annotated image here")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = pick_device(args.device)
    model = load_detector(args.checkpoint, voc_head=False).to(device)
    labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    image = Image.open(args.image).convert("RGB")
    dets = predict(model, [image], device, conf=args.conf, tta=args.tta)[0]
    print(explain_scene(dets, labels, *image.size, min_score=args.conf))
    if args.ocr:
        print(explain_text(read_text(image)))
    if args.save:
        draw_detections(image, dets, labels, args.conf).save(args.save)
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
