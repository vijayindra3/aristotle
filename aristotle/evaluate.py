"""Score a detector on Pascal VOC with the VOC07 metric (11-point AP, IoU 0.5, difficult ignored).

    python -m aristotle.evaluate --voc-root /data/VOCdevkit --checkpoint runs/voc/best
    python -m aristotle.evaluate --voc-root /data/VOCdevkit --checkpoint PekingU/rtdetr_r18vd --zero-shot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from .data import TEST_SOURCES, VocDetection
from .model import DEFAULT_CHECKPOINT, load_detector, pick_device, predict, to_voc_labels
from .pipeline import EvalResult, evaluate
from .voc import image_path


def _keep_batch(batch):
    return batch  # module-level so DataLoader workers can pickle it on Windows


class _ImageOnly(torch.utils.data.Dataset):
    """Original-resolution images, so boxes can be predicted in each image's own pixels."""

    def __init__(self, ds: VocDetection):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        year, image_id, _ = self.ds.items[i]
        return image_id, Image.open(image_path(self.ds.root, image_id, year)).convert("RGB")


def run_evaluation(
    model,
    dataset: VocDetection,
    device: torch.device,
    batch_size: int = 8,
    conf: float = 0.01,
    tta: bool = False,
    zero_shot: bool = False,
    num_workers: int = 0,
    size: int = 640,
) -> EvalResult:
    """Run ``model`` over ``dataset`` and score it. ``zero_shot`` maps a COCO model's labels onto VOC."""
    loader = DataLoader(_ImageOnly(dataset), batch_size=batch_size, num_workers=num_workers, collate_fn=_keep_batch)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    detections = {}
    for batch in loader:
        ids = [b[0] for b in batch]
        images = [b[1] for b in batch]
        for image_id, dets in zip(ids, predict(model, images, device, size=size, conf=conf, tta=tta)):
            detections[image_id] = to_voc_labels(dets, id2label) if zero_shot else dets
    annotations = [dataset.annotation(i) for i in range(len(dataset))]
    return evaluate(annotations, detections)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--voc-root", required=True, help="folder containing VOC2007/ (the VOCdevkit folder)")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Hub id or a folder saved by train.py")
    p.add_argument("--zero-shot", action="store_true", help="checkpoint is COCO-trained: map its labels to VOC by name")
    p.add_argument("--tta", action="store_true", help="also run the mirrored image and fuse with WBF")
    p.add_argument("--limit", type=int, default=None, help="only the first N images (quick check)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None, help="write results as JSON")
    args = p.parse_args()

    device = pick_device(args.device)
    model = load_detector(args.checkpoint, voc_head=False).to(device)
    ds = VocDetection(args.voc_root, TEST_SOURCES, train=False, limit=args.limit)
    print(f"{len(ds)} images, device={device}")
    result = run_evaluation(model, ds, device, args.batch_size, tta=args.tta, zero_shot=args.zero_shot)

    print(f"mAP@0.5 (VOC07 11-point): {result.mean_ap:.4f}")
    for name, ap in sorted(result.per_class.items()):
        print(f"  {name:<12} {ap:.4f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint": args.checkpoint,
            "zero_shot": args.zero_shot,
            "tta": args.tta,
            "num_images": result.num_images,
            "mean_ap": result.mean_ap,
            "per_class": result.per_class,
        }
        Path(args.out).write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
