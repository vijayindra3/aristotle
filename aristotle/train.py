"""Fine-tune RT-DETR on Pascal VOC.

    python -m aristotle.train --voc-root /data/VOCdevkit --out runs/voc

Trains on VOC07 trainval + VOC12 trainval and validates on VOC07 test after every epoch, keeping
the best checkpoint in <out>/best (loadable with ``RTDetrForObjectDetection.from_pretrained``).
Works on NVIDIA GPUs (CUDA), Apple Silicon (MPS) and CPU. Re-running with ``--resume`` continues
from <out>/last.pt.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import TEST_SOURCES, TRAIN_SOURCES, VocDetection, collate
from .evaluate import run_evaluation
from .model import DEFAULT_CHECKPOINT, load_detector, pick_device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def param_groups(model, lr: float, backbone_lr: float, weight_decay: float):
    """The pretrained backbone gets a smaller learning rate than the encoder/decoder/heads."""
    backbone, rest = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (backbone if "backbone" in name else rest).append(p)
    groups = [{"params": rest, "lr": lr}]
    if backbone:
        groups.append({"params": backbone, "lr": backbone_lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def warmup_cosine(total_steps: int, warmup_steps: int, floor: float = 0.05):
    """LR multiplier: linear warm-up, then cosine decay down to ``floor`` of the base rate."""

    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return fn


def amp_dtype(device: torch.device):
    """bf16 autocast on CUDA GPUs that support it; full precision elsewhere (safe default)."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None


def train_one_epoch(model, loader, optimizer, scheduler, device, grad_clip: float, log_every: int = 50) -> float:
    model.train()
    dtype = amp_dtype(device)
    total, n = 0.0, 0
    for step, batch in enumerate(loader):
        pixels = batch["pixel_values"].to(device, non_blocking=True)
        labels = [{k: v.to(device) for k, v in lab.items()} for lab in batch["labels"]]
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            out = model(pixel_values=pixels, labels=labels)
        loss = out.loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss became {loss.item()} at step {step}; lower --lr and try again")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        total += loss.item()
        n += 1
        if step % log_every == 0:
            print(f"  step {step:>5}/{len(loader)}  loss {loss.item():.3f}", flush=True)
    return total / max(1, n)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--voc-root", required=True, help="folder containing VOC2007/ and VOC2012/")
    p.add_argument("--out", default="runs/voc")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--backbone-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-limit", type=int, default=None, help="validate on the first N test images only")
    p.add_argument("--train-limit", type=int, default=None, help="use the first N images per split (debugging)")
    p.add_argument("--no-voc12", action="store_true", help="train on VOC07 trainval only")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    seed_everything(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sources = TRAIN_SOURCES[:1] if args.no_voc12 else TRAIN_SOURCES
    train_ds = VocDetection(args.voc_root, sources, train=True, size=args.size, limit=args.train_limit, seed=args.seed)
    val_ds = VocDetection(args.voc_root, TEST_SOURCES, train=False, limit=args.val_limit)
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate,
        drop_last=True,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    print(f"device={device}  train images={len(train_ds)}  val images={len(val_ds)}  steps/epoch={len(loader)}")

    model = load_detector(args.checkpoint).to(device)
    optimizer = param_groups(model, args.lr, args.backbone_lr, args.weight_decay)
    total_steps = args.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(total_steps, args.warmup_steps))

    start_epoch, best_map, history = 0, -1.0, []
    last = out / "last.pt"
    if args.resume and last.exists():
        state = torch.load(last, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, best_map, history = state["epoch"] + 1, state["best_map"], state["history"]
        print(f"resumed after epoch {state['epoch'] + 1}, best mAP so far {best_map:.4f}")

    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        print(f"epoch {epoch + 1}/{args.epochs}")
        train_loss = train_one_epoch(model, loader, optimizer, scheduler, device, args.grad_clip)
        result = run_evaluation(model, val_ds, device, batch_size=args.batch_size, size=args.size)
        record = {"epoch": epoch + 1, "train_loss": train_loss, "val_map": result.mean_ap, "seconds": time.time() - t0}
        history.append(record)
        print(f"  train loss {train_loss:.3f}   val mAP@0.5 {result.mean_ap:.4f}   ({record['seconds']:.0f}s)")

        if result.mean_ap > best_map:
            best_map = result.mean_ap
            model.save_pretrained(out / "best")
            (out / "best_per_class.json").write_text(json.dumps(result.per_class, indent=2))
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best_map": best_map,
                "history": history,
            },
            last,
        )
        (out / "history.json").write_text(json.dumps(history, indent=2))

    print(f"done. best val mAP@0.5 = {best_map:.4f}  (checkpoint: {out / 'best'})")


if __name__ == "__main__":
    main()
