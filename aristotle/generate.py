"""Text to image with SDXL-Turbo (Hugging Face diffusers).

    python -m aristotle.generate "a red bicycle leaning on a brick wall" --out bike.png
    python -m aristotle.generate "two dogs on a sofa" --out dogs.png --detect runs/voc/best
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch
from PIL import Image

from .model import pick_device

DEFAULT_MODEL = "stabilityai/sdxl-turbo"
MAX_PROMPT_CHARS = 300


@dataclass(frozen=True)
class Settings:
    steps: int = 4
    size: int = 512
    seed: int | None = None


def clean_prompt(prompt: str) -> str:
    p = " ".join((prompt or "").split())
    if not p:
        raise ValueError("Write a prompt first.")
    if len(p) > MAX_PROMPT_CHARS:
        raise ValueError(f"Prompt is too long ({len(p)} characters, limit {MAX_PROMPT_CHARS}).")
    return p


def clamp_settings(steps: int = 4, size: int = 512, seed: int | None = None) -> Settings:
    """Turbo models are made for 1 to 4 steps; more rarely helps. Size must be a multiple of 8."""
    size = int(round(min(max(size, 256), 768) / 8) * 8)
    return Settings(steps=int(min(max(steps, 1), 8)), size=size, seed=None if seed is None else int(seed))


def pick_dtype(device: torch.device) -> torch.dtype:
    return torch.float16 if device.type in ("cuda", "mps") else torch.float32


def load_generator(model_id: str = DEFAULT_MODEL, device: torch.device | None = None):
    """Download (first time only, about 7 GB) and load the pipeline onto the device."""
    from diffusers import AutoPipelineForText2Image

    device = device or pick_device()
    dtype = pick_dtype(device)
    pipe = AutoPipelineForText2Image.from_pretrained(
        model_id, torch_dtype=dtype, variant="fp16" if dtype == torch.float16 else None
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def generate_image(pipe, prompt: str, steps: int = 4, size: int = 512, seed: int | None = None) -> Image.Image:
    """Turbo models are trained without classifier-free guidance, so guidance_scale must be 0."""
    p = clean_prompt(prompt)
    s = clamp_settings(steps, size, seed)
    generator = None if s.seed is None else torch.Generator("cpu").manual_seed(s.seed)
    out = pipe(prompt=p, num_inference_steps=s.steps, guidance_scale=0.0, height=s.size, width=s.size, generator=generator)
    return out.images[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt")
    ap.add_argument("--out", default="generated.png")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--detect", metavar="CHECKPOINT", default=None, help="also run the detector and print what it sees")
    args = ap.parse_args()

    device = pick_device(args.device)
    image = generate_image(load_generator(args.model, device), args.prompt, args.steps, args.size, args.seed)
    image.save(args.out)
    print(f"saved {args.out}")

    if args.detect:
        from .draw import draw_detections
        from .explain import explain_scene
        from .model import load_detector, predict

        model = load_detector(args.detect, voc_head=False).to(device)
        labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
        dets = predict(model, [image], device, conf=0.3)[0]
        print(explain_scene(dets, labels, *image.size, min_score=0.3))
        draw_detections(image, dets, labels, 0.3).save(args.out.rsplit(".", 1)[0] + "_detected.png")


if __name__ == "__main__":
    main()
