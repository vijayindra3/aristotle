from __future__ import annotations

from PIL import Image, ImageDraw

from .pipeline import Detections

_COLOURS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080", "#9a6324", "#800000"]


def draw_detections(image: Image.Image, dets: Detections, labels: list[str], min_score: float = 0.3) -> Image.Image:
    out = image.convert("RGB").copy()
    pen = ImageDraw.Draw(out)
    for box, score, label in zip(dets.boxes, dets.scores, dets.labels):
        if score < min_score:
            continue
        colour = _COLOURS[int(label) % len(_COLOURS)]
        pen.rectangle([float(v) for v in box], outline=colour, width=3)
        caption = f"{labels[int(label)]} {score:.0%}"
        x, y = float(box[0]), max(float(box[1]) - 12, 0)
        pen.rectangle([x, y, x + 7 * len(caption) + 4, y + 12], fill=colour)
        pen.text((x + 2, y), caption, fill="white")
    return out
