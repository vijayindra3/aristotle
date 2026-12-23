"""Build a tiny fake VOCdevkit: images are grey with one or two coloured rectangles, one colour per class."""

import random
from pathlib import Path

from PIL import Image, ImageDraw

from aristotle.classes import VOC_CLASSES

PALETTE = {0: (220, 40, 40), 1: (40, 200, 60), 2: (50, 70, 230)}  # three classes are enough to learn from


def _xml(name, w, h, objs):
    body = "".join(
        f"<object><name>{VOC_CLASSES[c]}</name><difficult>0</difficult><bndbox><xmin>{x1 + 1}</xmin><ymin>{y1 + 1}</ymin>"
        f"<xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>"
        for c, (x1, y1, x2, y2) in objs
    )
    return f"<annotation><filename>{name}.jpg</filename><size><width>{w}</width><height>{h}</height><depth>3</depth></size>{body}</annotation>"


def build(root: Path, year: str, split: str, n: int, seed: int, size=(160, 120)) -> None:
    rng = random.Random(seed)
    base = Path(root) / f"VOC{year}"
    for d in ("Annotations", "JPEGImages", "ImageSets/Main"):
        (base / d).mkdir(parents=True, exist_ok=True)
    ids = []
    for i in range(n):
        name = f"{year}_{split}_{i:04d}" if year != "2007" else f"{i:06d}" if split == "test" else f"tv{i:05d}"
        w, h = size
        img = Image.new("RGB", size, (128, 128, 128))
        draw = ImageDraw.Draw(img)
        objs = []
        for _ in range(rng.choice([1, 1, 2])):
            c = rng.choice(list(PALETTE))
            bw, bh = rng.randint(30, 60), rng.randint(30, 60)
            x1, y1 = rng.randint(0, w - bw), rng.randint(0, h - bh)
            draw.rectangle([x1, y1, x1 + bw, y1 + bh], fill=PALETTE[c])
            objs.append((c, (x1, y1, x1 + bw, y1 + bh)))
        img.save(base / "JPEGImages" / f"{name}.jpg", quality=95)
        (base / "Annotations" / f"{name}.xml").write_text(_xml(name, w, h, objs))
        ids.append(name)
    (base / "ImageSets" / "Main" / f"{split}.txt").write_text("\n".join(ids) + "\n")
