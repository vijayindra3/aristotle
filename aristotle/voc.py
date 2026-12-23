"""Reading Pascal VOC annotations.

Expected layout (the standard VOCdevkit download):

    <root>/VOC2007/Annotations/000001.xml
    <root>/VOC2007/ImageSets/Main/test.txt
    <root>/VOC2007/JPEGImages/000001.jpg

VOC stores 1-based inclusive pixel coordinates. We subtract 1 from xmin and
ymin so boxes become ordinary 0-based xyxy boxes.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from .classes import VOC_CLASSES


@dataclass
class VocObject:
    label: int  # index into VOC_CLASSES
    box: tuple[float, float, float, float]
    difficult: bool


@dataclass
class VocAnnotation:
    image_id: str
    width: int
    height: int
    objects: list[VocObject]


def parse_annotation(xml_path: str | Path) -> VocAnnotation:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"{xml_path}: missing <size>")

    objects: list[VocObject] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in VOC_CLASSES:
            continue
        bb = obj.find("bndbox")
        if bb is None:
            continue
        xmin = float(bb.findtext("xmin")) - 1
        ymin = float(bb.findtext("ymin")) - 1
        xmax = float(bb.findtext("xmax"))
        ymax = float(bb.findtext("ymax"))
        difficult = (obj.findtext("difficult") or "0").strip() == "1"
        objects.append(VocObject(VOC_CLASSES.index(name), (xmin, ymin, xmax, ymax), difficult))

    return VocAnnotation(
        image_id=(root.findtext("filename") or Path(xml_path).stem).rsplit(".", 1)[0],
        width=int(size.findtext("width")),
        height=int(size.findtext("height")),
        objects=objects,
    )


def read_image_ids(root: str | Path, split: str = "test", year: str = "2007") -> list[str]:
    path = Path(root) / f"VOC{year}" / "ImageSets" / "Main" / f"{split}.txt"
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_annotations(root: str | Path, split: str = "test", year: str = "2007", limit: int | None = None):
    ids = read_image_ids(root, split, year)
    if limit is not None:
        ids = ids[:limit]
    ann_dir = Path(root) / f"VOC{year}" / "Annotations"
    return [parse_annotation(ann_dir / f"{image_id}.xml") for image_id in ids]


def image_path(root: str | Path, image_id: str, year: str = "2007") -> Path:
    return Path(root) / f"VOC{year}" / "JPEGImages" / f"{image_id}.jpg"
