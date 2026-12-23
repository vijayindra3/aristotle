"""Class lists and the COCO -> Pascal VOC name mapping.

The pretrained YOLO models predict the 80 COCO classes. Pascal VOC has 20
classes that are all (under slightly different names) inside COCO, so a COCO
model can be scored on VOC by keeping only those 20 and renaming them.
"""

from __future__ import annotations

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor",
]

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

# VOC name -> COCO name
VOC_TO_COCO_NAME = {
    "aeroplane": "airplane",
    "bicycle": "bicycle",
    "bird": "bird",
    "boat": "boat",
    "bottle": "bottle",
    "bus": "bus",
    "car": "car",
    "cat": "cat",
    "chair": "chair",
    "cow": "cow",
    "diningtable": "dining table",
    "dog": "dog",
    "horse": "horse",
    "motorbike": "motorcycle",
    "person": "person",
    "pottedplant": "potted plant",
    "sheep": "sheep",
    "sofa": "couch",
    "train": "train",
    "tvmonitor": "tv",
}


def coco_names_to_voc_ids(names: dict[int, str]) -> dict[int, int]:
    """Given a model's {class_id: name} dict, return {model_class_id: voc_class_id}.

    Works for both kinds of detector this project uses: a COCO-pretrained model
    (names like "airplane", "couch") and a model fine-tuned on VOC (names like
    "aeroplane", "sofa"). Matching is by name, not by index, so it keeps working
    if a model orders its classes differently. Names that are not in VOC are left out.
    """
    coco_to_voc = {coco: VOC_CLASSES.index(voc) for voc, coco in VOC_TO_COCO_NAME.items()}
    mapping: dict[int, int] = {}
    for idx, name in names.items():
        if name in VOC_CLASSES:
            mapping[idx] = VOC_CLASSES.index(name)
        elif name in coco_to_voc:
            mapping[idx] = coco_to_voc[name]
    return mapping
