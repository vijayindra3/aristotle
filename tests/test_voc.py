from aristotle.classes import VOC_CLASSES
from aristotle.voc import image_path, load_annotations, parse_annotation, read_image_ids


def test_parse_annotation_converts_to_zero_based_boxes(voc_root):
    ann = parse_annotation(voc_root / "VOC2007" / "Annotations" / "000001.xml")
    assert (ann.image_id, ann.width, ann.height) == ("000001", 500, 375)
    dog = ann.objects[0]
    assert dog.label == VOC_CLASSES.index("dog")
    assert dog.box == (48.0, 11.0, 250.0, 300.0)
    assert dog.difficult is False


def test_difficult_flag_and_unknown_classes(voc_root):
    ann = parse_annotation(voc_root / "VOC2007" / "Annotations" / "000001.xml")
    assert len(ann.objects) == 2  # the "unicorn" object is dropped
    assert ann.objects[1].difficult is True


def test_read_image_ids(voc_root):
    assert read_image_ids(voc_root) == ["000001", "000002"]


def test_load_annotations_with_limit(voc_root):
    assert [a.image_id for a in load_annotations(voc_root)] == ["000001", "000002"]
    assert [a.image_id for a in load_annotations(voc_root, limit=1)] == ["000001"]


def test_image_path(voc_root):
    assert image_path(voc_root, "000002").name == "000002.jpg"
