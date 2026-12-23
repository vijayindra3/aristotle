from aristotle.classes import COCO_CLASSES, VOC_CLASSES, VOC_TO_COCO_NAME, coco_names_to_voc_ids


def test_class_list_sizes():
    assert len(COCO_CLASSES) == 80
    assert len(VOC_CLASSES) == 20
    assert len(set(COCO_CLASSES)) == 80


def test_every_voc_class_maps_to_a_coco_class():
    assert set(VOC_TO_COCO_NAME) == set(VOC_CLASSES)
    assert all(name in COCO_CLASSES for name in VOC_TO_COCO_NAME.values())


def test_name_based_mapping_for_standard_coco_order():
    mapping = coco_names_to_voc_ids(dict(enumerate(COCO_CLASSES)))
    assert len(mapping) == 20
    assert mapping[COCO_CLASSES.index("airplane")] == VOC_CLASSES.index("aeroplane")
    assert mapping[COCO_CLASSES.index("couch")] == VOC_CLASSES.index("sofa")
    assert COCO_CLASSES.index("truck") not in mapping


def test_mapping_survives_a_reordered_class_list():
    names = {0: "dog", 1: "toaster", 2: "person"}
    assert coco_names_to_voc_ids(names) == {0: VOC_CLASSES.index("dog"), 2: VOC_CLASSES.index("person")}


def test_mapping_accepts_voc_named_models_too():
    names = dict(enumerate(VOC_CLASSES))
    mapping = coco_names_to_voc_ids(names)
    assert mapping == {i: i for i in range(20)}


def test_mixed_names_and_unknown_names():
    names = {0: "aeroplane", 1: "airplane", 2: "background", 3: "tvmonitor", 4: "tv"}
    assert coco_names_to_voc_ids(names) == {
        0: VOC_CLASSES.index("aeroplane"),
        1: VOC_CLASSES.index("aeroplane"),
        3: VOC_CLASSES.index("tvmonitor"),
        4: VOC_CLASSES.index("tvmonitor"),
    }
