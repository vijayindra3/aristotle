import numpy as np
import pytest

from aristotle.classes import VOC_CLASSES
from aristotle.explain import (
    confidence_word, count_phrase, explain_scene, explain_text, extract_findings, join_list, plural,
)
from aristotle.pipeline import Detections


def dets(*items):
    return Detections(
        np.array([i[0] for i in items], dtype=float),
        np.array([i[1] for i in items], dtype=float),
        np.array([VOC_CLASSES.index(i[2]) for i in items]),
    )


@pytest.mark.parametrize("word,expected", [
    ("person", "people"), ("dog", "dogs"), ("bus", "buses"), ("sheep", "sheep"),
    ("diningtable", "dining tables"), ("pottedplant", "potted plants"), ("bicycle", "bicycles"),
])
def test_plural(word, expected):
    assert plural(word) == expected


def test_count_phrase_and_join():
    assert count_phrase(1, "aeroplane") == "an aeroplane"
    assert count_phrase(3, "person") == "three people"
    assert count_phrase(1, "tvmonitor") == "a TV monitor"
    assert join_list(["a", "b", "c"]) == "a, b and c"
    assert [confidence_word(s) for s in (0.9, 0.6, 0.2)] == ["very likely", "probably", "possibly"]


def test_explain_scene_headline_and_position():
    d = dets(([0, 0, 10, 10], 0.9, "person"), ([20, 0, 30, 10], 0.9, "person"), ([40, 0, 90, 90], 0.9, "dog"))
    s = explain_scene(d, VOC_CLASSES, 100, 100)
    assert s.headline == "I can see two people and a dog."
    assert s.details[0] == "The biggest thing is a dog, in the middle (very likely)."


def test_explain_scene_mentions_unsure_objects_and_empty_pictures():
    d = dets(([0, 0, 100, 100], 0.9, "cat"), ([0, 0, 10, 10], 0.4, "chair"))
    assert "I'm less sure about the chair." in explain_scene(d, VOC_CLASSES, 100, 100).details
    assert "couldn't make out" in explain_scene(Detections(), VOC_CLASSES, 100, 100).headline


def test_scene_ignores_detections_below_min_score():
    d = dets(([0, 0, 10, 10], 0.1, "cat"))
    assert "couldn't make out" in explain_scene(d, VOC_CLASSES, 100, 100).headline


def test_text_findings():
    f = extract_findings("Total £12.50 due 03/11/2026. Mail help@shop.co.uk or visit www.shop.co.uk")
    assert sorted(k for k, _ in f) == ["date", "email", "price", "url"]
    assert extract_findings("me@example.com") == [("email", "me@example.com")]


def test_explain_text():
    assert explain_text("  ") == "I couldn't find any readable text."
    assert explain_text("Sale £5") == "This is just a few words. It mentions a price."
    assert explain_text("Coffee £3.20 and cake £4.50 today, thank you") == "This is a short piece of text. It mentions prices."
    assert "nothing that looks like" in explain_text("hello world again")
