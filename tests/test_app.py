import json
import urllib.request

import pytest

from aristotle.app import DETECT_CONF, build_app
from tests.tiny import make_tiny


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_app")
    make_tiny(num_labels=80).save_pretrained(path)
    return build_app(str(path), "cpu")


def test_the_app_has_exactly_the_three_tabs(demo):
    labels = [b.label for b in demo.blocks.values() if type(b).__name__ == "Tab"]
    assert labels == ["Detect", "Find by text", "Generate"]


def test_detect_tab_has_no_threshold_or_extra_options(demo):
    detect_tab = next(b for b in demo.blocks.values() if type(b).__name__ == "Tab" and b.label == "Detect")
    kinds = [type(b).__name__ for b in demo.blocks.values() if getattr(b, "parent", None) is not None and _inside(b, detect_tab)]
    assert "Slider" not in kinds and "Checkbox" not in kinds
    assert DETECT_CONF == 0.3


def _inside(block, ancestor):
    p = getattr(block, "parent", None)
    while p is not None:
        if p is ancestor:
            return True
        p = getattr(p, "parent", None)
    return False


def test_footer_links_are_hidden_when_served(demo):
    _, url, _ = demo.launch(prevent_thread_lock=True, server_port=7899, footer_links=[], quiet=True)
    try:
        cfg = json.load(urllib.request.urlopen(url.rstrip("/") + "/config"))
        assert cfg.get("footer_links") == []
    finally:
        demo.close()
