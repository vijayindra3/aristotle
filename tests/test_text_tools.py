import numpy as np
import pytest
import torch
from PIL import Image

from aristotle.generate import MAX_PROMPT_CHARS, clamp_settings, clean_prompt, generate_image, pick_dtype
from aristotle.openvocab import decode_owl, parse_queries


class FakePipe:
    def __init__(self):
        self.calls = []

    def __call__(self, **kw):
        self.calls.append(kw)
        return type("Out", (), {"images": [Image.new("RGB", (kw["width"], kw["height"]), "white")]})()


class TestGenerate:
    def test_prompt_is_cleaned_and_limited(self):
        assert clean_prompt("  a   red\n bike ") == "a red bike"
        with pytest.raises(ValueError):
            clean_prompt("   ")
        with pytest.raises(ValueError):
            clean_prompt("x" * (MAX_PROMPT_CHARS + 1))

    def test_settings_are_clamped_and_aligned(self):
        s = clamp_settings(steps=50, size=1000, seed=7)
        assert (s.steps, s.size, s.seed) == (8, 768, 7)
        s = clamp_settings(steps=0, size=10)
        assert (s.steps, s.size) == (1, 256)
        assert clamp_settings(size=517).size % 8 == 0

    def test_dtype_by_device(self):
        assert pick_dtype(torch.device("cpu")) == torch.float32
        assert pick_dtype(torch.device("mps")) == torch.float16
        assert pick_dtype(torch.device("cuda")) == torch.float16

    def test_pipeline_is_called_the_way_turbo_needs(self):
        pipe = FakePipe()
        img = generate_image(pipe, "a dog", steps=3, size=510, seed=1)
        call = pipe.calls[0]
        assert call["guidance_scale"] == 0.0 and call["num_inference_steps"] == 3
        assert call["height"] == call["width"] == img.size[0] == 512

    def test_same_seed_gives_same_generator_state(self):
        pipe = FakePipe()
        generate_image(pipe, "a", seed=5)
        generate_image(pipe, "a", seed=5)
        a, b = (torch.rand(3, generator=c["generator"]) for c in pipe.calls)
        assert torch.equal(a, b)

    def test_bad_prompt_never_reaches_the_model(self):
        pipe = FakePipe()
        with pytest.raises(ValueError):
            generate_image(pipe, "")
        assert pipe.calls == []


class TestQueries:
    def test_parsing(self):
        assert parse_queries("red bicycle, Cup,, red   Bicycle ,cup") == ["red bicycle", "Cup"]

    def test_rejects_empty_and_oversized(self):
        for bad in ["", " , ,", ",".join(f"item{i}" for i in range(21)), "x" * 61]:
            with pytest.raises(ValueError):
                parse_queries(bad)


def owl_output(entries, patches=8, queries=3):
    """(patch, query, probability, cx, cy, w, h) cells on an otherwise empty OWL output."""
    logits = torch.full((patches, queries), -12.0)
    boxes = torch.tensor([[0.5, 0.5, 0.1, 0.1]] * patches)
    for p, q, prob, *box in entries:
        logits[p, q] = float(np.log(prob / (1 - prob)))
        boxes[p] = torch.tensor(box)
    return logits, boxes


class TestDecodeOwl:
    def test_boxes_are_fractions_of_the_longer_side_when_padded(self):
        # 200x100 picture padded to 200x200: a box covering the left half of the padded square
        logits, boxes = owl_output([(0, 1, 0.9, 0.25, 0.25, 0.5, 0.5)])
        d = decode_owl(logits, boxes, (200, 100), padded_square=True)
        assert d.labels.tolist() == [1]
        assert d.boxes[0].tolist() == pytest.approx([0, 0, 100, 100])

    def test_boxes_reaching_into_the_padding_are_clipped_to_the_picture(self):
        logits, boxes = owl_output([(0, 0, 0.9, 0.5, 0.4, 1.0, 0.4)])  # y from 40 to 120 in a 200px square
        d = decode_owl(logits, boxes, (200, 100), padded_square=True)
        assert d.boxes[0].tolist() == pytest.approx([0, 40, 200, 100])

    def test_boxes_entirely_in_the_padding_are_dropped(self):
        logits, boxes = owl_output([(0, 0, 0.9, 0.5, 0.8, 0.5, 0.2)])  # y 140 to 180, below a 100px-tall picture
        assert len(decode_owl(logits, boxes, (200, 100), padded_square=True)) == 0

    def test_unpadded_models_scale_each_axis(self):
        logits, boxes = owl_output([(2, 0, 0.8, 0.5, 0.5, 0.5, 0.5)])
        d = decode_owl(logits, boxes, (200, 100), padded_square=False)
        assert d.boxes[0].tolist() == pytest.approx([50, 25, 150, 75])

    def test_threshold_and_empty_result(self):
        logits, boxes = owl_output([(0, 0, 0.15, 0.5, 0.5, 0.4, 0.4)])
        assert len(decode_owl(logits, boxes, (100, 100), threshold=0.2)) == 0
        assert len(decode_owl(logits, boxes, (100, 100), threshold=0.1)) == 1

    def test_overlapping_matches_for_one_query_are_merged_but_not_across_queries(self):
        logits, boxes = owl_output([
            (0, 0, 0.9, 0.5, 0.5, 0.4, 0.4),
            (1, 0, 0.7, 0.51, 0.5, 0.4, 0.4),
            (2, 1, 0.8, 0.5, 0.5, 0.4, 0.4),
        ])
        d = decode_owl(logits, boxes, (100, 100))
        assert sorted(d.labels.tolist()) == [0, 1]
        assert d.scores.max() == pytest.approx(0.9, abs=1e-4)

    def test_tiny_boxes_are_dropped(self):
        logits, boxes = owl_output([(0, 0, 0.9, 0.5, 0.5, 0.001, 0.001)])
        assert len(decode_owl(logits, boxes, (100, 100))) == 0
