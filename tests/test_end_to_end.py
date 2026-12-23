"""Run the real training and evaluation code on a tiny random RT-DETR and fake VOC data (no downloads)."""

import json
import sys

import pytest
import torch

pytest.importorskip("transformers")
from transformers import RTDetrForObjectDetection

from aristotle import evaluate as evaluate_mod
from aristotle import train as train_mod
from aristotle.data import TEST_SOURCES, VocDetection, collate
from aristotle.model import load_detector, predict
from tests.synthetic import build
from tests.tiny import make_tiny


@pytest.fixture(scope="module")
def fake_voc(tmp_path_factory):
    root = tmp_path_factory.mktemp("devkit")
    build(root, "2007", "trainval", 16, seed=1)
    build(root, "2012", "trainval", 8, seed=2)
    build(root, "2007", "test", 6, seed=3)
    return root


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    """A saved model with a COCO-sized (80) head, like the real pretrained checkpoint."""
    path = tmp_path_factory.mktemp("ckpt") / "tiny"
    make_tiny(80).save_pretrained(path)
    return path


def test_load_detector_replaces_the_head_with_20_voc_classes(tiny_checkpoint):
    model = load_detector(tiny_checkpoint)
    assert model.config.num_labels == 20
    assert model.config.id2label[0] == "aeroplane" and model.config.id2label[19] == "tvmonitor"
    assert model.model.decoder.class_embed[0].out_features == 20


def test_predict_returns_boxes_inside_each_image(fake_voc, tiny_checkpoint):
    from PIL import Image

    model = load_detector(tiny_checkpoint)
    images = [Image.new("RGB", (160, 120)), Image.new("RGB", (97, 211))]
    outs = predict(model, images, torch.device("cpu"), size=128, conf=0.0, top_k=10)
    for dets, (w, h) in zip(outs, [(160, 120), (97, 211)]):
        assert len(dets) == 10
        assert (dets.boxes[:, [0, 2]] <= w).all() and (dets.boxes[:, [1, 3]] <= h).all() and (dets.boxes >= 0).all()


def test_tta_runs_and_fuses(tiny_checkpoint):
    from PIL import Image

    model = load_detector(tiny_checkpoint)
    out = predict(model, [Image.new("RGB", (160, 120))], torch.device("cpu"), size=128, conf=0.0, top_k=20, tta=True)[0]
    assert len(out) > 0 and (out.scores <= 1).all()


def test_batches_flow_through_the_loss(fake_voc, tiny_checkpoint):
    model = load_detector(tiny_checkpoint)
    ds = VocDetection(fake_voc, TEST_SOURCES, train=True, size=128)
    batch = collate([ds[0], ds[1], ds[2]])
    out = model(pixel_values=batch["pixel_values"], labels=batch["labels"])
    assert torch.isfinite(out.loss) and out.loss.item() > 0


def test_cli_trains_evaluates_saves_and_resumes(fake_voc, tiny_checkpoint, tmp_path, monkeypatch):
    out = tmp_path / "run"
    argv = [
        "train", "--voc-root", str(fake_voc), "--out", str(out), "--checkpoint", str(tiny_checkpoint),
        "--epochs", "2", "--batch-size", "4", "--size", "128", "--workers", "0", "--device", "cpu",
        "--warmup-steps", "2",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    train_mod.main()

    history = json.loads((out / "history.json").read_text())
    assert [h["epoch"] for h in history] == [1, 2]
    assert all(0.0 <= h["val_map"] <= 1.0 and h["train_loss"] > 0 for h in history)
    assert (out / "best" / "config.json").exists() and (out / "last.pt").exists()

    best = RTDetrForObjectDetection.from_pretrained(out / "best")
    assert best.config.num_labels == 20

    # Resuming a finished run does nothing more; extending it by one epoch continues from the saved state.
    monkeypatch.setattr(sys, "argv", argv[:-4] + ["--epochs", "3", "--resume", "--warmup-steps", "2"])
    train_mod.main()
    assert [h["epoch"] for h in json.loads((out / "history.json").read_text())] == [1, 2, 3]


def test_evaluation_returns_a_valid_map(fake_voc, tiny_checkpoint):
    model = load_detector(tiny_checkpoint)
    ds = VocDetection(fake_voc, TEST_SOURCES, train=False)
    result = evaluate_mod.run_evaluation(model, ds, torch.device("cpu"), batch_size=3, size=128)
    assert result.num_images == 6 and 0.0 <= result.mean_ap <= 1.0
    zero_shot = evaluate_mod.run_evaluation(make_tiny(80), ds, torch.device("cpu"), size=128, zero_shot=True)
    assert 0.0 <= zero_shot.mean_ap <= 1.0


def test_loss_falls_when_overfitting_one_batch(fake_voc, tiny_checkpoint):
    torch.manual_seed(0)
    model = load_detector(tiny_checkpoint)
    ds = VocDetection(fake_voc, TEST_SOURCES, train=False, size=128)
    batch = collate([ds[0], ds[1], ds[2], ds[3]])
    optimizer = train_mod.param_groups(model, lr=3e-4, backbone_lr=3e-4, weight_decay=0.0)
    model.train()
    losses = []
    for _ in range(40):
        out = model(pixel_values=batch["pixel_values"], labels=batch["labels"])
        optimizer.zero_grad()
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()
        losses.append(out.loss.item())
    assert sum(losses[-5:]) / 5 < 0.8 * sum(losses[:5]) / 5, losses


def test_lr_schedule_shape():
    f = train_mod.warmup_cosine(total_steps=100, warmup_steps=10, floor=0.05)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(10) == pytest.approx(1.0)
    assert f(55) < f(10) and f(100) == pytest.approx(0.05)
