"""Venue-light augmentation of the square classifier training (tools/train_piece_classifier.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import train_piece_classifier as T  # noqa: E402
from chess_robot_hardware.piece_classifier import MEAN, STD, preprocess  # noqa: E402


def _crops(n=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, 96, 96, 3), dtype=np.uint8)


def test_venue_light_keeps_shape_and_stays_a_valid_image():
    x = preprocess(_crops(), "cpu"); torch.manual_seed(0)
    v = T.venue_light(x)
    assert v.shape == x.shape and torch.isfinite(v).all()
    raw = v * torch.tensor(STD).view(1, 3, 1, 1) + torch.tensor(MEAN).view(1, 3, 1, 1)
    assert raw.min() >= -1e-5 and raw.max() <= 1 + 1e-5          # clipped like a camera image
    assert not torch.allclose(v, x)                                # something was applied


def test_venue_validation_is_repeatable_and_leaves_training_randomness_alone():
    class Mean(torch.nn.Module):                                   # stand-in model: 3 logits from the mean colour
        def forward(self, x):
            return x.mean((2, 3))
    x = _crops(); y = np.zeros(len(x), np.int64)
    torch.manual_seed(5); before = torch.rand(1)
    torch.manual_seed(5)
    a = T.evaluate(Mean(), x, y, "cpu", 16, venue_seed=1234)
    after = torch.rand(1)
    b = T.evaluate(Mean(), x, y, "cpu", 16, venue_seed=1234)
    assert a["loss"] == pytest.approx(b["loss"])                   # same perturbation every epoch
    assert torch.equal(before, after)                              # the training random stream is not consumed
