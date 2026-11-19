"""Square classifier (empty / white piece / black piece) for real chess pieces: model, preprocessing, inference.

Training (tools/train_piece_classifier.py) and the live game use the same build_model() and preprocess(), so a
saved model always sees images prepared exactly as during training. Requires torch + torchvision.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .piece_vision import CLASSES, CROP_PX, BoardCamera, square_crops

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_model(num_classes=len(CLASSES), pretrained=False):
    import torch.nn as nn
    import torchvision
    weights = None
    if pretrained:
        try:
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            torchvision.models.resnet18(weights=weights)            # downloads once; fails offline
        except Exception as exc:                                    # noqa: BLE001
            print(f"ImageNet weights not available ({exc}); training from scratch")
            weights = None
    m = torchvision.models.resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def preprocess(x_uint8, device):
    """(N, H, W, 3) uint8 BGR crops -> normalised (N, 3, H, W) float RGB tensor on device."""
    import torch
    x = torch.as_tensor(np.ascontiguousarray(x_uint8), device=device)
    x = x.flip(-1).permute(0, 3, 1, 2).float().div_(255.0)          # BGR -> RGB, NCHW
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1); std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


class PieceClassifier:
    def __init__(self, path, device=None):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(Path(path), map_location=self.device, weights_only=False)
        if tuple(ck["classes"]) != CLASSES or ck["crop_px"] != CROP_PX:
            raise ValueError(f"model {path} was trained for {ck['classes']} / {ck['crop_px']} px, not {CLASSES} / {CROP_PX}")
        self.model = build_model(len(CLASSES)); self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval(); self.meta = {k: v for k, v in ck.items() if k != "state_dict"}

    def probs_from_crops(self, crops):
        import torch
        with torch.no_grad():
            return torch.softmax(self.model(preprocess(crops, self.device)), 1).cpu().numpy()

    def board_probs(self, frame, cam: BoardCamera):
        """(64, 3) class probabilities for squares a1..h8 of a camera frame."""
        return self.probs_from_crops(square_crops(cam.warp(frame)))
