"""Model definitions for the inhaler adherence models.

Two small networks, both trained from scratch (there is no openly licensed
pretrained audio backbone for inhaler sounds) and both far below the 5 M
trainable-parameter budget:

``AdherenceEventModel``
    A 2-D CNN over the 64 x 128 log-mel spectrogram that classifies a
    window into ``background / activation / inhalation / exhalation``.
    About 280 k parameters.

``InhalerTechniqueModel``
    A tiny MLP over the 65-dimensional envelope feature vector that predicts
    the logarithm of the peak inspiratory flow in litres per minute.
    About 2 k parameters.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "EVENT_NAMES",
    "EVENT_INDEX",
    "NUM_EVENTS",
    "TECHNIQUE_BANDS",
    "AdherenceEventModel",
    "InhalerTechniqueModel",
    "compute_event_loss",
    "compute_technique_loss",
    "technique_band",
]

#: The events the model recognises, in prediction order.
EVENT_NAMES = ["background", "activation", "inhalation", "exhalation"]
EVENT_INDEX = {name: i for i, name in enumerate(EVENT_NAMES)}
NUM_EVENTS = len(EVENT_NAMES)

#: Clinical inspiratory-flow bands for a dry-powder inhaler (L/min).
TECHNIQUE_BANDS = (
    ("inadequate", 0.0, 35.0),
    ("acceptable", 35.0, 60.0),
    ("optimal", 60.0, float("inf")),
)


class AdherenceEventModel(nn.Module):
    """Log-mel CNN that recognises the inhaler sounds."""

    def __init__(self, num_classes: int = NUM_EVENTS, dropout: float = 0.25):
        super().__init__()
        self.num_classes = num_classes
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32 x 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16 x 32
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8 x 16
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # The average over time keeps the *character* of the window:
            # a max pool would latch onto the loudest moment and confuse a
            # forceful exhalation with an actuation.
            nn.AdaptiveAvgPool2d((4, 8)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * 4 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """``mel``: ``[B, 1, 64, 128]`` -> class logits ``[B, 4]``."""
        if mel.dim() == 3:
            mel = mel.unsqueeze(1)
        return self.head(self.features(mel))

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class InhalerTechniqueModel(nn.Module):
    """Predicts the peak inspiratory flow from the acoustic envelope."""

    def __init__(self, in_features: int = 65, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """``features``: ``[B, 65]`` -> ``log(PIF)`` ``[B, 1]``."""
        if features.dim() == 1:
            features = features.unsqueeze(0)
        return self.net(features)

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def compute_event_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.05,
):
    """Cross entropy for the four event classes."""
    loss = F.cross_entropy(
        logits,
        labels,
        weight=class_weights,
        label_smoothing=label_smoothing,
    )
    return loss, loss.detach()


def compute_technique_loss(prediction: torch.Tensor, target: torch.Tensor):
    """Huber loss on the logarithm of the peak inspiratory flow."""
    loss = F.smooth_l1_loss(prediction, target, beta=0.15)
    return loss, loss.detach()


def technique_band(flow_lpm: float) -> str:
    """The clinical band a peak inspiratory flow falls into."""
    for name, low, high in TECHNIQUE_BANDS:
        if low <= flow_lpm < high:
            return name
    return "inadequate"
