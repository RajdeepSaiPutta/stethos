"""Sleep staging model - AASM five-stage classification from PSG epochs.

Architecture
------------
A compact 1-D CNN over the raw 30 s epoch followed by a bidirectional LSTM
with attention pooling::

    [B, 3, 3000]  (EEG Fpz-Cz, EEG Pz-Oz, horizontal EOG @ 100 Hz)
      -> 4 x (conv + BN + ReLU + maxpool)   -> [B, 128, 23]
      -> BiLSTM(128 -> 64 x 2)               -> [B, 23, 128]
      -> attention pooling                   -> [B, 128]
      -> Linear(128 -> 5)                   -> [B, 5]

There is no suitable public pretrained backbone for 100 Hz EEG, so the
network is trained from scratch - it is small on purpose (about 185 k
parameters, far below the project's 5 M trainable budget), which keeps a
12 GB card and a CPU-only build both comfortable.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "SleepStagingModel",
    "STAGE_NAMES",
    "STAGE_INDEX",
    "NUM_STAGES",
    "compute_loss",
]

#: AASM v2 five-stage classes, in the order the model predicts them.
STAGE_NAMES = ["W", "N1", "N2", "N3", "REM"]
STAGE_INDEX = {name: i for i, name in enumerate(STAGE_NAMES)}
NUM_STAGES = len(STAGE_NAMES)


class SleepStagingModel(nn.Module):
    """CNN + BiLSTM + attention pooling sleep stage classifier."""

    def __init__(
        self,
        num_classes: int = NUM_STAGES,
        in_channels: int = 3,
        dropout: float = 0.3,
        hidden: int = 64,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels

        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )
        self.rnn = nn.LSTM(
            input_size=128,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Linear(hidden * 2, 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``[B, C, T]`` standardised EEG/EOG -> class logits ``[B, 5]``."""
        if x.dim() == 2:
            x = x.unsqueeze(0)
        features = self.features(x)  # [B, 128, T']
        sequence, _ = self.rnn(features.transpose(1, 2))  # [B, T', 2H]
        weights = torch.softmax(self.attention(sequence), dim=1)  # [B, T', 1]
        pooled = (sequence * weights).sum(dim=1)  # [B, 2H]
        return self.head(pooled)

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.05,
):
    """Cross entropy with optional class weights.

    The Sleep Cassette corpus is dominated by Wake epochs, so the class
    weights are derived from the training histogram (inverse frequency).
    """
    loss = F.cross_entropy(
        logits,
        labels,
        weight=class_weights,
        label_smoothing=label_smoothing,
    )
    return loss, loss.detach()
