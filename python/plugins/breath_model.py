"""The architecture of the breath-sound classifier.

This is the one place the shape of the network is written down. The
training script (``train_breath.py``) and the exporter
(``plugins/breath_export.py``) both build the network from here, so a
checkpoint can never be exported with a different architecture than the
one it was trained with.

The architecture is unchanged from the legacy model, so the legacy
checkpoint still loads into it - ``plugins/legacy_models.py`` re-exports
this class. The weights are new: the legacy ones were trained on
synthetic waveforms, and the shipped model was trained on the SPRSound
corpus of real respiratory recordings.

The sidecar never imports this module. It runs the exported ONNX graph
through ONNX Runtime; torch is needed only to train and to export.
"""

from __future__ import annotations

import torch.nn as nn

__all__ = ["BreathCNN", "CLASS_NAMES", "NUM_CLASSES"]

#: The classes of the classifier, in the order the model expects them.
CLASS_NAMES = ["normal", "crackle", "wheeze", "both"]
NUM_CLASSES = len(CLASS_NAMES)


class BreathCNN(nn.Module):
    """A small CNN over a log-mel spectrogram.

    The input is ``[batch, 1, mel_bands, frames]``: one channel, the
    64 mel bands of the front end, and as many frames as the recording
    has. The time axis is not fixed - the network pools over it - so the
    same graph serves a clip of one second and a clip of ten.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, in_channels: int = 1):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 4
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)
