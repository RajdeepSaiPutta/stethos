"""CT emphysema plugin - emphysema subtype and severity from HRCT slices.

Backbone: DenseNet121 (frozen, ImageNet weights) operating on a single
lung-window normalised slice. Head: a 256-unit bottleneck with a 4-way
subtype classifier (normal / centrilobular / paraseptal / panlobular) and a
severity regressor (0-5).

Only the head is trained (about 0.3 M parameters), which keeps the model
inside the project's 5 M trainable budget and makes a 12 GB card sufficient.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["EmphysemaModel", "PATTERN_NAMES", "SEVERITY_MAX"]

PATTERN_NAMES = ["normal", "centrilobular", "paraseptal", "panlobular"]
SEVERITY_MAX = 5.0


class EmphysemaModel(nn.Module):
    """Frozen DenseNet121 backbone + trainable subtype/severity heads."""

    def __init__(
        self,
        num_patterns: int = len(PATTERN_NAMES),
        pretrained: bool = True,
        dropout: float = 0.3,
        feature_dim: int = 256,
    ):
        super().__init__()
        from torchvision.models import densenet121

        from plugins.base.backbones import load_pretrained

        if pretrained:
            backbone = load_pretrained(densenet121, "densenet121")
        else:
            backbone = densenet121(weights=None)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        backbone_dim = 1024  # densenet121 penultimate width

        # The backbone stays frozen: no gradients, no batch-norm updates.
        for param in self.features.parameters():
            param.requires_grad_(False)

        self.head = nn.Sequential(
            nn.Linear(backbone_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.pattern_head = nn.Linear(feature_dim, num_patterns)
        self.severity_head = nn.Linear(feature_dim, 1)

    def train(self, mode: bool = True):  # noqa: D401 - torch API
        """Keep the frozen backbone in eval mode so its BN stats stay fixed."""
        super().train(mode)
        self.features.eval()
        return self

    def forward(self, x: torch.Tensor):
        """``x``: ``[B, 1, H, W]`` in [0, 1] -> (pattern logits, severity)."""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        features = self.features(x)
        features = self.pool(features).flatten(1)
        embedding = self.head(features)
        pattern_logits = self.pattern_head(embedding)
        severity = self.severity_head(embedding).squeeze(-1)
        return pattern_logits, severity

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def compute_loss(
    pattern_logits: torch.Tensor,
    severity: torch.Tensor,
    labels: torch.Tensor,
    severity_targets: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    severity_weight: float = 0.5,
):
    """Combined subtype + severity loss."""
    cls_loss = F.cross_entropy(pattern_logits, labels, weight=class_weights)
    reg_loss = F.mse_loss(severity, severity_targets)
    return cls_loss + severity_weight * reg_loss, cls_loss.detach(), reg_loss.detach()
