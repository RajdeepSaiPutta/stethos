"""The torch architectures of the five legacy models.

These models were trained on synthetic data before the in-house work
began and they now ship as ONNX files. The sidecar does not import this
module - it runs the exported graphs through ONNX Runtime - but the
exporter does, because an ONNX graph has to be built from the torch
architecture that produced the weights.

Keeping the architectures here, away from the plugins, is what makes the
sidecar free of the torch runtime: ``plugins/breath.py`` and its siblings
describe *what* the models do, this module describes *how they were
built*.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from plugins.legacy_specs import (
    BREATH_CLASS_NAMES,
    CHEXNET_PATHOLOGIES,
    FUSION_MODALITY_DIMS,
    LUNG_CLASSES,
    PFT_PARAMETERS,
)

__all__ = [
    "BreathCNN",
    "CXRClassifier",
    "MedSAMSegmenter",
    "SpirometryTransformer",
    "CrossAttentionFusion",
]


class BreathCNN(nn.Module):
    """Small CNN for log-mel spectrogram classification."""

    def __init__(self, num_classes: int = 4, in_channels: int = 1):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class CXRClassifier(nn.Module):
    """DenseNet-121 based classifier for chest X-ray pathologies."""

    def __init__(self, num_classes: int = 14, pretrained: bool = True):
        super().__init__()
        from torchvision.models import DenseNet121_Weights, densenet121

        weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = densenet121(weights=weights)
        self.features = backbone.features
        num_features = backbone.classifier.in_features
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class MedSAMSegmenter(nn.Module):
    """Lightweight MedSAM-style segmentation for lung/heart structures."""

    def __init__(self, num_classes: int = 5):
        super().__init__()
        # Encoder (MobileNetV3-Small for efficiency); imagenet weights only on opt-in (offline by default)
        import os

        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        download = os.environ.get("STETHOS_PRETRAINED") == "1"
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if download else None
        backbone = mobilenet_v3_small(weights=weights)
        self.encoder = backbone.features

        # Decoder (U-Net style)
        self.decoder = nn.Sequential(
            nn.Conv2d(576, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return self.decoder(features)


class SpirometryTransformer(nn.Module):
    """Transformer for longitudinal spirometry analysis."""

    def __init__(
        self,
        input_dim: int = len(PFT_PARAMETERS),
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, 50, d_model))  # max 50 visits
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, d_model * 4, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.predictor = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, len(PFT_PARAMETERS)),
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, 4),  # Normal, Obstructive, Restrictive, Mixed
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: [batch, seq_len, input_dim]
        seq_len = x.shape[1]
        x = self.input_proj(x) + self.pos_encoding[:, :seq_len, :]
        x = self.encoder(x)
        last = x[:, -1, :]  # last visit
        return {
            "predicted": self.predictor(last),
            "pattern_logits": self.classifier(last),
        }


class CrossAttentionFusion(nn.Module):
    """Cross-modality fusion of multiple modalities."""

    def __init__(
        self,
        modality_dims: Dict[str, int],
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 3,
        num_classes: int = 5,  # risk levels
    ):
        super().__init__()
        self.modality_names = list(modality_dims.keys())
        self.d_model = d_model

        # Project each modality to common dimension
        self.projections = nn.ModuleDict(
            {name: nn.Linear(dim, d_model) for name, dim in modality_dims.items()}
        )

        # Modality embeddings
        self.modality_embeddings = nn.Parameter(
            torch.randn(len(self.modality_names), d_model)
        )

        # Cross-attention layers
        self.cross_attn_layers = nn.ModuleList(
            [
                nn.MultiheadAttention(d_model, nhead, batch_first=True)
                for _ in range(num_layers)
            ]
        )
        self.layer_norms = nn.ModuleList(
            [nn.LayerNorm(d_model) for _ in range(num_layers)]
        )

        # Output heads
        self.risk_head = nn.Sequential(
            nn.Linear(d_model * len(self.modality_names), 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

        self.explanation_head = nn.Sequential(
            nn.Linear(d_model * len(self.modality_names), 128),
            nn.ReLU(),
            nn.Linear(128, 64),  # embedding for explanation generation
        )

        self.contribution_head = nn.Sequential(
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )

    def forward(self, modalities: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        modalities: {modality_name: [batch, seq_len, feat_dim] or [batch, feat_dim]}
        """
        batch_size = next(iter(modalities.values())).shape[0]
        device = next(iter(modalities.values())).device

        # Project and add modality embeddings; absent modalities are zero-padded so
        # the flattened risk head always sees one token per expected modality slot
        projected = []
        for i, name in enumerate(self.modality_names):
            if name not in modalities:
                projected.append(torch.zeros(batch_size, 1, self.d_model, device=device))
                continue
            x = modalities[name]
            if x.dim() == 2:
                x = x.unsqueeze(1)  # [batch, 1, feat]
            x = self.projections[name](x)  # [batch, seq_len, d_model]
            x = x + self.modality_embeddings[i].unsqueeze(0).unsqueeze(0)
            projected.append(x)

        if not projected:
            raise ValueError("No valid modalities provided")

        # Concatenate all modalities
        fused = torch.cat(projected, dim=1)  # [batch, total_seq, d_model]

        # Cross-attention fusion
        for attn, ln in zip(self.cross_attn_layers, self.layer_norms):
            attn_out, _ = attn(fused, fused, fused)
            fused = ln(fused + attn_out)

        # Pool across sequence
        pooled = fused.mean(dim=1)  # [batch, d_model]

        # Per-modality contributions (attention weights)
        contributions = {}
        for i, name in enumerate(self.modality_names):
            if name in modalities:
                # Use the first token of each modality
                mod_tokens = fused[:, i : i + 1, :] if i < fused.shape[1] else fused[:, 0:1, :]
                contributions[name] = self.contribution_head(mod_tokens).squeeze(-1)

        # Risk prediction
        fused_flat = fused.reshape(batch_size, -1)
        risk_logits = self.risk_head(fused_flat)
        risk_probs = F.softmax(risk_logits, dim=1)

        # Explanation embedding
        explanation_emb = self.explanation_head(fused_flat)

        return {
            "risk_probs": risk_probs,
            "contributions": contributions,
            "explanation_embedding": explanation_emb,
            "fused_features": pooled,
        }


#: The default widths of the fusion head, matching the plugin.
DEFAULT_FUSION_DIMS = dict(FUSION_MODALITY_DIMS)

#: The class lists, re-exported for the exporter.
CLASS_NAMES = BREATH_CLASS_NAMES
