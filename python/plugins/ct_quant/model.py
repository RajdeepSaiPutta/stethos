"""CT quantitative analysis - lung mask and parenchymal tissue classification.

Task
----
Given a 96x96x96 mm HRCT patch (1 mm isotropic) the network predicts, on a
96x48x48 grid (1 mm through-plane, 2 mm in-plane):

* a **lung mask** (binary),
* the **local lung attenuation** (mean HU per block), and
* a **tissue class** for every voxel inside the lung:
  ``normal``, ``emphysema`` (< -950 HU), ``ground glass`` (-700..-250 HU) and
  ``solid`` (>= -250 HU, which is where vessels and airways end up).

Why the HU regression exists
----------------------------
The tissue label is, by definition, a threshold on the HU inside the lung.
Asking the network to classify four classes that are 0.7 % (emphysema) and
3 % (solid) of the lung voxels made it collapse onto "normal". Regressing
the local attenuation instead is a dense, well-conditioned regression that
every voxel contributes to, and the clinical numbers (LAV%, GG%, mean HU)
are then read off the predicted attenuation with the very thresholds a
radiologist uses. The four-class head is kept as an auxiliary task and as a
diagnostic.

Backbone
--------
Video R3D-18 (torchvision, Kinetics-pretrained) with the encoder **frozen**.
The backbone runs under ``no_grad`` so no activations are stored and no
backward pass reaches it - only the 479 k parameter decoder is trained, which
keeps the model far inside the 5 M trainable budget and makes a 12 GB card
ample.

The decoder fuses two scales: ``layer1`` (96x24x24, 64 channels) and
``layer2`` (96x12x12, 128 channels), both trilinearly upsampled to the
output grid (96x48x48). The R3D-18 stem keeps the through-plane resolution
and halves the in-plane resolution, so the output grid is 1 mm per slice and
2 mm in-plane - a good compromise between accuracy and memory on a 12 GB
card.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "CTQuantModel",
    "TISSUE_NAMES",
    "NUM_TISSUE_CLASSES",
    "compute_loss",
]

#: Dense tissue classes, index 0 is background.
TISSUE_NAMES = ["background", "normal", "emphysema", "ground_glass", "solid"]
NUM_TISSUE_CLASSES = len(TISSUE_NAMES)

#: Output grid of the dense head: (depth, height, width) in voxels.
OUTPUT_SIZE = (96, 48, 48)

#: Sentinel for "this block has no lung".
NO_LUNG_HU = -3000.0

#: Clinical thresholds the tissue classes are defined by.
EMPHYSEMA_HU = -950.0
NORMAL_HU = -700.0
GROUND_GLASS_HU = -250.0


def hu_to_normalised(hu: torch.Tensor) -> torch.Tensor:
    """Scale HU into the range the network works in."""
    return torch.clamp((hu + 1000.0) / 1000.0, -1.1, 3.0)


def normalised_to_hu(value: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`hu_to_normalised`."""
    return value * 1000.0 - 1000.0


def tissue_from_hu(pooled_hu: torch.Tensor) -> torch.Tensor:
    """Categorical tissue labels (1..4, 0 = background) from a HU map."""
    inside = pooled_hu > NO_LUNG_HU
    labels = torch.zeros_like(pooled_hu, dtype=torch.long)
    labels[inside & (pooled_hu < EMPHYSEMA_HU)] = 2
    labels[inside & (pooled_hu >= EMPHYSEMA_HU) & (pooled_hu < NORMAL_HU)] = 1
    labels[inside & (pooled_hu >= NORMAL_HU) & (pooled_hu < GROUND_GLASS_HU)] = 3
    labels[inside & (pooled_hu >= GROUND_GLASS_HU)] = 4
    return labels


class CTQuantModel(nn.Module):
    """Frozen R3D-18 encoder + a small dense decoder."""

    def __init__(
        self,
        num_tissue_classes: int = NUM_TISSUE_CLASSES - 1,
        pretrained: bool = True,
        decoder_channels: int = 64,
        output_size: Tuple[int, int, int] = OUTPUT_SIZE,
    ):
        super().__init__()
        try:
            from torchvision.models.video import r3d_18
        except ImportError:  # torchvision < 0.13
            from torchvision.models import r3d_18

        from plugins.base.backbones import load_pretrained

        if pretrained:
            backbone = load_pretrained(r3d_18, "r3d_18")
        else:
            backbone = r3d_18(weights=None)

        self.stem = backbone.stem
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2

        for param in self.parameters():
            param.requires_grad_(False)

        self.decoder = nn.Sequential(
            nn.Conv3d(64 + 128, decoder_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(decoder_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(decoder_channels, decoder_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(decoder_channels),
            nn.ReLU(inplace=True),
        )
        # 1 channel for the lung mask, then one per tissue class.
        self.head = nn.Conv3d(decoder_channels, 1 + num_tissue_classes, kernel_size=1)
        # The attenuation head sees the raw HU next to the decoder features,
        # so it can predict the local attenuation without having to dig it
        # out of the video backbone's features.
        self.hu_head = nn.Sequential(
            nn.Conv3d(decoder_channels + 1, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 1, kernel_size=1),
        )
        self.num_tissue_classes = num_tissue_classes
        self.output_size = tuple(int(x) for x in output_size)

    def train(self, mode: bool = True):  # noqa: D401 - torch API
        """Keep the frozen encoder in eval mode so its BN stats stay fixed."""
        super().train(mode)
        self.stem.eval()
        self.layer1.eval()
        self.layer2.eval()
        return self

    def forward(self, x: torch.Tensor):
        """``x``: ``[B, 1, D, H, W]`` HU -> (mask logits, HU map, tissue logits).

        The HU map and the tissue logits are ``[B, *, 96, 48, 48]``; the HU
        map is in the normalised scale (see :func:`hu_to_normalised`).
        """
        if x.dim() == 4:
            x = x.unsqueeze(1)
        if x.shape[1] == 1:
            # The pretrained encoder expects three video channels.
            x = x.repeat(1, 3, 1, 1, 1)

        with torch.no_grad():
            features = self.stem(x)
            features = self.layer1(features)
            coarse = self.layer2(features)

        target = self.output_size
        features = F.interpolate(
            features, size=target, mode="trilinear", align_corners=False
        )
        coarse = F.interpolate(
            coarse, size=target, mode="trilinear", align_corners=False
        )
        merged = torch.cat([features, coarse], dim=1)
        decoded = self.decoder(merged)
        logits = self.head(decoded)

        mask_logits = logits[:, :1]
        tissue_logits = logits[:, 1:]

        # The raw (normalised) HU at the output resolution, next to the
        # decoder features, so the attenuation head can localise the value.
        hu_input = F.interpolate(
            hu_to_normalised(x[:, :1]), size=target, mode="trilinear", align_corners=False
        )
        hu_map = self.hu_head(torch.cat([decoded, hu_input], dim=1))

        return mask_logits, hu_map, tissue_logits

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Soft Dice loss for a single-channel logit map."""
    probs = torch.sigmoid(logits)
    dims = tuple(range(1, probs.dim()))
    intersection = (probs * targets).sum(dims)
    denominator = probs.sum(dims) + targets.sum(dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def tissue_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    eps: float = 1.0,
) -> torch.Tensor:
    """Multiclass soft Dice loss for the tissue head.

    ``targets`` holds 0 for background (ignored) and 1..C for the tissue
    classes. Dice is the metric the model is judged by, so adding it to the
    cross entropy makes the loss agree with the score - and it gives the
    rare classes (emphysema is 0.7 % of the lung voxels) a gradient that
    plain cross entropy washes out.
    """
    probs = torch.softmax(logits, dim=1)
    valid = (targets > 0).unsqueeze(1)
    labels = (targets - 1).clamp(min=0).long()
    one_hot = F.one_hot(labels, num_classes).movedim(-1, 1)

    probs = probs * valid
    one_hot = one_hot * valid
    dims = (0, 2, 3, 4)
    intersection = (probs * one_hot).sum(dims)
    denominator = probs.sum(dims) + one_hot.sum(dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def compute_loss(
    mask_logits: torch.Tensor,
    hu_logits: torch.Tensor,
    tissue_logits: torch.Tensor,
    mask_target: torch.Tensor,
    hu_target: torch.Tensor,
    tissue_target: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    seg_weight: float = 1.0,
    tissue_weight: float = 1.0,
    tissue_dice_weight: float = 0.5,
    hu_weight: float = 1.0,
):
    """Combined segmentation + attenuation regression + tissue loss.

    ``hu_target`` holds the mean lung HU per output-grid block (normalised
    scale) and ``NO_LUNG_HU`` where there is no lung; ``tissue_target``
    holds 0 for background and 1..4 for the tissue classes.
    """
    mask_target = mask_target.float()
    bce = F.binary_cross_entropy_with_logits(mask_logits, mask_target)
    dice = dice_loss(mask_logits, mask_target)
    seg = bce + dice

    # --- attenuation regression -------------------------------------------
    # The target arrives as ``[B, 1, D, H, W]`` and the prediction as
    # ``[B, 1, D, H, W]``; squeeze the channel axis so they line up. The
    # lung mask says which blocks carry an attenuation value at all.
    hu_pred = hu_logits.squeeze(1)
    hu_truth = hu_target.squeeze(1)
    lung = mask_target.squeeze(1) > 0.5
    if lung.any():
        hu_error = F.smooth_l1_loss(
            hu_pred[lung], hu_truth[lung].float(), beta=0.1
        )
    else:
        hu_error = hu_logits.sum() * 0.0

    # --- tissue classification (auxiliary) --------------------------------
    target = (tissue_target - 1).long()
    valid = tissue_target > 0
    if valid.any():
        ce = F.cross_entropy(
            tissue_logits, target, weight=class_weights, ignore_index=-1
        )
        dense_dice = tissue_dice_loss(
            tissue_logits, tissue_target, tissue_logits.shape[1]
        )
        tissue = ce + tissue_dice_weight * dense_dice
    else:
        tissue = tissue_logits.sum() * 0.0

    total = seg_weight * seg + tissue_weight * tissue + hu_weight * hu_error
    return total, seg.detach(), tissue.detach(), hu_error.detach()
