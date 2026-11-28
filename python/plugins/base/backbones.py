"""Local backbone weight management.

Frozen backbones are the one piece of pretrained state Stethos uses. To keep
the product local-only, the weights are mirrored once into the torch hub cache
(or ``data/raw/backbones``) and then loaded from disk forever - no download
happens during training or inference.

Weights are fetched with a CA bundle that works for the model hosts (the
system store alone is missing some roots), and the download is atomic.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import ssl
import subprocess
import urllib.request
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

__all__ = ["BACKBONES", "ensure_weights", "load_pretrained", "backbone_cache_dir"]

TORCH_HUB_BASE = "https://download.pytorch.org/models"

# key -> (filename, url, sha256-prefix)
BACKBONES: Dict[str, tuple] = {
    "densenet121": (
        "densenet121-a639ec97.pth",
        f"{TORCH_HUB_BASE}/densenet121-a639ec97.pth",
        "a639ec97",
    ),
    "resnet18": (
        "resnet18-5c106cde.pth",
        f"{TORCH_HUB_BASE}/resnet18-5c106cde.pth",
        "5c106cde",
    ),
    "resnet50": (
        "resnet50-0676ba61.pth",
        f"{TORCH_HUB_BASE}/resnet50-0676ba61.pth",
        "0676ba61",
    ),
    "mobilenet_v3_large": (
        "mobilenet_v3_large-8738ca79.pth",
        f"{TORCH_HUB_BASE}/mobilenet_v3_large-8738ca79.pth",
        "8738ca79",
    ),
    "r3d_18": (
        "r3d_18-b3b3357e.pth",
        f"{TORCH_HUB_BASE}/r3d_18-b3b3357e.pth",
        "b3b3357e",
    ),
    "convnext_tiny": (
        "convnext_tiny-983f1562.pth",
        f"{TORCH_HUB_BASE}/convnext_tiny-983f1562.pth",
        "983f1562",
    ),
}


def backbone_cache_dir() -> Path:
    """Directory that holds the mirrored backbone weights."""
    import torch

    cache = Path(os.environ.get("STETHOS_BACKBONE_DIR", "")) if os.environ.get(
        "STETHOS_BACKBONE_DIR"
    ) else None
    if cache is None:
        repo_data = Path(__file__).resolve().parents[3] / "data" / "raw" / "backbones"
        if repo_data.is_dir():
            cache = repo_data
        else:
            cache = Path(torch.hub.get_dir()) / "checkpoints"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def _ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    try:
        import certifi

        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:
        pass
    return ctx


def _download(url: str, dest: Path) -> bool:
    tmp = dest.with_suffix(dest.suffix + ".partial")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 Stethos"})
        with urllib.request.urlopen(req, timeout=120, context=_ssl_context()) as resp:
            with open(tmp, "wb") as fh:
                shutil.copyfileobj(resp, fh, length=1 << 20)
        os.replace(tmp, dest)
        return True
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        logger.warning("urllib download failed for %s: %s", url, exc)
        curl = shutil.which("curl")
        if curl:
            result = subprocess.run(
                [curl, "-L", "--fail", "--retry", "3", "-o", str(tmp), url],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0 and tmp.exists():
                os.replace(tmp, dest)
                return True
        return False


def ensure_weights(key: str) -> Path:
    """Return the local path of a backbone checkpoint, downloading it once."""
    if key not in BACKBONES:
        raise KeyError(f"unknown backbone: {key} (known: {', '.join(BACKBONES)})")
    filename, url, hash_prefix = BACKBONES[key]

    cache = backbone_cache_dir()
    dest = cache / filename
    if dest.exists():
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        if digest.startswith(hash_prefix):
            return dest
        logger.warning("%s failed its checksum - re-downloading", filename)
        dest.unlink(missing_ok=True)

    logger.info("mirroring backbone %s -> %s", key, dest)
    if not _download(url, dest):
        raise RuntimeError(f"could not download backbone weights for {key} from {url}")
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if not digest.startswith(hash_prefix):
        dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"checksum mismatch for {filename}: expected {hash_prefix}, got {digest[:8]}"
        )
    return dest


def _remap_densenet(state: dict) -> dict:
    """Rename legacy DenseNet layer keys to the current torchvision layout.

    Older checkpoints store each dense layer as two sequential sub-modules
    (``norm.1``/``norm.2`` and ``conv.1``/``conv.2``); current torchvision uses
    flat attribute names (``norm1``/``norm2`` and ``conv1``/``conv2``).
    """
    remapped = {}
    for key, value in state.items():
        new_key = key
        for old, new in ((".norm.1.", ".norm1."), (".norm.2.", ".norm2."), (".conv.1.", ".conv1."), (".conv.2.", ".conv2.")):
            new_key = new_key.replace(old, new)
        remapped[new_key] = value
    return remapped


REMAPS = {"densenet121": _remap_densenet}


def load_pretrained(builder, key: str, strict: bool = True):
    """Build a torchvision model and load locally mirrored weights into it."""
    import torch

    path = ensure_weights(key)
    model = builder(weights=None)
    state = torch.load(path, map_location="cpu", weights_only=True)
    remap = REMAPS.get(key)
    if remap is not None:
        state = remap(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"backbone {key} did not load cleanly: {len(missing)} missing, "
            f"{len(unexpected)} unexpected keys (first missing: {missing[:3]})"
        )
    return model
