"""Tests for the negative patches of the CT quantitative corpus.

The corpus holds three kinds of "no lung" - soft tissue, lung-like
attenuation and plain air - and they fail differently: the air around
the patient is easy, the bowel gas is hard.  A model that is good at
the first and bad at the second looks fine on the average, so the
corpus has to say which kind every negative patch is, and the
validation has to report the false-positive rate for each kind apart.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

torch = pytest.importorskip("torch")

from plugins.ct_quant.dataset import NEGATIVE_KINDS, NEGATIVE_KIND_CODE  # noqa: E402

SHAPE = (96, 96, 96)


def _write_corpus(directory: Path, kinds: list[str]) -> Path:
    """A tiny corpus: one patch per kind, with the given negative kind."""
    from plugins.base.memmap_dataset import MemmapWriter

    writer = MemmapWriter(directory / "train_data.npy", dtype=np.float16)
    mask_writer = MemmapWriter(
        directory / "train_mask.npy",
        dtype=np.uint8,
        index_path=directory / "train_mask_index.json",
    )
    for index, kind in enumerate(kinds):
        # A lung patch is the one whose kind is "none".
        if kind == "none":
            hu = np.full(SHAPE, -800.0, dtype=np.float32)
            lung = np.ones(SHAPE, dtype=np.uint8)
        else:
            hu = np.full(SHAPE, -900.0, dtype=np.float32)
            lung = np.zeros(SHAPE, dtype=np.uint8)
        writer.add(
            hu.astype(np.float16),
            label=0,
            clinical=[],
            meta={
                "subject": f"s{index:04d}",
                "patch": index,
                "kind": "lung" if kind == "none" else "negative",
                **({"negative_kind": kind} if kind != "none" else {}),
            },
        )
        mask_writer.add(lung, label=0, clinical=[], meta={})
    writer.close()
    mask_writer.close()
    return directory


def test_the_dataset_reads_the_kind_of_every_negative(tmp_path):
    from plugins.ct_quant.dataset import CTQuantDataset

    corpus = _write_corpus(tmp_path, ["none", "tissue", "lung_like", "air"])
    dataset = CTQuantDataset(corpus / "train_data.npy", corpus / "train_index.json")

    codes = [int(dataset[index]["negative_kind"]) for index in range(len(dataset))]
    assert codes == [
        NEGATIVE_KIND_CODE["none"],
        NEGATIVE_KIND_CODE["tissue"],
        NEGATIVE_KIND_CODE["lung_like"],
        NEGATIVE_KIND_CODE["air"],
    ]
    # Every batch has to have the same shape, so the code is always there.
    assert all(code >= 0 for code in codes)


def test_the_batch_carries_the_kind_of_the_negative_patches(tmp_path):
    from torch.utils.data import DataLoader

    from plugins.ct_quant.dataset import CTQuantDataset

    corpus = _write_corpus(tmp_path, ["none", "tissue", "air"])
    dataset = CTQuantDataset(corpus / "train_data.npy", corpus / "train_index.json")
    loader = DataLoader(dataset, batch_size=3, shuffle=False)

    kinds = None
    for batch in loader:
        kinds = batch["negative_kind"].tolist()
    assert kinds == [
        NEGATIVE_KIND_CODE["none"],
        NEGATIVE_KIND_CODE["tissue"],
        NEGATIVE_KIND_CODE["air"],
    ]


def test_the_validation_reports_the_false_positive_rate_per_kind(tmp_path):
    """The rate of every kind has to be visible on its own.

    A single number over all the negatives hides the failure that
    matters: a model that calls the air around the patient lung and the
    bowel gas normal scores better than it is.
    """
    from plugins.ct_quant.train import CTQuantTrainer
    from plugins.base.trainer import TrainConfig

    class _AlwaysLung(torch.nn.Module):
        """A model that answers "lung" everywhere."""

        def __init__(self):
            super().__init__()
            # The trainer builds an optimizer over the parameters, so the
            # stub needs one.
            self.anchor = torch.nn.Parameter(torch.zeros(1))

        def forward(self, sample):
            mask = torch.full(
                (sample.shape[0], 1, 96, 48, 48), 10.0, device=sample.device
            ) + self.anchor
            hu = torch.zeros((sample.shape[0], 1, 96, 48, 48), device=sample.device)
            tissue = torch.zeros(
                (sample.shape[0], 5, 96, 48, 48), device=sample.device
            )
            return mask, hu, tissue

    corpus = _write_corpus(tmp_path, ["none", "tissue", "lung_like", "air"])
    from plugins.ct_quant.dataset import CTQuantDataset
    from torch.utils.data import DataLoader

    dataset = CTQuantDataset(corpus / "train_data.npy", corpus / "train_index.json")
    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    trainer = CTQuantTrainer(
        config=TrainConfig(),
        model=_AlwaysLung(),
        train_loader=loader,
        val_loader=loader,
        checkpoint_manager=None,
        class_weights=None,
    )
    metrics = trainer.validate()

    # The model says "lung" everywhere, so every negative is a false
    # positive and every rate is 1.
    assert metrics["negative_fp_rate"] == pytest.approx(1.0)
    for kind in ("tissue", "lung_like", "air"):
        assert metrics[f"negative_fp_rate_{kind}"] == pytest.approx(1.0)
    # A kind that was not in the validation set is left out, so a missing
    # number never looks like a perfect one.
    assert "negative_fp_rate_none" not in metrics
