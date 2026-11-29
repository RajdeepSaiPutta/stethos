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


# ---------------------------------------------------------------------------
# the sampler of the corpus
# ---------------------------------------------------------------------------


def _phantom_volume(shape=(160, 160, 160)):
    """A volume with a lung, tissue, a lung-like rim and air around it.

    The lung sits far from the body, so a 64 mm cube around the tissue
    holds no lung at all - which is what a negative patch needs.  The
    body is a slab of soft tissue with a rim of lung-like attenuation
    around it and a bubble of gas inside it.  It is the shape of the
    thing the sampler has to find.
    """
    hu = np.full(shape, -1000.0, dtype=np.float32)  # the air around
    lung = np.zeros(shape, dtype=bool)
    hu[40:60, 40:60, 40:60] = -800.0  # the lung
    lung[40:60, 40:60, 40:60] = True
    hu[95:135, 30:70, 30:70] = -600.0  # the rim: lung-like attenuation
    hu[105:125, 40:60, 40:60] = 40.0  # the soft tissue of the body
    hu[110:118, 45:53, 45:53] = -1000.0  # a bubble of gas inside it
    return hu, lung


def test_the_sampler_mixes_the_pools_instead_of_taking_them_one_by_one():
    """Every negative of a volume used to be a tissue patch.

    The sampler built its list pool by pool - tissue, then lung-like,
    then air - and then took the first entries of that list.  With a
    quota of four per volume and a tissue pool that always had enough,
    **every** negative of **every** volume was a tissue patch: the mix
    existed on paper and not in the data.
    """
    from prepare_ct_quant import choose_negative_centres

    hu, lung = _phantom_volume()
    centres = choose_negative_centres(
        hu,
        lung,
        count=8,
        seed=3,
        spacing=(1.0, 1.0, 1.0),
        patch_mm=64.0,
        mix=(1, 1, 1, 1),
    )
    pools = [pool for _centre, pool in centres]
    assert len(centres) == 8
    # The pools have to be interleaved, not appended one after the other.
    assert len(set(pools)) > 1, f"only one pool was used: {pools}"
    assert pools[:4] != sorted(pools[:4]), f"the pools are not mixed: {pools}"
    # No centre twice.
    assert len({tuple(int(v) for v in c) for c, _p in centres}) == len(centres)


def test_the_sampler_cuts_the_patches_where_the_pool_says():
    """The centre of a candidate has to be a voxel **of the pool**.

    The sampler drew a random number and used it as a flat index into
    the volume instead of into the list of the candidate voxels, so it
    cut its patches at random places of the volume.  The gas pool came
    back empty every time, and the other pools came back with patches
    that had nothing to do with them.
    """
    from prepare_ct_quant import choose_negative_centres

    hu, lung = _phantom_volume()
    spacing = (1.0, 1.0, 1.0)
    centres = choose_negative_centres(
        hu,
        lung,
        count=8,
        seed=3,
        spacing=spacing,
        patch_mm=64.0,
        mix=(1, 1, 1, 1),
    )
    native = 64
    half = native // 2
    for centre, pool in centres:
        c = np.asarray(centre)
        low = c - half
        high = low + native
        assert (low >= 0).all() and (high <= np.array(hu.shape)).all()
        cube = hu[
            low[0] : high[0], low[1] : high[1], low[2] : high[2]
        ]
        if pool == "soft":
            # The centre of a soft patch is soft tissue.
            assert cube[half, half, half] > -300.0
        elif pool == "air":
            # The centre of an air patch is gas.
            assert cube[half, half, half] < -950.0


def test_the_kind_of_a_negative_is_decided_by_the_patch():
    """The kind is a property of the patch, not of the centre voxel.

    A cube of soft tissue that holds a rim of lung-like attenuation is
    a harder negative than a cube of pure tissue, and only the patch
    itself says so.
    """
    from prepare_ct_quant import classify_negative_patch

    tissue = np.full((32, 32, 32), 40.0, dtype=np.float32)
    assert classify_negative_patch(tissue) == "tissue"

    air = np.full((32, 32, 32), -1000.0, dtype=np.float32)
    assert classify_negative_patch(air) == "air"

    # A patch that is mostly gas but holds a rim of lung-like
    # attenuation is the hard one.
    mixed = np.full((32, 32, 32), -1000.0, dtype=np.float32)
    mixed[:6] = -700.0
    assert classify_negative_patch(mixed) == "lung_like"

    # A patch that is mostly soft tissue with a small rim stays tissue.
    mostly = np.full((32, 32, 32), 40.0, dtype=np.float32)
    mostly[:2] = -700.0
    assert classify_negative_patch(mostly) == "tissue"


def test_the_gas_inside_the_body_is_told_apart_from_the_air_around_it():
    """The gas around the patient is easy; the gas in the bowel is not.

    The gas outside the patient reaches the edge of the scan; every
    other pocket of gas is enclosed by the body.
    """
    from prepare_ct_quant import split_gas

    hu = np.full((64, 64, 64), -1000.0, dtype=np.float32)
    lung = np.zeros(hu.shape, dtype=bool)
    # A body: soft tissue with a bubble of gas inside it.
    hu[16:48, 16:48, 16:48] = 40.0
    hu[28:36, 28:36, 28:36] = -1000.0
    inside, outside = split_gas(hu, lung)
    assert inside.sum() == 8 * 8 * 8
    assert inside[32, 32, 32]
    assert not outside[32, 32, 32]
    assert outside.sum() > inside.sum()

