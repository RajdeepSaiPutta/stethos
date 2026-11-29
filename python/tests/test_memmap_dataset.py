"""Tests for the zero-RAM memmap dataset helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from plugins.base.memmap_dataset import (  # noqa: E402
    MemmapDataset,
    MemmapWriter,
    load_index,
    patient_wise_split,
)


def _write_corpus(out_dir: Path, n_patients: int = 10, per_patient: int = 2):
    data_path = out_dir / "train_data.npy"
    with MemmapWriter(data_path, dtype=np.float16) as writer:
        for p in range(n_patients):
            for s in range(per_patient):
                volume = np.full((1, 4, 4, 4), p + s / 10, dtype=np.float32)
                writer.add(
                    volume,
                    label=p % 3,
                    clinical=[float(p), float(s)],
                    meta={"patient_id": f"P{p:03d}", "study_date": "2024-01-01"},
                )
    return data_path


def test_write_and_read_roundtrip(tmp_path):
    data_path = _write_corpus(tmp_path)
    dataset = MemmapDataset(data_path)

    assert len(dataset) == 20
    item = dataset[0]
    assert item["sample"].shape == (1, 4, 4, 4)
    assert item["sample"].dtype == np.float16
    assert item["meta"]["patient_id"] == "P000"
    assert item["label"] == 0
    # float16 rounding tolerance for 0.0
    assert float(item["sample"].mean()) == pytest.approx(0.0, abs=1e-3)


def test_second_array_needs_an_explicit_index_path(tmp_path):
    """A corpus with a second array must not overwrite it with its index.

    The default index name is derived from ``<split>_data.npy``; an array
    called ``<split>_labels.npy`` would otherwise get its own index written
    on top of it.
    """
    data_path = tmp_path / "train_data.npy"
    labels_path = tmp_path / "train_labels.npy"
    labels_index = tmp_path / "train_labels_index.json"

    with MemmapWriter(data_path, dtype=np.float16) as writer:
        writer.add(np.zeros((2, 2, 2), dtype=np.float32))
    with MemmapWriter(
        labels_path, dtype=np.uint8, index_path=labels_index
    ) as writer:
        writer.add(np.ones((2, 2, 2), dtype=np.uint8))

    assert labels_path.exists()
    assert labels_index.exists()
    # The label array is still a readable memmap, not a JSON index.
    labels = MemmapDataset(labels_path, labels_index, dtype=np.uint8)
    assert len(labels) == 1
    assert int(labels[0]["sample"].sum()) == 8


def test_index_is_consistent_with_memmap(tmp_path):
    data_path = _write_corpus(tmp_path)
    entries = load_index(data_path.with_name("train_index.json"))
    mm = np.load(data_path, mmap_mode="r")
    assert len(entries) == 20
    for entry in entries:
        assert entry.offset + entry.size <= mm.size
    assert entries[-1].offset + entries[-1].size == mm.size


def test_transform_hook_is_applied(tmp_path):
    data_path = _write_corpus(tmp_path)

    def transform(sample, entry):
        return {"sample": sample.astype("float32") * 2, "label": entry.label, "meta": entry.meta}

    dataset = MemmapDataset(data_path, transform=transform)
    item = dataset[3]
    assert item["sample"].dtype == np.float32
    # Sample 3 is patient 1 / session 1 -> value 1.1 -> doubled to 2.2.
    assert float(item["sample"].max()) == pytest.approx(2.2, abs=1e-2)


def test_copy_false_returns_view(tmp_path):
    data_path = _write_corpus(tmp_path)
    dataset = MemmapDataset(data_path, copy=False)
    item = dataset[0]
    assert item["sample"].base is not None


def test_patient_wise_split_is_disjoint(tmp_path):
    data_path = _write_corpus(tmp_path, n_patients=20)
    entries = load_index(data_path.with_name("train_index.json"))
    splits = patient_wise_split(entries, ratios=(0.8, 0.1, 0.1), seed=42)

    assert set(splits) == {"train", "val", "test"}
    assert sum(len(v) for v in splits.values()) == len(entries)

    patients = {split: {entries[i].patient_id for i in idxs} for split, idxs in splits.items()}
    assert not (patients["train"] & patients["val"])
    assert not (patients["train"] & patients["test"])
    assert not (patients["val"] & patients["test"])
    # Every sample of a patient stays in the same split.
    for split, idxs in splits.items():
        for idx in idxs:
            assert entries[idx].patient_id in patients[split]


def test_patient_wise_split_is_deterministic(tmp_path):
    data_path = _write_corpus(tmp_path, n_patients=20)
    entries = load_index(data_path.with_name("train_index.json"))
    a = patient_wise_split(entries, seed=7)
    b = patient_wise_split(entries, seed=7)
    c = patient_wise_split(entries, seed=8)
    assert a == b
    assert a["train"] != c["train"]


def test_split_requires_patient_id(tmp_path):
    data_path = _write_corpus(tmp_path)
    entries = load_index(data_path.with_name("train_index.json"))
    entries[0].meta.pop("patient_id")
    with pytest.raises(ValueError):
        patient_wise_split(entries)


def test_index_out_of_bounds_is_detected(tmp_path):
    data_path = _write_corpus(tmp_path)
    index_path = data_path.with_name("train_index.json")
    entries = load_index(index_path)
    entries[0].offset = 10**9
    index_path.write_text(json.dumps([e.to_dict() for e in entries]))
    with pytest.raises(ValueError):
        MemmapDataset(data_path)
