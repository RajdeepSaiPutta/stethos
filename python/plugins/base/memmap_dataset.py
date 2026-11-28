"""Zero-RAM dataset support for local Stethos training runs.

Large volumes (3D CT, PSG epochs, audio spectrograms) are stored as a single
``float16`` NumPy ``.npy`` memmap plus a JSON index describing where each
sample starts. The OS page cache does the buffering, so a 40 GB corpus costs
almost no resident memory and survives a reboot without re-preprocessing.

Layout on disk::

    data/processed/<dataset>/
        train_data.npy      # float16, concatenated samples
        train_index.json    # one entry per sample
        val_data.npy
        val_index.json
        test_data.npy
        test_index.json

Index entry::

    {
      "offset": 12582912,
      "shape": [1, 128, 128, 128],
      "label": 3,
      "clinical": [65, 1, 175.2, 78.5, 0.85, 12.3, 45.2],
      "meta": {"patient_id": "ILD_0042", "study_date": "2023-03-15"}
    }
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "MemmapIndexEntry",
    "MemmapDataset",
    "MemmapWriter",
    "patient_wise_split",
    "load_index",
]


@dataclass
class MemmapIndexEntry:
    """One sample inside a memmap corpus."""

    offset: int
    shape: Tuple[int, ...]
    label: Any = None
    clinical: List[float] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape)) if self.shape else 1

    @property
    def patient_id(self) -> Optional[str]:
        return self.meta.get("patient_id")

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "MemmapIndexEntry":
        return cls(
            offset=int(raw["offset"]),
            shape=tuple(int(x) for x in raw["shape"]),
            label=raw.get("label"),
            clinical=list(raw.get("clinical", []) or []),
            meta=dict(raw.get("meta", {}) or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "offset": int(self.offset),
            "shape": [int(x) for x in self.shape],
            "label": self.label,
            "clinical": list(self.clinical),
            "meta": dict(self.meta),
        }


def load_index(index_path: Path | str) -> List[MemmapIndexEntry]:
    """Read a JSON index file into :class:`MemmapIndexEntry` objects."""
    with open(index_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if isinstance(raw, dict):
        raw = raw.get("samples", [])
    return [MemmapIndexEntry.from_dict(item) for item in raw]


class MemmapDataset:
    """Read-only dataset over a float16 memmap plus a JSON index.

    The sample slice is a **view** into the memmap (no copy). ``copy=True``
    (the default) materialises the sample before handing it to torch, because
    torch needs writable, contiguous memory; set ``copy=False`` when the
    consumer only reads.
    """

    def __init__(
        self,
        data_path: Path | str,
        index_path: Path | str | None = None,
        transform: Optional[Callable[[np.ndarray, MemmapIndexEntry], Any]] = None,
        copy: bool = True,
        dtype: np.dtype | str = np.float16,
        label_key: str = "label",
    ):
        self.data_path = Path(data_path)
        if index_path is None:
            index_path = self.data_path.with_name(
                self.data_path.name.replace("_data.npy", "_index.json")
            )
        self.index_path = Path(index_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"memmap data not found: {self.data_path}")
        if not self.index_path.exists():
            raise FileNotFoundError(f"memmap index not found: {self.index_path}")

        self.entries: List[MemmapIndexEntry] = load_index(self.index_path)
        self.transform = transform
        self.copy = copy
        self.label_key = label_key
        self._mm = np.load(self.data_path, mmap_mode="r")
        self.dtype = dtype

        self._validate()

    # -- validation --------------------------------------------------------

    def _validate(self) -> None:
        total = int(self._mm.size)
        for i, entry in enumerate(self.entries):
            if entry.offset < 0:
                raise ValueError(f"index entry {i}: negative offset")
            end = entry.offset + entry.size
            if end > total:
                raise ValueError(
                    f"index entry {i}: slice [{entry.offset}:{end}] exceeds "
                    f"memmap size {total}"
                )

    # -- dataset protocol --------------------------------------------------

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        entry = self.entries[idx]
        view = self._mm[entry.offset : entry.offset + entry.size].reshape(entry.shape)
        sample = np.array(view, dtype=self.dtype) if self.copy else view

        item: Dict[str, Any] = {
            "sample": sample,
            "label": entry.label,
            "clinical": np.asarray(entry.clinical, dtype=np.float32),
            "meta": dict(entry.meta),
            "index": idx,
        }
        if self.transform is not None:
            item = self.transform(sample, entry) or item
        return item

    # -- helpers -----------------------------------------------------------

    @property
    def patient_ids(self) -> List[str]:
        return [e.patient_id or "" for e in self.entries]

    def labels(self) -> List[Any]:
        return [e.label for e in self.entries]

    def subset(self, indices: Sequence[int]) -> "MemmapDataset":
        """Return a view over a subset of the samples (shares the memmap)."""
        clone = object.__new__(MemmapDataset)
        clone.data_path = self.data_path
        clone.index_path = self.index_path
        clone.entries = [self.entries[i] for i in indices]
        clone.transform = self.transform
        clone.copy = self.copy
        clone.dtype = self.dtype
        clone.label_key = self.label_key
        clone._mm = self._mm
        return clone

    def close(self) -> None:
        """Release the memmap handle."""
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm._mmap.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            self._mm = None  # type: ignore[assignment]


class MemmapWriter:
    """Build a memmap corpus incrementally.

    Usage::

        with MemmapWriter(out_dir / "train_data.npy") as writer:
            for volume, label, meta in samples:
                writer.add(volume, label=label, meta=meta)
        # index written on close
    """

    def __init__(
        self,
        data_path: Path | str,
        dtype: np.dtype | str = np.float16,
        mode: str = "w+",
        shape_hint: Optional[Tuple[int, ...]] = None,
    ):
        self.data_path = Path(data_path)
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        self.dtype = np.dtype(dtype)
        self.index_path = self.data_path.with_name(
            self.data_path.name.replace("_data.npy", "_index.json")
        )
        self.entries: List[MemmapIndexEntry] = []
        self._offset = 0
        self._mm: Optional[np.memmap] = None
        self._shape_hint = shape_hint

        if shape_hint is not None:
            self._mm = np.lib.format.open_memmap(
                self.data_path, mode=mode, dtype=self.dtype, shape=shape_hint
            )

    def _ensure_capacity(self, needed: int) -> None:
        if self._mm is not None:
            if self._offset + needed > self._mm.size:
                raise ValueError("memmap is full - resize not supported while writing")
            return
        # Grow geometrically so a long stream never reallocates every sample.
        capacity = max(needed, 1024)
        tmp = self.data_path.with_suffix(".npy.tmp")
        if tmp.exists():
            tmp.unlink()
        if self._mm is not None:
            del self._mm
        self._mm = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=self.dtype, shape=(capacity,)
        )
        self._tmp_path = tmp

    def add(
        self,
        sample: np.ndarray,
        label: Any = None,
        clinical: Optional[Sequence[float]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> MemmapIndexEntry:
        """Append one sample and record its index entry."""
        arr = np.asarray(sample, dtype=self.dtype)
        flat = arr.reshape(-1)
        if self._mm is None:
            self._ensure_capacity(flat.size)
        if self._offset + flat.size > self._mm.size:
            # Grow: copy into a bigger memmap.
            new_capacity = max((self._offset + flat.size) * 2, self._mm.size * 2)
            old = self._mm
            grown = np.lib.format.open_memmap(
                self.data_path.with_suffix(".npy.grow"), mode="w+", dtype=self.dtype, shape=(new_capacity,)
            )
            grown[: self._offset] = old[: self._offset]
            del old
            self._mm = grown

        self._mm[self._offset : self._offset + flat.size] = flat
        entry = MemmapIndexEntry(
            offset=self._offset,
            shape=tuple(int(x) for x in arr.shape),
            label=label,
            clinical=list(clinical or []),
            meta=dict(meta or {}),
        )
        self.entries.append(entry)
        self._offset += flat.size
        return entry

    def close(self) -> Path:
        """Flush the memmap and write the JSON index."""
        if self._mm is None:
            raise RuntimeError("nothing was written")
        self._mm.flush()
        used = self._offset
        final = np.lib.format.open_memmap(
            self.data_path, mode="w+", dtype=self.dtype, shape=(used,)
        )
        final[:] = self._mm[:used]
        final.flush()
        del final
        del self._mm
        self._mm = None
        self.index_path.write_text(
            json.dumps([e.to_dict() for e in self.entries], indent=1, default=str)
        )
        return self.index_path

    def __enter__(self) -> "MemmapWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._mm is not None:
            try:
                self.close()
            except Exception:  # pragma: no cover - defensive
                logger.exception("failed to close memmap writer")


def patient_wise_split(
    entries: Sequence[MemmapIndexEntry],
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> Dict[str, List[int]]:
    """Split sample indices by patient so no patient leaks across splits.

    Patients are shuffled once with ``seed`` and then assigned to splits in
    proportion to ``ratios``. The assignment is deterministic: same seed, same
    split, regardless of the order of ``entries``.
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1.0, got {ratios}")

    by_patient: Dict[str, List[int]] = {}
    for idx, entry in enumerate(entries):
        pid = entry.patient_id
        if not pid:
            raise ValueError(f"sample {idx} has no meta.patient_id - cannot split safely")
        by_patient.setdefault(pid, []).append(idx)

    patients = sorted(by_patient.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)

    total = len(patients)
    n_train = int(round(total * ratios[0]))
    n_val = int(round(total * ratios[1]))
    # Guard against degenerate ratios on tiny datasets.
    if total >= 3:
        n_train = max(1, min(n_train, total - 2))
        n_val = max(1, min(n_val, total - n_train - 1))
    else:
        n_train, n_val = total, 0

    assignment: Dict[str, List[str]] = {
        "train": patients[:n_train],
        "val": patients[n_train : n_train + n_val],
        "test": patients[n_train + n_val :],
    }

    result: Dict[str, List[int]] = {}
    for split, pids in assignment.items():
        indices: List[int] = []
        for pid in pids:
            indices.extend(sorted(by_patient[pid]))
        result[split] = sorted(indices)
    return result
