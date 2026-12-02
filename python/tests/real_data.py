"""Where the real slices of the corpora live.

The corpora are 125 GB and are not in the repository: they are
downloaded and prepared on the machine that trains the models. A test
that needs a corpus can only run there, and a test that only runs
there protects nothing on the machine that ships the product.

So the repository ships the smallest **real** slice each of those tests
needs - a byte-for-byte part of the corpus, cut by
``scripts/make_test_slices.py``:

* ``test-data/ct/emphysema/`` — one labelled CT slice of the
  Copenhagen emphysema corpus,
* ``test-data/sleep/`` — two hours of one PSG recording of the
  Sleep-EDF corpus,
* ``test-data/ct/nsclc/`` — one patient of the TCIA NSCLC-Radiomics
  cohort: the planning CT and the radiotherapy structure set.

Each of the tests below takes the **slice** when it is there and the
**corpus** when it is not, so the same assertion runs in both places.
The corpus is preferred when it is on the machine: a whole night says
more than two hours of one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = REPO_ROOT / "test-data"

#: The slice of the Copenhagen emphysema corpus.
EMPHYSEMA_SLICE = TEST_DATA / "ct" / "emphysema" / "subject10_bottom.tiff"
EMPHYSEMA_CORPUS = (
    REPO_ROOT / "data" / "raw" / "emphysema_db" / "slices" / "subject10_bottom.tiff"
)

#: Two hours of one PSG recording of the Sleep-EDF corpus.
SLEEP_SLICE = TEST_DATA / "sleep" / "SC4001E0-PSG-2h.edf"
SLEEP_CORPUS = REPO_ROOT / "data" / "raw" / "sleep_edfx" / "SC4001E0-PSG.edf"

#: One patient of the TCIA NSCLC-Radiomics cohort.
NSCLC_SLICE = TEST_DATA / "ct" / "nsclc" / "LUNG1-001"
NSCLC_CORPUS = REPO_ROOT / "data" / "raw" / "nsclc_radiomics" / "LUNG1-001"

#: A real chest CT of that patient, for the CT quantitative model.
CT_CHEST = TEST_DATA / "ct" / "nsclc" / "LUNG1-001-chest.nii.gz"


def _first(*candidates: Optional[Path]) -> Optional[Path]:
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    return None


def emphysema_slice() -> Optional[Path]:
    """A real emphysema slice: the corpus first, the shipped slice second."""
    return _first(EMPHYSEMA_CORPUS, EMPHYSEMA_SLICE)


def sleep_recording() -> Optional[Path]:
    """A real PSG recording: the corpus first, the shipped slice second."""
    return _first(SLEEP_CORPUS, SLEEP_SLICE)


def nsclc_patient() -> Optional[Path]:
    """A real NSCLC patient: the corpus first, the shipped slice second."""
    for candidate in (NSCLC_CORPUS, NSCLC_SLICE):
        if candidate.exists() and (candidate / "ct.zip").exists():
            return candidate
    return None


def ct_chest() -> Optional[Path]:
    """A real chest CT as a NIfTI: the slice the repository ships.

    The chest of the patient of the NSCLC cohort, thirty-two slices
    with the voxel size in the header.  The quantitative CT model needs
    a volume with the chest wall in it - a crop that cuts the chest
    leaves the lung outside the patient, and the model refuses.
    """
    return _first(CT_CHEST)
