"""Tests for the files the spirometry workstation reads.

The rule of this workstation is that a value which was **not measured**
is absent and not zero, so the tests hold two things together: the
shapes of the files it accepts, and the message it gives for the ones
it does not.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from plugins.base import InferenceInput
from plugins.legacy_specs import PFT_PARAMETERS
from plugins.spirometry import SpirometryPlugin

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = REPO_ROOT / "test-data"


def _plugin() -> SpirometryPlugin:
    return SpirometryPlugin()


def _input(records, path: str = "") -> InferenceInput:
    return InferenceInput(
        modality="spirometry", data_path=path, data=records
    )


def test_a_file_of_one_patient_is_read(tmp_path):
    path = tmp_path / "patient.json"
    path.write_text(
        json.dumps(
            {
                "date": "2024-01-15",
                "age": 68,
                "sex": "M",
                "FVC": 2.8,
                "FEV1": 0.84,
            }
        ),
        encoding="utf-8",
    )

    records = _plugin()._parse_input(str(path))
    assert len(records) == 1
    assert records[0]["FVC"] == 2.8


def test_a_file_of_several_visits_is_read(tmp_path):
    path = tmp_path / "visits.json"
    path.write_text(
        json.dumps([{"date": "2024-01-15", "FVC": 2.8, "FEV1": 0.84}, {"date": "2024-04-15", "FVC": 2.7, "FEV1": 0.80}]),
        encoding="utf-8",
    )

    records = _plugin()._parse_input(str(path))
    assert len(records) == 2


def test_a_file_of_several_patients_says_how_many(tmp_path):
    # The shape of the training corpus: a mapping of a patient id to a
    # record with a list of visits. The workstation answers about one
    # patient, so it refuses - and it says what it found.
    path = tmp_path / "corpus.json"
    path.write_text(
        json.dumps(
            {
                "patient_a": {"visits": [{"params": {"FVC": 2.8, "FEV1": 0.84}}]},
                "patient_b": {"visits": [{"params": {"FVC": 3.4, "FEV1": 2.9}}]},
                "patient_c": {"visits": [{"params": {"FVC": 1.9, "FEV1": 1.5}}]},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as error:
        _plugin()._parse_input(str(path))
    message = str(error.value)
    assert "3 patients" in message
    assert "one patient at a time" in message


def test_the_shipped_high_risk_file_says_how_many_patients_it_holds():
    path = TEST_DATA / "spirometry-high-risk.json"
    assert path.exists(), path

    with pytest.raises(ValueError) as error:
        _plugin()._parse_input(str(path))
    assert "3 patients" in str(error.value)


def test_every_single_patient_file_of_the_test_data_is_read():
    directory = TEST_DATA / "spirometry"
    files = [
        path
        for path in sorted(directory.glob("*.json"))
        if path.name not in ("labels.json", "patients.json")
    ]
    assert files, "the test data should hold spirometry files"

    plugin = _plugin()
    for path in files:
        records = plugin._parse_input(str(path))
        assert records, path
        # and the parameters of the record are found
        prepared = plugin.preprocess(_input(records, str(path)))
        assert prepared["present"], path
        assert "FVC" in prepared["present"], path


def test_a_parameter_that_was_not_measured_is_absent_and_not_zero(tmp_path):
    path = tmp_path / "patient.json"
    path.write_text(
        json.dumps({"date": "2024-01-15", "FVC": 2.8, "FEV1": 0.84}), encoding="utf-8"
    )

    plugin = _plugin()
    records = plugin._parse_input(str(path))
    prepared = plugin.preprocess(_input(records, str(path)))

    present = prepared["present"]
    assert "FVC" in present
    assert "FEV1" in present
    assert "DLCO" not in present
    # The model is fed a zero for the parameter that was not measured,
    # but the workstation never *reports* it as a zero: the name is not
    # in the list of the parameters that are there.
    assert set(present).issubset(set(PFT_PARAMETERS))


def test_a_file_without_any_parameter_is_refused(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text(json.dumps({"date": "2024-01-15"}), encoding="utf-8")

    plugin = _plugin()
    records = plugin._parse_input(str(path))
    with pytest.raises(ValueError) as error:
        plugin.preprocess(_input(records, str(path)))
    assert "no pulmonary function parameters found" in str(error.value)
