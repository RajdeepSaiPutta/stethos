"""The record of the patient is encrypted where it rests.

A record store on a clinic machine holds the names of the medicines of
a patient, the notes of the visits and the results of the tests.  The
machine may be shared and it may be stolen, so the narrative of the
record is encrypted with AES-256-GCM before it is written.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from api.crypto import KEY_ENV, RecordCipher, cipher_for  # noqa: E402
from api.database import Database  # noqa: E402

pytest.importorskip("cryptography")


def _store(tmp_path: Path, name: str = "store.db") -> Database:
    return Database(tmp_path / name)


def _raw(tmp_path: Path, table: str, column: str, identifier: str) -> str:
    """The value of a column, read straight out of the file."""
    connection = sqlite3.connect(str(tmp_path / "store.db"))
    try:
        row = connection.execute(
            f"SELECT {column} FROM {table} WHERE id = ?", (identifier,)
        ).fetchone()
        return row[0] if row else ""
    finally:
        connection.close()


def _raw_by_patient(tmp_path: Path, table: str, column: str, patient_id: str) -> str:
    """The value of a column of the row of a patient."""
    connection = sqlite3.connect(str(tmp_path / "store.db"))
    try:
        row = connection.execute(
            f"SELECT {column} FROM {table} WHERE patient_id = ?", (patient_id,)
        ).fetchone()
        return row[0] if row else ""
    finally:
        connection.close()


def test_the_cipher_turns_a_value_into_something_else():
    cipher = RecordCipher(b"k" * 32)
    encrypted = cipher.encrypt("aspirin 100 mg once daily")
    assert encrypted != "aspirin 100 mg once daily"
    assert encrypted.startswith("enc:v1:")
    assert cipher.decrypt(encrypted) == "aspirin 100 mg once daily"


def test_the_same_text_gives_two_different_ciphertexts():
    """A nonce that repeats would leak that two records are the same."""
    cipher = RecordCipher(b"k" * 32)
    first = cipher.encrypt("the same note")
    second = cipher.encrypt("the same note")
    assert first != second
    assert cipher.decrypt(first) == cipher.decrypt(second) == "the same note"


def test_a_value_that_was_not_encrypted_stays_readable():
    """A store written before the encryption was turned on stays readable."""
    cipher = RecordCipher(b"k" * 32)
    assert cipher.decrypt("plain") == "plain"
    assert cipher.decrypt(None) is None


def test_an_absent_value_stays_absent():
    cipher = RecordCipher(b"k" * 32)
    assert cipher.encrypt(None) is None
    assert cipher.encrypt("") == ""


def test_the_medicines_of_a_patient_are_not_in_the_file(tmp_path):
    database = _store(tmp_path)
    database.upsert_patient({
        "patient_id": "P-1",
        "age": 68,
        "medications": ["aspirin 100 mg", "salbutamol inhaler"],
        "allergies": ["penicillin"],
    })
    raw = _raw(tmp_path, "patient", "medications", "P-1")
    assert "aspirin" not in raw
    assert "salbutamol" not in raw
    assert raw.startswith("enc:v1:")

    patient = database.get_patient("P-1")
    assert patient["medications"] == ["aspirin 100 mg", "salbutamol inhaler"]
    assert patient["allergies"] == ["penicillin"]


def test_the_note_of_a_visit_is_not_in_the_file(tmp_path):
    database = _store(tmp_path)
    database.upsert_patient({"patient_id": "P-2"})
    database.upsert_visit_note({
        "patient_id": "P-2",
        "body": "The patient reports a productive cough of three weeks.",
        "author": "Dr A. Clinician",
    })
    raw_any = _raw_by_patient(tmp_path, "visit_note", "body", "P-2")
    assert "productive cough" not in raw_any
    assert raw_any.startswith("enc:v1:")

    notes = database.list_visit_notes("P-2")
    assert notes[0]["body"] == "The patient reports a productive cough of three weeks."
    assert notes[0]["author"] == "Dr A. Clinician"


def test_the_inputs_of_a_score_are_not_in_the_file(tmp_path):
    database = _store(tmp_path)
    database.upsert_patient({"patient_id": "P-3"})
    database.add_clinical_score({
        "patient_id": "P-3",
        "score_id": "curb65",
        "name": "CURB-65",
        "inputs": {"confusion": True, "age_ge_65": True},
        "result": {"score": 2, "band": "moderate", "name": "CURB-65"},
    })
    raw = _raw_by_patient(tmp_path, "clinical_score", "inputs", "P-3")
    assert raw.startswith("enc:v1:")
    assert "confusion" not in raw

    scores = database.list_clinical_scores("P-3")
    assert scores[0]["inputs"]["confusion"] is True


def test_the_store_is_readable_with_the_same_key(tmp_path):
    database = _store(tmp_path)
    database.upsert_patient({"patient_id": "P-4", "medications": ["warfarin"]})

    # A second handle on the same file finds the key next to it.
    again = Database(tmp_path / "store.db")
    assert again.get_patient("P-4")["medications"] == ["warfarin"]


def test_a_store_without_its_key_is_not_opened(tmp_path):
    database = _store(tmp_path)
    database.upsert_patient({"patient_id": "P-5", "medications": ["warfarin"]})

    # The key file is gone and the environment has none.
    (tmp_path / "stethos.key").unlink()
    with pytest.raises(ValueError) as caught:
        Database(tmp_path / "store.db")
    assert "cannot be read" in str(caught.value)
    assert "will not write over them" in str(caught.value)


def test_the_key_of_the_environment_wins(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, "a passphrase of the operator")
    cipher = cipher_for(tmp_path / "store.db")
    assert cipher.enabled
    # The same passphrase gives the same key on another machine.
    monkeypatch.setenv(KEY_ENV, "a passphrase of the operator")
    again = cipher_for(tmp_path / "other.db")
    assert again.key == cipher.key


def test_a_hexadecimal_key_is_used_as_it_is(tmp_path, monkeypatch):
    key = "ab" * 32
    monkeypatch.setenv(KEY_ENV, key)
    cipher = cipher_for(tmp_path / "store.db")
    assert cipher.key == bytes.fromhex(key)


def test_the_key_file_is_readable_by_its_owner_only(tmp_path):
    cipher_for(tmp_path / "store.db")
    path = tmp_path / "stethos.key"
    assert path.exists()
    assert path.stat().st_mode & 0o077 == 0, "the key file is readable by others"
