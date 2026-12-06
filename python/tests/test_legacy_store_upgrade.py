"""A store written before the encryption is not lost.

Stethos v0.3.0 shipped without encryption at rest.  Every installation
that upgrades to this version has a store whose clinical narrative is in
the clear and whose key file is not there.  The app has to open it, to
encrypt it and to keep the trail of the audit whole — and it has to say
so when the key of a store that **is** encrypted is gone, because that
one cannot be read.

These tests write a store the way the old version wrote it, open it
with this version and check what came out.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))


def _write_a_legacy_store(path: Path) -> None:
    """A store of the old version: the narrative is in the clear.

    The schema is the one of the first five versions of the app, which
    is the schema of the release before the encryption was turned on.
    The rows carry no hash and no operator, because neither existed
    then.
    """
    from api.database import MIGRATIONS

    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "CREATE TABLE schema_migrations ("
            "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        for version, script in MIGRATIONS:
            if version > 5:
                break
            connection.executescript(script)
            connection.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (version, "2026-01-01T00:00:00+00:00"),
            )
        connection.execute(
            "INSERT INTO patient VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "P-OLD-1",
                68,
                "male",
                172.0,
                78.0,
                26.3,
                '["salbutamol"]',
                '["penicillin"]',
                '["asthma"]',
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
            ),
        )
        connection.execute(
            "INSERT INTO study VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "S-OLD-1",
                "P-OLD-1",
                None,
                "spirometry",
                "2026-01-01T00:00:00+00:00",
                "a device of the clinic",
                "the summary of the examination",
                '{"fev1": 1.7}',
                1200,
                "2026-01-01T00:00:00+00:00",
            ),
        )
        connection.execute(
            "INSERT INTO observation VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "O-OLD-1",
                "P-OLD-1",
                None,
                "S-OLD-1",
                "FEV1",
                "the forced expiratory volume",
                1.7,
                "L",
                1,
                "2026-01-01T00:00:00+00:00",
                "the interpretation of the clinician",
            ),
        )
        connection.execute(
            "INSERT INTO care_plan VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "CP-OLD-1",
                "P-OLD-1",
                None,
                None,
                "continue the inhaled therapy",
                "the plan of the clinician",
                "Dr A. Clinician",
                "active",
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
            ),
        )
        connection.execute(
            "INSERT INTO visit_note VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "VN-OLD-1",
                "P-OLD-1",
                None,
                None,
                "the note of the visit",
                "what the clinician wrote",
                "Dr A. Clinician",
                None,
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
            ),
        )
        connection.execute(
            "INSERT INTO clinical_score "
            "(id, patient_id, study_id, score_id, name, inputs, result, "
            "score_value, band, computed_at, author) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "CS-OLD-1",
                "P-OLD-1",
                None,
                "curb65",
                "CURB-65",
                '{"confusion": false}',
                '{"score": 1}',
                1.0,
                "low",
                "2026-01-01T00:00:00+00:00",
                "Dr A. Clinician",
            ),
        )
        for index in range(3):
            connection.execute(
                "INSERT INTO audit_log (at, action, entity, entity_id, detail) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    "2026-01-01T00:00:00+00:00",
                    "create",
                    "patient",
                    f"P-OLD-{index}",
                    '{"id": "P-OLD-1"}',
                ),
            )
        connection.commit()
    finally:
        connection.close()


def _raw_value(path: Path, table: str, column: str, rowid: str = "rowid") -> str:
    """The value as it lies in the file, without the cipher."""
    connection = sqlite3.connect(path)
    try:
        rows = connection.execute(
            f"SELECT {column} FROM {table} WHERE id = ?", (rowid,)  # noqa: S608
        ).fetchall()
        return str(rows[0][0])
    finally:
        connection.close()


# -- the store opens ---------------------------------------------------------


def test_a_legacy_store_opens_instead_of_being_refused(tmp_path):
    from api.database import Database

    path = tmp_path / "legacy.db"
    _write_a_legacy_store(path)

    # The old version had no key file. The app must not refuse the store.
    database = Database(path)
    assert database.encrypted is True
    assert (tmp_path / "stethos.key").exists()

    # The upgrade runs when the store is first used.
    assert database.list_patients()


def test_the_legacy_record_is_still_readable(tmp_path):
    from api.database import Database

    path = tmp_path / "legacy.db"
    _write_a_legacy_store(path)
    database = Database(path)

    patient = database.get_patient("P-OLD-1")
    assert patient is not None
    assert patient["medications"] == ["salbutamol"]
    assert patient["allergies"] == ["penicillin"]

    note = database.latest_visit_note("P-OLD-1")
    assert note is not None
    assert note["body"] == "what the clinician wrote"

    plan = database.latest_care_plan("P-OLD-1")
    assert plan is not None
    assert plan["intent"] == "continue the inhaled therapy"


# -- the store is encrypted --------------------------------------------------


def test_the_legacy_narrative_is_encrypted_in_the_file(tmp_path):
    from api.database import Database

    path = tmp_path / "legacy.db"
    _write_a_legacy_store(path)
    database = Database(path)
    database.list_patients()  # the upgrade runs on the first use

    assert _raw_value(path, "patient", "medications", "P-OLD-1").startswith("enc:v1:")
    assert _raw_value(path, "study", "summary", "S-OLD-1").startswith("enc:v1:")
    assert _raw_value(path, "observation", "display", "O-OLD-1").startswith("enc:v1:")
    assert _raw_value(path, "visit_note", "body", "VN-OLD-1").startswith("enc:v1:")
    assert _raw_value(path, "clinical_score", "inputs", "CS-OLD-1").startswith("enc:v1:")


def test_the_legacy_narrative_is_not_in_the_clear_anywhere(tmp_path):
    """The word of the clinician may not be found in the file."""
    from api.database import Database

    path = tmp_path / "legacy.db"
    _write_a_legacy_store(path)
    database = Database(path)
    database.list_patients()  # the upgrade runs on the first use

    raw = path.read_bytes()
    for secret in (
        b"salbutamol",
        b"penicillin",
        b"the summary of the examination",
        b"the interpretation of the clinician",
        b"continue the inhaled therapy",
        b"what the clinician wrote",
    ):
        assert secret not in raw, f"{secret!r} is still in the clear in the file"


# -- the trail ---------------------------------------------------------------


def test_the_legacy_trail_gets_its_chain(tmp_path):
    from api.database import Database

    path = tmp_path / "legacy.db"
    _write_a_legacy_store(path)
    database = Database(path)

    chain = database.audit_chain_is_intact()
    assert chain["intact"] is True, f"the chain broke at {chain['broken_at']}"
    assert chain["rows"] == 3


def test_the_legacy_trail_stays_append_only_after_the_upgrade(tmp_path):
    import sqlite3

    from api.database import Database

    path = tmp_path / "legacy.db"
    _write_a_legacy_store(path)
    database = Database(path)
    database.list_patients()  # the upgrade runs on the first use

    connection = sqlite3.connect(path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE audit_log SET action = 'changed' WHERE id = 1")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("DELETE FROM audit_log WHERE id = 1")
    finally:
        connection.close()


def test_the_upgrade_runs_once_and_not_again(tmp_path):
    from api.database import Database

    path = tmp_path / "legacy.db"
    _write_a_legacy_store(path)

    first = Database(path)
    first.list_patients()

    # A second store over the same file must not walk the record again,
    # and the values that are encrypted must stay readable.
    second = Database(path)
    patient = second.get_patient("P-OLD-1")
    assert patient is not None
    assert patient["medications"] == ["salbutamol"]
    assert second.audit_chain_is_intact()["intact"] is True


# -- the store that cannot be read -------------------------------------------


def test_a_store_whose_key_is_gone_is_still_refused(tmp_path):
    """The refusal is for a store that holds encrypted values."""
    from api.crypto import cipher_for
    from api.database import Database

    path = tmp_path / "encrypted.db"
    _write_a_legacy_store(path)
    database = Database(path)
    database.list_patients()  # the upgrade encrypts the store

    (tmp_path / "stethos.key").unlink()

    with pytest.raises(ValueError) as caught:
        Database(path)
    assert "key" in str(caught.value).lower()
    assert "will not write over" in str(caught.value).lower()


def test_the_key_in_the_environment_opens_a_store_whose_key_is_gone(tmp_path, monkeypatch):
    from api.crypto import cipher_for
    from api.database import Database

    path = tmp_path / "encrypted.db"
    _write_a_legacy_store(path)
    database = Database(path)
    database.list_patients()  # the upgrade encrypts the store

    key = (tmp_path / "stethos.key").read_text(encoding="utf-8").strip()
    (tmp_path / "stethos.key").unlink()
    monkeypatch.setenv("STETHOS_RECORD_KEY", key)

    database = Database(path)
    patient = database.get_patient("P-OLD-1")
    assert patient is not None
    assert patient["medications"] == ["salbutamol"]
