"""The audit trail is append-only, and its chain shows a silent edit.

A trail that can be changed is not a trail.  The database refuses an
update and a delete of a row of the trail, and every row carries the
hash of the row before it, so a row that was removed in the middle
breaks the chain at that point.

The check is read-only, so an auditor can run it without touching
anything.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from api.database import Database  # noqa: E402


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    return Database(tmp_path / "store.db")


def _write(database: Database, count: int = 3) -> None:
    for index in range(count):
        database.upsert_patient({
            "patient_id": f"P-{index}",
            "medications": [f"medicine {index}"],
        })


def test_the_trail_records_what_happened(database: Database):
    _write(database)
    entries = database.list_audit()
    assert entries, "the trail is empty"
    assert any(entry["action"] in ("create", "update") for entry in entries)
    assert all("row_hash" in entry for entry in entries)


def test_a_row_of_the_trail_may_not_be_changed(database: Database):
    _write(database)
    connection = sqlite3.connect(str(database.path))
    try:
        with pytest.raises(sqlite3.IntegrityError) as caught:
            connection.execute("UPDATE audit_log SET action = 'hidden'")
        assert "append-only" in str(caught.value)
    finally:
        connection.close()


def test_a_row_of_the_trail_may_not_be_removed(database: Database):
    _write(database)
    connection = sqlite3.connect(str(database.path))
    try:
        with pytest.raises(sqlite3.IntegrityError) as caught:
            connection.execute("DELETE FROM audit_log")
        assert "append-only" in str(caught.value)
    finally:
        connection.close()


def test_the_chain_of_a_whole_trail_is_intact(database: Database):
    _write(database, count=5)
    state = database.audit_chain_is_intact()
    assert state["intact"] is True
    assert state["rows"] >= 5
    assert state["broken_at"] is None
    assert state["head"]


def test_a_changed_row_breaks_the_chain(database: Database):
    """The trigger stops the change; the chain finds it if it happens anyway.

    The trigger is the first line of defence.  Somebody with the file
    and a SQLite shell can drop the trigger, and then the chain is the
    line that catches the edit.  This test drops the trigger on purpose
    and checks that the chain notices.
    """
    _write(database, count=4)
    assert database.audit_chain_is_intact()["intact"] is True

    connection = sqlite3.connect(str(database.path))
    try:
        connection.execute("DROP TRIGGER audit_log_is_append_only_update")
        connection.execute(
            "UPDATE audit_log SET detail = 'something else' WHERE id = 2"
        )
        connection.commit()
    finally:
        connection.close()

    state = database.audit_chain_is_intact()
    assert state["intact"] is False
    assert state["broken_at"] == 2


def test_a_removed_row_breaks_the_chain(database: Database):
    _write(database, count=4)
    connection = sqlite3.connect(str(database.path))
    try:
        connection.execute("DROP TRIGGER audit_log_is_append_only_delete")
        connection.execute("DELETE FROM audit_log WHERE id = 2")
        connection.commit()
    finally:
        connection.close()

    state = database.audit_chain_is_intact()
    assert state["intact"] is False
    # The break shows up at the row **after** the one that was removed:
    # that row still names the hash of the row that is gone.
    assert state["broken_at"] == 3
    assert state["rows"] < 5


def test_the_detail_of_the_trail_is_encrypted_on_disk(database: Database):
    _write(database)
    connection = sqlite3.connect(str(database.path))
    try:
        rows = connection.execute("SELECT detail FROM audit_log").fetchall()
    finally:
        connection.close()
    assert rows
    for (detail,) in rows:
        if detail:
            assert detail.startswith("enc:v1:")
            assert "medicine" not in detail


def test_the_detail_of_the_trail_is_readable_through_the_api(database: Database):
    _write(database)
    entries = database.list_audit()
    assert entries
    assert any(entry.get("detail") for entry in entries)


def test_two_rows_with_the_same_content_have_different_ciphertext(database: Database):
    """The chain is over the plain detail, and the ciphertext is not reused."""
    database.upsert_patient({"patient_id": "A", "medications": ["same"]})
    database.upsert_patient({"patient_id": "B", "medications": ["same"]})

    connection = sqlite3.connect(str(database.path))
    try:
        rows = connection.execute(
            "SELECT detail FROM audit_log WHERE detail IS NOT NULL ORDER BY id"
        ).fetchall()
    finally:
        connection.close()
    assert len(rows) >= 2
    assert rows[0][0] != rows[1][0], "the same content was encrypted twice the same way"
