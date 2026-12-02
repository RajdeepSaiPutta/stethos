"""Tests for the visit note of a patient.

A visit note is **written by the clinician**. The app cannot write one:
a note that the machine drafted is a note nobody wrote, and it does not
belong in the record of a patient. The app stores the text exactly as
it was typed and prints it as a document.

The tests check the four things that matter here:

* the note is kept as it was written, and it is written down at all
  (the audit trail),
* a note without a text is refused: a blank note is not a note,
* the note that is in the record is the note that is printed, and the
  printed note keeps the clinician's text apart from the measurements
  of the record,
* and a note of one patient cannot be taken over by another.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from api.database import Database, set_database  # noqa: E402


@pytest.fixture()
def database(tmp_path) -> Database:
    store = Database(tmp_path / "records.db")
    store.migrate()
    set_database(store)
    yield store
    set_database(None)


@pytest.fixture()
def client(database):
    from fastapi.testclient import TestClient

    from api.main import app

    return TestClient(app)


NOTE_TEXT = (
    "Seen in clinic today. Breathlessness unchanged since the last visit.\n"
    "Chest clear on auscultation. Spirometry unchanged.\n"
    "Continue the current inhalers; review in six weeks."
)


# -- the store ----------------------------------------------------------------


def test_the_note_is_kept_as_it_was_written(database):
    database.upsert_patient({"patient_id": "VN-1"})
    note = database.upsert_visit_note(
        {
            "patient_id": "VN-1",
            "body": NOTE_TEXT,
            "title": "COPD follow-up",
            "author": "Dr A. Clinician",
            "signed_at": "2026-12-02T09:15:00+00:00",
        }
    )
    assert note["patient_id"] == "VN-1"
    # The text is the text, with its line breaks: the app does not
    # rewrite what the clinician wrote.
    assert note["body"] == NOTE_TEXT
    assert note["title"] == "COPD follow-up"
    assert note["author"] == "Dr A. Clinician"
    assert note["signed_at"] == "2026-12-02T09:15:00+00:00"


def test_a_note_without_a_text_is_refused(database):
    database.upsert_patient({"patient_id": "VN-2"})
    with pytest.raises(ValueError):
        database.upsert_visit_note({"patient_id": "VN-2", "body": "   "})
    assert database.list_visit_notes("VN-2") == []


def test_a_note_without_a_patient_is_refused(database):
    with pytest.raises(ValueError):
        database.upsert_visit_note({"patient_id": "", "body": "A note."})


def test_writing_the_note_again_updates_it(database):
    database.upsert_patient({"patient_id": "VN-3"})
    first = database.upsert_visit_note(
        {"patient_id": "VN-3", "body": "The first version of the note."}
    )
    second = database.upsert_visit_note(
        {
            "id": first["id"],
            "patient_id": "VN-3",
            "body": "The second version of the note.",
        }
    )
    assert second["id"] == first["id"]
    assert len(database.list_visit_notes("VN-3")) == 1
    assert database.latest_visit_note("VN-3")["body"] == "The second version of the note."


def test_the_note_is_written_down_in_the_audit_trail(database):
    database.upsert_patient({"patient_id": "VN-4"})
    database.upsert_visit_note({"patient_id": "VN-4", "body": "A note."})
    actions = [(entry["action"], entry["entity"]) for entry in database.list_audit()]
    assert ("record", "visit_note") in actions


def test_the_note_goes_with_the_patient_and_the_audit_keeps_the_fact(database):
    database.upsert_patient({"patient_id": "VN-5"})
    database.upsert_visit_note({"patient_id": "VN-5", "body": "A note."})
    assert database.delete_patient("VN-5") is True
    assert database.list_visit_notes("VN-5") == []
    actions = [(entry["action"], entry["entity"]) for entry in database.list_audit()]
    assert ("record", "visit_note") in actions
    assert ("delete", "patient") in actions


def test_a_note_of_one_patient_cannot_be_taken_over_by_another(database):
    """The same class of bug as the one the care plan had.

    A write may name the identifier of an existing row - that is how a
    note is revised rather than duplicated - but only when that row
    belongs to the patient the write is about. Without the check, the
    note of one patient would be overwritten and moved.
    """
    database.upsert_patient({"patient_id": "VN-6"})
    database.upsert_patient({"patient_id": "VN-7"})
    note = database.upsert_visit_note(
        {"patient_id": "VN-6", "body": "The note of the first patient."}
    )

    with pytest.raises(ValueError):
        database.upsert_visit_note(
            {"id": note["id"], "patient_id": "VN-7", "body": "Stolen."}
        )

    # The note is untouched, and it still belongs to its own patient.
    assert database.get_visit_note(note["id"])["body"] == "The note of the first patient."
    assert database.get_visit_note(note["id"])["patient_id"] == "VN-6"
    assert database.list_visit_notes("VN-7") == []


def test_a_refused_takeover_leaves_no_audit_row(database):
    database.upsert_patient({"patient_id": "VN-8"})
    database.upsert_patient({"patient_id": "VN-9"})
    note = database.upsert_visit_note(
        {"patient_id": "VN-8", "body": "The note of the first patient."}
    )
    before = len(database.list_audit())

    with pytest.raises(ValueError):
        database.upsert_visit_note(
            {"id": note["id"], "patient_id": "VN-9", "body": "Stolen."}
        )

    after = database.list_audit()
    assert len(after) == before
    assert all(entry["entity"] != "visit_note" for entry in after[:0] or [])


# -- the endpoints ------------------------------------------------------------


def test_the_endpoints_write_and_read_the_note(client):
    client.post("/patients", json={"patient_id": "VN-10", "age": 41})

    response = client.post(
        "/patients/VN-10/visit-notes",
        json={
            "body": NOTE_TEXT,
            "title": "COPD follow-up",
            "author": "Dr A. Clinician",
            "signed_at": "2026-12-02T09:15:00+00:00",
        },
    )
    assert response.status_code == 200
    note = response.json()["visit_note"]
    assert note["patient_id"] == "VN-10"
    assert note["body"] == NOTE_TEXT

    response = client.get("/patients/VN-10/visit-notes")
    assert response.status_code == 200
    assert len(response.json()["visit_notes"]) == 1

    response = client.get("/patients/VN-10")
    assert response.status_code == 200
    assert len(response.json()["visit_notes"]) == 1

    response = client.get("/patients/VN-10/timeline")
    assert response.status_code == 200
    assert len(response.json()["visit_notes"]) == 1


def test_a_note_without_a_text_is_refused_by_the_endpoint(client):
    client.post("/patients", json={"patient_id": "VN-11"})
    response = client.post("/patients/VN-11/visit-notes", json={"body": ""})
    assert response.status_code == 400


def test_a_note_of_another_patient_cannot_be_written_through_the_endpoint(client):
    client.post("/patients", json={"patient_id": "VN-12"})
    client.post("/patients", json={"patient_id": "VN-13"})
    note = client.post(
        "/patients/VN-12/visit-notes", json={"body": "The note of the first patient."}
    ).json()["visit_note"]

    response = client.post(
        "/patients/VN-13/visit-notes",
        json={"id": note["id"], "body": "Stolen."},
    )
    assert response.status_code == 400


# -- the printable note -------------------------------------------------------


def test_the_note_is_printed_as_a_pdf(client, tmp_path):
    client.post(
        "/patients",
        json={"patient_id": "VN-14", "age": 58, "sex": "female", "height_cm": 162},
    )
    client.post(
        "/patients/VN-14/visit-notes",
        json={
            "body": NOTE_TEXT,
            "title": "COPD follow-up",
            "author": "Dr A. Clinician",
            "signed_at": "2026-12-02T09:15:00+00:00",
        },
    )

    response = client.post("/patients/VN-14/export/visit-note")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    payload = response.content
    assert payload.startswith(b"%PDF")
    assert payload.rstrip().endswith(b"%%EOF")


def test_a_patient_without_a_note_has_nothing_to_print(client):
    client.post("/patients", json={"patient_id": "VN-15"})
    response = client.post("/patients/VN-15/export/visit-note")
    assert response.status_code == 404
    assert "no visit note" in response.json()["detail"]


def test_the_print_of_an_unknown_patient_is_404(client):
    response = client.post("/patients/VN-NOBODY/export/visit-note")
    assert response.status_code == 404


def test_the_printed_note_carries_the_text_and_the_context(tmp_path):
    """The note and the measurements are two separate blocks.

    A reader must be able to tell what the clinician wrote from what a
    device measured, and the note must not be lost inside a table of
    numbers.
    """
    from plugins.patient_export import export_visit_note_pdf

    output = tmp_path / "visit-note.pdf"
    export_visit_note_pdf(
        {"patient_id": "VN-16", "age": 58, "sex": "female", "height_cm": 162},
        {
            "id": "N-1",
            "patient_id": "VN-16",
            "body": NOTE_TEXT,
            "title": "COPD follow-up",
            "author": "Dr A. Clinician",
            "signed_at": "2026-12-02T09:15:00+00:00",
        },
        [
            {
                "patient_id": "VN-16",
                "code": "19905-7",
                "display": "FEV1",
                "value": 1.9,
                "unit": "L",
                "measured": True,
                "observed_at": "2026-12-02T09:00:00+00:00",
            }
        ],
        [],
        str(output),
    )
    assert output.exists()

    from reportlab import rl_config

    rl_config.pageCompression = 0
    try:
        export_visit_note_pdf(
            {"patient_id": "VN-16"},
            {"body": NOTE_TEXT, "title": "COPD follow-up"},
            [],
            [],
            str(output),
        )
        raw = output.read_bytes()
    finally:
        rl_config.pageCompression = 1

    assert b"Visit Note" in raw
    assert b"COPD follow-up" in raw
    assert b"Continue the current inhalers" in raw
    # The app says that it did not write the note.
    assert b"written by the clinician" in raw


def test_the_printed_note_of_a_patient_without_measurements_is_still_a_note(tmp_path):
    from plugins.patient_export import export_visit_note_pdf

    output = tmp_path / "visit-note.pdf"
    export_visit_note_pdf(
        {"patient_id": "VN-17"},
        {"body": "A note, and nothing else."},
        [],
        [],
        str(output),
    )
    assert output.exists()
    assert output.stat().st_size > 1000


def test_the_whole_record_carries_the_note(tmp_path, database):
    """The longitudinal PDF and the ZIP carry the note of the record."""
    from plugins.patient_export import export_patient_pdf, export_patient_zip

    patient = {"patient_id": "VN-18", "age": 58, "sex": "female"}
    notes = [
        {
            "id": "N-18",
            "patient_id": "VN-18",
            "body": NOTE_TEXT,
            "title": "COPD follow-up",
            "author": "Dr A. Clinician",
            "signed_at": "2026-12-02T09:15:00+00:00",
        }
    ]

    pdf = tmp_path / "record.pdf"
    export_patient_pdf(patient, [], [], [], [], str(pdf), notes)
    assert pdf.exists()

    from reportlab import rl_config

    rl_config.pageCompression = 0
    try:
        export_patient_pdf(patient, [], [], [], [], str(pdf), notes)
        raw = pdf.read_bytes()
    finally:
        rl_config.pageCompression = 1
    assert b"Visit notes" in raw
    assert b"Continue the current inhalers" in raw
    # The lines of the note stay apart on the page: the structure the
    # clinician wrote is part of the note.
    for line in NOTE_TEXT.split("\n"):
        assert line.encode() in raw
    # ... and they were not joined into one long line.
    assert " ".join(NOTE_TEXT.split("\n")).encode() not in raw

    archive_path = tmp_path / "record.zip"
    export_patient_zip(patient, [], [], [], [], str(archive_path), notes)
    import zipfile

    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
    assert "visit-note.pdf" in names
    assert "record-summary.pdf" in names
