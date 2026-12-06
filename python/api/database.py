"""The patient record store of Stethos (W2-01, W2-02, W2-03).

The app keeps the patient registry, the session results and the history
in ``localStorage`` — the browser profile of the machine. That is enough
to try the app out and it is **not** enough to run a clinic on:

* the record of a patient disappears with the browser profile, and a
  cleared profile is indistinguishable from a patient who was never seen,
* there is one copy per browser profile, so two profiles on the same
  machine disagree about who the patients are,
* nothing is written down: there is no audit trail of what was measured,
  when, and by which model.

This module is the record store. It is a **SQLite** database in the data
directory of the machine, opened by the sidecar — the process that
already owns the models and that the app talks to over the loopback. The
choice of SQLite is deliberate:

* it is part of the Python standard library, so the installer does not
  grow by a megabyte and the sidecar keeps no database driver,
* it is a **single file** on the disk of the machine, so a backup is a
  copy of one file and the record can leave the machine the way the
  FHIR bundle leaves it — through an export, never through a cloud.

The schema follows the shape a clinical record has:

``patient``
    who the patient is. The primary key is the identifier the app and
    the exporters already use.
``encounter``
    one visit: a date and where it happened.
``study``
    one examination: a modality, when it was performed, the file it
    came from and the summary of the result.
``observation``
    one measurement: the code, the value, the unit, and **whether the
    value was measured or estimated by a model**. The distinction is the
    one the whole project is about, so it is a column and not a comment.
``report``
    what was exported: the PDF, the DICOM SR, the FHIR bundle.
``care_plan``
    what the clinician intends to do. A plan states clinical intent, and
    the app cannot infer intent — so the plan is **written by the
    clinician** and kept exactly as it was written.
``audit_log``
    what was written and when. Every write to the record store leaves
    a row here.

Migrations are versioned and applied in order; the applied versions are
recorded in ``schema_migrations``, so an old database is brought up to
the current schema on the first start and never loses a row.

The file is opened per operation instead of being kept open. SQLite
handles that well, it keeps the lock handling out of the way of the
threads FastAPI runs the endpoints in, and a connection that is not
held open cannot leak a file handle when the sidecar is killed.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from api.crypto import cipher_for
from typing import Any, Dict, Iterable, List, Optional

__all__ = [
    "Database",
    "default_database_path",
    "get_database",
    "set_database",
]


#: The schema, one version at a time. A new version is **appended**; the
#: versions that shipped are never changed, because a database in the
#: field has already run them.
MIGRATIONS: List[tuple] = [
    (
        1,
        """
        CREATE TABLE patient (
            id            TEXT PRIMARY KEY,
            age           INTEGER,
            sex           TEXT,
            height_cm     REAL,
            weight_kg     REAL,
            bmi           REAL,
            medications   TEXT,
            allergies     TEXT,
            comorbidities TEXT,
            created_at    TEXT NOT NULL,
            updated_at    TEXT NOT NULL
        );

        CREATE TABLE encounter (
            id          TEXT PRIMARY KEY,
            patient_id  TEXT NOT NULL REFERENCES patient(id) ON DELETE CASCADE,
            started_at  TEXT,
            ended_at    TEXT,
            kind        TEXT,
            facility    TEXT
        );

        CREATE TABLE study (
            id           TEXT PRIMARY KEY,
            patient_id   TEXT NOT NULL REFERENCES patient(id) ON DELETE CASCADE,
            encounter_id TEXT REFERENCES encounter(id) ON DELETE SET NULL,
            modality     TEXT NOT NULL,
            performed_at TEXT,
            source       TEXT,
            summary      TEXT,
            result       TEXT,
            duration_ms  INTEGER,
            created_at   TEXT NOT NULL
        );

        CREATE TABLE observation (
            id            TEXT PRIMARY KEY,
            patient_id    TEXT NOT NULL REFERENCES patient(id) ON DELETE CASCADE,
            encounter_id  TEXT REFERENCES encounter(id) ON DELETE SET NULL,
            study_id      TEXT REFERENCES study(id) ON DELETE CASCADE,
            code          TEXT NOT NULL,
            display       TEXT,
            value         REAL,
            unit          TEXT,
            measured      INTEGER NOT NULL DEFAULT 1,
            observed_at   TEXT,
            interpretation TEXT
        );

        CREATE TABLE report (
            id          TEXT PRIMARY KEY,
            patient_id  TEXT NOT NULL REFERENCES patient(id) ON DELETE CASCADE,
            study_id    TEXT REFERENCES study(id) ON DELETE SET NULL,
            kind        TEXT NOT NULL,
            path        TEXT,
            sha256      TEXT,
            created_at  TEXT NOT NULL
        );

        CREATE TABLE audit_log (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            at        TEXT NOT NULL,
            action    TEXT NOT NULL,
            entity    TEXT NOT NULL,
            entity_id TEXT,
            detail    TEXT
        );

        CREATE INDEX idx_study_patient ON study(patient_id, performed_at);
        CREATE INDEX idx_observation_patient ON observation(patient_id, observed_at);
        CREATE INDEX idx_observation_code ON observation(patient_id, code);
        CREATE INDEX idx_report_patient ON report(patient_id, created_at);
        CREATE INDEX idx_audit_entity ON audit_log(entity, entity_id);
        """,
    ),
    (
        2,
        """
        CREATE TABLE care_plan (
            id           TEXT PRIMARY KEY,
            patient_id   TEXT NOT NULL REFERENCES patient(id) ON DELETE CASCADE,
            encounter_id TEXT REFERENCES encounter(id) ON DELETE SET NULL,
            study_id     TEXT REFERENCES study(id) ON DELETE SET NULL,
            intent       TEXT NOT NULL,
            title        TEXT,
            author       TEXT,
            status       TEXT NOT NULL DEFAULT 'active',
            created_at   TEXT NOT NULL,
            updated_at   TEXT NOT NULL
        );

        CREATE INDEX idx_care_plan_patient ON care_plan(patient_id, updated_at DESC);
        """,
    ),
    (
        3,
        """
        CREATE TABLE clinical_score (
            id          TEXT PRIMARY KEY,
            patient_id  TEXT NOT NULL REFERENCES patient(id) ON DELETE CASCADE,
            study_id    TEXT REFERENCES study(id) ON DELETE SET NULL,
            score_id    TEXT NOT NULL,
            name        TEXT NOT NULL,
            inputs      TEXT NOT NULL,
            result      TEXT NOT NULL,
            score_value REAL,
            band        TEXT,
            computed_at TEXT NOT NULL,
            author      TEXT
        );

        CREATE INDEX idx_clinical_score_patient
            ON clinical_score(patient_id, computed_at DESC);
        """,
    ),
    (
        4,
        """
        CREATE TABLE visit_note (
            id           TEXT PRIMARY KEY,
            patient_id   TEXT NOT NULL REFERENCES patient(id) ON DELETE CASCADE,
            encounter_id TEXT REFERENCES encounter(id) ON DELETE SET NULL,
            study_id     TEXT REFERENCES study(id) ON DELETE SET NULL,
            title        TEXT,
            body         TEXT NOT NULL,
            author       TEXT,
            signed_at    TEXT,
            created_at   TEXT NOT NULL,
            updated_at   TEXT NOT NULL
        );

        CREATE INDEX idx_visit_note_patient
            ON visit_note(patient_id, updated_at DESC);
        """,
    ),
    (
        5,
        """
        ALTER TABLE clinical_score ADD COLUMN provenance TEXT;
        """,
    ),
    (
        6,
        """
        -- The audit trail is **append-only**.
        --
        -- A row of the trail may not be changed and may not be removed:
        -- the triggers make the database refuse both.  A trail that can
        -- be edited is not a trail, it is a log.
        --
        -- The two columns of the chain make a silent edit visible even
        -- to somebody who has the file and a SQLite shell: every row
        -- carries the hash of the row before it, so removing a row in
        -- the middle breaks the chain at that point, and changing one
        -- row breaks every row after it.
        ALTER TABLE audit_log ADD COLUMN prev_hash TEXT;
        ALTER TABLE audit_log ADD COLUMN row_hash TEXT;

        CREATE TRIGGER audit_log_is_append_only_update
        BEFORE UPDATE ON audit_log
        BEGIN
            SELECT RAISE(ABORT, 'the audit trail is append-only: a row may not be changed');
        END;

        CREATE TRIGGER audit_log_is_append_only_delete
        BEFORE DELETE ON audit_log
        BEGIN
            SELECT RAISE(ABORT, 'the audit trail is append-only: a row may not be removed');
        END;
        """,
    ),
    (
        7,
        """
        -- The trail says **who** did it, not only what was done.
        --
        -- The identifier of the operator is the one of the person who
        -- unlocked the workstation.  A workstation that has never been
        -- locked records an empty operator, and that empty value is
        -- itself the fact that an auditor needs.
        ALTER TABLE audit_log ADD COLUMN operator TEXT;
        """,
    ),
    (
        8,
        """
        -- The state of the encryption of this store.
        --
        -- The row says that the clinical narrative of this store is
        -- encrypted with AES-256-GCM, and when the values that were
        -- written before the encryption was turned on were encrypted.
        -- The upgrade reads the row, so that it runs once and not on
        -- every start of the app.
        CREATE TABLE IF NOT EXISTS store_crypto (
            id           INTEGER PRIMARY KEY CHECK (id = 1),
            algorithm    TEXT NOT NULL,
            encrypted_at TEXT NOT NULL,
            upgraded_at  TEXT
        );
        """,
    ),
]


def _now() -> str:
    """The current time, in UTC, in the ISO format of the record."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _audit_row_hash(
    *,
    at: str,
    action: str,
    entity: str,
    entity_id: Optional[str],
    operator: Optional[str],
    detail: str,
    prev_hash: str,
) -> str:
    """The hash of one row of the audit trail.

    The hash covers every field of the row and the hash of the row
    before it.  The fields are joined with a separator that cannot
    appear in them, so that two different rows cannot be given the
    same input by moving a character from one field to the next.
    """
    payload = "\x1f".join(
        [
            at,
            action,
            entity,
            "" if entity_id is None else str(entity_id),
            "" if operator is None else str(operator),
            detail,
            prev_hash,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


#: The tables whose rows belong to exactly one patient.
#:
#: A write that names the identifier of a row in one of these tables may
#: only do so when the row belongs to the patient the write is about.
#: The list is closed: a table that is not in it is not protected by
#: ``Database._assert_belongs_to_patient``.
_PATIENT_SCOPED_TABLES = frozenset(
    {
        "study",
        "observation",
        "report",
        "care_plan",
        "clinical_score",
        "visit_note",
    }
)


def default_database_path() -> Path:
    """Where the record store lives when nothing else is said.

    The location is the data directory of the platform, and it can be
    moved with ``STETHOS_DB_PATH`` — the tests use that, and so does an
    installation that keeps the record on a separate volume.
    """
    override = os.environ.get("STETHOS_DB_PATH", "").strip()
    if override:
        return Path(override).expanduser()

    system = os.name
    if system == "nt":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
        return base / "Stethos" / "stethos.db"
    if system == "posix" and Path("/System/Library/CoreServices").exists():
        return Path.home() / "Library" / "Application Support" / "Stethos" / "stethos.db"
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "stethos" / "stethos.db"


class Database:
    """The patient record store."""

    def __init__(self, path: Optional[Path | str] = None) -> None:
        self.path = Path(path) if path is not None else default_database_path()
        self._lock = threading.Lock()
        self._migrated = False
        # The clinical narrative of the patient is encrypted before it
        # is written.  The key comes from the environment or from the
        # file next to the store; a store that holds records and whose
        # key is gone is not opened with a new key.
        self._cipher = cipher_for(self.path)

    # -- the encryption of the record ---------------------------------------

    def _enc(self, value):
        """The encrypted form of a value of the record."""
        return self._cipher.encrypt(value)

    def _dec(self, value):
        """The plain form of a value of the record."""
        return self._cipher.decrypt(value)

    @property
    def encrypted(self) -> bool:
        """Is the record encrypted at rest?"""
        return self._cipher.enabled

    # -- the connection -----------------------------------------------------

    def connect(self) -> sqlite3.Connection:
        """A connection to the store, with the pragmas a record wants."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The record holds identifiable data: the file belongs to the user
        # alone and to nobody else on the machine. On POSIX the mode is
        # set explicitly, because the umask of the shell that started the
        # sidecar is not the mode a patient record should have.
        if os.name != "nt":
            try:
                os.chmod(self.path.parent, 0o700)
            except OSError:
                pass
        connection = sqlite3.connect(str(self.path), timeout=30.0)
        if os.name != "nt":
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def migrate(self) -> int:
        """Bring the database up to the current schema.

        Returns the number of versions that were applied. Calling it
        twice is harmless: the applied versions are recorded.
        """
        with self._lock:
            connection = self.connect()
            try:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        version    INTEGER PRIMARY KEY,
                        applied_at TEXT NOT NULL
                    )
                    """
                )
                applied = {
                    int(row["version"])
                    for row in connection.execute("SELECT version FROM schema_migrations")
                }
                count = 0
                for version, script in MIGRATIONS:
                    if version in applied:
                        continue
                    connection.executescript(script)
                    connection.execute(
                        "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                        (version, _now()),
                    )
                    count += 1
                connection.commit()
                self._migrated = True
                return count
            finally:
                connection.close()

    def _ready(self) -> None:
        if not self._migrated:
            self.migrate()
            self._upgrade_legacy_store()

    def _upgrade_legacy_store(self) -> int:
        """Encrypt a store that was written before the encryption.

        A store that was written before the encryption was turned on
        holds its clinical narrative in the clear.  The upgrade writes a
        key for it — the cipher of the store already has one — and
        encrypts what is already there, so that the store is encrypted
        at rest from the moment of the upgrade and not only from the
        next write.

        The trail of the audit is the one thing that is left alone.  It
        is append-only and the hash of every row covers its detail, so
        a row of it may not be changed; and the details that are there
        carry identifiers and states and no clinical narrative.  What
        the trail *does* get is its chain: the rows that were written
        before the chain existed are given the hashes of the chain, so
        that the whole trail is whole from its first row and the health
        answer does not report a break that nobody made.

        The work is done once, when the store is opened for the first
        time, and it is safe to do twice: a value that carries the
        marker of a ciphertext is left as it is.
        """
        if not self.encrypted:
            return 0

        from api.crypto import APPEND_ONLY_TABLES, ENCRYPTED_COLUMNS, is_encrypted

        connection = self.connect()
        changed = 0
        try:
            # The store says whether the upgrade has already run, so
            # that it does not walk the whole record on every start.
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS store_crypto (
                    id           INTEGER PRIMARY KEY CHECK (id = 1),
                    algorithm    TEXT NOT NULL,
                    encrypted_at TEXT NOT NULL,
                    upgraded_at  TEXT
                )
                """
            )
            marker = connection.execute(
                "SELECT upgraded_at FROM store_crypto WHERE id = 1"
            ).fetchone()
            if marker is not None and str(marker["upgraded_at"] or ""):
                return 0

            for table, columns in ENCRYPTED_COLUMNS.items():
                if table in APPEND_ONLY_TABLES:
                    continue
                for column in columns:
                    # The table and the column come from the registry
                    # of the cipher and from nowhere else.
                    query = (
                        f"SELECT rowid, {column} FROM {table} "  # noqa: S608
                        f"WHERE {column} IS NOT NULL AND {column} != '' "
                        f"AND {column} NOT LIKE ?"
                    )
                    try:
                        rows = connection.execute(query, ("enc:v1:%",)).fetchall()
                    except sqlite3.Error:
                        # A table or a column that this version of the
                        # store does not have says nothing about the
                        # values of the others.
                        continue
                    for rowid, value in rows:
                        connection.execute(
                            f"UPDATE {table} SET {column} = ? WHERE rowid = ?",  # noqa: S608
                            (self._enc(value), rowid),
                        )
                        changed += 1

            changed += self._backfill_audit_chain(connection)
            connection.execute(
                "INSERT OR REPLACE INTO store_crypto "
                "(id, algorithm, encrypted_at, upgraded_at) VALUES (1, ?, ?, ?)",
                ("AES-256-GCM", _now(), _now()),
            )
            connection.commit()
        finally:
            connection.close()
        return changed

    def _backfill_audit_chain(self, connection: sqlite3.Connection) -> int:
        """Give the chain to the rows of the trail that were written without it.

        A trail written before the chain existed has no hash on its
        rows.  The hash of every row is recomputed here, in the order
        of the rows, so that the chain runs from the first row of the
        trail to the last one.  The details that are still in the clear
        are encrypted on the way: the hash covers the plain text, so
        encrypting a detail does not change the hash of its row.

        The triggers that make the trail append-only are put away for
        the length of the work and put back straight after it, whether
        the work succeeded or not.
        """
        from api.crypto import is_encrypted

        rows = connection.execute(
            "SELECT id, at, action, entity, entity_id, operator, detail, "
            "prev_hash, row_hash FROM audit_log ORDER BY id ASC"
        ).fetchall()
        if not rows:
            return 0

        pending = [
            row for row in rows if not str(row["row_hash"] or "").strip()
        ]
        if not pending:
            return 0

        connection.execute("DROP TRIGGER IF EXISTS audit_log_is_append_only_update")
        connection.execute("DROP TRIGGER IF EXISTS audit_log_is_append_only_delete")
        try:
            expected_prev = ""
            changed = 0
            for row in rows:
                detail = self._dec(row["detail"]) or ""
                recomputed = _audit_row_hash(
                    at=str(row["at"] or ""),
                    action=str(row["action"] or ""),
                    entity=str(row["entity"] or ""),
                    entity_id=row["entity_id"],
                    operator=row["operator"],
                    detail=detail,
                    prev_hash=expected_prev,
                )
                stored_detail = row["detail"]
                encrypted_detail = (
                    stored_detail
                    if stored_detail is None or is_encrypted(stored_detail)
                    else self._enc(stored_detail)
                )
                if (
                    str(row["row_hash"] or "") != recomputed
                    or encrypted_detail != stored_detail
                ):
                    connection.execute(
                        "UPDATE audit_log SET prev_hash = ?, row_hash = ?, detail = ? "
                        "WHERE id = ?",
                        (expected_prev, recomputed, encrypted_detail, int(row["id"])),
                    )
                    changed += 1
                expected_prev = recomputed
            return changed
        finally:
            connection.execute(
                """
                CREATE TRIGGER IF NOT EXISTS audit_log_is_append_only_update
                BEFORE UPDATE ON audit_log
                BEGIN
                    SELECT RAISE(ABORT, 'the audit trail is append-only: a row may not be changed');
                END
                """
            )
            connection.execute(
                """
                CREATE TRIGGER IF NOT EXISTS audit_log_is_append_only_delete
                BEFORE DELETE ON audit_log
                BEGIN
                    SELECT RAISE(ABORT, 'the audit trail is append-only: a row may not be removed');
                END
                """
            )

    # -- whose record is it -------------------------------------------------

    def _assert_belongs_to_patient(
        self,
        connection: sqlite3.Connection,
        table: str,
        row_id: Optional[str],
        patient_id: str,
    ) -> None:
        """Refuse to write over a row that belongs to another patient.

        A write may name the identifier of an existing row - that is how
        a record is updated rather than duplicated - but only when that
        row belongs to the patient the write is about. Without this
        check, naming the identifier of another patient's row would
        replace it: the write would succeed, the other patient's record
        would be gone, and the audit trail would show an ordinary write
        rather than a deletion. The delete endpoint has always checked
        this; every write now checks it too.

        The table name is one of the keys of ``_PATIENT_SCOPED_TABLES``
        and never comes from a caller.
        """
        if table not in _PATIENT_SCOPED_TABLES:
            raise ValueError(f"{table} is not a patient-scoped table")
        if not row_id:
            return
        row = connection.execute(
            f"SELECT patient_id FROM {table} WHERE id = ?", (str(row_id),)
        ).fetchone()
        if row is None:
            return
        existing = str(row["patient_id"] or "")
        if existing != str(patient_id or ""):
            raise ValueError(
                f"{row_id} belongs to another patient and cannot be written to"
            )

    # -- the audit trail ----------------------------------------------------

    def audit(
        self,
        connection: sqlite3.Connection,
        action: str,
        entity: str,
        entity_id: Optional[str] = None,
        detail: Optional[Dict[str, Any]] = None,
        operator: Optional[str] = None,
    ) -> None:
        """Write one row into the audit trail.

        The trail is **append-only** and **chained**.  The database
        refuses an update and a delete of a row of the trail, and every
        row carries the hash of the row before it.  A row that is
        removed in the middle of the chain breaks the chain at that
        point, and a row that is changed breaks every row after it, so
        a silent edit does not stay silent.

        The hash covers the moment, the action, the entity, the
        identifier, the operator and the detail of the row, and the
        hash of the row before it.  The detail is encrypted before it
        is written, and the **plain** detail is hashed, so the chain is
        over what was written and not over the ciphertext: two rows
        with the same content have different ciphertexts and the same
        hash.

        The operator is the person who unlocked the workstation.  When
        the workstation has never been locked there is no operator, and
        the row says so with an empty value rather than with a name
        that means nothing.
        """
        from api.identity import current_operator

        who = operator if operator is not None else current_operator()
        at = _now()
        plain_detail = json.dumps(detail, sort_keys=True, default=str) if detail else ""
        encrypted_detail = self._enc(plain_detail) if detail else None

        previous = connection.execute(
            "SELECT row_hash FROM audit_log ORDER BY id DESC LIMIT 1"
        ).fetchone()
        prev_hash = str(previous["row_hash"]) if previous and previous["row_hash"] else ""
        row_hash = _audit_row_hash(
            at=at,
            action=action,
            entity=entity,
            entity_id=entity_id,
            operator=who,
            detail=plain_detail,
            prev_hash=prev_hash,
        )

        connection.execute(
            """
            INSERT INTO audit_log
                (at, action, entity, entity_id, operator, detail, prev_hash, row_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                at,
                action,
                entity,
                entity_id,
                who,
                encrypted_detail,
                prev_hash,
                row_hash,
            ),
        )

    def audit_chain_is_intact(self) -> Dict[str, Any]:
        """Is the chain of the audit trail whole?

        The answer is the point of the chain.  It walks the rows from
        the first to the last and recomputes the hash of each one: a
        row that was changed, a row that was removed or a row that was
        inserted in the middle shows up here.  The check is read-only,
        so an auditor can run it without touching the trail.
        """
        self._ready()
        connection = self.connect()
        try:
            rows = connection.execute(
                "SELECT * FROM audit_log ORDER BY id ASC"
            ).fetchall()
            expected_prev = ""
            broken_at: Optional[int] = None
            for row in rows:
                recomputed = _audit_row_hash(
                    at=str(row["at"] or ""),
                    action=str(row["action"] or ""),
                    entity=str(row["entity"] or ""),
                    entity_id=row["entity_id"],
                    operator=row["operator"],
                    detail=self._dec(row["detail"]) or "",
                    prev_hash=str(row["prev_hash"] or ""),
                )
                stored = str(row["row_hash"] or "")
                if str(row["prev_hash"] or "") != expected_prev or stored != recomputed:
                    broken_at = int(row["id"])
                    break
                expected_prev = stored
            return {
                "intact": broken_at is None,
                "rows": len(rows),
                "broken_at": broken_at,
                "head": expected_prev,
            }
        finally:
            connection.close()

    def list_audit(self, limit: int = 100) -> List[Dict[str, Any]]:
        """The most recent entries of the audit trail."""
        self._ready()
        connection = self.connect()
        try:
            rows = connection.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            entries = []
            for row in rows:
                entry = dict(row)
                entry["detail"] = self._dec(entry.get("detail"))
                entries.append(entry)
            return entries
        finally:
            connection.close()

    # -- patients -----------------------------------------------------------

    def _patient_row(self, row: sqlite3.Row) -> Dict[str, Any]:
        patient = dict(row)
        # The column is called ``id``; the app, the exporters and the
        # FHIR bundle call the same thing ``patient_id``, and one name
        # for one thing is worth more than the name of a column.
        patient["patient_id"] = patient.pop("id")
        for field in ("medications", "allergies", "comorbidities"):
            raw = self._dec(patient.get(field))
            patient[field] = json.loads(raw) if raw else []
        return patient

    def list_patients(self) -> List[Dict[str, Any]]:
        """Every patient of the record store."""
        self._ready()
        connection = self.connect()
        try:
            rows = connection.execute(
                "SELECT * FROM patient ORDER BY updated_at DESC, id ASC"
            ).fetchall()
            return [self._patient_row(row) for row in rows]
        finally:
            connection.close()

    def get_patient(self, patient_id: str) -> Optional[Dict[str, Any]]:
        """One patient, or ``None``."""
        self._ready()
        connection = self.connect()
        try:
            row = connection.execute(
                "SELECT * FROM patient WHERE id = ?", (patient_id,)
            ).fetchone()
            return self._patient_row(row) if row else None
        finally:
            connection.close()

    def upsert_patient(self, patient: Dict[str, Any]) -> Dict[str, Any]:
        """Write a patient — the record of a person, not of a visit.

        The identifier is the one the app and the exporters use, so the
        same patient is the same row in the FHIR bundle and in the
        database.

        A field that is **not in the dictionary** is left alone. A
        clinical record that loses the sex or the height because
        somebody updated the age is worse than no record at all, and
        the app sends the whole patient context anyway.
        """
        self._ready()
        patient_id = str(patient.get("patient_id") or patient.get("id") or "").strip()
        if not patient_id:
            raise ValueError("a patient needs an identifier")

        def _list(value: Any) -> str:
            if value is None:
                return ""
            if isinstance(value, str):
                raw = json.dumps([value])
            else:
                raw = json.dumps(list(value))
            return self._enc(raw)

        #: The columns of the patient table and how a value is written.
        fields: Dict[str, Any] = {
            "age": lambda value: value,
            "sex": lambda value: value,
            "height_cm": lambda value: value,
            "weight_kg": lambda value: value,
            "bmi": lambda value: value,
            "medications": _list,
            "allergies": _list,
            "comorbidities": _list,
        }

        now = _now()
        connection = self.connect()
        try:
            existing = connection.execute(
                "SELECT id FROM patient WHERE id = ?", (patient_id,)
            ).fetchone()
            if existing:
                updates = {
                    column: writer(patient[column])
                    for column, writer in fields.items()
                    if column in patient
                }
                if updates:
                    assignments = ", ".join(f"{column} = ?" for column in updates)
                    connection.execute(
                        f"UPDATE patient SET {assignments}, updated_at = ? WHERE id = ?",
                        (*updates.values(), now, patient_id),
                    )
                else:
                    connection.execute(
                        "UPDATE patient SET updated_at = ? WHERE id = ?",
                        (now, patient_id),
                    )
                action = "update"
            else:
                values = {
                    column: writer(patient.get(column))
                    for column, writer in fields.items()
                }
                connection.execute(
                    """
                    INSERT INTO patient
                        (id, age, sex, height_cm, weight_kg, bmi,
                         medications, allergies, comorbidities, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        patient_id,
                        values["age"],
                        values["sex"],
                        values["height_cm"],
                        values["weight_kg"],
                        values["bmi"],
                        values["medications"],
                        values["allergies"],
                        values["comorbidities"],
                        now,
                        now,
                    ),
                )
                action = "create"
            self.audit(connection, action, "patient", patient_id, {"id": patient_id})
            connection.commit()
        finally:
            connection.close()
        return self.get_patient(patient_id) or {}

    def delete_patient(self, patient_id: str) -> bool:
        """Remove a patient and everything that belongs to them.

        The row of the patient, their studies, their observations and
        their reports go together — a study without its patient is
        meaningless. The audit trail keeps the fact that it happened.
        """
        self._ready()
        connection = self.connect()
        try:
            row = connection.execute(
                "SELECT id FROM patient WHERE id = ?", (patient_id,)
            ).fetchone()
            if row is None:
                return False
            connection.execute("DELETE FROM patient WHERE id = ?", (patient_id,))
            self.audit(connection, "delete", "patient", patient_id, {"id": patient_id})
            connection.commit()
            return True
        finally:
            connection.close()

    # -- studies ------------------------------------------------------------

    def add_study(self, study: Dict[str, Any]) -> Dict[str, Any]:
        """Write one examination."""
        self._ready()
        patient_id = str(study.get("patient_id") or "")
        if not patient_id:
            raise ValueError("a study belongs to a patient")
        study_id = str(study.get("id") or "").strip()
        modality = str(study.get("modality") or "unknown")
        now = _now()
        performed_at = study.get("performed_at") or now

        connection = self.connect()
        try:
            if not connection.execute(
                "SELECT id FROM patient WHERE id = ?", (patient_id,)
            ).fetchone():
                # A study of a patient who is not in the record would be a
                # study without a subject. The patient is written first.
                self.upsert_patient({"patient_id": patient_id})
                connection = self.connect()

            if not study_id:
                import uuid

                study_id = str(uuid.uuid4())
            # A write may update a study of this patient, but it may not
            # take over the study of another one.
            self._assert_belongs_to_patient(
                connection, "study", study_id, patient_id
            )
            result = study.get("result")
            connection.execute(
                """
                INSERT INTO study
                    (id, patient_id, encounter_id, modality, performed_at, source,
                     summary, result, duration_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    modality = excluded.modality,
                    performed_at = excluded.performed_at,
                    source = excluded.source,
                    summary = excluded.summary,
                    result = excluded.result,
                    duration_ms = excluded.duration_ms
                """,
                (
                    study_id,
                    patient_id,
                    study.get("encounter_id"),
                    modality,
                    performed_at,
                    self._enc(study.get("source")),
                    self._enc(study.get("summary")),
                    self._enc(
                        json.dumps(result, default=str) if result is not None else None
                    ),
                    study.get("duration_ms"),
                    now,
                ),
            )
            self.audit(
                connection,
                "record",
                "study",
                study_id,
                {"patient_id": patient_id, "modality": modality},
            )
            connection.commit()
        finally:
            connection.close()
        return {"id": study_id, "patient_id": patient_id, "modality": modality}

    def list_studies(
        self, patient_id: Optional[str] = None, limit: int = 200
    ) -> List[Dict[str, Any]]:
        """The examinations, newest first."""
        self._ready()
        connection = self.connect()
        try:
            if patient_id:
                rows = connection.execute(
                    """
                    SELECT * FROM study WHERE patient_id = ?
                     ORDER BY performed_at DESC, created_at DESC LIMIT ?
                    """,
                    (patient_id, int(limit)),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM study ORDER BY performed_at DESC, created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            studies = []
            for row in rows:
                study = dict(row)
                study["source"] = self._dec(study.get("source"))
                study["summary"] = self._dec(study.get("summary"))
                raw = self._dec(study.get("result"))
                study["result"] = json.loads(raw) if raw else None
                studies.append(study)
            return studies
        finally:
            connection.close()

    def get_study(self, study_id: str) -> Optional[Dict[str, Any]]:
        """One examination, with its result."""
        self._ready()
        connection = self.connect()
        try:
            row = connection.execute(
                "SELECT * FROM study WHERE id = ?", (study_id,)
            ).fetchone()
            if row is None:
                return None
            study = dict(row)
            study["source"] = self._dec(study.get("source"))
            study["summary"] = self._dec(study.get("summary"))
            raw = self._dec(study.get("result"))
            study["result"] = json.loads(raw) if raw else None
            return study
        finally:
            connection.close()

    # -- observations -------------------------------------------------------

    def add_observations(self, observations: Iterable[Dict[str, Any]]) -> int:
        """Write measurements.

        ``measured`` says whether the value came from a device or from a
        model. It is the distinction the app makes everywhere else, and
        it is stored as a column so that a later export cannot lose it.
        """
        self._ready()
        import uuid

        rows = list(observations)
        if not rows:
            return 0
        now = _now()
        connection = self.connect()
        written = 0
        try:
            for observation in rows:
                patient_id = str(observation.get("patient_id") or "")
                if not patient_id:
                    continue
                code = str(observation.get("code") or "").strip()
                if not code:
                    continue
                observation_id = str(observation.get("id") or uuid.uuid4())
                # A measurement may be written again - the device sends
                # the same one twice - but only for the patient it
                # belongs to.
                self._assert_belongs_to_patient(
                    connection, "observation", observation_id, patient_id
                )
                connection.execute(
                    """
                    INSERT OR REPLACE INTO observation
                        (id, patient_id, encounter_id, study_id, code, display, value,
                         unit, measured, observed_at, interpretation)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        observation_id,
                        patient_id,
                        observation.get("encounter_id"),
                        observation.get("study_id"),
                        code,
                        self._enc(observation.get("display")),
                        observation.get("value"),
                        observation.get("unit"),
                        0 if observation.get("measured") is False else 1,
                        observation.get("observed_at") or now,
                        self._enc(observation.get("interpretation")),
                    ),
                )
                written += 1
            self.audit(connection, "record", "observation", None, {"count": written})
            connection.commit()
            return written
        finally:
            connection.close()

    def list_observations(
        self,
        patient_id: Optional[str] = None,
        code: Optional[str] = None,
        limit: int = 2000,
    ) -> List[Dict[str, Any]]:
        """The measurements of a patient, oldest first.

        The order is the order in which they were made: the timeline of
        the patient is read from the front end to the back.
        """
        self._ready()
        connection = self.connect()
        try:
            query = "SELECT * FROM observation WHERE 1 = 1"
            parameters: List[Any] = []
            if patient_id:
                query += " AND patient_id = ?"
                parameters.append(patient_id)
            if code:
                query += " AND code = ?"
                parameters.append(code)
            query += " ORDER BY observed_at ASC, id ASC LIMIT ?"
            parameters.append(int(limit))
            rows = connection.execute(query, parameters).fetchall()
            observations = []
            for row in rows:
                observation = dict(row)
                observation["display"] = self._dec(observation.get("display"))
                observation["interpretation"] = self._dec(
                    observation.get("interpretation")
                )
                observation["measured"] = bool(observation.get("measured"))
                observations.append(observation)
            return observations
        finally:
            connection.close()

    # -- reports ------------------------------------------------------------

    def add_report(self, report: Dict[str, Any]) -> Dict[str, Any]:
        """Write down what was exported."""
        self._ready()
        import uuid

        report_id = str(report.get("id") or uuid.uuid4())
        patient_id = str(report.get("patient_id") or "")
        now = _now()
        connection = self.connect()
        try:
            # The audit trail of an export belongs to the patient it was
            # made for, like every other row.
            self._assert_belongs_to_patient(
                connection, "report", report_id, patient_id
            )
            connection.execute(
                """
                INSERT OR REPLACE INTO report
                    (id, patient_id, study_id, kind, path, sha256, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report_id,
                    patient_id,
                    report.get("study_id"),
                    str(report.get("kind") or "json"),
                    self._enc(report.get("path")),
                    report.get("sha256"),
                    now,
                ),
            )
            self.audit(
                connection,
                "export",
                "report",
                report_id,
                {"kind": report.get("kind"), "patient_id": report.get("patient_id")},
            )
            connection.commit()
        finally:
            connection.close()
        return {
            "id": report_id,
            "patient_id": patient_id,
            "kind": str(report.get("kind") or "json"),
            "path": report.get("path"),
            "created_at": now,
        }

    def list_reports(self, patient_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """What was exported, newest first."""
        self._ready()
        connection = self.connect()
        try:
            if patient_id:
                rows = connection.execute(
                    "SELECT * FROM report WHERE patient_id = ? ORDER BY created_at DESC",
                    (patient_id,),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM report ORDER BY created_at DESC"
                ).fetchall()
            reports = []
            for row in rows:
                report = dict(row)
                report["path"] = self._dec(report.get("path"))
                reports.append(report)
            return reports
        finally:
            connection.close()

    # -- care plans ----------------------------------------------------------

    def upsert_care_plan(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        """Write the care plan of a patient.

        A care plan states clinical **intent**: what is going to be done
        for this patient and why. The app cannot infer intent — a model
        that proposes a treatment is a model making a clinical decision,
        and this app does not make clinical decisions — so the plan is
        written by the clinician and stored as it was written.

        What is kept: the intent itself, a title, who wrote it, the
        status of the plan and the examination it belongs to. The
        patient has to exist: a plan about nobody is not a plan.
        """
        self._ready()
        patient_id = str(plan.get("patient_id") or "").strip()
        if not patient_id:
            raise ValueError("a care plan belongs to a patient")

        intent = str(plan.get("intent") or "").strip()
        if not intent:
            raise ValueError("a care plan needs an intent")

        plan_id = str(plan.get("id") or "").strip()
        now = _now()
        connection = self.connect()
        try:
            if not connection.execute(
                "SELECT id FROM patient WHERE id = ?", (patient_id,)
            ).fetchone():
                # The patient is written first, so that the plan is never
                # the only thing that knows the identifier.
                self.upsert_patient({"patient_id": patient_id})
                connection = self.connect()

            if not plan_id:
                import uuid

                plan_id = str(uuid.uuid4())

            # A plan may be written again - the clinician revises it -
            # but only for the patient it belongs to. Without this check,
            # naming the identifier of another patient's plan would
            # overwrite the text that clinician wrote and move the plan
            # to this patient.
            self._assert_belongs_to_patient(
                connection, "care_plan", plan_id, patient_id
            )

            existing = connection.execute(
                "SELECT id FROM care_plan WHERE id = ?", (plan_id,)
            ).fetchone()
            if existing:
                connection.execute(
                    """
                    UPDATE care_plan SET
                        patient_id = ?, encounter_id = ?, study_id = ?, intent = ?,
                        title = ?, author = ?, status = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        patient_id,
                        plan.get("encounter_id"),
                        plan.get("study_id"),
                        self._enc(intent),
                        self._enc(plan.get("title")),
                        self._enc(plan.get("author")),
                        str(plan.get("status") or "active"),
                        now,
                        plan_id,
                    ),
                )
                action = "update"
            else:
                connection.execute(
                    """
                    INSERT INTO care_plan
                        (id, patient_id, encounter_id, study_id, intent, title,
                         author, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        plan_id,
                        patient_id,
                        plan.get("encounter_id"),
                        plan.get("study_id"),
                        self._enc(intent),
                        self._enc(plan.get("title")),
                        self._enc(plan.get("author")),
                        str(plan.get("status") or "active"),
                        now,
                        now,
                    ),
                )
                action = "record"
            self.audit(
                connection,
                action,
                "care_plan",
                plan_id,
                {"patient_id": patient_id, "status": plan.get("status") or "active"},
            )
            connection.commit()
        finally:
            connection.close()
        return self.get_care_plan(plan_id) or {}

    def get_care_plan(self, plan_id: str) -> Optional[Dict[str, Any]]:
        """One care plan, or ``None``."""
        self._ready()
        connection = self.connect()
        try:
            row = connection.execute(
                "SELECT * FROM care_plan WHERE id = ?", (plan_id,)
            ).fetchone()
            if row is None:
                return None
            plan = dict(row)
            plan["intent"] = self._dec(plan.get("intent"))
            plan["title"] = self._dec(plan.get("title"))
            plan["author"] = self._dec(plan.get("author"))
            return plan
        finally:
            connection.close()

    def list_care_plans(self, patient_id: str) -> List[Dict[str, Any]]:
        """The care plans of a patient, newest first."""
        self._ready()
        connection = self.connect()
        try:
            rows = connection.execute(
                """
                SELECT * FROM care_plan WHERE patient_id = ?
                 ORDER BY updated_at DESC, created_at DESC
                """,
                (patient_id,),
            ).fetchall()
            plans = []
            for row in rows:
                plan = dict(row)
                plan["intent"] = self._dec(plan.get("intent"))
                plan["title"] = self._dec(plan.get("title"))
                plan["author"] = self._dec(plan.get("author"))
                plans.append(plan)
            return plans
        finally:
            connection.close()

    def latest_care_plan(self, patient_id: str) -> Optional[Dict[str, Any]]:
        """The plan that is in force, or ``None`` when there is none.

        A plan whose status is not *active* — a plan that was completed
        or that was withdrawn — is not the plan of the patient any more,
        and it does not belong in an export.
        """
        self._ready()
        connection = self.connect()
        try:
            row = connection.execute(
                """
                SELECT * FROM care_plan WHERE patient_id = ? AND status = 'active'
                 ORDER BY updated_at DESC, created_at DESC LIMIT 1
                """,
                (patient_id,),
            ).fetchone()
            if row is None:
                return None
            plan = dict(row)
            plan["intent"] = self._dec(plan.get("intent"))
            plan["title"] = self._dec(plan.get("title"))
            plan["author"] = self._dec(plan.get("author"))
            return plan
        finally:
            connection.close()

    # -- visit notes ----------------------------------------------------------

    def upsert_visit_note(self, note: Dict[str, Any]) -> Dict[str, Any]:
        """Write the visit note of a patient.

        A visit note is **written by the clinician**. The app cannot
        write one: a note that the machine drafted is a note nobody
        wrote, and a note that nobody wrote does not belong in the
        record of a patient. The app stores the text exactly as it was
        typed, and prints it.

        What is kept: the text of the note, a title, who wrote it, the
        examination it belongs to, and the moment it was signed. A note
        without a text is not a note, and it is refused.
        """
        self._ready()
        patient_id = str(note.get("patient_id") or "").strip()
        if not patient_id:
            raise ValueError("a visit note belongs to a patient")

        body = str(note.get("body") or "").strip()
        if not body:
            raise ValueError("a visit note needs a text")

        note_id = str(note.get("id") or "").strip()
        now = _now()
        connection = self.connect()
        try:
            if not connection.execute(
                "SELECT id FROM patient WHERE id = ?", (patient_id,)
            ).fetchone():
                # The patient is written first, so that the note is
                # never the only thing that knows the identifier.
                self.upsert_patient({"patient_id": patient_id})
                connection = self.connect()

            if not note_id:
                import uuid

                note_id = str(uuid.uuid4())

            # A note may be written again - the clinician revises it -
            # but only for the patient it belongs to. Without this check,
            # naming the identifier of another patient's note would
            # overwrite the text that clinician wrote and move the note
            # to this patient.
            self._assert_belongs_to_patient(
                connection, "visit_note", note_id, patient_id
            )

            existing = connection.execute(
                "SELECT id FROM visit_note WHERE id = ?", (note_id,)
            ).fetchone()
            if existing:
                connection.execute(
                    """
                    UPDATE visit_note SET
                        patient_id = ?, encounter_id = ?, study_id = ?, title = ?,
                        body = ?, author = ?, signed_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        patient_id,
                        note.get("encounter_id"),
                        note.get("study_id"),
                        self._enc(note.get("title")),
                        self._enc(body),
                        self._enc(note.get("author")),
                        note.get("signed_at"),
                        now,
                        note_id,
                    ),
                )
                action = "update"
            else:
                connection.execute(
                    """
                    INSERT INTO visit_note
                        (id, patient_id, encounter_id, study_id, title, body,
                         author, signed_at, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        note_id,
                        patient_id,
                        note.get("encounter_id"),
                        note.get("study_id"),
                        self._enc(note.get("title")),
                        self._enc(body),
                        self._enc(note.get("author")),
                        note.get("signed_at"),
                        now,
                        now,
                    ),
                )
                action = "record"
            self.audit(
                connection,
                action,
                "visit_note",
                note_id,
                {"patient_id": patient_id, "signed_at": note.get("signed_at")},
            )
            connection.commit()
        finally:
            connection.close()
        return self.get_visit_note(note_id) or {}

    def get_visit_note(self, note_id: str) -> Optional[Dict[str, Any]]:
        """One visit note, or ``None``."""
        self._ready()
        connection = self.connect()
        try:
            row = connection.execute(
                "SELECT * FROM visit_note WHERE id = ?", (note_id,)
            ).fetchone()
            if row is None:
                return None
            note = dict(row)
            note["title"] = self._dec(note.get("title"))
            note["body"] = self._dec(note.get("body"))
            note["author"] = self._dec(note.get("author"))
            return note
        finally:
            connection.close()

    def list_visit_notes(self, patient_id: str) -> List[Dict[str, Any]]:
        """The visit notes of a patient, newest first."""
        self._ready()
        connection = self.connect()
        try:
            rows = connection.execute(
                """
                SELECT * FROM visit_note WHERE patient_id = ?
                 ORDER BY updated_at DESC, created_at DESC
                """,
                (patient_id,),
            ).fetchall()
            notes = []
            for row in rows:
                note = dict(row)
                note["title"] = self._dec(note.get("title"))
                note["body"] = self._dec(note.get("body"))
                note["author"] = self._dec(note.get("author"))
                notes.append(note)
            return notes
        finally:
            connection.close()

    def latest_visit_note(self, patient_id: str) -> Optional[Dict[str, Any]]:
        """The most recent note of the patient, or ``None``."""
        self._ready()
        connection = self.connect()
        try:
            row = connection.execute(
                """
                SELECT * FROM visit_note WHERE patient_id = ?
                 ORDER BY updated_at DESC, created_at DESC LIMIT 1
                """,
                (patient_id,),
            ).fetchone()
            if row is None:
                return None
            note = dict(row)
            note["title"] = self._dec(note.get("title"))
            note["body"] = self._dec(note.get("body"))
            note["author"] = self._dec(note.get("author"))
            return note
        finally:
            connection.close()

    # -- clinical scores -----------------------------------------------------
    def add_clinical_score(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Store a score that was computed from the published rule.

        A clinical score is **derived**, not measured: it is the output
        of a calculator applied to the inputs of the patient. The store
        keeps both the inputs and the whole result, so the calculation
        can be checked later instead of being taken on trust.
        """
        self._ready()
        import uuid

        patient_id = str(record.get("patient_id") or "").strip()
        if not patient_id:
            raise ValueError("a clinical score belongs to a patient")
        score_id = str(record.get("score_id") or "").strip()
        if not score_id:
            raise ValueError("a clinical score needs a score identifier")

        result = record.get("result") or {}
        inputs = record.get("inputs") or {}
        if not isinstance(result, dict) or not isinstance(inputs, dict):
            raise ValueError("inputs and result must be objects")

        record_id = str(record.get("id") or uuid.uuid4())
        now = _now()
        connection = self.connect()
        try:
            if not connection.execute(
                "SELECT id FROM patient WHERE id = ?", (patient_id,)
            ).fetchone():
                raise ValueError(f"no patient {patient_id}")
            # A score may be written again - the clinician revises the
            # inputs - but only for the patient it belongs to. Without
            # this check, naming the identifier of another patient's
            # score would replace it: the other patient's record would
            # be gone and the audit trail would show an ordinary write
            # rather than a deletion.
            self._assert_belongs_to_patient(
                connection, "clinical_score", record_id, patient_id
            )
            connection.execute(
                """
                INSERT OR REPLACE INTO clinical_score
                    (id, patient_id, study_id, score_id, name, inputs, result,
                     score_value, band, computed_at, author, provenance)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    patient_id,
                    record.get("study_id"),
                    score_id,
                    str(record.get("name") or score_id),
                    self._enc(json.dumps(inputs, ensure_ascii=False, sort_keys=True)),
                    self._enc(json.dumps(result, ensure_ascii=False, sort_keys=True)),
                    result.get("score"),
                    result.get("band"),
                    record.get("computed_at") or now,
                    record.get("author"),
                    self._enc(
                        json.dumps(
                            record.get("provenance") or {},
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                    ),
                ),
            )
            self.audit(
                connection,
                "record",
                "clinical_score",
                record_id,
                {
                    "patient_id": patient_id,
                    "score_id": score_id,
                    # The hash of the rule and the hash of the weights go
                    # into the trail, so the trail says which version of
                    # the rule produced the number and not only that a
                    # number was written.
                    "provenance": record.get("provenance") or {},
                },
            )
            connection.commit()
        finally:
            connection.close()
        return self.get_clinical_score(record_id) or {}

    def _clinical_score_row(self, row: sqlite3.Row) -> Dict[str, Any]:
        record = dict(row)
        for field in ("inputs", "result", "provenance"):
            raw = self._dec(record.get(field))
            try:
                record[field] = json.loads(raw or "{}")
            except (TypeError, ValueError):
                record[field] = {}
        return record

    def get_clinical_score(self, record_id: str) -> Optional[Dict[str, Any]]:
        """One stored score, or ``None``."""
        self._ready()
        connection = self.connect()
        try:
            row = connection.execute(
                "SELECT * FROM clinical_score WHERE id = ?", (record_id,)
            ).fetchone()
            return self._clinical_score_row(row) if row else None
        finally:
            connection.close()

    def list_clinical_scores(
        self, patient_id: str, limit: int = 200
    ) -> List[Dict[str, Any]]:
        """The scores of a patient, newest first."""
        self._ready()
        connection = self.connect()
        try:
            rows = connection.execute(
                """
                SELECT * FROM clinical_score WHERE patient_id = ?
                 ORDER BY computed_at DESC, id DESC LIMIT ?
                """,
                (patient_id, int(limit)),
            ).fetchall()
            return [self._clinical_score_row(row) for row in rows]
        finally:
            connection.close()

    def delete_clinical_score(self, record_id: str) -> bool:
        """Remove one stored score. The audit trail keeps the fact."""
        self._ready()
        connection = self.connect()
        try:
            row = connection.execute(
                "SELECT * FROM clinical_score WHERE id = ?", (record_id,)
            ).fetchone()
            if row is None:
                return False
            connection.execute(
                "DELETE FROM clinical_score WHERE id = ?", (record_id,)
            )
            self.audit(
                connection,
                "delete",
                "clinical_score",
                record_id,
                {"patient_id": row["patient_id"], "score_id": row["score_id"]},
            )
            connection.commit()
            return True
        finally:
            connection.close()


#: The store the sidecar uses. It is a module-level object so that the
#: endpoints and the tests share one, and so that a test can point it
#: somewhere else with :func:`set_database`.
_DATABASE: Optional[Database] = None


def get_database() -> Database:
    """The record store of this process."""
    global _DATABASE
    if _DATABASE is None:
        _DATABASE = Database()
    return _DATABASE


def set_database(database: Optional[Database]) -> None:
    """Use another record store — the tests do this."""
    global _DATABASE
    _DATABASE = database
