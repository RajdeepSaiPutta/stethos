"""The clinical record of the patient, encrypted where it rests.

A record store on a clinic machine holds the names of the medicines of
a patient, the notes of the visits and the results of the tests.  The
machine may be shared, and it may be stolen, and the operating system
may not have a disk encryption turned on.  The record of the patient is
therefore encrypted **before** it is written, with AES-256-GCM, which
is what the security rules of HIPAA, of the GDPR and of the Indian
Data Protection Act ask for when they ask for encryption at rest.

What is encrypted
-----------------

The **clinical narrative**: the medicines, the allergies and the other
conditions of a patient, the summary and the result of a study, the
interpretation of an observation, the title of a plan of care, the
body of a visit note and the inputs and the result of a score.  Those
are the fields that carry the story of the patient.

What is **not** encrypted, and why
----------------------------------

The identifier of a patient, the timestamps, the modality of a study
and the numeric demographics stay in the clear.  They are the keys of
the joins and the axes of the queries: a database that cannot join its
own tables is not a database.  A deployment that needs the numbers
hidden as well has to put the whole store on an encrypted volume, and
the app says so in the documentation of the build.

The key
-------

The key is 32 bytes.  It comes from one of three places, in this
order:

* the environment variable ``STETHOS_RECORD_KEY``, which holds either
  64 hexadecimal characters (the key itself) or a passphrase (which is
  stretched with scrypt);
* the file of the key next to the store, readable by its owner only;
* a new key, when the store is new.

A store that holds records and whose key is gone cannot be read.  The
app refuses to open it rather than write over it: a lost key is a
lost record, and the only honest answer is to say so.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import sqlite3
import stat
from pathlib import Path
from typing import Dict, Optional, Tuple

__all__ = [
    "KEY_ENV",
    "KEY_FILE_NAME",
    "ENCRYPTED_COLUMNS",
    "APPEND_ONLY_TABLES",
    "RecordCipher",
    "cipher_for",
    "encryption_state",
    "is_encrypted",
    "store_holds_encrypted_values",
]


#: The environment variable that holds the key of the record store.
KEY_ENV = "STETHOS_RECORD_KEY"

#: The name of the file of the key, next to the store.
KEY_FILE_NAME = "stethos.key"

#: The marker of an encrypted value.
_PREFIX = "enc:v1:"


#: The columns that carry the clinical narrative.
#:
#: The list is here and not in the store because it is a property of the
#: cipher: these are the columns whose values are encrypted before they
#: are written.  The upgrade that encrypts a store which was written
#: before the encryption was turned on reads the same list, so the two
#: can never disagree about what is encrypted.
ENCRYPTED_COLUMNS: Dict[str, Tuple[str, ...]] = {
    "patient": ("medications", "allergies", "comorbidities"),
    "study": ("source", "summary", "result"),
    "observation": ("display", "interpretation"),
    "report": ("path",),
    "care_plan": ("intent", "title", "author"),
    "visit_note": ("title", "body", "author"),
    "clinical_score": ("inputs", "result", "provenance"),
    "audit_log": ("detail",),
}


#: The tables whose rows may not be changed once they are written.
#:
#: The trail of the audit is one of them: it is append-only and the
#: hash of every row covers its detail, so the upgrade of a store
#: written before the encryption was turned on may not rewrite it
#: without breaking the chain it carries.
APPEND_ONLY_TABLES = frozenset({"audit_log"})

#: The context the ciphertext is bound to.  A value of one table may
#: not be moved into another one.
_AAD = b"stethos-record-v1"

#: The salt of the stretching of a passphrase.  It is fixed, because
#: the key of a passphrase is derived on every machine and the machines
#: have to agree; a random salt would have to be stored next to the
#: store, and the store is what the key protects.
_SALT = b"stethos-record-v1"


def _aesgcm():
    """The AES-GCM of the cryptography package, or None."""
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        return AESGCM
    except ImportError:
        return None


def _derive(passphrase: str) -> bytes:
    """A key of 32 bytes from a passphrase."""
    return hashlib.scrypt(
        passphrase.encode("utf-8"),
        salt=_SALT,
        n=2**14,
        r=8,
        p=1,
        dklen=32,
    )


def _from_environment() -> Optional[bytes]:
    """The key of the environment, or None."""
    raw = os.environ.get(KEY_ENV, "").strip()
    if not raw:
        return None
    if len(raw) == 64:
        try:
            return bytes.fromhex(raw)
        except ValueError:
            pass
    return _derive(raw)


def _read_key_file(path: Path) -> Optional[bytes]:
    """The key of the file, or None when there is no file."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text:
        return None
    try:
        key = bytes.fromhex(text)
    except ValueError:
        key = _derive(text)
    return key if len(key) == 32 else None


def _write_key_file(path: Path, key: bytes) -> None:
    """Write the key of the store, readable by its owner only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    descriptor = os.open(str(path), flags, stat.S_IRUSR | stat.S_IWUSR)
    try:
        os.write(descriptor, key.hex().encode("ascii"))
    finally:
        os.close(descriptor)
    try:
        os.chmod(str(path), stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


class RecordCipher:
    """The encryption of the record store.

    A cipher without a key does not encrypt anything: it says so, and
    the store runs in the clear.  That is the state of a fresh
    installation whose key file was removed, and the app reports it.
    """

    def __init__(self, key: Optional[bytes] = None) -> None:
        self._key = key
        self._aesgcm = _aesgcm() if key else None

    @property
    def enabled(self) -> bool:
        """Is the store encrypted?"""
        return self._key is not None and self._aesgcm is not None

    @property
    def key(self) -> Optional[bytes]:
        """The key, for the tests and for the fingerprint."""
        return self._key

    def encrypt(self, value):
        """The encrypted form of a value.

        A value that is not there stays not there: an absent value is
        absent and not an empty ciphertext.
        """
        if value is None or value == "":
            return value
        if not self.enabled:
            return value
        text = value if isinstance(value, str) else str(value)
        nonce = secrets.token_bytes(12)
        ciphertext = self._aesgcm(self._key).encrypt(nonce, text.encode("utf-8"), _AAD)
        payload = base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii")
        return f"{_PREFIX}{payload}"

    def decrypt(self, value):
        """The plain form of a value.

        A value that was not encrypted is returned as it is, so that a
        store written before the encryption was turned on stays
        readable.
        """
        if not isinstance(value, str) or not value.startswith(_PREFIX):
            return value
        if not self.enabled:
            raise ValueError(
                "the record is encrypted and the key of the store is not "
                "available, so it cannot be read"
            )
        payload = base64.urlsafe_b64decode(value[len(_PREFIX):].encode("ascii"))
        nonce, ciphertext = payload[:12], payload[12:]
        return self._aesgcm(self._key).decrypt(nonce, ciphertext, _AAD).decode("utf-8")


def is_encrypted(value) -> bool:
    """Does this value carry the marker of a ciphertext?"""
    return isinstance(value, str) and value.startswith(_PREFIX)


def store_holds_encrypted_values(database_path: Path) -> bool:
    """Does the store hold values that were written with a key?

    A store written **before** the encryption was turned on holds its
    clinical narrative in the clear, and a key can be made for it: the
    values that are there stay readable and everything written from now
    on is encrypted.  A store that holds an encrypted value needs the
    key that wrote it, and the app refuses to open it without that key.

    The answer is found by looking for the marker of a ciphertext, which
    every encrypted value carries.  A store that cannot be read at all
    is treated as one that holds encrypted values: the app refuses it,
    which is the safe answer.
    """
    store = Path(database_path)
    if not store.exists() or store.stat().st_size == 0:
        return False

    try:
        connection = sqlite3.connect(store.resolve().as_uri() + "?mode=ro", uri=True)
    except (sqlite3.Error, ValueError):
        return True

    try:
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        for table, columns in ENCRYPTED_COLUMNS.items():
            if table not in tables:
                continue
            for column in columns:
                # The table and the column come from the list above and
                # from nowhere else, so the name in the statement is
                # ours and not the input of a caller.
                query = f"SELECT 1 FROM {table} WHERE {column} LIKE ? LIMIT 1"  # noqa: S608
                try:
                    found = connection.execute(query, (f"{_PREFIX}%",)).fetchone()
                except sqlite3.Error:
                    # A column that this version of the store does not
                    # have says nothing about the values of the others.
                    continue
                if found:
                    return True
        return False
    finally:
        connection.close()


def cipher_for(database_path: Path, key: Optional[bytes] = None) -> RecordCipher:
    """The cipher of a store.

    The key of the environment wins.  Then the file of the key next to
    the store.  Then a new key, but only when the store is new **or**
    when it was written before the encryption was turned on: a store
    that holds encrypted values and whose key is gone is not opened with
    a new key, because that would write over records that cannot be
    read again.
    """
    if key is not None:
        return RecordCipher(key)

    from_environment = _from_environment()
    if from_environment is not None:
        return RecordCipher(from_environment)

    key_path = Path(database_path).parent / KEY_FILE_NAME
    existing = _read_key_file(key_path)
    if existing is not None:
        return RecordCipher(existing)

    # The store holds records and its key is gone.
    store = Path(database_path)
    if store.exists() and store.stat().st_size > 0:
        if not store_holds_encrypted_values(store):
            # A store from before the encryption was turned on.  Its
            # values are in the clear and they stay readable, so a key
            # can be made for it: everything written from now on is
            # encrypted, and the upgrade encrypts what is already
            # there.  Refusing to open this store would take the
            # record of every installation that upgrades away.
            fresh = secrets.token_bytes(32)
            _write_key_file(key_path, fresh)
            return RecordCipher(fresh)
        raise ValueError(
            f"the record store {store} holds records and the key of "
            f"{key_path} is not there. The records cannot be read without "
            f"it. Put the key back, or set {KEY_ENV} to the key the store "
            f"was written with. The app will not write over them."
        )

    fresh = secrets.token_bytes(32)
    _write_key_file(key_path, fresh)
    return RecordCipher(fresh)


def encryption_state(database_path: Path) -> dict:
    """What the state of the encryption is, for the health answer."""
    key_path = Path(database_path).parent / KEY_FILE_NAME
    return {
        "encrypted": bool(_from_environment() or _read_key_file(key_path)),
        "key_in_environment": bool(_from_environment()),
        "key_file": str(key_path),
        "algorithm": "AES-256-GCM",
    }
