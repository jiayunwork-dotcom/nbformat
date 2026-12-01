"""Utilities for signing notebooks"""

# Copyright (c) IPython Development Team.
# Distributed under the terms of the Modified BSD License.
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import typing as t
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
from hmac import HMAC
from pathlib import Path

try:
    import sqlite3

    # Use adapters recommended by Python 3.12 stdlib docs.
    # https://docs.python.org/3.12/library/sqlite3.html#default-adapters-and-converters-deprecated
    def adapt_datetime_iso(val):
        """Adapt datetime.datetime to timezone-naive ISO 8601 date."""
        return val.isoformat()

    def convert_datetime(val):
        """Convert ISO 8601 datetime to datetime.datetime object."""
        return datetime.fromisoformat(val.decode())

    sqlite3.register_adapter(datetime, adapt_datetime_iso)
    sqlite3.register_converter("datetime", convert_datetime)
except ImportError:
    try:
        from pysqlite2 import dbapi2 as sqlite3  # type:ignore[no-redef]
    except ImportError:
        sqlite3 = None  # type:ignore[assignment]

from base64 import encodebytes

from jupyter_core.application import JupyterApp, base_flags
from traitlets import Any, Bool, Bytes, Callable, Enum, Instance, Integer, Unicode, default, observe
from traitlets.config import LoggingConfigurable, MultipleInstanceError

from . import NO_CONVERT, __version__, read, reads
from .validator import ValidationError as NotebookValidationError
from .validator import isvalid

algorithms_set = hashlib.algorithms_guaranteed
# The shake algorithms in are not compatible with hmac
# due to required length argument in digests
algorithms = [a for a in algorithms_set if not a.startswith("shake_")]


class SignatureStore:
    """Base class for a signature store."""

    def store_signature(self, digest, algorithm):
        """Implement in subclass to store a signature.

        Should not raise if the signature is already stored.
        """
        raise NotImplementedError

    def check_signature(self, digest, algorithm):
        """Implement in subclass to check if a signature is known.

        Return True for a known signature, False for unknown.
        """
        raise NotImplementedError

    def remove_signature(self, digest, algorithm):
        """Implement in subclass to delete a signature.

        Should not raise if the signature is not stored.
        """
        raise NotImplementedError

    def close(self):
        """Close any open connections this store may use.

        If the store maintains any open connections (e.g. to a database),
        they should be closed.
        """

    def store_scope_signatures(self, scope, prefix_digests, digest, algorithm):
        """Store a signed notebook version and its trusted prefixes for a scope.

        Parameters
        ----------
        scope : str
            The scope in which the version is signed.
        prefix_digests : list[str]
            One digest per code cell, covering the notebook up to and
            including that cell.
        digest : str
            The digest of the complete notebook.
        algorithm : str
            The hash algorithm used to compute the digests.

        Should not raise if the same version is already stored.
        """
        raise NotImplementedError

    def remove_scope_signature(self, scope, digests, algorithm):
        """Remove signed notebook versions (and their prefixes) from a scope.

        Every version whose digest is in ``digests`` is removed, together
        with its trusted prefixes. The removal must be atomic: a failure
        partway through leaves every version untouched. Digests that are
        not stored are ignored.
        """
        raise NotImplementedError

    def check_scope_signature(self, scope, digests, algorithm):
        """Return True if any of the complete-notebook digests is signed.

        All digests are matched against a single state of the store.
        """
        raise NotImplementedError

    def scope_prefix_digests(self, scope, prefix_digests, algorithm):
        """Return the subset of ``prefix_digests`` with a signed prefix match."""
        raise NotImplementedError


class MemorySignatureStore(SignatureStore):
    """Non-persistent storage of signatures in memory."""

    cache_size = 65535

    def __init__(self):
        """Initialize a memory signature store."""
        # We really only want an ordered set, but the stdlib has OrderedDict,
        # and it's easy to use a dict as a set.
        self.data = OrderedDict()

    def store_signature(self, digest, algorithm):
        """Store a signature."""
        key = (digest, algorithm)
        # Pop it so it goes to the end when we reinsert it
        self.data.pop(key, None)
        self.data[key] = None

        self._maybe_cull()

    def _maybe_cull(self):
        """If more than cache_size signatures are stored, delete the oldest 25%"""
        if len(self.data) < self.cache_size:
            return

        for _ in range(len(self.data) // 4):
            self.data.popitem(last=False)

    def check_signature(self, digest, algorithm):
        """Check a signature."""
        key = (digest, algorithm)
        if key in self.data:
            # Move it to the end (.move_to_end() method is new in Py3)
            del self.data[key]
            self.data[key] = None
            return True
        return False

    def remove_signature(self, digest, algorithm):
        """Remove a signature."""
        self.data.pop((digest, algorithm), None)


class SQLiteSignatureStore(SignatureStore, LoggingConfigurable):
    """Store signatures in an SQLite database."""

    # 64k entries ~ 12MB
    cache_size = Integer(
        65535,
        help="""The number of notebook signatures to cache.
        When the number of signatures exceeds this value,
        the oldest 25% of signatures will be culled.
        """,
    ).tag(config=True)

    def __init__(self, db_file, **kwargs):
        """Initialize a sql signature store."""
        super().__init__(**kwargs)
        self.db_file = db_file
        self.db = self._connect_db(db_file)

    def close(self):
        """Close the db."""
        if self.db is not None:
            self.db.close()

    @contextmanager
    def _immediate_transaction(self):
        """Open a serialized write transaction.

        ``BEGIN IMMEDIATE`` acquires the database write lock up front, so
        interleaved sign/unsign operations from several notary instances on
        the same database file can only be observed in some serial order.
        """
        if self.db is None:
            yield
            return
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except Exception:
            self.db.rollback()
            raise
        else:
            self.db.commit()

    def _connect_db(self, db_file):
        kwargs: dict[str, t.Any] = {
            "detect_types": sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
            # Wait for locks held by other notary instances instead of failing
            # immediately, so interleaved operations serialize cleanly.
            "timeout": 30,
        }
        db = None
        try:
            db = sqlite3.connect(db_file, **kwargs)
            db.execute("PRAGMA busy_timeout = 30000")
            self.init_db(db)
        except (sqlite3.DatabaseError, sqlite3.OperationalError):
            if db_file != ":memory:":
                old_db_location = db_file + ".bak"
                if db is not None:
                    db.close()
                self.log.warning(
                    (
                        "The signatures database cannot be opened; maybe it is corrupted or encrypted. "
                        "You may need to rerun your notebooks to ensure that they are trusted to run Javascript. "
                        "The old signatures database has been renamed to %s and a new one has been created."
                    ),
                    old_db_location,
                )
                try:
                    Path(db_file).rename(old_db_location)
                    db = sqlite3.connect(db_file, **kwargs)
                    db.execute("PRAGMA busy_timeout = 30000")
                    self.init_db(db)
                except (sqlite3.DatabaseError, sqlite3.OperationalError, OSError):
                    if db is not None:
                        db.close()
                    self.log.warning(
                        "Failed committing signatures database to disk. "
                        "You may need to move the database file to a non-networked file system, "
                        "using config option `NotebookNotary.db_file`. "
                        "Using in-memory signatures database for the remainder of this session."
                    )
                    self.db_file = ":memory:"
                    db = sqlite3.connect(":memory:", **kwargs)
                    db.execute("PRAGMA busy_timeout = 30000")
                    self.init_db(db)
            else:
                raise
        return db

    def init_db(self, db):
        """Initialize the db."""
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS nbsignatures
            (
                id integer PRIMARY KEY AUTOINCREMENT,
                algorithm text,
                signature text,
                path text,
                last_seen timestamp
            )"""
        )
        db.execute(
            """
            CREATE INDEX IF NOT EXISTS algosig ON nbsignatures(algorithm, signature)
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS nbscope_signatures
            (
                id integer PRIMARY KEY AUTOINCREMENT,
                scope text NOT NULL,
                algorithm text NOT NULL,
                signature text NOT NULL,
                last_seen timestamp,
                UNIQUE (scope, algorithm, signature)
            )"""
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS nbscope_prefixes
            (
                id integer PRIMARY KEY AUTOINCREMENT,
                signature_id integer NOT NULL,
                prefix_index integer NOT NULL,
                prefix_signature text NOT NULL,
                FOREIGN KEY(signature_id) REFERENCES nbscope_signatures(id) ON DELETE CASCADE
            )"""
        )
        db.execute(
            """
            CREATE INDEX IF NOT EXISTS scopeprefix
            ON nbscope_prefixes(prefix_signature)
            """
        )
        db.commit()

    def store_signature(self, digest, algorithm):
        """Store a signature in the db."""
        if self.db is None:
            return
        if not self.check_signature(digest, algorithm):
            self.db.execute(
                """
                INSERT INTO nbsignatures (algorithm, signature, last_seen)
                VALUES (?, ?, ?)
                """,
                (algorithm, digest, datetime.now(tz=timezone.utc)),
            )
        else:
            self.db.execute(
                """UPDATE nbsignatures SET last_seen = ? WHERE
                algorithm = ? AND
                signature = ?;
                """,
                (datetime.now(tz=timezone.utc), algorithm, digest),
            )
        self.db.commit()

        # Check size and cull old entries if necessary
        (n,) = self.db.execute("SELECT Count(*) FROM nbsignatures").fetchone()
        if n > self.cache_size:
            self.cull_db()

    def check_signature(self, digest, algorithm):
        """Check a signature against the db."""
        if self.db is None:
            return False
        r = self.db.execute(
            """SELECT id FROM nbsignatures WHERE
            algorithm = ? AND
            signature = ?;
            """,
            (algorithm, digest),
        ).fetchone()
        if r is None:
            return False
        self.db.execute(
            """UPDATE nbsignatures SET last_seen = ? WHERE
            algorithm = ? AND
            signature = ?;
            """,
            (datetime.now(tz=timezone.utc), algorithm, digest),
        )
        self.db.commit()
        return True

    def remove_signature(self, digest, algorithm):
        """Remove a signature from the db."""
        self.db.execute(
            """DELETE FROM nbsignatures WHERE
                algorithm = ? AND
                signature = ?;
            """,
            (algorithm, digest),
        )

        self.db.commit()

    def cull_db(self):
        """Cull oldest 25% of the trusted signatures when the size limit is reached"""
        self.db.execute(
            """DELETE FROM nbsignatures WHERE id IN (
            SELECT id FROM nbsignatures ORDER BY last_seen DESC LIMIT -1 OFFSET ?
        );
        """,
            (max(int(0.75 * self.cache_size), 1),),
        )

    def store_scope_signatures(self, scope, prefix_digests, digest, algorithm):
        """Store a scoped notebook version and its trusted prefixes.

        Re-signing an identical version is a no-op: at most one row per
        ``(scope, algorithm, signature)`` is ever stored.
        """
        if self.db is None:
            return
        with self._immediate_transaction():
            cur = self.db.execute(
                """
                INSERT OR IGNORE INTO nbscope_signatures
                    (scope, algorithm, signature, last_seen)
                VALUES (?, ?, ?, ?)
                """,
                (scope, algorithm, digest, datetime.now(tz=timezone.utc)),
            )
            if cur.rowcount == 0:
                # The same version is already stored in this scope; keep a
                # single record and do not duplicate its prefixes.
                return
            row = self.db.execute(
                """
                SELECT id FROM nbscope_signatures
                WHERE scope = ? AND algorithm = ? AND signature = ?
                """,
                (scope, algorithm, digest),
            ).fetchone()
            signature_id = row[0]
            self.db.executemany(
                """
                INSERT INTO nbscope_prefixes
                    (signature_id, prefix_index, prefix_signature)
                VALUES (?, ?, ?)
                """,
                [
                    (signature_id, index, prefix_digest)
                    for index, prefix_digest in enumerate(prefix_digests)
                ],
            )

    def remove_scope_signature(self, scope, digests, algorithm):
        """Remove scoped notebook versions and their prefixes.

        Every stored version whose digest is in ``digests`` is removed in a
        single serialized transaction, so a failure partway through removes
        nothing and concurrent notaries can only observe the state before
        or after the whole removal. Other signed versions, including
        versions that share trusted prefixes, are kept. Digests that are
        not stored are ignored.
        """
        if self.db is None:
            return
        # Accept a single digest (the previous call shape) or an iterable.
        if isinstance(digests, str):
            digests = [digests]
        digests = list(dict.fromkeys(digests))
        if not digests:
            return
        # The placeholders are generated ``?`` marks only; no user-provided
        # text ever enters the SQL string itself.
        placeholders = ",".join("?" for _ in digests)
        with self._immediate_transaction():
            rows = self.db.execute(
                f"""
                SELECT id FROM nbscope_signatures
                WHERE scope = ? AND algorithm = ? AND signature IN ({placeholders})
                """,  # noqa: S608
                (scope, algorithm, *digests),
            ).fetchall()
            if not rows:
                return
            signature_ids = [row[0] for row in rows]
            id_placeholders = ",".join("?" for _ in signature_ids)
            self.db.execute(
                f"DELETE FROM nbscope_prefixes WHERE signature_id IN ({id_placeholders})",  # noqa: S608
                signature_ids,
            )
            self.db.execute(
                f"DELETE FROM nbscope_signatures WHERE id IN ({id_placeholders})",  # noqa: S608
                signature_ids,
            )

    def check_scope_signature(self, scope, digests, algorithm):
        """Check whether any of the given notebook versions is signed in a scope.

        All digests are matched in a single query, so the answer always
        reflects one consistent state of the store.
        """
        if self.db is None:
            return False
        # Accept a single digest (the previous call shape) or an iterable.
        if isinstance(digests, str):
            digests = [digests]
        digests = list(dict.fromkeys(digests))
        if not digests:
            return False
        # The placeholders are generated ``?`` marks only; no user-provided
        # text ever enters the SQL string itself.
        placeholders = ",".join("?" for _ in digests)
        row = self.db.execute(
            f"""
            SELECT id FROM nbscope_signatures
            WHERE scope = ? AND algorithm = ? AND signature IN ({placeholders})
            LIMIT 1
            """,  # noqa: S608
            (scope, algorithm, *digests),
        ).fetchone()
        return row is not None

    def scope_prefix_digests(self, scope, prefix_digests, algorithm):
        """Return the given prefix digests that back a still-signed version.

        A prefix counts when at least one signed version in ``scope`` whose
        algorithm matches records it. Digests are returned in the order in
        which they were requested.
        """
        if self.db is None or not prefix_digests:
            return []
        # The placeholders are generated ``?`` marks only; no user-provided
        # text ever enters the SQL string itself.
        placeholders = ",".join("?" for _ in prefix_digests)
        query = f"""
            SELECT DISTINCT p.prefix_signature
            FROM nbscope_prefixes AS p
            JOIN nbscope_signatures AS s ON s.id = p.signature_id
            WHERE s.scope = ?
              AND s.algorithm = ?
              AND p.prefix_signature IN ({placeholders})
            """  # noqa: S608
        rows = self.db.execute(
            query,
            (scope, algorithm, *prefix_digests),
        ).fetchall()
        known = {row[0] for row in rows}
        return [digest for digest in prefix_digests if digest in known]


def yield_everything(obj):
    """Yield every item in a container as bytes

    Allows any JSONable object to be passed to an HMAC digester
    without having to serialize the whole thing.
    """
    if isinstance(obj, dict):
        for key in sorted(obj):
            value = obj[key]
            assert isinstance(key, str)
            yield key.encode()
            yield from yield_everything(value)
    elif isinstance(obj, (list, tuple)):
        for element in obj:
            yield from yield_everything(element)
    elif isinstance(obj, str):
        yield obj.encode("utf8")
    else:
        yield str(obj).encode("utf8")


def yield_code_cells(nb):
    """Iterator that yields all cells in a notebook

    nbformat version independent
    """
    if nb.nbformat >= 4:
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                yield cell
    elif nb.nbformat == 3:
        for ws in nb["worksheets"]:
            for cell in ws["cells"]:
                if cell["cell_type"] == "code":
                    yield cell


@contextmanager
def signature_removed(nb):
    """Context manager for operating on a notebook with its signature removed

    Used for excluding the previous signature when computing a notebook's signature.
    """
    save_signature = nb["metadata"].pop("signature", None)
    try:
        yield
    finally:
        if save_signature is not None:
            nb["metadata"]["signature"] = save_signature


# Notebook metadata fields that never participate in scoped signature matching.
_SCOPE_IGNORED_METADATA = ("signature", "orig_nbformat", "orig_nbformat_minor")

# nbformat v4.5 cell identifiers are non-empty strings of at most 64
# characters from ``[a-zA-Z0-9-_]`` (see nbformat.v4.5.schema.json).
_CELL_ID_PATTERN = re.compile(r"^[a-zA-Z0-9-_]{1,64}$")

# Mimetypes whose data is a JSON value rather than a multiline string:
# ``application/json`` and every ``application/*+json`` type (see the
# mimebundle definition in nbformat.v4.5.schema.json).
_JSON_MIMETYPE_PATTERN = re.compile(r"^application/(.*\+)?json$")


def _is_json_mimetype(mimetype):
    """Whether data for ``mimetype`` is a JSON value, not a multiline string."""
    return isinstance(mimetype, str) and _JSON_MIMETYPE_PATTERN.fullmatch(mimetype) is not None


def _is_string_list(value):
    """Whether ``value`` is a multiline string stored as a list of lines."""
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _join_mimebundle(bundle):
    """Return a copy of a mimebundle with multiline string lists joined.

    A list of lines and the text it concatenates to are the same content.
    JSON mimetypes keep their original JSON value, which is never joined.
    Returns ``None`` when no value needed joining.
    """
    if not isinstance(bundle, dict):
        return None
    joined_bundle = None
    for mimetype, data in bundle.items():
        if _is_json_mimetype(mimetype):
            continue
        if _is_string_list(data):
            if joined_bundle is None:
                joined_bundle = dict(bundle)
            joined_bundle[mimetype] = "".join(data)
    return joined_bundle


def _join_attachments(attachments):
    """Return a copy of an attachments mapping with joined MIME data.

    Returns ``None`` when no attachment needed joining.
    """
    if not isinstance(attachments, dict):
        return None
    joined_attachments = None
    for name, bundle in attachments.items():
        joined_bundle = _join_mimebundle(bundle)
        if joined_bundle is not None:
            if joined_attachments is None:
                joined_attachments = dict(attachments)
            joined_attachments[name] = joined_bundle
    return joined_attachments


def _join_outputs(outputs):
    """Return a copy of an output list with multiline string lists joined.

    Only stream ``text`` and ``display_data``/``execute_result`` MIME data
    are affected; everything else (including error tracebacks, which are
    genuine lists) is left alone. Returns ``None`` when no output needed
    joining.
    """
    if not isinstance(outputs, list):
        return None
    joined_outputs = None
    for index, output in enumerate(outputs):
        if not isinstance(output, dict):
            continue
        output_type = output.get("output_type")
        joined_output = None
        if output_type == "stream":
            text = output.get("text")
            if _is_string_list(text):
                joined_output = dict(output)
                joined_output["text"] = "".join(text)
        elif output_type in ("display_data", "execute_result"):
            joined_data = _join_mimebundle(output.get("data"))
            if joined_data is not None:
                joined_output = dict(output)
                joined_output["data"] = joined_data
        if joined_output is not None:
            if joined_outputs is None:
                joined_outputs = list(outputs)
            joined_outputs[index] = joined_output
    return joined_outputs


def _join_cell_multiline(cell):
    """Return ``cell`` with multiline string lists replaced by joined text.

    A list of lines and the text it concatenates to are the same content:
    the cell ``source``, stream output ``text``, attachments and non-JSON
    MIME data of ``display_data``/``execute_result`` outputs are compared
    after joining. JSON MIME types keep their original JSON value.

    The cell is never mutated: the original object is returned when no
    joining is needed, otherwise a copy holding the joined values (with
    untouched substructures shared).
    """
    joined_cell = None
    source = cell.get("source")
    if _is_string_list(source):
        joined_cell = dict(cell)
        joined_cell["source"] = "".join(source)
    joined_attachments = _join_attachments(cell.get("attachments"))
    if joined_attachments is not None:
        if joined_cell is None:
            joined_cell = dict(cell)
        joined_cell["attachments"] = joined_attachments
    joined_outputs = _join_outputs(cell.get("outputs"))
    if joined_outputs is not None:
        if joined_cell is None:
            joined_cell = dict(cell)
        joined_cell["outputs"] = joined_outputs
    return joined_cell if joined_cell is not None else cell


def _canonical_json(obj):
    """Serialize a JSON-compatible object to canonical bytes.

    Dictionary key order is ignored (keys are sorted), while values, types
    and the order of list elements are preserved.
    """
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _framed(value):
    """Length-prefix canonical bytes so concatenated fields stay unambiguous."""
    payload = value if isinstance(value, bytes) else _canonical_json(value)
    return len(payload).to_bytes(8, "big") + payload


def _serialize_cell(cell):
    """Canonical JSON form of one cell, ignoring ``cell.metadata.trusted``."""
    cell = dict(cell)
    metadata = cell.get("metadata")
    if isinstance(metadata, dict) and "trusted" in metadata:
        metadata = {key: value for key, value in metadata.items() if key != "trusted"}
        cell["metadata"] = metadata
    return _canonical_json(cell)


def _canonical_cell(cell):
    """Canonical form of one cell for scoped signing.

    Multiline string lists are joined first (see `_join_cell_multiline`):
    a list of lines and the text it concatenates to are the same content.
    ``cell.metadata.trusted`` is ignored.
    """
    return _serialize_cell(_join_cell_multiline(cell))


def _legacy_canonical_cell(cell):
    """Canonical form of one cell as recorded before multiline normalization.

    Multiline strings are serialized exactly as they appear in the
    notebook; lists of lines are not joined. Scoped signatures written
    before multiline normalization was introduced can only be verified
    against this form.
    """
    return _serialize_cell(cell)


def _canonical_scoped_notebook(nb):
    """Canonical top-level form of a notebook for scoped signing.

    Only the top-level fields other than ``cells`` are included, with the
    notebook-level ``signature``, ``orig_nbformat`` and
    ``orig_nbformat_minor`` metadata ignored. Cells are handled separately so
    each cell's content is canonicalized at most once per signing operation.
    """
    content = {key: value for key, value in nb.items() if key != "cells"}
    metadata = content.get("metadata")
    if isinstance(metadata, dict):
        content["metadata"] = {
            key: value for key, value in metadata.items() if key not in _SCOPE_IGNORED_METADATA
        }
    return _canonical_json(content)


def _validate_scoped_nb(nb):
    """Validate a notebook for the scoped trust API.

    Only nbformat 4.5 notebooks are accepted, and every cell must carry a
    valid, unique id. Invalid notebooks raise ``ValueError``; the notebook is
    never repaired.
    """
    if not isinstance(nb, dict) or nb.get("nbformat") != 4 or nb.get("nbformat_minor") != 5:
        msg = "Scoped notebook signatures are only supported for nbformat 4.5 notebooks."
        raise ValueError(msg)

    cells = nb.get("cells")
    if not isinstance(cells, list):
        msg = "Invalid 4.5 notebook: missing 'cells' list."
        raise ValueError(msg)

    seen_ids = set()
    for index, cell in enumerate(cells):
        if not isinstance(cell, dict):
            msg = f"Invalid 4.5 notebook: cell {index} is not an object."
            raise ValueError(msg)
        cell_id = cell.get("id")
        if not isinstance(cell_id, str) or not _CELL_ID_PATTERN.fullmatch(cell_id):
            msg = f"Invalid 4.5 notebook: cell {index} is missing a valid id."
            raise ValueError(msg)
        if cell_id in seen_ids:
            msg = f"Invalid 4.5 notebook: duplicate cell id {cell_id!r}."
            raise ValueError(msg)
        seen_ids.add(cell_id)

    try:
        valid = isvalid(nb, version=4, version_minor=5)
    except NotebookValidationError as exc:
        msg = f"Invalid 4.5 notebook: {exc.message}"
        raise ValueError(msg) from exc
    if not valid:
        msg = "Invalid 4.5 notebook: schema validation failed."
        raise ValueError(msg)


class ScopedDigests(t.NamedTuple):
    """Digests of a notebook for scoped trust, in both representations.

    ``prefix_digests`` and ``digest`` cover the normalized representation
    (multiline string lists joined) used for new signatures.
    ``legacy_prefix_digests`` and ``legacy_digest`` cover the notebook
    exactly as stored, matching scoped signatures written before multiline
    normalization was introduced.
    """

    prefix_digests: list[str]
    digest: str
    legacy_prefix_digests: list[str]
    legacy_digest: str


def _compute_scoped_digests(nb, secret, digestmod, scope):
    """Compute the full-notebook digest and one digest per code cell.

    Both representations are hashed in a single pass over the cells: the
    normalized representation (multiline string lists joined) and the
    legacy representation (content exactly as stored). The top-level
    content is hashed once, and each cell is canonicalized and fed to each
    HMAC chain exactly once, so prefix digests are produced incrementally
    without re-reading any cell content.
    """
    hmac = HMAC(secret, digestmod=digestmod)
    legacy_hmac = HMAC(secret, digestmod=digestmod)
    for chain in (hmac, legacy_hmac):
        chain.update(_framed(b"nbformat-scoped-v1"))
        chain.update(_framed(scope))
        chain.update(_framed(_canonical_scoped_notebook(nb)))

    prefix_digests = []
    legacy_prefix_digests = []
    for cell in nb["cells"]:
        joined_cell = _join_cell_multiline(cell)
        framed = _framed(_canonical_cell(joined_cell))
        hmac.update(framed)
        if joined_cell is cell:
            # No multiline lists: both representations are identical.
            legacy_hmac.update(framed)
        else:
            legacy_hmac.update(_framed(_legacy_canonical_cell(cell)))
        if cell["cell_type"] == "code":
            prefix_digests.append(hmac.copy().hexdigest())
            legacy_prefix_digests.append(legacy_hmac.copy().hexdigest())

    return ScopedDigests(
        prefix_digests=prefix_digests,
        digest=hmac.hexdigest(),
        legacy_prefix_digests=legacy_prefix_digests,
        legacy_digest=legacy_hmac.hexdigest(),
    )


class NotebookNotary(LoggingConfigurable):
    """A class for computing and verifying notebook signatures."""

    data_dir = Unicode(help="""The storage directory for notary secret and database.""").tag(
        config=True
    )

    @default("data_dir")
    def _data_dir_default(self):
        app = None
        try:
            if JupyterApp.initialized():
                app = JupyterApp.instance()
        except MultipleInstanceError:
            pass
        if app is None:
            # create an app, without the global instance
            app = JupyterApp()
            app.initialize(argv=[])
        return app.data_dir

    store_factory = Callable(
        help="""A callable returning the storage backend for notebook signatures.
         The default uses an SQLite database."""
    ).tag(config=True)

    @default("store_factory")
    def _store_factory_default(self):
        def factory():
            if sqlite3 is None:
                self.log.warning(  # type:ignore[unreachable]
                    "Missing SQLite3, all notebooks will be untrusted!"
                )
                return MemorySignatureStore()
            return SQLiteSignatureStore(self.db_file)

        return factory

    db_file = Unicode(
        help="""The sqlite file in which to store notebook signatures.
        By default, this will be in your Jupyter data directory.
        You can set it to ':memory:' to disable sqlite writing to the filesystem.
        """
    ).tag(config=True)

    @default("db_file")
    def _db_file_default(self):
        if not self.data_dir:
            return ":memory:"
        return str(Path(self.data_dir) / "nbsignatures.db")

    algorithm = Enum(
        algorithms,
        default_value="sha256",
        help="""The hashing algorithm used to sign notebooks.""",
    ).tag(config=True)

    @observe("algorithm")
    def _algorithm_changed(self, change):
        self.digestmod = getattr(hashlib, change["new"])

    digestmod = Any()

    @default("digestmod")
    def _digestmod_default(self):
        return getattr(hashlib, self.algorithm)

    secret_file = Unicode(help="""The file where the secret key is stored.""").tag(config=True)

    @default("secret_file")
    def _secret_file_default(self):
        if not self.data_dir:
            return ""
        return str(Path(self.data_dir) / "notebook_secret")

    secret = Bytes(help="""The secret key with which notebooks are signed.""").tag(config=True)

    @default("secret")
    def _secret_default(self):
        # note : this assumes an Application is running
        if Path(self.secret_file).exists():
            with Path(self.secret_file).open("rb") as f:
                return f.read()
        else:
            secret = encodebytes(os.urandom(1024))
            self._write_secret_file(secret)
            return secret

    def __init__(self, **kwargs):
        """Initialize the notary."""
        super().__init__(**kwargs)
        self.store = self.store_factory()

    def _write_secret_file(self, secret):
        """write my secret to my secret_file"""
        self.log.info("Writing notebook-signing key to %s", self.secret_file)
        with Path(self.secret_file).open("wb") as f:
            f.write(secret)
        try:
            Path(self.secret_file).chmod(0o600)
        except OSError:
            self.log.warning("Could not set permissions on %s", self.secret_file)
        return secret

    def compute_signature(self, nb):
        """Compute a notebook's signature

        by hashing the entire contents of the notebook via HMAC digest.
        """
        hmac = HMAC(self.secret, digestmod=self.digestmod)
        # don't include the previous hash in the content to hash
        with signature_removed(nb):
            # sign the whole thing
            for b in yield_everything(nb):
                hmac.update(b)

        return hmac.hexdigest()

    def check_signature(self, nb, scope=None):
        """Check a notebook's stored signature

        If a signature is stored in the notebook's metadata,
        a new signature is computed and compared with the stored value.

        Returns True if the signature is found and matches, False otherwise.

        The following conditions must all be met for a notebook to be trusted:
        - a signature is stored in the form 'scheme:hexdigest'
        - the stored scheme matches the requested scheme
        - the requested scheme is available from hashlib
        - the computed hash from notebook_signature matches the stored hash

        When ``scope`` is given, the notebook must be a valid nbformat 4.5
        notebook and the check is performed against the versions signed in
        that scope: the full notebook content must match a signed version.
        Multiline string lists and the text they concatenate to are the
        same content, so re-wrapping lines does not lose trust. Signatures
        written before this normalization are also accepted when they match
        the notebook exactly as stored.
        """
        if scope is not None:
            scope = self._validate_scope(scope)
            nb = self._prepare_scoped_nb(nb)
            digests = _compute_scoped_digests(nb, self.secret, self.digestmod, scope)
            return self.store.check_scope_signature(
                scope, [digests.digest, digests.legacy_digest], self.algorithm
            )

        if nb.nbformat < 3:
            return False
        signature = self.compute_signature(nb)
        return self.store.check_signature(signature, self.algorithm)

    def sign(self, nb, scope=None):
        """Sign a notebook, indicating that its output is trusted on this machine

        Stores hash algorithm and hmac digest in a local database of trusted
        notebooks.

        When ``scope`` is given, the notebook must be a valid nbformat 4.5
        notebook. The complete version and the digest of every code-cell
        prefix (the top-level content plus all cells up to and including that
        cell) are stored for the scope, so that unchanged prefixes remain
        trusted after later cells are edited. Multiline string lists are
        joined before hashing: a list of lines and the text it concatenates
        to sign the same version. Signing the same version again does not
        create a second record.
        """
        if scope is not None:
            scope = self._validate_scope(scope)
            nb = self._prepare_scoped_nb(nb)
            digests = _compute_scoped_digests(nb, self.secret, self.digestmod, scope)
            self.store.store_scope_signatures(
                scope, digests.prefix_digests, digests.digest, self.algorithm
            )
            return

        if nb.nbformat < 3:
            return
        signature = self.compute_signature(nb)
        self.store.store_signature(signature, self.algorithm)

    def unsign(self, nb, scope=None):
        """Ensure that a notebook is untrusted

        by removing its signature from the trusted database, if present.

        When ``scope`` is given, the signed version of this exact content is
        removed, together with any older signed version that this notebook
        still verifies against (one written before multiline string lists
        were joined for signing). Both are removed in a single transaction.
        Other signed versions in the scope, including versions that share
        trusted prefixes with this one, are left untouched, and prefixes
        they still support remain trusted. If no matching version exists
        the database is unchanged.
        """
        if scope is not None:
            scope = self._validate_scope(scope)
            nb = self._prepare_scoped_nb(nb)
            digests = _compute_scoped_digests(nb, self.secret, self.digestmod, scope)
            self.store.remove_scope_signature(
                scope, [digests.digest, digests.legacy_digest], self.algorithm
            )
            return

        signature = self.compute_signature(nb)
        self.store.remove_signature(signature, self.algorithm)

    def trusted_cell_ids(self, nb, *, scope):
        """Return the ids of the trusted code cells, in notebook order.

        A code cell is trusted within ``scope`` when some validly signed
        version in that scope has identical top-level (non-``cells``)
        content and identical cells from the beginning of the notebook up to
        and including that cell. Cells after an untrusted prefix can still be
        trusted if another signed version supports their prefix. Multiline
        string lists and the text they concatenate to are the same content;
        prefixes signed before this normalization are honored when they
        match the notebook exactly as stored. All evidence is looked up in
        a single query, so the result reflects one state of the store.

        Parameters
        ----------
        nb : NotebookNode
            A valid nbformat 4.5 notebook.
        scope : str
            Non-empty scope in which to look up signed versions.

        Returns
        -------
        list[str]
            The ``id`` of each trusted code cell, in the order in which the
            cells appear in the notebook.

        Raises
        ------
        ValueError
            If ``scope`` is not a non-empty string, the notebook is not a
            valid 4.5 notebook, a cell id is missing or duplicated, or the
            signature store cannot hold scoped signatures.
        """
        scope = self._validate_scope(scope)
        nb = self._prepare_scoped_nb(nb)
        return self._trusted_cell_ids(nb, scope)

    def _trusted_cell_ids(self, nb, scope, stored_nb=None):
        """Trusted code-cell ids, honoring every supported representation.

        A prefix counts when its digest is backed by a signed version in
        ``scope``, whether the signature was written with multiline string
        lists joined (new signatures), or matches the notebook exactly as
        stored (legacy signatures). ``stored_nb`` is the same notebook
        exactly as stored on disk, before the read pipeline joined its
        multiline strings; its legacy digests are additional evidence, so
        legacy signatures provable from the file as stored still count.
        All digests are looked up in a single query, so the result reflects
        one state of the store.
        """
        digests = _compute_scoped_digests(nb, self.secret, self.digestmod, scope)
        chains = [digests.prefix_digests, digests.legacy_prefix_digests]
        if stored_nb is not None:
            stored = _compute_scoped_digests(stored_nb, self.secret, self.digestmod, scope)
            chains.append(stored.legacy_prefix_digests)
        evidence = [digest for chain in chains for digest in chain]
        trusted_digests = set(self.store.scope_prefix_digests(scope, evidence, self.algorithm))
        code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
        return [
            cell["id"]
            for index, cell in enumerate(code_cells)
            if any(index < len(chain) and chain[index] in trusted_digests for chain in chains)
        ]

    @staticmethod
    def _validate_scope(scope):
        """Validate and normalize a scope argument."""
        if not isinstance(scope, str) or not scope:
            msg = "scope must be a non-empty string."
            raise ValueError(msg)
        return scope

    def _prepare_scoped_nb(self, nb):
        """Validate the notebook and the store for a scoped operation."""
        if not isinstance(self.store, SQLiteSignatureStore):
            msg = (
                "Scoped notebook signatures require an SQLite signature store; "
                "configure NotebookNotary with a SQLite db_file."
            )
            raise ValueError(msg)
        _validate_scoped_nb(nb)
        return nb

    def _mark_scoped_cells(self, nb, scope, stored_nb=None):
        """Reset ``metadata.trusted`` on all code cells from scoped trust.

        Trusted code cells are marked ``True`` and every other code cell
        ``False``; non-code cells are left alone. ``stored_nb`` is the same
        notebook exactly as stored on disk (before multiline strings were
        joined while reading); legacy signatures provable from that
        representation are honored as well.
        """
        scope = self._validate_scope(scope)
        nb = self._prepare_scoped_nb(nb)
        trusted_ids = set(self._trusted_cell_ids(nb, scope, stored_nb=stored_nb))
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            cell["metadata"]["trusted"] = cell["id"] in trusted_ids
        return nb

    def mark_cells(self, nb, trusted):
        """Mark cells as trusted if the notebook's signature can be verified

        Sets ``cell.metadata.trusted = True | False`` on all code cells,
        depending on the *trusted* parameter. This will typically be the return
        value from ``self.check_signature(nb)``.

        This function is the inverse of check_cells
        """
        if nb.nbformat < 3:
            return

        for cell in yield_code_cells(nb):
            cell["metadata"]["trusted"] = trusted

    def _check_cell(self, cell, nbformat_version):
        """Do we trust an individual cell?

        Return True if:

        - cell is explicitly trusted
        - cell has no potentially unsafe rich output

        If a cell has no output, or only simple print statements,
        it will always be trusted.
        """
        # explicitly trusted
        if cell["metadata"].pop("trusted", False):
            return True

        # explicitly safe output
        if nbformat_version >= 4:
            unsafe_output_types = ["execute_result", "display_data"]
            safe_keys = {"output_type", "execution_count", "metadata"}
        else:  # v3
            unsafe_output_types = ["pyout", "display_data"]
            safe_keys = {"output_type", "prompt_number", "metadata"}

        for output in cell["outputs"]:
            output_type = output["output_type"]
            if output_type in unsafe_output_types:
                # if there are any data keys not in the safe whitelist
                output_keys = set(output)
                if output_keys.difference(safe_keys):
                    return False

        return True

    def check_cells(self, nb):
        """Return whether all code cells are trusted.

        A cell is trusted if the 'trusted' field in its metadata is truthy, or
        if it has no potentially unsafe outputs.
        If there are no code cells, return True.

        This function is the inverse of mark_cells.
        """
        if nb.nbformat < 3:
            return False
        trusted = True
        for cell in yield_code_cells(nb):
            # only distrust a cell if it actually has some output to distrust
            if not self._check_cell(cell, nb.nbformat):
                trusted = False

        return trusted


trust_flags: dict[str, t.Any] = {
    "reset": (
        {"TrustNotebookApp": {"reset": True}},
        """Delete the trusted notebook cache.
        All previously signed notebooks will become untrusted.
        """,
    ),
}
trust_flags.update(base_flags)


class TrustNotebookApp(JupyterApp):
    """An application for handling notebook trust."""

    version = __version__
    description = """Sign one or more Jupyter notebooks with your key,
    to trust their dynamic (HTML, Javascript) output.

    Otherwise, you will have to re-execute the notebook to see output.
    """
    # This command line tool should use the same config file as the notebook

    @default("config_file_name")
    def _config_file_name_default(self):
        return "jupyter_notebook_config"

    examples = """
    jupyter trust mynotebook.ipynb and_this_one.ipynb
    """

    flags = trust_flags

    reset = Bool(
        False,
        help="""If True, delete the trusted signature cache.
        After reset, all previously signed notebooks will become untrusted.
        """,
    ).tag(config=True)

    notary = Instance(NotebookNotary)

    @default("notary")
    def _notary_default(self):
        return NotebookNotary(parent=self, data_dir=self.data_dir)

    def sign_notebook_file(self, notebook_path):
        """Sign a notebook from the filesystem"""
        if not Path(notebook_path).exists():
            self.log.error("Notebook missing: %s", notebook_path)
            self.exit(1)
        with Path(notebook_path).open(encoding="utf8") as f:
            nb = read(f, NO_CONVERT)
        self.sign_notebook(nb, notebook_path)

    def sign_notebook(self, nb, notebook_path="<stdin>"):
        """Sign a notebook that's been loaded"""
        if self.notary.check_signature(nb):
            print("Notebook already signed: %s" % notebook_path)  # noqa: T201
        else:
            print("Signing notebook: %s" % notebook_path)  # noqa: T201
            self.notary.sign(nb)

    def generate_new_key(self):
        """Generate a new notebook signature key"""
        print("Generating new notebook key: %s" % self.notary.secret_file)  # noqa: T201
        self.notary._write_secret_file(os.urandom(1024))

    def start(self):
        """Start the trust notebook app."""
        if self.reset:
            if Path(self.notary.db_file).exists():
                print("Removing trusted signature cache: %s" % self.notary.db_file)  # noqa: T201
                Path(self.notary.db_file).unlink()
            self.generate_new_key()
            return
        if not self.extra_args:
            self.log.debug("Reading notebook from stdin")
            nb_s = sys.stdin.read()
            assert isinstance(nb_s, str)
            nb = reads(nb_s, NO_CONVERT)
            self.sign_notebook(nb, "<stdin>")
        else:
            for notebook_path in self.extra_args:
                self.sign_notebook_file(notebook_path)


main = TrustNotebookApp.launch_instance

if __name__ == "__main__":
    main()
