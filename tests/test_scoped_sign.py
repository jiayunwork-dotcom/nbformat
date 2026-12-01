"""Tests for scoped notebook signing (per-project prefix trust)."""

# Copyright (c) IPython Development Team.
# Distributed under the terms of the Modified BSD License.
from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import threading
from hmac import HMAC
from pathlib import Path

import pytest

import nbformat
from nbformat import NO_CONVERT, read, reads, sign
from nbformat.v4.rwbase import rejoin_lines

FIXTURE_DIR = Path(__file__).parent

SCOPE = "my-project"
OTHER_SCOPE = "other-project"


def load_notebook(name):
    """Load a fixture as a NotebookNode without read-time normalization."""
    with (Path(__file__).parent / name).open(encoding="utf8") as f:
        return nbformat.from_dict(json.load(f))


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "scoped-signatures.db")


@pytest.fixture
def notary(db_path):
    notary = sign.NotebookNotary(db_file=db_path, secret=b"test-secret")
    yield notary
    notary.store.close()


@pytest.fixture
def notebook():
    return load_notebook("test4.5.ipynb")


@pytest.fixture
def code_cell_ids(notebook):
    return [cell.id for cell in notebook.cells if cell.cell_type == "code"]


class TestScopedValidation:
    @pytest.mark.parametrize("bad_scope", ["", 0, 1, b"scope", ["scope"]])
    def test_scope_must_be_nonempty_string(self, notary, notebook, bad_scope):
        with pytest.raises(ValueError):
            notary.sign(notebook, scope=bad_scope)
        with pytest.raises(ValueError):
            notary.unsign(notebook, scope=bad_scope)
        with pytest.raises(ValueError):
            notary.check_signature(notebook, scope=bad_scope)
        with pytest.raises(ValueError):
            notary.trusted_cell_ids(notebook, scope=bad_scope)

    def test_none_scope_keeps_legacy_unscoped_behavior(self, notary, notebook):
        # scope=None is the documented sentinel for the old, unscoped API
        notary.sign(notebook, scope=None)
        assert notary.check_signature(notebook, scope=None)
        notary.unsign(notebook, scope=None)
        assert not notary.check_signature(notebook, scope=None)

    @pytest.mark.parametrize(
        "fixture",
        [
            "v4_5_no_cell_id.ipynb",
            "invalid_cell_id.ipynb",
            "invalid_unique_cell_id.ipynb",
            "v4_5_invalid_metadata.ipynb",
        ],
    )
    def test_invalid_notebooks_are_rejected(self, notary, fixture):
        bad_nb = load_notebook(fixture)
        with pytest.raises(ValueError):
            notary.sign(bad_nb, scope=SCOPE)
        with pytest.raises(ValueError):
            notary.unsign(bad_nb, scope=SCOPE)
        with pytest.raises(ValueError):
            notary.check_signature(bad_nb, scope=SCOPE)
        with pytest.raises(ValueError):
            notary.trusted_cell_ids(bad_nb, scope=SCOPE)

    def test_other_nbformat_versions_are_rejected(self, notary):
        with (FIXTURE_DIR / "test3.ipynb").open(encoding="utf8") as f:
            nb3 = read(f, as_version=3)
        with pytest.raises(ValueError):
            notary.sign(nb3, scope=SCOPE)
        with pytest.raises(ValueError):
            notary.check_signature(nb3, scope=SCOPE)
        with pytest.raises(ValueError):
            notary.trusted_cell_ids(nb3, scope=SCOPE)

    def test_invalid_notebook_is_not_repaired(self, notary):
        bad_nb = load_notebook("v4_5_no_cell_id.ipynb")
        original = copy.deepcopy(bad_nb)
        with pytest.raises(ValueError):
            notary.sign(bad_nb, scope=SCOPE)
        assert bad_nb == original
        assert "id" not in bad_nb.cells[0]

    def test_memory_store_rejects_scope(self, notebook):
        notary = sign.NotebookNotary(
            db_file=":memory:",
            secret=b"test-secret",
            store_factory=sign.MemorySignatureStore,
        )
        with pytest.raises(ValueError):
            notary.sign(notebook, scope=SCOPE)
        with pytest.raises(ValueError):
            notary.unsign(notebook, scope=SCOPE)
        with pytest.raises(ValueError):
            notary.check_signature(notebook, scope=SCOPE)
        with pytest.raises(ValueError):
            notary.trusted_cell_ids(notebook, scope=SCOPE)
        # the legacy, unscoped API keeps working with the memory store
        notary.sign(notebook)
        assert notary.check_signature(notebook)


class TestScopedSigning:
    def test_sign_check_and_trusted_ids(self, notary, notebook, code_cell_ids):
        assert not notary.check_signature(notebook, scope=SCOPE)
        assert notary.trusted_cell_ids(notebook, scope=SCOPE) == []

        notary.sign(notebook, scope=SCOPE)

        assert notary.check_signature(notebook, scope=SCOPE)
        assert notary.trusted_cell_ids(notebook, scope=SCOPE) == code_cell_ids

    def test_scopes_are_isolated(self, notary, notebook, code_cell_ids):
        notary.sign(notebook, scope=SCOPE)
        assert notary.trusted_cell_ids(notebook, scope=OTHER_SCOPE) == []
        assert not notary.check_signature(notebook, scope=OTHER_SCOPE)
        assert notary.trusted_cell_ids(notebook, scope=SCOPE) == code_cell_ids

    def test_signing_twice_stores_one_version(self, notary, notebook, code_cell_ids):
        notary.sign(notebook, scope=SCOPE)
        notary.sign(notebook, scope=SCOPE)

        db = notary.store.db
        (n_versions,) = db.execute("SELECT COUNT(*) FROM nbscope_signatures").fetchone()
        (n_prefixes,) = db.execute("SELECT COUNT(*) FROM nbscope_prefixes").fetchone()
        assert n_versions == 1
        assert n_prefixes == len(code_cell_ids)

    def test_ignored_metadata_does_not_affect_trust(self, notary, notebook, code_cell_ids):
        notary.sign(notebook, scope=SCOPE)
        other = copy.deepcopy(notebook)
        other.metadata["signature"] = "scheme:deadbeef"
        other.metadata["orig_nbformat"] = 3
        other.metadata["orig_nbformat_minor"] = 0
        for cell in other.cells:
            if cell.cell_type == "code":
                cell.metadata["trusted"] = not cell.metadata.get("trusted", False)

        assert notary.check_signature(other, scope=SCOPE)
        assert notary.trusted_cell_ids(other, scope=SCOPE) == code_cell_ids

    def test_dict_key_order_is_ignored(self, notary, notebook):
        notary.sign(notebook, scope=SCOPE)
        reordered = nbformat.from_dict(json.loads(json.dumps(notebook, sort_keys=False)))
        # rebuild the same content with metadata keys inserted in reverse order
        reordered.metadata = nbformat.NotebookNode(list(reversed(list(notebook.metadata.items()))))
        assert list(reordered.metadata) != list(notebook.metadata)
        assert notary.check_signature(reordered, scope=SCOPE)

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda nb: nb.metadata.__setitem__("extra", True),
            lambda nb: nb.cells[3].__setitem__("source", ["changed"]),
            lambda nb: nb.cells[3].metadata.__setitem__("tags", ["x"]),
        ],
    )
    def test_content_changes_break_full_signature(self, notary, notebook, mutate):
        notary.sign(notebook, scope=SCOPE)
        changed = copy.deepcopy(notebook)
        mutate(changed)
        assert not notary.check_signature(changed, scope=SCOPE)

    def test_cell_list_order_matters(self, notary, notebook, code_cell_ids):
        notary.sign(notebook, scope=SCOPE)
        swapped = copy.deepcopy(notebook)
        # swap the last markdown cell with the last code cell; prefixes
        # computed before that point must remain trusted, the tail does not
        swapped.cells[-2], swapped.cells[-1] = swapped.cells[-1], swapped.cells[-2]
        assert not notary.check_signature(swapped, scope=SCOPE)
        assert notary.trusted_cell_ids(swapped, scope=SCOPE) == code_cell_ids[:-1]

    def test_outputs_are_part_of_the_content(self, notary, notebook, code_cell_ids):
        notary.sign(notebook, scope=SCOPE)
        changed = copy.deepcopy(notebook)
        last_code_cell = [c for c in changed.cells if c.cell_type == "code"][-1]
        last_code_cell.outputs = []

        # every prefix up to the edited cell stays trusted
        assert notary.trusted_cell_ids(changed, scope=SCOPE) == code_cell_ids[:-1]
        assert not notary.check_signature(changed, scope=SCOPE)


class TestPrefixTrust:
    def test_edited_tail_keeps_prefix_trust(self, notary, notebook, code_cell_ids):
        notary.sign(notebook, scope=SCOPE)
        edited = copy.deepcopy(notebook)
        edited.cells[-1].outputs = []

        assert notary.trusted_cell_ids(edited, scope=SCOPE) == code_cell_ids[:-1]

        # signing the edited version trusts the whole edited notebook
        notary.sign(edited, scope=SCOPE)
        assert notary.trusted_cell_ids(edited, scope=SCOPE) == code_cell_ids
        assert notary.check_signature(edited, scope=SCOPE)
        # the original version is still signed and trusted
        assert notary.check_signature(notebook, scope=SCOPE)
        assert notary.trusted_cell_ids(notebook, scope=SCOPE) == code_cell_ids

    def test_unsign_only_removes_matching_version(self, notary, notebook, code_cell_ids):
        notary.sign(notebook, scope=SCOPE)
        edited = copy.deepcopy(notebook)
        edited.cells[-1].outputs = []
        notary.sign(edited, scope=SCOPE)

        # unsigning an unsigned version changes nothing
        stranger = copy.deepcopy(notebook)
        stranger.metadata["extra"] = "never-signed"
        notary.unsign(stranger, scope=SCOPE)
        assert notary.check_signature(notebook, scope=SCOPE)
        assert notary.check_signature(edited, scope=SCOPE)

        notary.unsign(edited, scope=SCOPE)
        assert not notary.check_signature(edited, scope=SCOPE)
        # the original version survives and still supports the shared prefixes
        assert notary.check_signature(notebook, scope=SCOPE)
        assert notary.trusted_cell_ids(edited, scope=SCOPE) == code_cell_ids[:-1]

        notary.unsign(notebook, scope=SCOPE)
        assert notary.trusted_cell_ids(edited, scope=SCOPE) == []
        assert not notary.check_signature(notebook, scope=SCOPE)

    def test_unsign_without_signature_is_a_noop(self, notary, notebook):
        notary.unsign(notebook, scope=SCOPE)
        assert notary.trusted_cell_ids(notebook, scope=SCOPE) == []

    def test_trusted_ids_follow_notebook_order(self, notary, notebook):
        notary.sign(notebook, scope=SCOPE)
        ids = notary.trusted_cell_ids(notebook, scope=SCOPE)
        expected = [cell.id for cell in notebook.cells if cell.cell_type == "code"]
        assert ids == expected
        # only code cells are reported
        assert all(cell.cell_type == "code" for cell in notebook.cells if cell.id in ids)


class TestPersistenceAndConcurrency:
    def test_results_survive_reopen(self, db_path, notebook, code_cell_ids):
        first = sign.NotebookNotary(db_file=db_path, secret=b"test-secret")
        first.sign(notebook, scope=SCOPE)
        first.store.close()

        reopened = sign.NotebookNotary(db_file=db_path, secret=b"test-secret")
        assert reopened.check_signature(notebook, scope=SCOPE)
        assert reopened.trusted_cell_ids(notebook, scope=SCOPE) == code_cell_ids
        reopened.store.close()

    def test_interleaved_instances_share_state(self, db_path, notebook, code_cell_ids):
        first = sign.NotebookNotary(db_file=db_path, secret=b"test-secret")
        first.sign(notebook, scope=SCOPE)
        first.store.close()

        a = sign.NotebookNotary(db_file=db_path, secret=b"test-secret")
        b = sign.NotebookNotary(db_file=db_path, secret=b"test-secret")
        try:
            assert b.check_signature(notebook, scope=SCOPE)
            a.unsign(notebook, scope=SCOPE)
            assert not b.check_signature(notebook, scope=SCOPE)
            b.sign(notebook, scope=SCOPE)
            assert a.check_signature(notebook, scope=SCOPE)

            # repeated interleaved signing remains a single stored version
            a.sign(notebook, scope=SCOPE)
            b.sign(notebook, scope=SCOPE)
            (n,) = a.store.db.execute(
                "SELECT COUNT(*) FROM nbscope_signatures WHERE scope = ?",
                (SCOPE,),
            ).fetchone()
            assert n == 1
        finally:
            a.store.close()
            b.store.close()

    def test_database_holds_only_digests(self, db_path, notebook):
        notary = sign.NotebookNotary(db_file=db_path, secret=b"test-secret")
        notary.sign(notebook, scope=SCOPE)
        notary.store.close()
        raw = Path(db_path).read_bytes()
        assert b"hello" not in raw
        assert b"Lorem ipsum" not in raw

    def test_concurrent_interleaving_is_serializable(self, db_path, notebook):
        # Several notary instances (separate connections, as different
        # processes would have) interleave sign/unsign/check operations.
        # No operation may raise, and the final state must be explainable by
        # some serial ordering of those operations.
        errors: list[BaseException] = []

        def worker(worker_id):
            # Each thread opens its own connection, like a separate process.
            notary = sign.NotebookNotary(db_file=db_path, secret=b"test-secret")
            try:
                for round_index in range(10):
                    if round_index % 2 == 0:
                        notary.sign(notebook, scope=SCOPE)
                    else:
                        notary.unsign(notebook, scope=SCOPE)
                    # reads never see a corrupted or half-written record
                    notary.check_signature(notebook, scope=SCOPE)
                    notary.trusted_cell_ids(notebook, scope=SCOPE)
            except BaseException as exc:  # pragma: no cover - failure reporting
                errors.append(exc)
            finally:
                notary.store.close()

        threads = [threading.Thread(target=worker, args=(worker_id,)) for worker_id in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert not errors
        # Every sign was of the same version and every unsign of that same
        # version, so the table can hold at most one row for the scope.
        checker = sign.NotebookNotary(db_file=db_path, secret=b"test-secret")
        try:
            (n,) = checker.store.db.execute(
                "SELECT COUNT(*) FROM nbscope_signatures WHERE scope = ?",
                (SCOPE,),
            ).fetchone()
            assert n in (0, 1)
            final_signed = checker.check_signature(notebook, scope=SCOPE)
            assert n == (1 if final_signed else 0)
        finally:
            checker.store.close()


class TestSinglePassHashing:
    def test_each_cell_processed_once_per_call(self, notary, notebook, monkeypatch):
        import nbformat.sign as sign_module

        original = sign_module._canonical_cell
        counts = {"calls": 0}

        def counting(cell):
            counts["calls"] += 1
            return original(cell)

        monkeypatch.setattr(sign_module, "_canonical_cell", counting)
        n_cells = len(notebook.cells)

        counts["calls"] = 0
        notary.sign(notebook, scope=SCOPE)
        assert counts["calls"] == n_cells

        counts["calls"] = 0
        notary.check_signature(notebook, scope=SCOPE)
        assert counts["calls"] == n_cells

        counts["calls"] = 0
        notary.trusted_cell_ids(notebook, scope=SCOPE)
        assert counts["calls"] == n_cells

        counts["calls"] = 0
        notary.unsign(notebook, scope=SCOPE)
        assert counts["calls"] == n_cells


class TestReadIntegration:
    def _notary(self, tmp_path):
        return sign.NotebookNotary(db_file=str(tmp_path / "read.db"), secret=b"test-secret")

    def test_reads_resets_trusted_flags(self, tmp_path):
        notary = self._notary(tmp_path)
        text = (FIXTURE_DIR / "test4.5.ipynb").read_text(encoding="utf8")
        signed = reads(text, NO_CONVERT)
        notary.sign(signed, scope=SCOPE)

        nb = reads(text, NO_CONVERT, notary=notary, scope=SCOPE)
        for cell in nb.cells:
            if cell.cell_type == "code":
                assert cell.metadata.trusted is True
            else:
                assert "trusted" not in cell.metadata
        notary.store.close()

    def test_reads_marks_untrusted_after_edit(self, tmp_path):
        notary = self._notary(tmp_path)
        text = (FIXTURE_DIR / "test4.5.ipynb").read_text(encoding="utf8")
        signed = reads(text, NO_CONVERT)
        notary.sign(signed, scope=SCOPE)

        edited = copy.deepcopy(signed)
        edited.cells[-1].outputs = []
        text = nbformat.writes(edited, NO_CONVERT)

        nb = reads(text, NO_CONVERT, notary=notary, scope=SCOPE)
        code_cells = [cell for cell in nb.cells if cell.cell_type == "code"]
        assert all(cell.metadata.trusted is True for cell in code_cells[:-1])
        assert code_cells[-1].metadata.trusted is False
        notary.store.close()

    def test_read_filelike_and_path(self, tmp_path):
        notary = self._notary(tmp_path)
        with (FIXTURE_DIR / "test4.5.ipynb").open(encoding="utf8") as f:
            signed = read(f, NO_CONVERT)
        notary.sign(signed, scope=SCOPE)

        with (FIXTURE_DIR / "test4.5.ipynb").open(encoding="utf8") as f:
            nb = read(f, NO_CONVERT, notary=notary, scope=SCOPE)
        assert all(cell.metadata.trusted is True for cell in nb.cells if cell.cell_type == "code")

        nb = read(str(FIXTURE_DIR / "test4.5.ipynb"), NO_CONVERT, notary=notary, scope=SCOPE)
        assert all(cell.metadata.trusted is True for cell in nb.cells if cell.cell_type == "code")
        notary.store.close()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"scope": SCOPE},
            {"notary": object()},
        ],
    )
    def test_notary_and_scope_must_come_together(self, kwargs):
        text = (FIXTURE_DIR / "test4.5.ipynb").read_text(encoding="utf8")
        with pytest.raises(ValueError):
            reads(text, NO_CONVERT, **kwargs)

    def test_scope_requires_no_convert(self, tmp_path):
        notary = self._notary(tmp_path)
        text = (FIXTURE_DIR / "test4.5.ipynb").read_text(encoding="utf8")
        with pytest.raises(ValueError):
            reads(text, 4, notary=notary, scope=SCOPE)
        with (FIXTURE_DIR / "test4.5.ipynb").open(encoding="utf8") as f, pytest.raises(ValueError):
            read(f, 4, notary=notary, scope=SCOPE)
        notary.store.close()

    def test_default_read_behavior_unchanged(self):
        """Without the new kwargs no trusted metadata is injected."""
        text = (FIXTURE_DIR / "test4.5.ipynb").read_text(encoding="utf8")
        nb = reads(text, NO_CONVERT)
        for cell in nb.cells:
            assert "trusted" not in cell.metadata

    @pytest.mark.parametrize(
        "fixture",
        [
            "v4_5_no_cell_id.ipynb",
            "invalid_unique_cell_id.ipynb",
            "invalid_cell_id.ipynb",
            "v4_5_invalid_metadata.ipynb",
        ],
    )
    def test_scoped_read_rejects_invalid_notebook(self, tmp_path, fixture):
        notary = self._notary(tmp_path)
        text = (FIXTURE_DIR / fixture).read_text(encoding="utf8")
        with pytest.raises(ValueError):
            reads(text, NO_CONVERT, notary=notary, scope=SCOPE)
        notary.store.close()

    def test_scoped_read_does_not_repair_notebook(self, tmp_path):
        notary = self._notary(tmp_path)
        text = (FIXTURE_DIR / "v4_5_no_cell_id.ipynb").read_text(encoding="utf8")
        raw_before = json.loads(text)
        with pytest.raises(ValueError):
            reads(text, NO_CONVERT, notary=notary, scope=SCOPE)
        # the source document is untouched
        assert "id" not in raw_before["cells"][0]
        notary.store.close()


class TestLegacyApiUnchanged:
    def test_unscoped_methods_use_legacy_store(self, tmp_path):
        db = tmp_path / "legacy.db"
        notary = sign.NotebookNotary(db_file=str(db), secret=b"test-secret")
        with (FIXTURE_DIR / "test3.ipynb").open(encoding="utf8") as f:
            nb3 = read(f, as_version=3)
        assert not notary.check_signature(nb3)
        notary.sign(nb3)
        assert notary.check_signature(nb3)
        notary.unsign(nb3)
        assert not notary.check_signature(nb3)
        # scope tables stay empty when only the legacy API is used
        (n,) = notary.store.db.execute("SELECT COUNT(*) FROM nbscope_signatures").fetchone()
        assert n == 0
        notary.store.close()

    def test_unscoped_signature_ignores_line_wrapping(self, notary, notebook):
        # the legacy whole-notebook hash concatenates multiline content, so
        # unscoped signatures never depended on the line wrapping
        notary.sign(notebook)
        rewrapped = rejoin_lines(copy.deepcopy(notebook))
        assert notary.check_signature(rewrapped)
        notary.unsign(rewrapped)
        assert not notary.check_signature(notebook)


def multiline_notebook():
    """A valid 4.5 notebook using list-form multiline strings throughout."""
    nb = nbformat.v4.new_notebook()
    markdown = nbformat.v4.new_markdown_cell(["# Title\n", "intro\n"])
    markdown["attachments"] = {
        "file.txt": {
            "text/plain": ["hello \n", "world"],
            "application/json": {"keep": ["arrays", "as-is"]},
        }
    }
    code = nbformat.v4.new_code_cell(["print('hi')\n", "print('there')\n"])
    code.outputs = [
        nbformat.v4.new_output("stream", name="stdout", text=["hi\n", "there\n"]),
        nbformat.v4.new_output(
            "execute_result",
            data={"text/plain": ["<obj", "ect>"], "application/json": ["a", "b"]},
            execution_count=1,
        ),
        nbformat.v4.new_output(
            "display_data",
            data={
                "text/html": ["<b>", "</b>"],
                "application/geo+json": {"type": "Point", "coordinates": [1, 2]},
            },
        ),
    ]
    nb.cells = [markdown, code, nbformat.v4.new_code_cell("x = 1")]
    return nb


def json_output_notebook(data, mimetype="application/json"):
    """A one-cell 4.5 notebook whose execute_result carries ``data``."""
    nb = nbformat.v4.new_notebook()
    cell = nbformat.v4.new_code_cell("x = 1")
    cell.outputs = [
        nbformat.v4.new_output("execute_result", data={mimetype: data}, execution_count=1)
    ]
    nb.cells = [cell]
    return nb


def mime_data_variant(nb, mimetype, data):
    """A copy of ``nb`` with one MIME value replaced in its output."""
    variant = copy.deepcopy(nb)
    variant.cells[0].outputs[0].data[mimetype] = data
    return variant


def legacy_scoped_digests(nb, secret, scope, algorithm="sha256"):
    """Reimplementation of the scoped hashing from before multiline joining.

    Cells are serialized exactly as stored; lists of lines are not joined.
    This is what scoped signatures written by the previous version prove.
    """

    def canonical_cell(cell):
        cell = dict(cell)
        metadata = cell.get("metadata")
        if isinstance(metadata, dict) and "trusted" in metadata:
            cell["metadata"] = {key: value for key, value in metadata.items() if key != "trusted"}
        return sign._canonical_json(cell)

    hmac = HMAC(secret, digestmod=getattr(hashlib, algorithm))
    hmac.update(sign._framed(b"nbformat-scoped-v1"))
    hmac.update(sign._framed(scope))
    hmac.update(sign._framed(sign._canonical_scoped_notebook(nb)))
    prefix_digests = []
    for cell in nb["cells"]:
        hmac.update(sign._framed(canonical_cell(cell)))
        if cell["cell_type"] == "code":
            prefix_digests.append(hmac.copy().hexdigest())
    return prefix_digests, hmac.hexdigest()


def store_legacy_record(notary, nb, scope, secret=b"test-secret"):
    """Store a scoped signature exactly as the pre-normalization version did."""
    prefix_digests, digest = legacy_scoped_digests(nb, secret, scope)
    notary.store.store_scope_signatures(scope, prefix_digests, digest, notary.algorithm)
    return digest


class TestMultilineNormalization:
    def test_rewrapped_source_keeps_trust(self, notary, notebook, code_cell_ids):
        notary.sign(notebook, scope=SCOPE)
        # the same notebook as the read pipeline returns it: lines joined
        rewrapped = rejoin_lines(copy.deepcopy(notebook))
        assert notary.check_signature(rewrapped, scope=SCOPE)
        assert notary.trusted_cell_ids(rewrapped, scope=SCOPE) == code_cell_ids

    def test_sign_joined_check_split(self, notary, notebook, code_cell_ids):
        joined = rejoin_lines(copy.deepcopy(notebook))
        notary.sign(joined, scope=SCOPE)
        assert notary.check_signature(notebook, scope=SCOPE)
        assert notary.trusted_cell_ids(notebook, scope=SCOPE) == code_cell_ids

    def test_source_split_variants_are_one_version(self, notary):
        nb = nbformat.v4.new_notebook()
        nb.cells = [nbformat.v4.new_code_cell(["a\n", "b\n", "c"])]
        notary.sign(nb, scope=SCOPE)
        for source in ("a\nb\nc", ["a\nb\nc"], ["a\n", "b\nc"], ["a", "\nb\n", "c"]):
            variant = copy.deepcopy(nb)
            variant.cells[0].source = source
            assert notary.check_signature(variant, scope=SCOPE)
            assert notary.trusted_cell_ids(variant, scope=SCOPE) == [nb.cells[0].id]

    def test_stream_text_splitting(self, notary):
        nb = multiline_notebook()
        notary.sign(nb, scope=SCOPE)
        variant = copy.deepcopy(nb)
        variant.cells[1].outputs[0].text = "hi\nthere\n"
        assert notary.check_signature(variant, scope=SCOPE)

    def test_mime_data_splitting(self, notary):
        nb = multiline_notebook()
        notary.sign(nb, scope=SCOPE)
        variant = copy.deepcopy(nb)
        variant.cells[1].outputs[1].data["text/plain"] = "<object>"
        variant.cells[1].outputs[2].data["text/html"] = "<b></b>"
        assert notary.check_signature(variant, scope=SCOPE)

    def test_attachment_splitting(self, notary):
        nb = multiline_notebook()
        notary.sign(nb, scope=SCOPE)
        variant = copy.deepcopy(nb)
        variant.cells[0].attachments["file.txt"]["text/plain"] = "hello \nworld"
        assert notary.check_signature(variant, scope=SCOPE)

    def test_empty_source_list_equals_empty_string(self, notary):
        nb = nbformat.v4.new_notebook()
        nb.cells = [nbformat.v4.new_code_cell([])]
        notary.sign(nb, scope=SCOPE)
        variant = copy.deepcopy(nb)
        variant.cells[0].source = ""
        assert notary.check_signature(variant, scope=SCOPE)

    def test_same_content_signed_once_across_wrappings(self, notary, notebook):
        notary.sign(notebook, scope=SCOPE)
        notary.sign(rejoin_lines(copy.deepcopy(notebook)), scope=SCOPE)
        (n,) = notary.store.db.execute(
            "SELECT COUNT(*) FROM nbscope_signatures WHERE scope = ?", (SCOPE,)
        ).fetchone()
        assert n == 1

    def test_error_traceback_is_a_genuine_list(self, notary):
        nb = nbformat.v4.new_notebook()
        cell = nbformat.v4.new_code_cell("boom")
        cell.outputs = [
            nbformat.v4.new_output(
                "error", ename="ValueError", evalue="x", traceback=["line1", "line2"]
            )
        ]
        nb.cells = [cell]
        notary.sign(nb, scope=SCOPE)
        changed = copy.deepcopy(nb)
        changed.cells[0].outputs[0].traceback = ["line1line2"]
        assert not notary.check_signature(changed, scope=SCOPE)
        assert notary.trusted_cell_ids(changed, scope=SCOPE) == []

    def test_json_mime_types_compare_json_values(self, notary):
        nb = json_output_notebook(["a", "b"])
        notary.sign(nb, scope=SCOPE)
        # a JSON array and the concatenation of its elements are not the same
        assert not notary.check_signature(
            mime_data_variant(nb, "application/json", "ab"), scope=SCOPE
        )
        # array order is significant
        assert not notary.check_signature(
            mime_data_variant(nb, "application/json", ["b", "a"]), scope=SCOPE
        )
        # the identical JSON value still verifies
        assert notary.check_signature(
            mime_data_variant(nb, "application/json", ["a", "b"]), scope=SCOPE
        )

    def test_json_mime_object_key_order_is_ignored(self, notary):
        nb = json_output_notebook({"a": 1, "b": [1, 2]})
        notary.sign(nb, scope=SCOPE)
        assert notary.check_signature(
            mime_data_variant(nb, "application/json", {"b": [1, 2], "a": 1}), scope=SCOPE
        )
        assert not notary.check_signature(
            mime_data_variant(nb, "application/json", {"a": 1, "b": [2, 1]}), scope=SCOPE
        )

    @pytest.mark.parametrize("mimetype", ["application/geo+json", "application/json"])
    def test_json_suffix_mime_types_are_not_joined(self, notary, mimetype):
        nb = json_output_notebook(["a", "b"], mimetype)
        notary.sign(nb, scope=SCOPE)
        assert notary.check_signature(mime_data_variant(nb, mimetype, ["a", "b"]), scope=SCOPE)
        assert not notary.check_signature(mime_data_variant(nb, mimetype, "ab"), scope=SCOPE)

    def test_non_json_mime_types_are_joined(self, notary):
        nb = json_output_notebook(["a", "b"], "text/plain")
        notary.sign(nb, scope=SCOPE)
        assert notary.check_signature(mime_data_variant(nb, "text/plain", "ab"), scope=SCOPE)

    def test_entry_points_do_not_mutate_notebook(self, notary):
        nb = multiline_notebook()
        snapshot = copy.deepcopy(nb)
        notary.sign(nb, scope=SCOPE)
        assert nb == snapshot
        notary.check_signature(nb, scope=SCOPE)
        assert nb == snapshot
        notary.trusted_cell_ids(nb, scope=SCOPE)
        assert nb == snapshot
        notary.unsign(nb, scope=SCOPE)
        assert nb == snapshot
        assert json.dumps(nb, sort_keys=True) == json.dumps(snapshot, sort_keys=True)


class TestLegacyScopedRecords:
    def test_legacy_record_verifies_as_stored(self, notary, notebook, code_cell_ids):
        store_legacy_record(notary, notebook, SCOPE)
        assert notary.check_signature(notebook, scope=SCOPE)
        assert notary.trusted_cell_ids(notebook, scope=SCOPE) == code_cell_ids

    def test_legacy_record_verifies_joined_representation(self, notary, notebook, code_cell_ids):
        # the record was written for the joined representation; the notebook
        # at hand stores the same content as lists of lines
        store_legacy_record(notary, rejoin_lines(copy.deepcopy(notebook)), SCOPE)
        assert notary.check_signature(notebook, scope=SCOPE)
        assert notary.trusted_cell_ids(notebook, scope=SCOPE) == code_cell_ids

    def test_legacy_record_matching_neither_representation_does_not_count(
        self, notary, notebook
    ):
        # the record proves the list-of-lines wrapping, so it cannot be
        # verified from the joined notebook alone
        store_legacy_record(notary, notebook, SCOPE)
        joined = rejoin_lines(copy.deepcopy(notebook))
        assert not notary.check_signature(joined, scope=SCOPE)
        assert notary.trusted_cell_ids(joined, scope=SCOPE) == []

    def test_legacy_records_are_scope_isolated(self, notary, notebook):
        store_legacy_record(notary, notebook, SCOPE)
        assert not notary.check_signature(notebook, scope=OTHER_SCOPE)
        assert notary.trusted_cell_ids(notebook, scope=OTHER_SCOPE) == []

    def test_unsign_removes_new_and_verifiable_legacy_together(self, notary, notebook):
        notary.sign(notebook, scope=SCOPE)
        store_legacy_record(notary, notebook, SCOPE)
        (n,) = notary.store.db.execute("SELECT COUNT(*) FROM nbscope_signatures").fetchone()
        assert n == 2

        notary.unsign(notebook, scope=SCOPE)

        (n,) = notary.store.db.execute("SELECT COUNT(*) FROM nbscope_signatures").fetchone()
        assert n == 0
        assert not notary.check_signature(notebook, scope=SCOPE)
        assert notary.trusted_cell_ids(notebook, scope=SCOPE) == []

    def test_unsign_keeps_legacy_record_matching_neither_representation(
        self, notary, notebook, code_cell_ids
    ):
        store_legacy_record(notary, notebook, SCOPE)
        joined = rejoin_lines(copy.deepcopy(notebook))
        # the joined notebook cannot verify the list-wrapped legacy record,
        # so unsigning it must leave that record alone
        notary.unsign(joined, scope=SCOPE)
        assert notary.check_signature(notebook, scope=SCOPE)
        assert notary.trusted_cell_ids(notebook, scope=SCOPE) == code_cell_ids

    def test_prefix_trust_combines_old_and_new_evidence(self, notary):
        nb = nbformat.v4.new_notebook()
        nb.cells = [
            nbformat.v4.new_code_cell(["a = 1\n"]),
            nbformat.v4.new_code_cell(["b = 2\n"]),
        ]
        first, second = [cell.id for cell in nb.cells]
        store_legacy_record(notary, nb, SCOPE)

        edited = copy.deepcopy(nb)
        edited.cells[1].source = ["b = 3\n"]
        notary.sign(edited, scope=SCOPE)

        probe = copy.deepcopy(nb)
        probe.cells[1].source = ["b = 4\n"]
        # the first prefix is backed by both the legacy record (as stored)
        # and the new record (joined); the second by neither
        assert notary.trusted_cell_ids(probe, scope=SCOPE) == [first]

        # removing the legacy record leaves the new record's prefix evidence
        notary.unsign(nb, scope=SCOPE)
        assert notary.trusted_cell_ids(probe, scope=SCOPE) == [first]
        notary.unsign(edited, scope=SCOPE)
        assert notary.trusted_cell_ids(probe, scope=SCOPE) == []
        assert second not in notary.trusted_cell_ids(edited, scope=SCOPE)

    def test_failed_unsign_removes_nothing(self, notary, notebook, monkeypatch):
        notary.sign(notebook, scope=SCOPE)
        store_legacy_record(notary, notebook, SCOPE)

        class BombConnection:
            def __init__(self, real):
                self._real = real

            def execute(self, sql, parameters=()):
                if "DELETE FROM nbscope_prefixes" in sql:
                    raise sqlite3.OperationalError("injected failure")
                return self._real.execute(sql, parameters)

            def __getattr__(self, name):
                return getattr(self._real, name)

        monkeypatch.setattr(notary.store, "db", BombConnection(notary.store.db))
        with pytest.raises(sqlite3.OperationalError):
            notary.unsign(notebook, scope=SCOPE)
        monkeypatch.undo()

        # the transaction rolled back: both versions are still signed
        (n,) = notary.store.db.execute("SELECT COUNT(*) FROM nbscope_signatures").fetchone()
        assert n == 2
        assert notary.check_signature(notebook, scope=SCOPE)

        notary.unsign(notebook, scope=SCOPE)
        assert not notary.check_signature(notebook, scope=SCOPE)


class TestScopedReadLegacyEvidence:
    def _notary(self, tmp_path):
        return sign.NotebookNotary(db_file=str(tmp_path / "read-legacy.db"), secret=b"test-secret")

    def test_read_verifies_legacy_record_from_file_as_stored(self, tmp_path):
        notary = self._notary(tmp_path)
        text = (FIXTURE_DIR / "test4.5.ipynb").read_text(encoding="utf8")
        stored = nbformat.from_dict(json.loads(text))
        store_legacy_record(notary, stored, SCOPE)

        nb = reads(text, NO_CONVERT, notary=notary, scope=SCOPE)
        assert all(cell.metadata.trusted is True for cell in nb.cells if cell.cell_type == "code")
        # the returned content is still the usual joined representation
        assert all(isinstance(cell.source, str) for cell in nb.cells)
        notary.store.close()

    def test_read_verifies_legacy_record_from_joined_form(self, tmp_path):
        notary = self._notary(tmp_path)
        text = (FIXTURE_DIR / "test4.5.ipynb").read_text(encoding="utf8")
        store_legacy_record(notary, reads(text, NO_CONVERT), SCOPE)

        nb = reads(text, NO_CONVERT, notary=notary, scope=SCOPE)
        assert all(cell.metadata.trusted is True for cell in nb.cells if cell.cell_type == "code")
        notary.store.close()

    def test_read_ignores_legacy_record_matching_neither_form(self, tmp_path):
        notary = self._notary(tmp_path)
        text = (FIXTURE_DIR / "test4.5.ipynb").read_text(encoding="utf8")
        stored = nbformat.from_dict(json.loads(text))
        store_legacy_record(notary, stored, SCOPE)

        # the file was rewritten with joined lines: the record of the
        # list-of-lines wrapping can no longer be verified from it
        joined_text = nbformat.writes(reads(text, NO_CONVERT), NO_CONVERT, split_lines=False)
        nb = reads(joined_text, NO_CONVERT, notary=notary, scope=SCOPE)
        assert all(cell.metadata.trusted is False for cell in nb.cells if cell.cell_type == "code")
        notary.store.close()

    def test_read_with_new_signature_survives_rewrapping(self, tmp_path):
        notary = self._notary(tmp_path)
        text = (FIXTURE_DIR / "test4.5.ipynb").read_text(encoding="utf8")
        notary.sign(reads(text, NO_CONVERT), scope=SCOPE)

        # re-save with a different line wrapping: trust must survive
        rewrapped = nbformat.writes(reads(text, NO_CONVERT), NO_CONVERT, split_lines=False)
        nb = reads(rewrapped, NO_CONVERT, notary=notary, scope=SCOPE)
        assert all(cell.metadata.trusted is True for cell in nb.cells if cell.cell_type == "code")
        assert notary.check_signature(nb, scope=SCOPE)
        notary.store.close()

    def test_read_marks_only_store_backed_cells(self, tmp_path):
        notary = self._notary(tmp_path)
        text = (FIXTURE_DIR / "test4.5.ipynb").read_text(encoding="utf8")
        signed = reads(text, NO_CONVERT)
        notary.sign(signed, scope=SCOPE)

        edited = copy.deepcopy(signed)
        edited.cells[-1].outputs = []
        edited_text = nbformat.writes(edited, NO_CONVERT)
        nb = reads(edited_text, NO_CONVERT, notary=notary, scope=SCOPE)
        code_cells = [cell for cell in nb.cells if cell.cell_type == "code"]
        assert [cell.metadata.trusted for cell in code_cells] == [True] * (
            len(code_cells) - 1
        ) + [False]
        notary.store.close()


class TestLegacyDatabaseCompatibility:
    def test_pre_scoped_database_opens_and_works(self, tmp_path, notebook, code_cell_ids):
        db_file = str(tmp_path / "old.db")
        # a database as written before scoped signatures existed
        conn = sqlite3.connect(db_file)
        conn.execute(
            """
            CREATE TABLE nbsignatures
            (
                id integer PRIMARY KEY AUTOINCREMENT,
                algorithm text,
                signature text,
                path text,
                last_seen timestamp
            )"""
        )
        conn.execute("CREATE INDEX algosig ON nbsignatures(algorithm, signature)")
        conn.commit()
        conn.close()

        notary = sign.NotebookNotary(db_file=db_file, secret=b"test-secret")
        # the unscoped API works on the old file, and scoped tables are added
        notary.sign(notebook)
        notary.sign(notebook, scope=SCOPE)
        notary.store.close()

        reopened = sign.NotebookNotary(db_file=db_file, secret=b"test-secret")
        assert reopened.check_signature(notebook)
        assert reopened.check_signature(notebook, scope=SCOPE)
        assert reopened.trusted_cell_ids(notebook, scope=SCOPE) == code_cell_ids
        reopened.store.close()

    def test_legacy_records_survive_reopen(self, db_path, notebook, code_cell_ids):
        first = sign.NotebookNotary(db_file=db_path, secret=b"test-secret")
        store_legacy_record(first, notebook, SCOPE)
        first.store.close()

        reopened = sign.NotebookNotary(db_file=db_path, secret=b"test-secret")
        assert reopened.check_signature(notebook, scope=SCOPE)
        assert reopened.trusted_cell_ids(notebook, scope=SCOPE) == code_cell_ids
        reopened.store.close()

    def test_database_holds_only_digests_after_legacy_record(self, db_path, notebook):
        notary = sign.NotebookNotary(db_file=db_path, secret=b"test-secret")
        store_legacy_record(notary, notebook, SCOPE)
        notary.store.close()
        raw = Path(db_path).read_bytes()
        assert b"hello" not in raw
        assert b"Lorem ipsum" not in raw
