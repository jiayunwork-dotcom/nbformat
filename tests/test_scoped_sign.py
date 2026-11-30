"""Tests for scoped notebook signing (per-project prefix trust)."""

# Copyright (c) IPython Development Team.
# Distributed under the terms of the Modified BSD License.
from __future__ import annotations

import copy
import json
import threading
from pathlib import Path

import pytest

import nbformat
from nbformat import NO_CONVERT, read, reads, sign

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
