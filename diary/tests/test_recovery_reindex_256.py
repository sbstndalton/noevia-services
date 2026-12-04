"""noevia-services#256: a tenant's first reads after a new state (a restart, an LRU eviction, a lost
Rust write) must not wait for recovery's re-index, which waits on the embedding model. The re-index
runs in the background: one pass per state, stopped by a close or a delete, documents that need no
new embedding first, a document changed meanwhile left dirty. Synthetic tenant and text only; no real
model or storage."""
from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

import agent.app as appmod
import agent.retrieval as retrieval_mod
from tests.test_dedicated_storage import volume, B  # noqa: F401 (fixture)

ENTRY = "Entries/2026/December/December 3, 2026.md"
OTHER = "Entries/2026/December/December 4, 2026.md"
HEADERS = {"X-Cowork-User-ID": B}


class Engine:
    """Retriever.prepare_reindex/apply_reindex stand-ins. `ready` documents have every chunk indexed
    (the no-embedding pass plans them); any other needs the engine, whose first call while armed
    blocks until released (a model busy with a chat). Engine calls fail with an outage unless
    `plan_after_release` is set, when the blocked call returns a plan."""

    def __init__(self, monkeypatch, ready=(), plan_after_release=False):
        self.armed, self.entered, self.release = threading.Event(), threading.Event(), threading.Event()
        self.ready, self.plan_after_release = set(ready), plan_after_release
        self.engine_calls, self.applied = [], []
        engine = self

        def prepare(retriever, file_name, text, embed=True):
            if not embed:
                return ("plan", file_name) if file_name in engine.ready else None
            engine.engine_calls.append((file_name, threading.get_ident()))
            if engine.armed.is_set() and not engine.entered.is_set():
                engine.entered.set()
                assert engine.release.wait(30), "the test never released the embedder"
                if engine.plan_after_release:
                    return ("plan", file_name)
            raise RuntimeError("synthetic embed outage")

        def apply(retriever, plan):
            engine.applied.append(plan[1])
            return 0

        monkeypatch.setattr(retrieval_mod.Retriever, "prepare_reindex", prepare)
        monkeypatch.setattr(retrieval_mod.Retriever, "apply_reindex", apply)


def _recovering_tenant(client, engine, *documents):
    """Write the documents, then lose the process cache: the next request builds a new state whose
    recovery sweeps every Markdown document into the re-index."""
    for path, text in documents:
        body = {"path": path, "content": text, "version": None}
        assert client.put("/api/file", headers=HEADERS, json=body).status_code == 200
    for state in appmod._tenant_states.values():
        appmod._close_state(state)
    appmod._tenant_states.clear()
    engine.engine_calls.clear()
    engine.applied.clear()


def _state():
    return next(iter(appmod._tenant_states.values()))


TEA = (ENTRY, "## Thursday, December 3, 2026\n\nSynthetic note about tea.\n")
RAIN = (OTHER, "## Friday, December 4, 2026\n\nSynthetic note about rain.\n")


@pytest.fixture
def client(volume, monkeypatch):  # noqa: F811
    monkeypatch.setattr(appmod, "_deleted_tenants", {})
    return TestClient(appmod.app)


def test_first_reads_and_writes_answer_while_the_recovery_reindex_waits_on_the_embedder(client, monkeypatch):
    engine = Engine(monkeypatch)
    _recovering_tenant(client, engine, TEA)
    engine.armed.set()
    answers = {}

    def read():
        answers["month"] = client.get("/api/day", headers=HEADERS, params={"month": "2026-12"})
        answers["months"] = client.get("/api/months", headers=HEADERS)
        answers["file"] = client.post("/api/file", headers=HEADERS, json={"path": ENTRY})

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        assert engine.entered.wait(10), "recovery never reached the embedder"
        reader.join(10)
        assert not reader.is_alive(), "the first reads waited on the recovery re-index"
        assert answers["month"].status_code == 200 and "Synthetic note about tea." in answers["month"].json()["log"]
        assert answers["months"].status_code == 200 and answers["months"].json()["months"]
        assert answers["file"].status_code == 200 and "tea" in answers["file"].json()["content"]
        # Nor does the re-index hold the tenant's writes while it embeds.
        body = {"path": OTHER, "content": RAIN[1], "version": None}
        writer = threading.Thread(target=lambda: answers.setdefault("write", client.put("/api/file", headers=HEADERS, json=body)),
                                  daemon=True)
        writer.start()
        writer.join(10)
        assert not writer.is_alive(), "a write waited on the recovery re-index"
        assert answers["write"].status_code == 200
    finally:
        engine.release.set()
        reader.join(30)
    state = _state()
    state.reindexing.join(30)
    assert not state.reindexing.is_alive() and state.recovered
    # The failed embed left the document dirty for the next pass.
    assert ENTRY in state.journal.dirty_documents()


def test_recoveries_during_a_pass_run_it_once_more_instead_of_starting_threads(client, monkeypatch):
    """F1: every forwarded or parent-served write recovers the state again; while a pass waits on the
    engine they must not each start a thread that asks the engine for the same embeddings."""
    engine = Engine(monkeypatch)
    _recovering_tenant(client, engine, TEA)
    engine.armed.set()
    assert client.get("/api/months", headers=HEADERS).status_code == 200
    try:
        assert engine.entered.wait(10), "recovery never reached the embedder"
        for _ in range(3):
            appmod._rust_write_uncertain(B)  # what a lost forwarded write does
            assert client.get("/api/months", headers=HEADERS).status_code == 200
            assert _state().recovered
    finally:
        engine.release.set()
    state = _state()
    state.reindexing.join(30)
    assert not state.reindexing.is_alive() and not state.reindex_running
    # The blocked pass, then exactly one more, on one thread.
    assert [doc for doc, _ in engine.engine_calls] == [ENTRY, ENTRY]
    assert len({ident for _, ident in engine.engine_calls}) == 1
    # A recovery after the pass ended starts a new one.
    appmod._rust_write_uncertain(B)
    assert client.get("/api/months", headers=HEADERS).status_code == 200
    state.reindexing.join(30)
    assert [doc for doc, _ in engine.engine_calls] == [ENTRY, ENTRY, ENTRY]


def test_a_pass_stops_when_the_tenant_is_deleted_meanwhile(client, monkeypatch):
    """F2: the tenant deleted while a document waits on the engine: nothing is applied afterwards."""
    engine = Engine(monkeypatch, plan_after_release=True)
    _recovering_tenant(client, engine, TEA, RAIN)
    engine.armed.set()
    assert client.get("/api/months", headers=HEADERS).status_code == 200
    state = _state()
    try:
        assert engine.entered.wait(10), "recovery never reached the embedder"
        with appmod._tenant_lock:
            appmod._mark_tenant_deleted_locked(B)
    finally:
        engine.release.set()
    state.reindexing.join(30)
    assert not state.reindexing.is_alive() and not state.reindex_running
    assert engine.applied == []
    assert [doc for doc, _ in engine.engine_calls].count(OTHER) <= 1  # stopped at the next step


def test_documents_needing_no_new_embedding_are_searchable_while_another_waits(client, monkeypatch):
    """F3: search leaves dirty documents out; one document waiting on the engine must not keep the
    already-indexed ones dirty."""
    engine = Engine(monkeypatch, ready={OTHER})
    _recovering_tenant(client, engine, TEA, RAIN)
    engine.armed.set()
    assert client.get("/api/months", headers=HEADERS).status_code == 200
    state = _state()
    try:
        assert engine.entered.wait(10), "recovery never reached the embedder"
        assert engine.applied == [OTHER]
        assert OTHER not in state.journal.dirty_documents()
        assert ENTRY in state.journal.dirty_documents()
    finally:
        engine.release.set()
    state.reindexing.join(30)
    assert engine.applied == [OTHER] and ENTRY in state.journal.dirty_documents()


def test_a_document_edited_while_it_was_embedded_stays_dirty_and_its_old_text_is_not_applied(client, monkeypatch):
    """F4: the plan for the old text is dropped; the edit's own re-index owns the document."""
    engine = Engine(monkeypatch, plan_after_release=True)
    _recovering_tenant(client, engine, TEA)
    engine.armed.set()
    assert client.get("/api/months", headers=HEADERS).status_code == 200
    state = _state()
    try:
        assert engine.entered.wait(10), "recovery never reached the embedder"
        with state.store._write_lock:  # what an edit leaves: the mark, then the new text
            state.journal.mark_dirty(ENTRY)
            assert state.managed.put(ENTRY, b"## Thursday, December 3, 2026\n\nSynthetic note about coffee.\n",
                                     if_none_match=None)[0]
    finally:
        engine.release.set()
    state.reindexing.join(30)
    assert not state.reindexing.is_alive()
    assert engine.applied == []
    assert ENTRY in state.journal.dirty_documents()
    bodies = [r[0] for r in state.retrieval._conn.execute("SELECT body FROM chunks")]
    assert not any("tea" in b for b in bodies)


def test_prepare_without_embedding_plans_only_a_fully_indexed_document(tmp_path, monkeypatch):
    """F3, the real Retriever: embed=False never calls the engine; it plans a document whose chunks
    all have vectors and answers None for one that needs a new embedding."""
    from tests.test_retrieval_context import DAY_TEXT, StubLLM
    real_load = retrieval_mod._load_vec_extension

    def load(conn):
        try:
            conn.enable_load_extension(True)
        except Exception:  # noqa: BLE001: builds without extension support
            pass
        return real_load(conn)
    monkeypatch.setattr(retrieval_mod, "_load_vec_extension", load)
    llm = StubLLM()
    retriever = retrieval_mod.Retriever(tmp_path / "index.db", llm)
    try:
        if not retriever.vec_available:
            pytest.skip("sqlite-vec not available in this environment")
        assert retriever.prepare_reindex("2026-08.md", DAY_TEXT, embed=False) is None
        assert llm.calls == 0
        assert retriever.reindex_file("2026-08.md", DAY_TEXT) > 0
        calls = llm.calls
        plan = retriever.prepare_reindex("2026-08.md", DAY_TEXT, embed=False)
        assert plan is not None and plan.embeddings == {} and not plan.pending and llm.calls == calls
        edited = DAY_TEXT.replace("Slept badly", "Slept well", 1)
        assert edited != DAY_TEXT and retriever.prepare_reindex("2026-08.md", edited, embed=False) is None
    finally:
        retriever.close()


def test_a_stop_check_that_fails_mid_pass_clears_the_running_flag_and_a_later_recovery_starts_a_pass(client, monkeypatch):
    """Round 2: the closed/deleted check raising inside a pass (here on its second lap) must still
    clear the running flag; otherwise the tenant never re-indexes again."""
    engine = Engine(monkeypatch)
    _recovering_tenant(client, engine, TEA)
    engine.armed.set()
    assert client.get("/api/months", headers=HEADERS).status_code == 200
    state = _state()
    real_deleted = appmod._tenant_deleted
    try:
        assert engine.entered.wait(10), "recovery never reached the embedder"
        appmod._rust_write_uncertain(B)  # a recovery during the pass: it runs once more
        assert client.get("/api/months", headers=HEADERS).status_code == 200

        def failing(uid):
            raise RuntimeError("synthetic tenant registry failure")
        monkeypatch.setattr(appmod, "_tenant_deleted", failing)
    finally:
        engine.release.set()
    state.reindexing.join(30)
    assert not state.reindexing.is_alive()
    assert not state.reindex_running
    monkeypatch.setattr(appmod, "_tenant_deleted", real_deleted)
    calls = len(engine.engine_calls)
    appmod._rust_write_uncertain(B)
    assert client.get("/api/months", headers=HEADERS).status_code == 200
    state.reindexing.join(30)
    assert len(engine.engine_calls) == calls + 1 and not state.reindex_running


def test_a_pass_that_cannot_start_clears_the_running_flag(client, monkeypatch):
    """Round 2: a failed thread start (no thread left) must not leave the tenant marked as running."""
    engine = Engine(monkeypatch)
    _recovering_tenant(client, engine, TEA)
    assert client.get("/api/months", headers=HEADERS).status_code == 200
    state = _state()
    state.reindexing.join(30)
    real_start = threading.Thread.start

    def start(thread):
        if thread.name == "diary-recovery-reindex":
            raise RuntimeError("can't start new thread")
        return real_start(thread)
    monkeypatch.setattr(threading.Thread, "start", start)
    appmod._rust_write_uncertain(B)
    appmod._recover_state(state)  # the read is served; the pass is left for the next recovery
    assert state.recovered and not state.reindex_running
    monkeypatch.setattr(threading.Thread, "start", real_start)
    calls = len(engine.engine_calls)
    appmod._rust_write_uncertain(B)
    appmod._recover_state(state)
    state.reindexing.join(30)
    assert len(engine.engine_calls) == calls + 1 and not state.reindex_running
