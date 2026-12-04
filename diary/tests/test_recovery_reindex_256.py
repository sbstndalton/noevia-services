"""noevia-services#256: a tenant's first reads after a new state (a restart, an LRU eviction, a lost
Rust write) must not wait for recovery's re-index, which waits on the embedding model. Synthetic
tenant and text only; no real model or storage."""
from __future__ import annotations

import threading

from fastapi.testclient import TestClient

import agent.app as appmod
import agent.retrieval as retrieval_mod
from tests.test_dedicated_storage import volume, B  # noqa: F401 (fixture)

ENTRY = "Entries/2026/December/December 3, 2026.md"
OTHER = "Entries/2026/December/December 4, 2026.md"


def test_first_reads_and_writes_answer_while_the_recovery_reindex_waits_on_the_embedder(volume, monkeypatch):  # noqa: F811
    armed, entered, release = threading.Event(), threading.Event(), threading.Event()

    def prepare(self, file_name, text):
        # The first armed call stands for an embedding model busy with a chat; any other is an
        # instant embed outage (the document stays dirty, nothing is indexed).
        if armed.is_set() and not entered.is_set():
            entered.set()
            assert release.wait(30), "the test never released the embedder"
        raise RuntimeError("synthetic embed outage")

    monkeypatch.setattr(retrieval_mod.Retriever, "prepare_reindex", prepare)
    client = TestClient(appmod.app)
    headers = {"X-Cowork-User-ID": B}
    body = {"path": ENTRY, "content": "## Thursday, December 3, 2026\n\nSynthetic note about tea.\n", "version": None}
    assert client.put("/api/file", headers=headers, json=body).status_code == 200
    # Process-cache loss: the next request builds a new state, whose recovery sweeps every
    # Markdown document into the re-index.
    for state in appmod._tenant_states.values():
        appmod._close_state(state)
    appmod._tenant_states.clear()
    armed.set()

    answers = {}

    def read():
        answers["month"] = client.get("/api/day", headers=headers, params={"month": "2026-12"})
        answers["months"] = client.get("/api/months", headers=headers)
        answers["file"] = client.post("/api/file", headers=headers, json={"path": ENTRY})

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        assert entered.wait(10), "recovery never reached the embedder"
        reader.join(10)
        assert not reader.is_alive(), "the first reads waited on the recovery re-index"
        assert answers["month"].status_code == 200 and "Synthetic note about tea." in answers["month"].json()["log"]
        assert answers["months"].status_code == 200 and answers["months"].json()["months"]
        assert answers["file"].status_code == 200 and "tea" in answers["file"].json()["content"]
        # Nor does the re-index hold the tenant's writes while it embeds.
        other = {"path": OTHER, "content": "## Friday, December 4, 2026\n\nSynthetic note about rain.\n", "version": None}
        writer = threading.Thread(target=lambda: answers.setdefault("write", client.put("/api/file", headers=headers, json=other)),
                                  daemon=True)
        writer.start()
        writer.join(10)
        assert not writer.is_alive(), "a write waited on the recovery re-index"
        assert answers["write"].status_code == 200
    finally:
        release.set()
        reader.join(30)
    state = next(iter(appmod._tenant_states.values()))
    state.reindexing.join(30)
    assert not state.reindexing.is_alive() and state.recovered
    # The failed embed left the documents dirty for the next pass.
    assert ENTRY in state.journal.dirty_documents()
