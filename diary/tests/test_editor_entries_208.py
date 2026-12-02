"""Regression tests for noevia-web#208: CorpusStore and all readers see Entries/YYYY-MM-DD.md."""
from datetime import date
import hashlib

import pytest

from agent.config import Config
from agent.corpus_store import CorpusStore
from agent.journal import Journal
from agent.retrieval import Retriever
from agent.workspace_files import file_write


class MemBackend:
    """Minimal in-memory CorpusBackend for CorpusStore + workspace_files tests."""

    def __init__(self):
        self.files = {}

    def get_text(self, path):
        return self.files.get(path, (None, None))

    def put(self, path, data, if_match=None):
        text = data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data
        cur = self.files.get(path)
        if if_match is not None and cur is not None and cur[1] != if_match:
            return False, None, 412
        etag = f"\"{hashlib.sha256(text.encode()).hexdigest()[:12]}\""
        self.files[path] = (text, etag)
        return True, etag, 200

    def list_dir(self, remote_dir):
        prefix = remote_dir.strip("/")
        seen_dirs = set()
        out = []
        for path in sorted(self.files):
            if prefix:
                if not path.startswith(prefix + "/"):
                    continue
                rest = path[len(prefix) + 1 :]
            else:
                rest = path
            if not rest:
                continue
            if "/" in rest:
                d = rest.split("/", 1)[0]
                if d not in seen_dirs:
                    seen_dirs.add(d)
                    full = f"{prefix}/{d}" if prefix else d
                    out.append({"name": d, "path": full, "is_dir": True})
            else:
                out.append({"name": rest, "path": path, "is_dir": False})
        return out


class StubEmbedLLM:
    def embed(self, texts, model=None):
        out = []
        for t in texts:
            digest = hashlib.sha256(t.encode("utf-8")).digest()
            vec = [b / 255.0 for b in digest[:64]]
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            out.append([v / norm for v in vec])
        return out


def _make_store(tmp_path, entry_layout="monthly"):
    cfg = Config({
        "corpus": {
            "root": "",
            "monthly_prefix": "",
            "entries_prefix": "Entries",
            "entry_layout": entry_layout,
            "index_file": "INDEX.md",
            "index_enabled": False,
        },
        "retrieval": {"db_path": str(tmp_path / "j.db")},
    })
    backend = MemBackend()
    return CorpusStore(cfg, backend, Journal(tmp_path / "j.db")), backend


def test_editor_only_vault_with_and_without_heading(tmp_path):
    store, _ = _make_store(tmp_path)
    file_write(store, {"path": "Entries/2026-12-01.md", "content": "# 2026-12-01\n\nMorning walk.", "version": None})
    file_write(store, {"path": "Entries/2026-12-02.md", "content": "Evening tea without heading.", "version": None})

    months = store.list_months()
    assert [m["id"] for m in months] == ["2026-12"]

    month_text = store.read_month_text(2026, 12)
    assert "# 2026-12-01\n\nMorning walk." in month_text
    assert month_text.count("# 2026-12-01") == 1
    assert "# 2026-12-02\n\nEvening tea without heading." in month_text


def test_mixed_vault_precedence_and_dedup(tmp_path):
    store, backend = _make_store(tmp_path, entry_layout="monthly")
    # Day 1: identical content in editor and daily -> deduped
    backend.files["Entries/2026-12-01.md"] = ("# 2026-12-01\n\nSame note.", "\"e1\"")
    backend.files["Entries/2026/December/December 1, 2026.md"] = ("# 2026-12-01\n\nSame note.", "\"d1\"")
    # Day 2: different content across editor, daily, monthly -> all preserved, editor first
    backend.files["Entries/2026-12-02.md"] = ("Editor day 2.", "\"e2\"")
    backend.files["Entries/2026/December/December 2, 2026.md"] = ("## Wednesday, December 2, 2026\n\nDaily day 2.", "\"d2\"")
    backend.files["2026-12.md"] = (
        "## Wednesday, December 2, 2026\n\n### 10:00 — Chat\n\n**Me:** Monthly day 2.\n\n"
        "## Saturday, December 5, 2026\n\n### 11:00 — Chat\n\n**Me:** Monthly day 5.\n",
        "\"m1\"",
    )

    months = store.list_months()
    assert [m["id"] for m in months] == ["2026-12"]

    text = store.read_month_text(2026, 12)
    assert text.count("Same note.") == 1
    idx_editor = text.index("Editor day 2.")
    idx_daily = text.index("Daily day 2.")
    idx_monthly = text.index("Monthly day 2.")
    assert idx_editor < idx_daily < idx_monthly
    assert "Monthly day 5." in text

    day2_text = store.get_day_text(date(2026, 12, 2))
    assert day2_text.index("Editor day 2.") < day2_text.index("Monthly day 2.")


def test_malformed_entries_names_ignored(tmp_path):
    store, backend = _make_store(tmp_path)
    backend.files["Entries/2026-02-30.md"] = ("bad date", "\"1\"")
    backend.files["Entries/2026-13-01.md"] = ("bad month", "\"2\"")
    backend.files["Entries/2026-12-01.md.tmp"] = ("temp file", "\"3\"")
    backend.files["Entries/notes.txt"] = ("not markdown", "\"4\"")
    backend.files["Entries/random.md"] = ("not a date", "\"5\"")
    backend.files["Entries/2026-12-03.md"] = ("Valid entry.", "\"6\"")

    months = store.list_months()
    assert [m["id"] for m in months] == ["2026-12"]
    text = store.read_month_text(2026, 12)
    assert "Valid entry." in text
    for bad in ("bad date", "bad month", "temp file", "not markdown", "not a date"):
        assert bad not in text


def test_today_and_search_readers_see_editor_entries(tmp_path):
    store, _ = _make_store(tmp_path)
    file_write(store, {
        "path": "Entries/2026-12-01.md",
        "content": "Went kayaking on the river.",
        "version": None,
    })

    day_text = store.get_day_text(date(2026, 12, 1))
    assert "Went kayaking on the river." in day_text

    ret = Retriever(tmp_path / "idx.db", StubEmbedLLM())
    embedded = ret.reindex_file("Entries/2026-12-01.md", "Went kayaking on the river.")
    assert embedded == 1
    row = ret._conn.execute("SELECT day, body FROM chunks").fetchone()
    assert row is not None
    assert row[0] == "2026-12-01"
    assert "kayaking" in row[1]
    if ret.vec_available:
        hits = ret.search("kayaking on the river", top_k=3, min_score=0.0)
        assert hits and hits[0]["day"] == "2026-12-01"


def test_read_month_text_empty_daily_vault_returns_empty(tmp_path):
    """Review B1: an empty month in a daily-layout vault must return "" (no NameError / 500)."""
    store, _backend = _make_store(tmp_path, entry_layout="daily")
    assert store.read_month_text(2026, 11) == ""


def test_read_month_text_failed_entries_listing_returns_empty(tmp_path):
    """Review B1: a failing Entries/ listing in a daily-layout vault must degrade to "" like main."""
    store, backend = _make_store(tmp_path, entry_layout="daily")

    def boom(_remote_dir):
        raise OSError("listing failed")

    backend.list_dir = boom
    assert store.read_month_text(2026, 11) == ""
