"""CorpusStore — owns the diary corpus: WebDAV reads/writes + write-ahead journal.

Every mutation is: enqueue in journal → apply via ETag-guarded WebDAV PUT → mark applied.
Replays after crashes are safe: month appends dedupe on the xid marker; index edits
dedupe on bullet-text equality.
"""
from __future__ import annotations

import calendar
import logging
import re
import uuid
import threading
import time
from functools import wraps
from contextlib import nullcontext

def month_name_pattern() -> str:
    """Regex alternation for the {month_name} template field.

    Built from calendar.month_name[1..12] (i.e. exactly what month_filename()'s
    day.strftime("%B") produces under the current locale — Windows and glibc
    differ, and %B is not necessarily ASCII: "März", "août", etc.), escaped and
    joined with "|". A blanket [A-Za-z]+ would silently drop locale-specific
    protection for such names; both list_months() and workspace_ops.protected()
    must use this so a real month file is always recognized as protected.
    """
    return "|".join(re.escape(calendar.month_name[m]) for m in range(1, 13))


def serialized(fn):
    @wraps(fn)
    def call(self, *args, **kwargs):
        guard = getattr(self.backend, "write_transaction", nullcontext)
        with self._write_lock:
            if getattr(self, "closed", False):
                raise StoreClosed("store is closed")
            with guard():
                return fn(self, *args, **kwargs)
    return call

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import corpus as fmt
from . import corpus_write_native as native_write
from .config import Config
from .journal import Journal, JournalEntry
from .storage import CorpusBackend
from . import tenant_writer

log = logging.getLogger(__name__)


class CorpusError(RuntimeError):
    pass


MONTH_ID_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
EDITOR_FILE_RE = re.compile(r"^([0-9]{4})-([0-9]{2})-([0-9]{2})\.md$", re.ASCII)
_ISO_DATE_IN_HEADING_RE = re.compile(r"\b([0-9]{4})-([0-9]{2})-([0-9]{2})\b")
_NAMED_DATE_IN_HEADING_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December) (\d{1,2}), (\d{4})\b"
)
_MONTH_NUM_BY_NAME = {calendar.month_name[i]: i for i in range(1, 13)}


@dataclass(frozen=True)
class CorpusDocument:
    """A discovered corpus document across editor, daily, or monthly layouts."""

    path: str
    kind: str  # "editor" | "daily" | "monthly"
    year: int
    month: int
    day: Optional[int]
    name: str


def parse_editor_filename(name: str) -> Optional[date]:
    """Parse ``YYYY-MM-DD.md`` into a valid calendar date in [2000, 2100], or None."""
    m = EDITOR_FILE_RE.match(name or "")
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if y < 2000 or y > 2100 or not (1 <= mo <= 12):
        return None
    try:
        return date(y, mo, d)
    except ValueError:
        return None


def _heading_date(line: str) -> Optional[date]:
    """Extract a valid calendar date from a ``# ...`` or ``## ...`` heading line."""
    if not (line.startswith("# ") or line.startswith("## ")):
        return None
    iso = _ISO_DATE_IN_HEADING_RE.search(line)
    if iso:
        try:
            return date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
        except ValueError:
            return None
    named = _NAMED_DATE_IN_HEADING_RE.search(line)
    if named:
        mo = _MONTH_NUM_BY_NAME.get(named.group(1))
        if mo:
            try:
                return date(int(named.group(3)), mo, int(named.group(2)))
            except ValueError:
                return None
    return None


def _ensure_editor_heading(text: str, day: date) -> str:
    """Synthesize ``# YYYY-MM-DD`` when an editor file lacks a date heading for ``splitDays()``."""
    stripped = text.strip()
    if not stripped:
        return ""
    first_line = stripped.splitlines()[0].strip()
    if _heading_date(first_line) == day:
        return stripped
    return f"# {day.isoformat()}\n\n{stripped}"


def _strip_day_heading(text: str) -> str:
    """Strip a single leading day heading line so identical entries across layouts dedup."""
    stripped = text.strip()
    if not stripped:
        return ""
    lines = stripped.splitlines()
    if _heading_date(lines[0].strip()) is not None:
        return "\n".join(lines[1:]).strip()
    return stripped


def _dedup_key(text: str) -> str:
    return _strip_day_heading(text)


def _split_month_days(text: str, year: int, month: int) -> Tuple[str, Dict[int, List[str]]]:
    """Split a monthly document into (preamble, {day_number: [block, ...]}) by day headings."""
    preamble_lines: List[str] = []
    by_day: Dict[int, List[str]] = {}
    current_day: Optional[int] = None
    buf: List[str] = []

    def flush() -> None:
        nonlocal buf
        block = "\n".join(buf).strip()
        buf = []
        if not block:
            return
        if current_day is None:
            preamble_lines.append(block)
        else:
            by_day.setdefault(current_day, []).append(block)

    for raw in text.splitlines():
        hd = _heading_date(raw.strip())
        if hd is not None and hd.year == year and hd.month == month:
            flush()
            current_day = hd.day
            buf.append(raw)
        else:
            buf.append(raw)
    flush()
    return "\n\n".join(preamble_lines).strip(), by_day


class EditConflict(CorpusError):
    """The exchange changed since the client loaded it (stale base hash)."""

    def __init__(
        self,
        current_hash: Optional[str],
        current_text: Optional[str],
        message: str = "The entry changed since it was opened; reload and retry",
    ):
        super().__init__(message)
        self.current_hash = current_hash
        self.current_text = current_text


class PermanentApplyError(CorpusError):
    """A journal entry that can never succeed on retry (target gone or malformed)."""


def sanitize_index_ops(ops, section: str = "", quiet: bool = False) -> list:
    """Keep only well-formed index edit ops: dicts with a string `text` (and a
    string `replacement` when present). Anything else is dropped and logged so
    a malformed model reply can never be journaled as a poison entry."""
    if not ops:
        return []
    if not isinstance(ops, list):
        if not quiet:
            log.warning("index_update %s: dropped non-list ops (%s)", section, type(ops).__name__)
        return []
    kept = [
        op for op in ops
        if isinstance(op, dict) and isinstance(op.get("text"), str)
        and ("replacement" not in op or isinstance(op["replacement"], str))
    ]
    if len(kept) != len(ops) and not quiet:
        log.warning("index_update %s: dropped %d malformed op(s)", section, len(ops) - len(kept))
    return kept


class StoreClosed(CorpusError):
    """The tenant store was closed (e.g. tenant deleted); no further writes."""


# R9 S6b (main mode only; app.py sets it when this app is the Rust process's child): a journal row
# this store did not just enqueue itself is a replay, and marks the document it writes dirty, as the
# parent's replay does. With Python as the main process every replay runs right after a sweep, so
# it marks nothing (False: unchanged).
REPLAY_MARKS = False

MAX_APPLY_ATTEMPTS = 20
# After a transient (storage/network) failure, apply_pending is a no-op for
# this long so appends during an outage do not hammer the backend.
TRANSIENT_RETRY_COOLDOWN_S = 30.0


def is_transient_failure(exc: Optional[BaseException]) -> bool:
    """True for storage/network outages that may succeed later.

    Such errors never count towards quarantine: an outage of any length must
    not retire a user's exchange. Covers StorageUnavailable (an OSError),
    OSError/ConnectionError/TimeoutError, httpx transport errors and HTTP
    5xx/429 responses surfaced via raise_for_status().
    """
    seen = 0
    while exc is not None and seen < 8:
        if isinstance(exc, (OSError, ConnectionError, TimeoutError)):
            return True
        try:
            import httpx  # optional at import time for local-only installs
        except ImportError:  # pragma: no cover
            httpx = None
        if httpx is not None:
            if isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
                return True
            if isinstance(exc, httpx.HTTPStatusError):
                code = exc.response.status_code if exc.response is not None else 0
                return code == 429 or code >= 500
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


class CorpusStore:
    def __init__(self, cfg: Config, backend: CorpusBackend, journal: Journal):
        # D5: the tenant writer lock (shared with the Rust process for a writer tenant), then the
        # store's RLock. app.py sets .tenant on tenant states.
        self._write_lock = tenant_writer.TenantWriteLock()
        self._corpus_write_impl = native_write.implementation()
        self.closed = False
        self.cfg = cfg
        self.backend = backend
        self.dav = backend  # one-release compatibility for integrations/tests
        self.journal = journal
        self._clock = time.monotonic
        self._transient_until = 0.0
        self.remote_root = (cfg.get("corpus.root") or cfg.get("corpus.webdav.remote_root") or "").strip("/")
        self.monthly_prefix = cfg.get("corpus.monthly_prefix") or ""
        self.entry_layout = str(cfg.get("corpus.entry_layout", "monthly")).strip().lower()
        if self.entry_layout not in ("daily", "monthly"):
            raise ValueError("corpus.entry_layout must be 'daily' or 'monthly'")
        self.entries_prefix = cfg.get("corpus.entries_prefix") or "Entries"
        self.index_file = cfg.get("corpus.index_file") or "INDEX.md"
        # Month-file naming template (default preserves the original 2026-09 style).
        # Example for human-named corpora: "Diary - {month_name} {year}.md"
        # Recognized fields: {year} {month02} {month} {month_name}. The default
        # uses {month02} (NOT the old {month:02d} format-spec style): the two
        # render identically, but only named fields are recognized by
        # list_months, so a format-spec default would write files it could
        # never list back. Legacy format-spec templates are normalized below.
        raw_template = cfg.get("corpus.month_file_template") or "{year}-{month02}.md"
        self.month_file_template = raw_template.replace("{month:02d}", "{month02}")
        # INDEX.md standing sections can be disabled entirely (corpora that manage
        # their own index / don't use one). Default: enabled (original behavior).
        self.index_enabled = bool(cfg.get("corpus.index_enabled", True))

    def require_write_transform(self) -> None:
        """Refuse known native outages before companion inference starts."""
        if self._corpus_write_impl == "rust":
            native_write.transform("prepare_append", time_token="00:00", topic="", me="",
                                   assistant="", xid="00000000-0000-4000-8000-000000000000")

    # ---------------- paths ----------------

    def month_filename(self, day: date) -> str:
        return self.month_file_template.format(
            year=day.year,
            month=day.month,
            month02=f"{day.month:02d}",
            month_name=day.strftime("%B"),
        )

    def _join(self, *parts: str) -> str:
        return "/".join(p.strip("/") for p in [self.remote_root, *parts] if p)

    def month_path(self, day: date) -> str:
        return self._join(self.monthly_prefix, self.month_filename(day))

    def daily_filename(self, day: date) -> str:
        return f"{day.strftime('%B')} {day.day}, {day.year}.md"

    def daily_path(self, day: date) -> str:
        return self._join(
            self.entries_prefix,
            str(day.year),
            day.strftime("%B"),
            self.daily_filename(day),
        )

    def editor_path(self, day: date) -> str:
        return self._join(self.entries_prefix, f"{day.isoformat()}.md")

    def document_path(self, day: date) -> str:
        return self.daily_path(day) if self.entry_layout == "daily" else self.month_path(day)

    def index_path(self) -> str:
        return self._join(self.monthly_prefix, self.index_file)

    # ---------------- reads ----------------

    def read_month(self, day: date) -> Tuple[Optional[str], Optional[str]]:
        # Compatibility name: in daily layout this reads the day's document.
        return self.backend.get_text(self.document_path(day))

    def read_index(self) -> Tuple[Optional[str], Optional[str]]:
        return self.backend.get_text(self.index_path())

    def month_label(self, day: date) -> str:
        return day.strftime("%B %Y")

    # ---------------- month browsing (read-only) ----------------

    def _month_template_regex(self) -> re.Pattern:
        template = self.month_file_template
        pattern = re.escape(template)
        pattern = pattern.replace(re.escape("{year}"), r"(?P<year>[0-9]{4})")
        pattern = pattern.replace(re.escape("{month02}"), r"(?P<month02>[0-9]{2})")
        pattern = pattern.replace(re.escape("{month}"), r"(?P<month>[0-9]{1,2})")
        pattern = pattern.replace(re.escape("{month_name}"), rf"(?P<month_name>{month_name_pattern()})")
        return re.compile(f"^{pattern}$", re.ASCII)

    def _parse_month_filename(self, name: str, rx: re.Pattern) -> Optional[Tuple[int, int]]:
        if name == self.index_file:
            return None
        m = rx.match(name)
        if not m:
            return None
        gd = m.groupdict()
        try:
            year = int(gd["year"])
            if gd.get("month_name"):
                month = next(
                    (i for i, mn in enumerate(calendar.month_name) if mn.lower() == gd["month_name"].lower()),
                    None,
                )
                if month is None:
                    return None
            elif gd.get("month02"):
                month = int(gd["month02"])
            elif gd.get("month"):
                month = int(gd["month"])
            else:
                month = 1  # lone {year} template
        except (TypeError, ValueError):
            return None
        if not (1 <= month <= 12) or year < 2000 or year > 2100:
            return None
        return year, month

    def discover_documents(
        self,
        year: Optional[int] = None,
        month: Optional[int] = None,
        errors: Optional[list] = None,
    ) -> List[CorpusDocument]:
        """Single discovery path for all corpus documents across editor, daily, and monthly layouts."""
        docs: List[CorpusDocument] = []
        target_ym = (year, month) if (year is not None and month is not None) else None

        # 1. Entries/ root: editor files (Entries/YYYY-MM-DD.md) and daily year subdirs.
        entries_root = self._join(self.entries_prefix)
        entries_items: list = []
        try:
            entries_items = self.backend.list_dir(entries_root)
        except Exception as exc:  # noqa: BLE001
            log.debug("entries dir listing skipped for %s: %s", entries_root, exc)
            if errors is not None:
                errors.append(exc)

        for item in entries_items:
            if item.get("is_dir"):
                continue
            name = item.get("name") or ""
            d = parse_editor_filename(name)
            if d is None:
                continue
            if target_ym is not None and (d.year, d.month) != target_ym:
                continue
            docs.append(CorpusDocument(
                path=item.get("path") or self.editor_path(d),
                kind="editor",
                year=d.year,
                month=d.month,
                day=d.day,
                name=name,
            ))

        # 2. Daily layout: Entries/YYYY/MonthName/MonthName D, YYYY.md
        if target_ym is not None:
            y, m = target_ym
            month_name = date(y, m, 1).strftime("%B")
            month_dir = self._join(self.entries_prefix, str(y), month_name)
            daily_rx = re.compile(rf"^{re.escape(month_name)} (\d{{1,2}}), {y}\.md$")
            try:
                for item in self.backend.list_dir(month_dir):
                    name = item.get("name") or ""
                    match = daily_rx.match(name)
                    if item.get("is_dir") or not match:
                        continue
                    day_num = int(match.group(1))
                    if 1 <= day_num <= calendar.monthrange(y, m)[1]:
                        d = date(y, m, day_num)
                        docs.append(CorpusDocument(
                            path=item.get("path") or self.daily_path(d),
                            kind="daily",
                            year=y,
                            month=m,
                            day=day_num,
                            name=name,
                        ))
            except Exception as exc:  # noqa: BLE001
                log.debug("daily month dir listing skipped for %s: %s", month_dir, exc)
                if errors is not None:
                    errors.append(exc)
        else:
            for year_entry in entries_items:
                y_name = year_entry.get("name") or ""
                if not year_entry.get("is_dir") or not re.fullmatch(r"\d{4}", y_name):
                    continue
                y = int(y_name)
                if y < 2000 or y > 2100:
                    continue
                try:
                    month_entries = self.backend.list_dir(year_entry.get("path") or self._join(self.entries_prefix, y_name))
                except Exception as exc:  # noqa: BLE001
                    log.debug("daily year dir listing skipped for %s: %s", y_name, exc)
                    if errors is not None:
                        errors.append(exc)
                    continue
                for month_entry in month_entries:
                    m_name = month_entry.get("name") or ""
                    if not month_entry.get("is_dir") or m_name not in calendar.month_name:
                        continue
                    m = list(calendar.month_name).index(m_name)
                    month_dir = month_entry.get("path") or self._join(self.entries_prefix, y_name, m_name)
                    daily_rx = re.compile(rf"^{re.escape(m_name)} (\d{{1,2}}), {y}\.md$")
                    try:
                        for item in self.backend.list_dir(month_dir):
                            name = item.get("name") or ""
                            match = daily_rx.match(name)
                            if item.get("is_dir") or not match:
                                continue
                            day_num = int(match.group(1))
                            if 1 <= day_num <= calendar.monthrange(y, m)[1]:
                                d = date(y, m, day_num)
                                docs.append(CorpusDocument(
                                    path=item.get("path") or self.daily_path(d),
                                    kind="daily",
                                    year=y,
                                    month=m,
                                    day=day_num,
                                    name=name,
                                ))
                    except Exception as exc:  # noqa: BLE001
                        log.debug("daily month dir listing skipped for %s: %s", month_dir, exc)
                        if errors is not None:
                            errors.append(exc)

        # 3. Monthly layout: monthly_prefix/<month_file_template>
        rx = self._month_template_regex()
        try:
            monthly_entries = self.backend.list_dir(self._join(self.monthly_prefix))
        except Exception as exc:  # noqa: BLE001
            log.warning("month listing failed (degrading to empty): %s", exc)
            if errors is not None:
                errors.append(exc)
            monthly_entries = []
        seen_monthly_paths = set()
        for entry in monthly_entries:
            if entry.get("is_dir"):
                continue
            name = entry.get("name") or ""
            ym = self._parse_month_filename(name, rx)
            if ym is None:
                continue
            if target_ym is not None and ym != target_ym:
                continue
            y, m = ym
            m_path = entry.get("path") or self.month_path(date(y, m, 1))
            seen_monthly_paths.add(m_path)
            docs.append(CorpusDocument(
                path=m_path,
                kind="monthly",
                year=y,
                month=m,
                day=None,
                name=name,
            ))
        if target_ym is not None and self.entry_layout == "monthly":
            y, m = target_ym
            first = date(y, m, 1)
            default_month_path = self.month_path(first)
            if default_month_path not in seen_monthly_paths:
                docs.append(CorpusDocument(
                    path=default_month_path,
                    kind="monthly",
                    year=y,
                    month=m,
                    day=None,
                    name=self.month_filename(first),
                ))

        kind_order = {"editor": 0, "daily": 1, "monthly": 2}
        docs.sort(key=lambda doc: (doc.year, doc.month, doc.day or 0, kind_order[doc.kind], doc.path))
        return docs

    # ---------------- month browsing (read-only) ----------------

    def read_month_text(self, year: int, month: int, include_xids: bool = False) -> str:
        """A whole month's text for display across editor, daily, and monthly layouts.

        Precedence & dedup rule: never drop content. When the same day exists in
        more than one layout, identical content (after stripping any leading day
        heading) is deduplicated keeping the highest-precedence copy (editor >
        daily > monthly); differing content is included with editor first, then
        daily, then monthly. Editor files without a date heading get a
        synthesized ``# YYYY-MM-DD`` heading so the web ``splitDays()`` parses them.
        """
        docs = self.discover_documents(year=year, month=month)
        if not docs:
            return ""
        texts = self._read_many([doc.path for doc in docs])

        preamble_parts: List[str] = []
        kind_order = {"editor": 0, "daily": 1, "monthly": 2}
        per_day: Dict[int, List[Tuple[int, str]]] = {}
        try:
            for doc, raw in zip(docs, texts):
                if isinstance(raw, Exception):
                    raise raw
                if not raw:
                    continue
                cleaned = (raw if include_xids else fmt.strip_markers(raw)).strip()
                if not cleaned:
                    continue
                if doc.kind == "editor" and doc.day is not None:
                    cleaned = _ensure_editor_heading(cleaned, date(year, month, doc.day))
                    if cleaned:
                        per_day.setdefault(doc.day, []).append((kind_order["editor"], cleaned))
                elif doc.kind == "daily" and doc.day is not None:
                    per_day.setdefault(doc.day, []).append((kind_order["daily"], cleaned))
                else:
                    preamble, by_day = _split_month_days(cleaned, year, month)
                    if preamble:
                        preamble_parts.append(preamble)
                    for d_num, blocks in by_day.items():
                        for block in blocks:
                            per_day.setdefault(d_num, []).append((kind_order["monthly"], block))
        except Exception as exc:  # noqa: BLE001
            log.warning("month read failed (degrading to partial/empty): %s", exc)

        parts: List[str] = list(preamble_parts)
        for d_num in sorted(per_day):
            seen_keys = set()
            for _, block in sorted(per_day[d_num], key=lambda item: item[0]):
                key = _dedup_key(block)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                parts.append(block)
        return "\n\n".join(part for part in parts if part)

    def _read_many(self, paths: List[str]) -> list:
        """Read files in order. Remote backends that declare concurrent_reads fetch
        several at once: a month of daily files was up to 31 sequential round trips.
        A failed read is returned in place so callers keep their partial-read policy."""
        def one(path):
            try:
                return self.backend.get_text(path)[0]
            except Exception as exc:  # noqa: BLE001
                return exc
        workers = int(getattr(self.backend, "concurrent_reads", 0) or 0)
        if workers <= 1 or len(paths) <= 1:
            out = []
            for path in paths:
                out.append(one(path))
                if isinstance(out[-1], Exception):
                    break
            return out
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, len(paths))) as pool:
            return list(pool.map(one, paths))

    def list_months(self) -> List[dict]:
        """Months that actually have a corpus file (editor, daily, or monthly), oldest first."""
        by_ym: Dict[Tuple[int, int], dict] = {}
        for doc in self.discover_documents():
            key = (doc.year, doc.month)
            if key not in by_ym:
                if doc.kind == "monthly":
                    file_ref = doc.name
                elif doc.kind == "daily":
                    file_ref = self._join(self.entries_prefix, str(doc.year), date(doc.year, doc.month, 1).strftime("%B"))
                else:
                    file_ref = doc.path
                by_ym[key] = {
                    "id": f"{doc.year:04d}-{doc.month:02d}",
                    "label": date(doc.year, doc.month, 1).strftime("%B %Y"),
                    "file": file_ref,
                }
            elif doc.kind == "monthly":
                by_ym[key]["file"] = doc.name
        return [by_ym[k] for k in sorted(by_ym)]

    # ---------------- guarded remote writes ----------------

    def _guarded_write(
        self,
        path: str,
        mutate: Callable[[Optional[str]], Tuple[Optional[str], bool]],
        max_attempts: int = 5,
    ) -> Tuple[bool, Optional[str]]:
        """ETag-guarded create/modify loop. mutate(current_text) -> (new_text, changed).

        On 412 (concurrent change), re-GETs and re-runs mutate against fresh content —
        the mutate function must be idempotent w.r.t. already-applied content.
        Returns (applied, final_etag).
        """
        for attempt in range(max_attempts):
            text, etag = self.backend.get_text(path)
            new_text, changed = mutate(text)
            if not changed:
                return True, etag  # nothing to do (already applied)
            ok, new_etag, status = self.backend.put(
                path,
                (new_text or "").encode("utf-8"),
                if_match=etag,
            )
            if ok:
                return True, new_etag
            log.warning("write conflict on %s (status %s), attempt %d", path, status, attempt + 1)
        raise CorpusError(f"could not write {path} after {max_attempts} attempts (persistent conflict)")

    # ---------------- exchange logging ----------------

    @serialized
    def log_exchange(
        self,
        day: date,
        sub_header: str,
        me_text: str,
        claude_text: str,
        now: Optional[datetime] = None,
        xid: Optional[str] = None,
    ) -> str:
        """Durably record the intent to log an exchange, then apply it. Returns the xid.

        A caller-chosen ``xid`` makes a retried request idempotent: the applier skips a document
        that already carries the marker, so a replay never logs the text twice.
        """
        if xid is None:
            xid = str(uuid.uuid4())
        else:
            existing, _ = self.backend.get_text(self.document_path(day))
            if existing is not None and fmt.has_marker(existing, xid):
                return xid
        if self._corpus_write_impl == "rust":
            prepared = native_write.transform(
                "prepare_append", time_token=(now or datetime.now()).strftime("%H:%M"),
                topic=sub_header, me=me_text, assistant=claude_text, xid=xid,
            )
            body, header_text = prepared["body"], prepared["sub_header"]
        else:
            body = fmt.render_exchange(me_text, claude_text, xid)
            rendered_header = fmt.render_subsection_header(now=now, topic=sub_header)
            # store the header TEXT (no '### ' prefix) — the appender adds the prefix
            header_text = rendered_header[4:] if rendered_header.startswith("### ") else rendered_header
        # Existing journals/corpora are not migrated. Persist the decision with
        # the exchange so partial scaffold writes are retried after a crash.
        scaffold = not self.journal.has_exchange() and not self.list_months()
        exchange_jid = self.journal.enqueue(
            "exchange",
            {
                "scaffold": scaffold,
                "xid": xid,
                "day": day.isoformat(),
                "sub_header": header_text,
                "body": body,
                "month": self.month_filename(day),
                "document": self.document_path(day),
                "month_label": self.month_label(day),
            },
        )
        own = {exchange_jid}
        # Register the month link too (applier dedupes; harmless if the link exists).
        # Skipped entirely when the corpus runs without an INDEX.md.
        if self.index_enabled and self.entry_layout == "monthly":
            own.add(self.journal.enqueue(
                "index_month",
                {"month": self.month_filename(day), "label": self.month_label(day)},
            ))
        self._apply_own(own)
        if self._corpus_write_impl == "rust" and not self.journal.is_applied(exchange_jid):
            raise native_write.NativeWriteUnavailable(
                "Diary exchange is pending; the save outcome is uncertain until journal replay"
            )
        return xid

    @serialized
    def update_standing_sections(self, open_question_ops: list, timeline_ops: list, today: str) -> Optional[str]:
        """Enqueue + apply INDEX.md standing-section edits. Returns journal id."""
        if not self.index_enabled:
            return None
        open_question_ops = sanitize_index_ops(open_question_ops, "open_questions")
        timeline_ops = sanitize_index_ops(timeline_ops, "timeline")
        if not open_question_ops and not timeline_ops:
            return None
        jid = self.journal.enqueue(
            "index_update",
            {"open_questions": open_question_ops, "timeline": timeline_ops, "today": today},
        )
        self._apply_own({jid})
        return jid

    # ---------------- editing ----------------

    @serialized
    def edit_exchange(self, xid: str, new_me: str, new_claude: str, month: Optional[str] = None, base_hash: Optional[str] = None) -> str:
        """Durably record + apply a human-initiated correction to one logged exchange.

        The edit intent goes through the same write-ahead journal as appends, then
        applies via the same ETag-guarded write — there is no unguarded path. The
        exchange keeps its xid marker, so replays and further edits stay safe.

        month (YYYY-MM) narrows the document search when the caller knows it (the
        UI always does); without it, all corpus documents are scanned newest-first.
        Returns the document path that was edited.

        The xid is located synchronously BEFORE anything is enqueued, so a bad id
        fails fast here instead of leaving a permanently-retrying journal entry.
        The apply step still re-discovers (replay after a crash cannot rely on
        this call's pre-check) — a race between check and apply merely leaves the
        entry pending for the next apply_pending, which is the safe direction.

        base_hash (optional) is the fmt.exchange_hash the client saw when it
        opened the editor. When given and the exchange has changed since (a
        second tab saved first), EditConflict is raised and nothing is
        enqueued. Omitting it keeps the legacy last-write-wins behaviour for
        older clients.

        Returns (document path, owning day ISO, post-edit exchange hash).
        """
        if month is not None and not MONTH_ID_RE.fullmatch(month):
            raise ValueError("month must be YYYY-MM")
        found = self._find_document_with_xid(xid, month)
        if found is None:
            raise CorpusError(f"no corpus document contains exchange {xid}")
        original, _ = self.backend.get_text(found[0])
        if self._corpus_write_impl == "rust":
            inspected = native_write.transform("inspect_edit", current=original, xid=xid,
                                               new_me=new_me, new_assistant=new_claude)
            edited = inspected["edited_text"] if inspected["found"] else None
            current_hash = inspected["current_hash"]
            current_text = inspected["current_text"]
            edited_hash = inspected["edited_hash"]
        else:
            edited = None if original is None else fmt.replace_exchange_text(original, xid, new_me, new_claude)
            current_hash = fmt.exchange_hash(original, xid) if edited is not None else None
            current_text = fmt.exchange_text(original, xid) if edited is not None else None
            edited_hash = fmt.exchange_hash(edited, xid) if edited is not None else None
        if edited is None:
            raise CorpusError("The entry cannot be edited safely: malformed or missing block")
        if base_hash is not None:
            if current_hash != base_hash.strip().lower():
                raise EditConflict(current_hash, current_text)
            queued = self.journal.unapplied_exchange_edit(xid)
            if queued is not None:
                # The caller's base matches current storage, but an earlier edit
                # for this same exchange is still queued (e.g. mid transient-
                # failure cooldown): applying it after this one lands would
                # silently discard whichever write applies second. We cannot
                # cheaply know the hash the queued edit will produce without
                # re-deriving it here, so treat it as a conflict outright.
                queued_new_me = queued.payload.get("new_me")
                queued_new_claude = queued.payload.get("new_claude")
                if self._corpus_write_impl == "rust":
                    queued_inspected = native_write.transform("inspect_edit", current=original, xid=xid,
                                                              new_me=queued_new_me, new_assistant=queued_new_claude)
                    queued_hash = queued_inspected["edited_hash"] if queued_inspected["found"] else None
                else:
                    queued_result = fmt.replace_exchange_text(original, xid, queued_new_me, queued_new_claude)
                    queued_hash = fmt.exchange_hash(queued_result, xid) if queued_result else None
                if queued_hash is None or queued_hash != base_hash.strip().lower():
                    raise EditConflict(
                        current_hash,
                        current_text,
                        message="An edit for this exchange is still queued; reload and retry",
                    )
        payload = {"xid": xid, "new_me": new_me, "new_claude": new_claude}
        if month:
            payload["month"] = month
        jid = self.journal.enqueue("exchange_edit", payload)
        self.apply_pending()
        if not self.journal.is_applied(jid):
            raise CorpusError("Correction is queued but could not be saved yet. It will retry when storage is available.")
        path, day = found
        return path, day.isoformat(), edited_hash

    def _documents_for_month(
        self, month_id: str, errors: Optional[list] = None
    ) -> List[Tuple[str, date]]:
        """(document path, owning day) pairs for a YYYY-MM month id."""
        year, mon = int(month_id[:4]), int(month_id[5:7])
        discovered = self.discover_documents(year=year, month=mon, errors=errors)
        return [(doc.path, date(doc.year, doc.month, doc.day or 1)) for doc in discovered]

    def _find_document_with_xid(
        self, xid: str, month: Optional[str] = None, errors: Optional[list] = None
    ) -> Optional[Tuple[str, date]]:
        """Newest-first scan for the document containing an exchange marker.

        Edits overwhelmingly target recent entries, so months are walked in
        reverse; without a month hint this remains O(months) GETs — acceptable
        for an explicit, human-initiated action. Returns (path, owning day).
        """
        if month:
            candidates = self._documents_for_month(month, errors)
        else:
            candidates = []
            for m in reversed(self.list_months()):
                docs = self._documents_for_month(m["id"], errors)
                candidates.extend(reversed(docs))
        for path, day in candidates:
            try:
                text, _ = self.backend.get_text(path)
            except Exception as exc:  # noqa: BLE001 — unreachable doc: keep scanning
                log.warning("edit discovery: read failed for %s: %s", path, exc)
                if errors is not None:
                    errors.append(exc)
                continue
            if text and fmt.has_marker(text, xid):
                return path, day
        return None

    def _apply_exchange_edit(self, entry: JournalEntry) -> None:
        p = entry.payload
        xid = p["xid"]
        scan_errors: list = []
        found = self._find_document_with_xid(xid, p.get("month"), scan_errors)
        if found is None:
            if scan_errors:  # storage trouble during the scan: may succeed later
                raise CorpusError(
                    f"no corpus document contains exchange {xid} (scan incomplete)"
                ) from scan_errors[0]
            raise PermanentApplyError(f"no corpus document contains exchange {xid}")
        target, day = found
        self.journal.mark_dirty(target)

        def mutate(current: Optional[str]) -> Tuple[Optional[str], bool]:
            if current is None:
                raise PermanentApplyError("The entry no longer exists")
            if self._corpus_write_impl == "rust":
                result = native_write.transform("apply_edit", current=current, xid=xid,
                                                new_me=p["new_me"], new_assistant=p["new_claude"])
                if not result["found"]:
                    raise PermanentApplyError("The entry cannot be edited safely: malformed or missing block")
                return result["text"], result["changed"]
            new_text = fmt.replace_exchange_text(current, xid, p["new_me"], p["new_claude"])
            if new_text is None:
                raise PermanentApplyError("The entry cannot be edited safely: malformed or missing block")
            if new_text == current:
                return current, False  # nothing to do (already applied — replay safe)
            return new_text, True

        self._guarded_write(target, mutate)
        log.info("exchange %s edited in %s", xid, target)

    # ---------------- appliers ----------------

    _KNOWN_KINDS = ("exchange", "exchange_edit", "index_month", "index_update")

    def _is_permanent_failure(self, entry: JournalEntry, exc: Optional[BaseException] = None) -> bool:
        """Return True if the entry will never succeed on retry.

        Covers bad kinds/payloads, appliers that signal PermanentApplyError, and
        entries that already failed MAX_APPLY_ATTEMPTS times, so one entry can
        never block the journal forever.
        """
        if isinstance(exc, StoreClosed):
            return False
        if isinstance(exc, PermanentApplyError):
            return True
        if is_transient_failure(exc):
            return False  # outages never quarantine, however long they last
        # Shape errors from an applier are deterministic: retrying cannot help.
        if isinstance(exc, (TypeError, AttributeError, KeyError)):
            return True
        if entry.attempts + 1 >= MAX_APPLY_ATTEMPTS:
            return True
        if entry.kind not in self._KNOWN_KINDS:
            return True
        p = entry.payload
        try:
            if entry.kind == "exchange":
                date.fromisoformat(p["day"])
                p["xid"]
                p["sub_header"]
                p["body"]
            elif entry.kind == "exchange_edit":
                p["xid"]
                p["new_me"]
                p["new_claude"]
            elif entry.kind == "index_month":
                p["label"]
                p["month"]
            elif entry.kind == "index_update":
                for key in ("open_questions", "timeline"):
                    ops = p.get(key) or []
                    if not isinstance(ops, list) or sanitize_index_ops(ops, key, quiet=True) != ops:
                        return True
        except (KeyError, ValueError, TypeError, AttributeError):
            return True
        return False

    def _apply_own(self, ids: set) -> None:
        """apply_pending right after enqueueing `ids`: their first application is not a replay
        (REPLAY_MARKS); a row of them still pending afterwards is one when it is applied later."""
        self.__dict__.setdefault("_own_rows", set()).update(ids)
        try:
            self.apply_pending()
        finally:
            self._own_rows.difference_update(ids)

    def _mark_replay(self, entry: JournalEntry, path: str) -> None:
        if REPLAY_MARKS and entry.id not in self.__dict__.get("_own_rows", ()):
            self.journal.mark_dirty(path)

    @serialized
    def apply_pending(self, limit: int = 100, force: bool = False) -> int:
        """Apply all unapplied journal entries in order. Returns count applied now.

        After a transient failure, calls within TRANSIENT_RETRY_COOLDOWN_S are
        skipped (entries stay pending) unless force=True.
        """
        applied = 0
        if not force and self._clock() < self._transient_until:
            return 0
        quarantined_this_pass: set = set()
        for entry in self.journal.unapplied(limit=limit):
            if entry.id in quarantined_this_pass:
                # Already retired below as a dependent of an earlier
                # quarantined entry with the same xid (#200); skip re-applying.
                continue
            try:
                self._apply_entry(entry)
                self.journal.mark_applied(entry.id)
                applied += 1
            except Exception as exc:  # noqa: BLE001 — keep trying remaining entries
                if self._is_permanent_failure(entry, exc):
                    log.error(
                        "journal entry %s (kind=%s) quarantined — permanent failure: %s",
                        entry.id, entry.kind, exc,
                    )
                    # Row stays in the journal (applied=1, last_error kept) for inspection.
                    self.journal.quarantine(entry.id, f"quarantined: {exc}")
                    self._quarantine_dependents(entry, quarantined_this_pass)
                else:
                    log.error("journal entry %s failed: %s", entry.id, exc)
                    self.journal.mark_failed(entry.id, str(exc))
                    if is_transient_failure(exc):
                        self._transient_until = self._clock() + TRANSIENT_RETRY_COOLDOWN_S
                    break  # preserve ordering: an older failed correction must not overwrite a newer one later
        return applied

    def _quarantine_dependents(self, entry: JournalEntry, quarantined_this_pass: set) -> None:
        """When ``entry`` is quarantined (#200), also quarantine every later,
        still-unapplied journal entry that shares its xid.

        A later entry with the same xid (e.g. a queued exchange_edit) is a
        correction to the exchange ``entry`` was trying to write; if the
        original can never apply, replaying the dependent edit later would
        either fail identically or, worse, silently apply against stale
        content. Quarantining them together, in the same pass, keeps the
        journal from getting stuck retrying entries that can never succeed
        and makes the dependency explicit in last_error.
        """
        xid = entry.payload.get("xid") if isinstance(entry.payload, dict) else None
        if not xid:
            return
        after_rowid = self.journal.rowid_of(entry.id)
        for dependent in self.journal.unapplied_after_with_xid(after_rowid, xid):
            if dependent.id in quarantined_this_pass:
                continue
            log.error(
                "journal entry %s (kind=%s) quarantined — depends on quarantined %s",
                dependent.id, dependent.kind, entry.id,
            )
            self.journal.quarantine(dependent.id, f"quarantined: depends on quarantined {entry.id}")
            quarantined_this_pass.add(dependent.id)

    def _apply_entry(self, entry: JournalEntry) -> None:
        if entry.kind == "exchange":
            self._apply_exchange(entry)
        elif entry.kind == "exchange_edit":
            self._apply_exchange_edit(entry)
        elif entry.kind == "index_month":
            self._apply_month_registration(entry)
        elif entry.kind == "index_update":
            self._apply_index_update(entry)
        else:
            raise CorpusError(f"unknown journal kind: {entry.kind}")

    def _apply_exchange(self, entry: JournalEntry) -> None:
        p = entry.payload
        day = date.fromisoformat(p["day"])
        xid = p["xid"]
        sub_header = p["sub_header"]
        body = p["body"]
        path = self.document_path(day)

        def mutate(current: Optional[str]) -> Tuple[Optional[str], bool]:
            if self._corpus_write_impl == "rust":
                result = native_write.transform(
                    "apply_append", current=current, day_header=fmt.canonical_day_header(day),
                    sub_header=sub_header, body=body, xid=xid,
                )
                return result["text"], result["changed"]
            if current is not None and fmt.has_marker(current, xid):
                return current, False  # already applied — replay safe
            return fmt.append_to_month_text(current, day, sub_header, body), True

        self._mark_replay(entry, path)
        self._guarded_write(path, mutate)
        if p.get("scaffold"):
            self._scaffold()
        log.info("exchange %s logged to %s", xid, path)

    def _scaffold(self) -> None:
        """Create-only seed files, inside the exchange's existing durable intent."""
        seeds = {
            self.entries_prefix: "Diary entries are saved in the configured daily or monthly layout.\n",
            "AI Memory": "Keep durable diary memory and context as Markdown files here.\n",
            "Raw Sources": "Keep original reference material for your diary here.\n",
        }
        for folder, seed in seeds.items():
            self._guarded_write(
                self._join(folder, "README.md"),
                lambda current, seed=seed: (seed, True) if current is None else (current, False),
            )

    def _apply_month_registration(self, entry: JournalEntry) -> None:
        p = entry.payload

        def mutate(current: Optional[str]) -> Tuple[Optional[str], bool]:
            idx = fmt.parse_index(current)
            if fmt.register_month(idx, p["label"], p["month"]):
                return idx.render(), True
            return current, False

        self._mark_replay(entry, self.index_path())
        self._guarded_write(self.index_path(), mutate)

    def _apply_index_update(self, entry: JournalEntry) -> None:
        p = entry.payload

        def mutate(current: Optional[str]) -> Tuple[Optional[str], bool]:
            idx = fmt.parse_index(current)
            changed = fmt.apply_index_edits(
                idx,
                open_question_ops=p.get("open_questions") or [],
                timeline_ops=p.get("timeline") or [],
                today=p.get("today"),
            )
            return (idx.render(), True) if changed else (current, False)

        self._mark_replay(entry, self.index_path())
        self._guarded_write(self.index_path(), mutate)

    # ---------------- context helpers ----------------

    def get_day_text(self, day: date, max_chars: Optional[int] = None, include_markers: bool = False) -> str:
        """The current day's log section across editor, daily, and monthly layouts.

        With include_markers=True the hidden xid markers are kept so the UI can
        key edit affordances to specific exchanges — never used for model context,
        which must stay free of markers.
        """
        from .corpus_parse import parse

        kind_order = {"editor": 0, "daily": 1, "monthly": 2}
        docs = sorted(
            (
                doc for doc in self.discover_documents(year=day.year, month=day.month)
                if doc.day == day.day or doc.day is None
            ),
            key=lambda doc: (kind_order[doc.kind], doc.path),
        )
        if not docs:
            return ""
        texts = self._read_many([doc.path for doc in docs])
        header = fmt.canonical_day_header(day)
        sections: List[str] = []
        seen_keys = set()
        parsed_any = False

        for doc, raw in zip(docs, texts):
            if isinstance(raw, Exception):
                log.warning("day-text read failed (degrading to partial/empty): %s", raw)
                continue
            if not raw:
                continue
            parsed_any = True
            parsed = parse(raw)
            matched_canonical = False
            for d in parsed.days:
                if d.header == header:
                    matched_canonical = True
                    parts = [d.header, ""]
                    for sub in d.subsections:
                        parts.append(f"### {sub.header}")
                        parts.append("")
                        for ex in sub.exchanges:
                            if ex.me:
                                parts.append(f"**Me:** {ex.me}")
                                parts.append("")
                            if ex.claude:
                                parts.append(f"**Assistant:** {ex.claude}")
                                parts.append("")
                            if include_markers and ex.xid:
                                parts.append(f"<!-- xid:{ex.xid} -->")
                                parts.append("")
                    rendered = "\n".join(parts).strip()
                    key = _dedup_key(rendered)
                    if rendered and key not in seen_keys:
                        seen_keys.add(key)
                        sections.append(rendered)
            if not matched_canonical and doc.kind == "editor":
                cleaned = (raw if include_markers else fmt.strip_markers(raw)).strip()
                rendered = _ensure_editor_heading(cleaned, day)
                key = _dedup_key(rendered)
                if rendered and key not in seen_keys:
                    seen_keys.add(key)
                    sections.append(rendered)

        if not parsed_any:
            # Like main: an empty day still probes the parser so a broken parser
            # raises ParseUnavailable instead of looking like an empty day.
            parse("")
        text = "\n\n".join(sections).strip()
        if max_chars and len(text) > max_chars:
            text = "(earlier exchanges today truncated)\n…" + text[-max_chars:]
        return text

    def get_standing_sections_text(self, max_chars: Optional[int] = None) -> str:
        if not self.index_enabled:
            return ""
        try:
            index_text, _ = self.read_index()
        except Exception as exc:  # noqa: BLE001
            log.warning("index read failed (degrading to empty): %s", exc)
            index_text = None
        idx = fmt.parse_index(index_text)
        out = fmt.IndexFile(
            preamble=idx.preamble, month_links=idx.month_links, sections=idx.sections
        ).render()
        if max_chars and len(out) > max_chars:
            out = out[:max_chars] + "\n…(standing sections truncated)"
        return out

    def new_xid(self) -> str:
        return str(uuid.uuid4())
