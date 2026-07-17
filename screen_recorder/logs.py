"""In-app diagnostic log (UI + on-disk) for troubleshooting installs."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

_MAX_ENTRIES = 400
_lock = threading.Lock()
_entries: deque[dict] = deque(maxlen=_MAX_ENTRIES)
_log_path = Path.home() / ".local" / "share" / "vmss" / "vmss.log"
_session_t0: float | None = None


@dataclass
class LogEntry:
    time: str
    level: str
    message: str
    detail: str = ""


def log_path() -> Path:
    return _log_path


def clear_logs() -> None:
    with _lock:
        _entries.clear()


def begin_session(label: str = "session") -> str:
    """Reset relative timing used in +NNNms detail prefixes. Returns t0 ISO time."""
    global _session_t0
    _session_t0 = time.monotonic()
    return datetime.now().isoformat(timespec="milliseconds")


def elapsed_ms() -> int | None:
    if _session_t0 is None:
        return None
    return int((time.monotonic() - _session_t0) * 1000)


def list_logs() -> list[dict]:
    with _lock:
        return list(_entries)


def log(level: str, message: str, detail: str = "") -> dict:
    """Append a log entry and write to disk. Returns the entry dict."""
    level = (level or "info").lower()
    if level not in ("info", "warn", "error"):
        level = "info"
    ms = elapsed_ms()
    if ms is not None and detail:
        detail = f"+{ms}ms · {detail}"
    elif ms is not None:
        detail = f"+{ms}ms"
    now = datetime.now()
    entry = LogEntry(
        time=now.strftime("%H:%M:%S.") + f"{now.microsecond // 1000:03d}",
        level=level,
        message=(message or "").strip() or "(empty)",
        detail=(detail or "").strip(),
    )
    data = asdict(entry)
    with _lock:
        _entries.append(data)
        _write_disk(data)
    return data


def info(message: str, detail: str = "") -> dict:
    return log("info", message, detail)


def warn(message: str, detail: str = "") -> dict:
    return log("warn", message, detail)


def error(message: str, detail: str = "") -> dict:
    return log("error", message, detail)


def _write_disk(entry: dict) -> None:
    try:
        _log_path.parent.mkdir(parents=True, exist_ok=True)
        line = f"[{entry['time']}] {entry['level'].upper():5} {entry['message']}"
        if entry.get("detail"):
            # Keep multi-line details readable in the file.
            detail = entry["detail"].replace("\n", " | ")
            line = f"{line} — {detail}"
        with _log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        # Never let logging crash the app.
        pass
