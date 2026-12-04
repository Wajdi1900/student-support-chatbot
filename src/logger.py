"""Basic response logging (JSON Lines: one JSON object per line)."""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import config

# Safety net: if a key-like string ever ends up in a log line, mask it.
_KEY_PATTERN = re.compile(r"(sk-[A-Za-z0-9_\-]{12,}|sk-ant-[A-Za-z0-9_\-]{12,})")


def new_session_id() -> str:
    return uuid.uuid4().hex[:8]


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def redact(text: str) -> str:
    return _KEY_PATTERN.sub("[REDACTED-KEY]", text)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = redact(json.dumps(record, ensure_ascii=False, default=str))
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def log_chat(record: dict) -> None:
    """Append one chat turn to logs/chat_log.jsonl (never raises: logging must not break the app)."""
    try:
        append_jsonl(config.LOG_DIR / "chat_log.jsonl", {"timestamp_utc": now_utc(), **record})
    except Exception:
        pass
