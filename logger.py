"""Application logging and the JSON question/retrieval log."""
import json
import logging
import os
import re
import threading
from datetime import datetime, timezone

import config

_lock = threading.Lock()
_SECRET = re.compile(r"gsk_[A-Za-z0-9_\-]+")


def redact(text: str) -> str:
    """Remove anything that looks like a Groq API key."""
    key = os.getenv("GROQ_API_KEY")
    if key:
        text = text.replace(key, "[REDACTED]")
    return _SECRET.sub("[REDACTED]", text)


class _RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def get_logger() -> logging.Logger:
    log = logging.getLogger("maintenance_rag")
    if not log.handlers:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(config.APP_LOG, encoding="utf-8")
        handler.setFormatter(_RedactingFormatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
    return log


def read_history() -> list[dict]:
    """Return all logged questions, oldest first."""
    try:
        data = json.loads(config.RETRIEVAL_LOG.read_text(encoding="utf-8") or "[]")
        if isinstance(data, list):
            return data
        raise ValueError("log root is not a list")
    except FileNotFoundError:
        return []
    except ValueError:
        # Keep the damaged file for inspection instead of overwriting it.
        backup = config.RETRIEVAL_LOG.with_suffix(f".corrupt-{datetime.now():%Y%m%d%H%M%S}.json")
        config.RETRIEVAL_LOG.replace(backup)
        get_logger().error("Retrieval log was corrupt; moved to %s", backup.name)
        return []


def log_interaction(question: str, chunks: list, answer: str, supported: bool) -> dict:
    """Append one question to logs/retrieval_logs.json."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question": redact(question),
        "document_names": sorted({c.filename for c in chunks}),
        "chunks": [
            {"chunk_id": c.chunk_id, "filename": c.filename, "page": c.page,
             "score": c.score, "excerpt": redact(c.text[:300])}
            for c in chunks
        ],
        "answer": redact(answer),
        "supported": supported,
    }
    with _lock:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        history = read_history() + [entry]
        temp = config.RETRIEVAL_LOG.with_suffix(".tmp")
        temp.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        temp.replace(config.RETRIEVAL_LOG)
    return entry
