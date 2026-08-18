"""
Lightweight per-key daily call tracker used by GeminiKeyPool to avoid
preferring keys that are probably already out of daily quota.
"""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path(os.environ.get("LOYALTY_DATA_DIR", "./data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
TRACKER_PATH = DATA_DIR / "gemini_quota_tracker.json"

# Default is intentionally high so tracking is advisory unless overridden.
DAILY_LIMIT_PER_KEY = int(os.environ.get("GEMINI_DAILY_CALL_LIMIT_PER_KEY", "1000000"))

_lock = threading.Lock()
_cache = None


def _today_utc() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _load() -> dict:
    global _cache
    if _cache is not None:
        return _cache
    if TRACKER_PATH.exists():
        try:
            with open(TRACKER_PATH, "r", encoding="utf-8") as f:
                _cache = json.load(f)
        except Exception:
            _cache = {}
    else:
        _cache = {}
    return _cache


def _save(data: dict):
    global _cache
    _cache = data
    try:
        with open(TRACKER_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        # Tracking is advisory only; never break pipeline flow on I/O issues.
        pass


def is_likely_exhausted(label: str) -> bool:
    with _lock:
        data = _load()
        today = _today_utc()
        counts = data.get(today, {})
        return counts.get(label, 0) >= DAILY_LIMIT_PER_KEY


def record_call(label: str):
    with _lock:
        data = _load()
        today = _today_utc()
        if today not in data:
            data.clear()
            data[today] = {}
        data[today][label] = data[today].get(label, 0) + 1
        _save(data)
