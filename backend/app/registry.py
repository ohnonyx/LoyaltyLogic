"""
Scrape registry: tracks when each program was last scraped, so the
pipeline can skip re-scraping a program that was already scraped
recently (within ttl_days). This is the redundant-rescrape cache.
Ported unchanged from the notebook.
"""
import sqlite3
from datetime import datetime, timedelta, timezone

from app.clients import DATA_DIR

REGISTRY_DB = str(DATA_DIR / "registry.db")


def normalize_program_key(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def init_registry():
    conn = sqlite3.connect(REGISTRY_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS programs (
            program_key TEXT PRIMARY KEY, program_name TEXT NOT NULL,
            last_scraped_at TEXT NOT NULL, doc_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'fresh', ttl_days INTEGER NOT NULL DEFAULT 30
        )
    """)
    conn.commit()
    conn.close()


def needs_scrape(program_name: str, ttl_days: int = 30) -> tuple:
    """Returns (should_scrape: bool, reason: str)."""
    key = normalize_program_key(program_name)
    conn = sqlite3.connect(REGISTRY_DB)
    row = conn.execute("SELECT * FROM programs WHERE program_key=?", (key,)).fetchone()
    conn.close()
    if row is None:
        return True, "no_existing_data"
    _, name, last_scraped_at, doc_count, status, ttl = row
    if status != "fresh":
        return True, f"status={status}"
    last = datetime.fromisoformat(last_scraped_at)
    if (datetime.now(timezone.utc) - last) > timedelta(days=ttl):
        return True, f"stale (scraped {last_scraped_at})"
    return False, f"fresh ({doc_count} docs, scraped {last_scraped_at})"


def list_all_known_programs() -> list[str]:
    """
    Returns every distinct program name that has any registry row --
    fresh, stale, or otherwise. Used only for a cheap frontend pre-check
    of whether a cache-vs-rescrape choice is even meaningful; not used
    for any scraping decision (that stays exclusively in needs_scrape()).
    """
    conn = sqlite3.connect(REGISTRY_DB)
    rows = conn.execute(
        "SELECT DISTINCT program_name FROM programs ORDER BY program_name"
    ).fetchall()
    conn.close()
    return [row[0] for row in rows]


def list_all_known_program_cache_info() -> list[dict]:
    """
    Returns the registry-backed cache metadata for every known program.
    Used only by the cheap frontend cache-preview endpoint so the popup
    can show which programs were matched and when each was last scraped.
    """
    conn = sqlite3.connect(REGISTRY_DB)
    rows = conn.execute(
        "SELECT program_name, last_scraped_at FROM programs ORDER BY program_name"
    ).fetchall()
    conn.close()
    return [{"program_name": row[0], "last_scraped_at": row[1]} for row in rows]


def mark_scraped(program_name: str, doc_count: int, ttl_days: int = 30):
    key = normalize_program_key(program_name)
    now = datetime.now(timezone.utc).isoformat()
    conn = sqlite3.connect(REGISTRY_DB)
    conn.execute("""
        INSERT INTO programs (program_key, program_name, last_scraped_at, doc_count, status, ttl_days)
        VALUES (?, ?, ?, ?, 'fresh', ?)
        ON CONFLICT(program_key) DO UPDATE SET
            last_scraped_at=excluded.last_scraped_at, doc_count=excluded.doc_count, status='fresh'
    """, (key, program_name, now, doc_count, ttl_days))
    conn.commit()
    conn.close()


init_registry()
