"""
Checkpoint utility: saves scraped_documents to a single fixed JSON file
in data/ right after scraping, before embedding/extraction/graph-writing.

Why this exists: scraping is the most expensive, most failure-prone, most
credit-consuming step in the pipeline (Tavily/Firecrawl calls, multiple
fallback tiers, real network I/O). If extraction or graph-writing crashes
downstream, you do NOT want to be forced to re-scrape from zero to debug
or retry that later stage. This is a single overwritten file (not
timestamped, not per-program) -- simplest possible checkpoint, always
reflects the most recent scrape run.
"""
import json
import os
from datetime import datetime, timezone

CHECKPOINT_PATH = os.path.join("data", "scraped_documents_checkpoint.json")


def save_scrape_checkpoint(scraped_documents: list, user_message: str = None,
                             path: str = CHECKPOINT_PATH) -> str:
    """
    Overwrites the single checkpoint file with the current scrape run.

    Mirrors the same "every doc must have url + access_date" check used
    in the original notebook's save step, since this checkpoint is the
    last point before that data gets consumed downstream -- catching a
    missing field here is cheaper than discovering it inside extraction.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    missing_required_fields = [
        d.get("url", "<no url>") for d in scraped_documents
        if not d.get("url") or not d.get("access_date")
    ]
    if missing_required_fields:
        print(f"WARNING: {len(missing_required_fields)} document(s) missing "
              f"url or access_date -- saving checkpoint anyway, but flag this:")
        for u in missing_required_fields:
            print(f"  - {u}")

    payload = {
        "metadata": {
            "user_message": user_message,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_documents": len(scraped_documents),
        },
        "documents": scraped_documents,
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"Checkpoint saved: {len(scraped_documents)} document(s) -> {path}")
    return path


def load_scrape_checkpoint(path: str = CHECKPOINT_PATH) -> list:
    """
    Loads the checkpoint back, e.g. for resuming extraction/embedding
    work without re-scraping, or for debugging what was actually
    captured in the last run.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No checkpoint found at {path}. Run the pipeline at least "
            f"once (with scraping enabled) before trying to load a checkpoint."
        )

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    print(f"Loaded checkpoint: {payload['metadata']['total_documents']} document(s), "
          f"saved {payload['metadata']['saved_at_utc']}")
    return payload["documents"]