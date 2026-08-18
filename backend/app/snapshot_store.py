"""
Snapshot Store -- preserves a historical record of each program's
extracted profile every time it meaningfully changes, separate from the
TTL cache (which is disposable) and ChromaDB (which has no version
history). Flat JSON files on disk, one folder per program, one file per
distinct snapshot. Deliberately the scoped-down version of "full
point-in-time query reconstruction" -- see HANDOFF.md Section 6, item #2
for why the full version was descoped.
"""
import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Optional

from app.clients import DATA_DIR

SNAPSHOT_DIR = os.path.join(DATA_DIR, "snapshot_store")


def _program_dir(program: str) -> str:
    # sanitize program name for use as a folder name -- same alnum+-_
    # pattern main.py already uses for session_id, to avoid path traversal
    safe = "".join(c if c.isalnum() or c in "-_ " else "_" for c in program).strip()
    path = os.path.join(SNAPSHOT_DIR, safe)
    os.makedirs(path, exist_ok=True)
    return path


def _hash_profile(profile_dict: dict) -> str:
    """Hash only the stable content of a profile -- fact texts and their
    source URLs. Deliberately excludes authority_score and freshness_score
    since these are floating-point values that can drift between runs
    (freshness degrades as documents age, authority scores can vary
    slightly) and would cause false 'changed' detections even when the
    actual program facts are identical."""
    def _stable(obj):
        if isinstance(obj, dict):
            # Keep only content-bearing keys, drop score floats
            skip = {"authority_score", "freshness_score", "is_regional"}
            return {k: _stable(v) for k, v in sorted(obj.items()) if k not in skip}
        if isinstance(obj, list):
            # Sort list of dicts by their text field for stable ordering
            # (Gemini doesn't guarantee consistent fact ordering between runs)
            stable_items = [_stable(i) for i in obj]
            if stable_items and isinstance(stable_items[0], dict):
                return sorted(stable_items, key=lambda x: json.dumps(x, sort_keys=True))
            return stable_items
        return obj

    normalized = _stable(profile_dict)
    serialized = json.dumps(normalized, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _latest_snapshot_path(program: str) -> Optional[str]:
    dir_path = _program_dir(program)
    files = sorted(f for f in os.listdir(dir_path) if f.endswith(".json"))
    return os.path.join(dir_path, files[-1]) if files else None


def save_snapshot_if_changed(program: str, profile_dict: dict) -> Optional[str]:
    """Saves a new snapshot only if the content hash differs from the
    most recent existing snapshot for this program. Returns the path of
    the newly-created snapshot, or None if nothing changed (no-op).
    profile_dict should be the JSON-serializable form of a ProgramProfile
    (e.g. ProgramProfile.model_dump())."""
    new_hash = _hash_profile(profile_dict)

    latest_path = _latest_snapshot_path(program)
    if latest_path:
        with open(latest_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("content_hash") == new_hash:
            return None  # no meaningful change -- skip, per user's hash-gate design

    snapshot_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    snapshot = {
        "program": program,
        "snapshot_date": snapshot_date,
        "snapshot_timestamp": datetime.now(timezone.utc).isoformat(),
        "content_hash": new_hash,
        "profile": profile_dict,
    }

    dir_path = _program_dir(program)
    # filename includes time-of-day too, in the rare case of >1 genuine
    # change being saved on the same calendar day during testing
    filename = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S") + ".json"
    out_path = os.path.join(dir_path, filename)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)

    return out_path


def list_snapshots(program: str) -> list:
    """Returns metadata (date, path) for every snapshot of a program,
    oldest first. Does NOT load the full profile content -- callers
    should use load_snapshot() for that."""
    dir_path = _program_dir(program)
    files = sorted(f for f in os.listdir(dir_path) if f.endswith(".json"))
    out = []
    for f in files:
        path = os.path.join(dir_path, f)
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        out.append({"snapshot_date": data["snapshot_date"], "path": path})
    return out


def load_snapshot(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_closest_snapshot(program: str, target_date: datetime) -> Optional[dict]:
    """Returns the full snapshot (loaded) whose date is closest to
    target_date, among all snapshots for this program. Returns None if
    no snapshots exist yet for this program."""
    snapshots = list_snapshots(program)
    if not snapshots:
        return None

    def parse(d):
        return datetime.strptime(d["snapshot_date"], "%Y-%m-%d").replace(tzinfo=timezone.utc)

    closest = min(snapshots, key=lambda s: abs((parse(s) - target_date).total_seconds()))
    return load_snapshot(closest["path"])


def get_latest_snapshot(program: str) -> Optional[dict]:
    path = _latest_snapshot_path(program)
    return load_snapshot(path) if path else None