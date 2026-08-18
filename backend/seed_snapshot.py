# seed_test_snapshots.py -- run from backend/
import json, os
from datetime import datetime, timezone
from app.snapshot_store import _program_dir, _hash_profile

program = "Marriott Bonvoy"
dir_path = _program_dir(program)  # creates the folder

# --- snapshot 1: "6 months ago" (old state) ---
old_profile = {
    "program": "Marriott Bonvoy",
    "program_basics": {"name": [{"text": "Marriott Bonvoy", "source_url": "https://marriott.com", "source_domain": "marriott.com"}]},
    "partnerships": [],
    "earn_mechanics": {
        "base_earn_rate": [{"text": "Members earn 10 points per dollar.", "source_url": "https://marriott.com", "source_domain": "marriott.com"}],
        "bonus_categories": [{"text": "Earn bonus points at restaurants.", "source_url": "https://marriott.com", "source_domain": "marriott.com"}],
        "non_transaction_earn": [],
    },
    "burn_mechanics": {"redemption_options": [], "thresholds": [], "point_value": [], "expiry_policy": []},
    "digital_experience": {"mobile_app": [], "app_ratings": [], "personalization": [], "gamification": []},
    "member_sentiment": {"ratings": [], "common_praise": [], "common_complaints": [], "source_checked": []},
    "tiers": {
        "tier_names": [{"text": "Silver Elite tier exists.", "source_url": "https://marriott.com", "source_domain": "marriott.com"}],
        "qualification_criteria": [], "benefits": [], "qualification_period": [],
    },
    "competitive_position": {"key_differentiators": [], "weaknesses": [], "closest_competitors": []},
}
old_hash = _hash_profile(old_profile)
old_snapshot = {
    "program": program,
    "snapshot_date": "2026-01-15",
    "snapshot_timestamp": "2026-01-15T10:00:00+00:00",
    "content_hash": old_hash,
    "profile": old_profile,
}
old_path = os.path.join(dir_path, "2026-01-15_100000.json")
with open(old_path, "w") as f:
    json.dump(old_snapshot, f, indent=2)
print(f"Wrote old snapshot: {old_path}")

# --- snapshot 2: "today" (new state -- different content) ---
new_profile = {
    **old_profile,
    "earn_mechanics": {
        "base_earn_rate": [{"text": "Members now earn 15 points per dollar.", "source_url": "https://marriott.com", "source_domain": "marriott.com"}],
        "bonus_categories": [
            {"text": "Earn bonus points at restaurants.", "source_url": "https://marriott.com", "source_domain": "marriott.com"},
            {"text": "NEW: Earn bonus points on Marriott co-branded credit cards.", "source_url": "https://marriott.com", "source_domain": "marriott.com"},
        ],
        "non_transaction_earn": [],
    },
    "tiers": {
        "tier_names": [
            {"text": "Silver Elite tier exists.", "source_url": "https://marriott.com", "source_domain": "marriott.com"},
            {"text": "NEW: Ambassador Elite tier added for top spenders.", "source_url": "https://marriott.com", "source_domain": "marriott.com"},
        ],
        "qualification_criteria": [], "benefits": [], "qualification_period": [],
    },
}
new_hash = _hash_profile(new_profile)
new_snapshot = {
    "program": program,
    "snapshot_date": "2026-06-30",
    "snapshot_timestamp": datetime.now(timezone.utc).isoformat(),
    "content_hash": new_hash,
    "profile": new_profile,
}
new_path = os.path.join(dir_path, "2026-06-30_100000.json")
with open(new_path, "w") as f:
    json.dump(new_snapshot, f, indent=2)
print(f"Wrote new snapshot: {new_path}")
print(f"\nHashes differ: {old_hash != new_hash}")  # must be True