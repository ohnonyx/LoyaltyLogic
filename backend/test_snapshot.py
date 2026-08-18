# test_snapshot.py -- run from backend/ with: python test_snapshot.py
from datetime import datetime, timezone, timedelta
from app.snapshot_store import get_latest_snapshot, get_closest_snapshot
from app.diff_engine import compute_diff, generate_diff_summary

program = "Marriott Bonvoy"

latest = get_latest_snapshot(program)
print("Latest snapshot date:", latest["snapshot_date"] if latest else "NONE")

target = datetime.now(timezone.utc) - timedelta(days=180)
historical = get_closest_snapshot(program, target)
print("Historical snapshot date:", historical["snapshot_date"] if historical else "NONE")

if latest and historical and latest["snapshot_date"] != historical["snapshot_date"]:
    diff = compute_diff(historical, latest)
    print(f"\nChanges detected: {len(diff.changes)}")
    for c in diff.changes:
        print(f"  {c.category}/{c.subfield}: +{len(c.added)} added, -{len(c.removed)} removed")
    
    summary = generate_diff_summary(diff)
    print("\nGemini summary:")
    print(summary.summary)
else:
    print("No two distinct snapshots to diff yet.")