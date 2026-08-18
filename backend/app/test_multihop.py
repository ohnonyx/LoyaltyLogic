# test_multihop.py -- run from backend/ with: python test_multihop.py
from app.retrieval import retrieve_multihop_graph_context

entities = ["Marriott Bonvoy", "Hilton Honors", "Etihad Guest", "Emirates Skywards"]

for e in entities:
    print(f"\n--- Testing single entity: {e} ---")
    try:
        rows = retrieve_multihop_graph_context([e], max_hops=2, max_paths=10)
        print(f"OK — {len(rows)} rows returned")
        for r in rows[:5]:
            print(f"  {r['subject']} --{r['relation']}--> {r['object']}  (hop {r['hop_index']})")
    except Exception as ex:
        print(f"FAILED: {ex}")

print("\n--- Testing all four together (the real multihop use case) ---")
try:
    rows = retrieve_multihop_graph_context(entities, max_hops=2, max_paths=40)
    print(f"OK — {len(rows)} total rows across all four entities")
except Exception as ex:
    print(f"FAILED: {ex}")