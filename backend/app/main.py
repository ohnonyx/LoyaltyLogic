"""
FastAPI service exposing the loyalty-program comparison pipeline.
Run with: uvicorn app.main:app --reload --port 8000
"""
import json
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from rapidfuzz import fuzz

from app.clients import DATA_DIR
from app.registry import list_all_known_programs, list_all_known_program_cache_info
from app.query_understanding import ConversationState, resolve_conversational_query
from app.comparison import generate_comparison_report, RenderedComparisonReport
from app.pipeline import run_pipeline
from app.snapshot_store import get_latest_snapshot, get_closest_snapshot
from app.diff_engine import compute_diff, generate_diff_summary

from datetime import datetime, timedelta, timezone

app = FastAPI(title="Loyalty Program Comparison API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CONVERSATIONS_DIR = DATA_DIR / "conversations"
CONVERSATIONS_DIR.mkdir(parents=True, exist_ok=True)


def _session_path(session_id: str) -> Path:
    safe_id = "".join(c for c in session_id if c.isalnum() or c in "-_")
    return CONVERSATIONS_DIR / f"{safe_id}.json"


def load_conversation(session_id: str) -> ConversationState:
    path = _session_path(session_id)
    if not path.exists():
        return ConversationState()
    with open(path, "r", encoding="utf-8") as f:
        return ConversationState.from_dict(json.load(f))


def save_conversation(state: ConversationState, session_id: str):
    path = _session_path(session_id)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state.to_dict(), f, indent=2)


class CompareRequest(BaseModel):
    message: str
    session_id: str = "default"


class CompareResponse(BaseModel):
    state: dict
    report: RenderedComparisonReport


@app.post("/api/compare", response_model=CompareResponse)
def compare(req: CompareRequest):
    """
    One turn of the conversation: resolve the message against prior state
    for this session, retrieve from Chroma+Neo4j, generate the structured
    comparison, persist state for the next turn.

    NOTE: this endpoint only supports comparison-type queries (the
    response is strictly typed as ComparisonReport). Single-fact
    existence/availability questions ("does X exist in India") are
    classified separately and return a different shape (FactAnswer) --
    use GET /api/compare/stream for those, since it can return either
    shape depending on query_type.
    """
    if not req.message.strip():
        raise HTTPException(400, "message cannot be empty")

    state = load_conversation(req.session_id)
    state = resolve_conversational_query(state, req.message)

    if not state.programs:
        raise HTTPException(422, "Could not identify any programs to compare in that message.")

    if state.query_type in ("standalone_simple", "standalone_multihop"):
        raise HTTPException(
            422,
            "This looks like a standalone question (about one program, or "
            "requiring a multihop lookup across entities), not a comparison. "
            "Use GET /api/compare/stream instead, which supports all response shapes.",
        )

    report = generate_comparison_report(state)
    save_conversation(state, req.session_id)

    return CompareResponse(state=state.to_dict(), report=report)


def _sse_format(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/api/compare/stream")
def compare_stream(message: str, session_id: str = "default", force_rescrape: bool = False):
    """
    Streams progress as Server-Sent Events while the pipeline runs.
    GET + query params (not POST + body) because EventSource only
    supports GET requests.
    """
    if not message.strip():
        raise HTTPException(400, "message cannot be empty")

    def event_stream():
        state = load_conversation(session_id)
        try:
            for stage, payload in run_pipeline(message, state, force_rescrape=force_rescrape):
                if stage == "done":
                    save_conversation(payload["state"], session_id)
                    # payload["report"] may be a Pydantic model (comparison /
                    # standalone flows) or already a plain dict (historical_comparison
                    # flow -- diff + summary assembled in pipeline.py, not a
                    # Pydantic model). Handle both so .model_dump() doesn't crash
                    # on the dict case.
                    report_payload = payload["report"]
                    report_data = (
                        report_payload.model_dump()
                        if hasattr(report_payload, "model_dump")
                        else report_payload
                    )
                    yield _sse_format("done", {
                        "state": payload["state"].to_dict(),
                        "report": report_data,
                        "query_type": payload.get("query_type", "comparison"),
                    })
                elif stage == "error":
                    yield _sse_format("error", {"message": payload})
                else:
                    yield _sse_format("progress", {"stage": stage, "message": payload})
        except Exception as e:
            yield _sse_format("error", {"message": f"Pipeline failed: {e}"})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# Only genuine comparison-signal phrases raise the required match count to
# 2 -- "and"/"," are deliberately EXCLUDED from this pattern, since they
# co-occur with "compare"/"vs" in normal phrasing ("compare X and Y") and
# counting BOTH would double-count a single comparison as needing 3+
# entities. This was a real bug: "compare marriott bonvoy and hilton
# honors" matched both "compare" and "and" as separate signals, inflating
# the requirement to 3 matched programs for what is genuinely a 2-program
# query, causing a false "not all cached" result and silently skipping
# the popup.
_COMPARISON_SIGNAL_PATTERN = re.compile(
    r"\bvs\.?\b|\bversus\b|\bcompare\b|\bcompared to\b|\bbetween\b",
    re.IGNORECASE,
)


@app.get("/api/cache-preview")
def cache_preview(message: str):
    """
    Cheap, no-LLM check: are ALL entities plausibly named in the query
    already cached (have a registry entry)? Used ONLY to decide whether
    the cache-vs-rescrape popup is worth showing -- it must NEVER be the
    thing that decides force_rescrape's actual value. When this check is
    uncertain or returns has_all_cached=False, the frontend must fall
    back to force_rescrape=FALSE, not True -- sending False is always
    safe (the backend's own registry-based needs_scrape() check
    independently and accurately determines per-program staleness
    regardless of this endpoint's guess), while defaulting to True on an
    approximate frontend heuristic can silently override a genuinely
    fresh cache and trigger an expensive, unwanted rescrape -- which is
    strictly worse than occasionally showing an unnecessary popup.

    FIXED (this version): comparison-signal detection no longer counts
    "and"/"," as separate connectors alongside "compare"/"vs" -- doing so
    double-counted ordinary "compare X and Y" phrasing as needing 3+
    matched programs instead of 2, causing false negatives on completely
    normal comparison queries.
    """
    known_programs = list_all_known_program_cache_info()
    if not known_programs:
        return {"has_all_cached": False, "matched_programs": []}

    message_lower = message.lower()

    matched_programs = []
    for program in known_programs:
        program_name = program["program_name"]
        program_lower = program_name.lower()
        if program_lower in message_lower or fuzz.partial_ratio(program_lower, message_lower) > 80:
            matched_programs.append(program)

    if not matched_programs:
        return {"has_all_cached": False, "matched_programs": []}

    is_comparison_query = bool(_COMPARISON_SIGNAL_PATTERN.search(message))
    min_required = 2 if is_comparison_query else 1

    has_all_cached = len(matched_programs) >= min_required

    return {"has_all_cached": has_all_cached, "matched_programs": matched_programs}


@app.get("/api/historical/{program}")
def get_historical_diff(program: str, days_ago: int = 180):
    """
    Direct endpoint for historical diffs -- bypasses the NL query
    classification pipeline entirely. The frontend's "vs 6 months ago"
    button calls this directly with the program name it already knows
    from the current comparison turn, so there's no ambiguity about
    which program is being asked about and no LLM classification needed.

    Returns {diff: DiffResult, summary: str} -- the same shape that
    pipeline.py's historical_comparison branch returns via SSE, so
    HistoricalDiffCard in the frontend can render both interchangeably.
    """
    latest = get_latest_snapshot(program)
    if latest is None:
        raise HTTPException(
            404,
            f"No snapshots exist yet for '{program}'. Run a comparison first "
            f"to create a baseline snapshot, then rescrape after some time has "
            f"passed to generate a second one to diff against."
        )

    target_date = datetime.now(timezone.utc) - timedelta(days=days_ago)
    historical = get_closest_snapshot(program, target_date)

    if historical is None or historical["snapshot_date"] == latest["snapshot_date"]:
        raise HTTPException(
            404,
            f"Only one snapshot exists for '{program}' (dated {latest['snapshot_date']}). "
            f"Nothing to compare against yet -- check back after the program has been "
            f"re-scraped and changed at least once."
        )

    diff = compute_diff(historical, latest)
    summary = generate_diff_summary(diff)

    return {
        "diff": diff.model_dump(),
        "summary": summary.summary,
    }


@app.get("/api/conversation/{session_id}")
def get_conversation(session_id: str):
    state = load_conversation(session_id)
    return state.to_dict()


@app.delete("/api/conversation/{session_id}")
def reset_conversation(session_id: str):
    path = _session_path(session_id)
    if path.exists():
        path.unlink()
    return {"status": "reset"}


@app.get("/api/health")
def health():
    from app.clients import collection
    return {"status": "ok", "chroma_chunks": collection.count()}    