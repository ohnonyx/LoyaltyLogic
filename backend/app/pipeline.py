"""
Ties the whole pipeline together. Four distinct flows depending on
ConversationState.query_type:
  - "comparison": resolve -> check registry (skip fresh programs) ->
    scrape what's stale -> embed -> extract -> write to graph -> compare
    -> save a snapshot of each resulting profile if it changed.
  - "standalone_simple" / "standalone_multihop": resolve -> TRY ANSWERING
    from whatever's already in Chroma/Neo4j first -> if that comes back
    with nothing useful, scrape fresh data for the named entities (same
    8-fetch/4-keep scoring as comparison) -> retry the answer. This is
    the opposite order from comparison's flow (comparison always checks
    the registry and scrapes proactively; standalone tries existing data
    BEFORE deciding whether scraping is even needed at all).
  - "historical_comparison": resolve -> load the latest snapshot and the
    snapshot closest to the requested historical date from the Snapshot
    Store -> diff them in Python -> have Gemini summarize the confirmed
    diff. NO web scraping happens for this flow -- it's purely a lookup
    over already-saved snapshots, so it's fast and doesn't depend on
    whether the original source pages still exist/match.

run_pipeline() is a generator that yields (stage: str, message: str)
tuples as it progresses, so main.py's SSE endpoint can stream live
progress to the frontend instead of one opaque request/response.
"""
from collections import Counter
from datetime import datetime, timedelta, timezone

from app.query_understanding import ConversationState, resolve_conversational_query
from app.registry import needs_scrape, mark_scraped
from app.query_templates import build_query_plan
from app.scraping import run_search_for_plan, run_scrape_for_results, PIPELINE_TEST_MODE
from app.documents import CanonicalDocument, upsert_document_chunks
from app.extraction import extract_all_facts_parallel
from app.graph_writer import write_triples_to_graph, MissingProvenanceError
from app.comparison import generate_comparison_report
from app.fact_lookup import generate_fact_answer
from app.checkpoint import save_scrape_checkpoint
from app.snapshot_store import save_snapshot_if_changed, get_latest_snapshot, get_closest_snapshot
from app.diff_engine import compute_diff, generate_diff_summary


def _scrape_and_ingest(entity_names: list, user_message: str, facets: list, force_rescrape: bool = False):
    """
    Shared scrape -> embed -> extract -> write-to-graph sequence, used by
    BOTH the comparison flow and the standalone scrape-fallback flow.
    Yields the same progress tuples either caller already expects.
    Returns the list of newly-created CanonicalDocuments (possibly empty).
    """
    yield "scraping", f"Building search plan for {len(entity_names)} entity/entities..."
    plan = build_query_plan(entity_names, facets)

    fetch_count = 1 if PIPELINE_TEST_MODE else 8
    keep_count = 1 if PIPELINE_TEST_MODE else 4
    search_progress = []
    search_results = run_search_for_plan(
        plan, fetch_count=fetch_count, keep_count=keep_count,
        on_progress=lambda m: search_progress.append(m),
    )
    for m in search_progress:
        yield "scraping", m
    yield "scraping", f"Found {len(search_results)} candidate sources; scraping..."

    scrape_progress = []
    scraped_documents = run_scrape_for_results(
        search_results, sleep_between=1.0,
        on_progress=lambda m: scrape_progress.append(m),
    )
    for m in scrape_progress:
        yield "scraping", m
    yield "scraping", f"Scraped {len(scraped_documents)} / {len(search_results)} pages successfully."

    if not scraped_documents:
        yield "scraping", "No usable pages found for this query."
        return

    save_scrape_checkpoint(scraped_documents, user_message=user_message)
    yield "scraping", "Checkpoint saved."

    new_canonical_docs = [CanonicalDocument(raw, query_text=user_message) for raw in scraped_documents]

    program_doc_counts = Counter(d.program for d in new_canonical_docs)
    for program, count in program_doc_counts.items():
        mark_scraped(program, count)
    yield "scraping", f"Cache updated: {dict(program_doc_counts)}"

    yield "embedding", f"Embedding {len(new_canonical_docs)} new documents into the vector store..."
    total_chunks = 0
    for doc in new_canonical_docs:
        total_chunks += upsert_document_chunks(doc)
    yield "embedding", f"Embedded {total_chunks} chunks."

    yield "extracting", "Extracting structured facts from the highest-quality sources..."
    extraction_progress = []
    graph_write_progress = []
    total_triples_written = [0]

    def _write_to_graph_immediately(doc, facts):
        try:
            n = write_triples_to_graph(doc, facts)
            total_triples_written[0] += n
            graph_write_progress.append(f"  wrote {n} triples  <-  {doc.title[:50] if doc.title else doc.url[:50]}")
        except MissingProvenanceError as e:
            graph_write_progress.append(f"  WARNING: skipped a document -- {e}")

    extract_all_facts_parallel(
        new_canonical_docs, on_progress=lambda m: extraction_progress.append(m),
        on_doc_extracted=_write_to_graph_immediately,
    )
    for m in extraction_progress:
        yield "extracting", m

    yield "writing_graph", "Facts were written to the knowledge graph as they were extracted."
    for m in graph_write_progress:
        yield "writing_graph", m
    yield "writing_graph", f"Wrote {total_triples_written[0]} new facts to the graph."

    return new_canonical_docs


def _save_snapshots_for_report(report):
    """Saves a historical snapshot of each program's profile from a
    freshly-generated comparison report, IF the content actually changed
    since the last saved snapshot (hash-gated inside save_snapshot_if_changed
    -- identical re-runs produce no new files). This is intentionally
    decoupled from _scrape_and_ingest(): it runs once per finished
    comparison report, not once per scraped document, since a profile
    is only fully assembled after generate_comparison_report() regroups
    the extracted facts."""
    saved_summaries = []
    for profile in report.profiles:
        saved_path = save_snapshot_if_changed(profile.program, profile.model_dump())
        if saved_path:
            saved_summaries.append(f"{profile.program}: new snapshot saved")
        else:
            saved_summaries.append(f"{profile.program}: no change since last snapshot")
    return saved_summaries


def run_pipeline(user_message: str, state: ConversationState, force_rescrape: bool = False):
    """
    Generator. Yields ("stage_name", "human-readable progress message")
    tuples throughout, and as the FINAL yield:
    ("done", {"report": ..., "state": ConversationState, "query_type": ...}).
    """
    yield "resolving_query", f'Understanding: "{user_message}"'
    state = resolve_conversational_query(state, user_message)
    yield "resolving_query", f"Programs in scope: {', '.join(state.programs)}"

    if not state.programs:
        yield "error", "Could not identify any programs to compare in that message."
        return

    if state.query_type == "historical_comparison":
        # NO scraping happens here at all -- purely a lookup over the
        # Snapshot Store, diffed in Python, summarized by Gemini. See
        # diff_engine.py for why the diff itself is computed in Python
        # rather than asked of Gemini directly (zero hallucination risk
        # on "what changed," since that's a literal set comparison).
        yield "resolving_query", "Looking up historical snapshots..."

        program = getattr(state, "historical_target_program", "") or (
            state.standalone_program or (state.programs[0] if state.programs else None)
        )
        if not program:
            yield "error", "Could not identify which program this historical question is about."
            return

        latest = get_latest_snapshot(program)
        if latest is None:
            yield "error", (
                f"No snapshots exist yet for {program} -- run a normal comparison "
                f"or lookup first so a baseline snapshot can be created."
            )
            return

        offset_days = getattr(state, "historical_offset_days", 0) or 180
        target_date = datetime.now(timezone.utc) - timedelta(days=offset_days)
        historical = get_closest_snapshot(program, target_date)

        if historical is None or historical["snapshot_date"] == latest["snapshot_date"]:
            yield "error", (
                f"Only one snapshot exists for {program} so far ({latest['snapshot_date']}) "
                f"-- nothing to compare against yet. Check back after the program has been "
                f"re-scraped and changed at least once."
            )
            return

        yield "comparing", f"Comparing {program}: {historical['snapshot_date']} -> {latest['snapshot_date']}..."
        diff = compute_diff(historical, latest)
        yield "comparing", f"Detected {len(diff.changes)} changed field(s)." if diff.has_changes else "No changes detected between these snapshots."

        summary = generate_diff_summary(diff)

        yield "done", {
            "report": {"diff": diff.model_dump(), "summary": summary.summary},
            "state": state,
            "query_type": "historical_comparison",
        }
        return

    if state.query_type in ("standalone_simple", "standalone_multihop"):
        # Try answering from whatever's already in Chroma/Neo4j FIRST --
        # this is the opposite order from comparison's flow, since most
        # standalone questions about an already-scraped program can be
        # answered instantly with zero scraping. Only scrape if the first
        # attempt comes back with nothing useful (per requirement #4).
        yield "comparing", "Checking existing data..."
        answer = generate_fact_answer(state)

        if not answer.sources:
            yield "checking_cache", "No useful existing data found -- scraping fresh sources for this question..."
            # BUG FIX: this previously preferred state.programs (the WHOLE
            # conversation's program list, e.g. both Marriott and Hilton
            # from an earlier comparison turn) over state.standalone_program
            # (the ONE program this specific standalone question is
            # actually about) -- meaning a single-program question like
            # "which countries does Marriott run in" was scraping BOTH
            # programs at full volume. standalone_program must win when
            # set; state.programs is only a last-resort fallback for the
            # rare case neither got set. For standalone_multihop questions
            # (which genuinely aren't scoped to one program),
            # standalone_program is None by design, so this correctly
            # falls through to state.programs there.
            entity_names = (
                [state.standalone_program] if state.standalone_program
                else state.programs if state.programs
                else []
            )
            if entity_names:
                yield from _scrape_and_ingest(entity_names, user_message, state.facets, force_rescrape)
                yield "comparing", "Re-checking with newly scraped data..."
                answer = generate_fact_answer(state)
            else:
                yield "error", "Could not identify what to scrape for this question."

        yield "done", {"report": answer, "state": state, "query_type": state.query_type}
        return

    # --- comparison flow (unchanged in shape from before) ---
    programs_to_scrape = []
    for program in state.programs:
        stale, reason = needs_scrape(program)
        yield "checking_cache", f"{program}: {'needs scraping' if stale else 'using cached data'} ({reason})"
        if stale or force_rescrape:
            programs_to_scrape.append(program)

    if programs_to_scrape:
        yield from _scrape_and_ingest(programs_to_scrape, user_message, state.facets, force_rescrape)
    else:
        yield "scraping", "All programs already have fresh data -- skipping scraping entirely."

    yield "comparing", "Generating the comparison..."
    report = generate_comparison_report(state)

    # Only save snapshots when fresh data was actually scraped -- cache
    # runs regenerate the report via Gemini (which rephrases facts
    # slightly each time) so the profile content differs even when the
    # underlying scraped data is identical. Snapshotting on cache runs
    # would create a new file every run for LLM phrasing variation, not
    # real program changes.
    if programs_to_scrape:
        yield "comparing", "Saving historical snapshots of freshly scraped programs..."
        snapshot_summaries = _save_snapshots_for_report(report)
        for s in snapshot_summaries:
            yield "comparing", f"  {s}"
    else:
        yield "comparing", "Using cached data -- skipping snapshot (no new scrape occurred)."

    yield "done", {"report": report, "state": state, "query_type": "comparison"}