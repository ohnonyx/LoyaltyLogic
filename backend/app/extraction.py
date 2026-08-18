"""
Triple extraction from scraped documents into Neo4j-ready facts. Ported
from the notebook's Cell 29, adapted for a long-running service:
    - Gemini requests go through the shared key pool (GEMINI_API_KEY_1..N),
        so extraction workers can fail over immediately to the next key.
  - No file-based checkpoint pickle -- a backend process doesn't need to
    resume mid-extraction the way a Colab session recovering from a
    runtime restart does; if a request is interrupted, the caller just
    retries via the registry/cache.
"""
import re
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from app.clients import GEMINI_MODEL, gemini_pool
from app.documents import CanonicalDocument
from app.extraction_schema import (
    KNOWN_ENTITY_TYPES, KNOWN_RELATION_TYPES, TRIPLE_EXTRACTION_SCHEMA, EXTRACTION_PROMPT,
)
from app.retry_utils import call_gemini_pooled


def _salvage_partial_triples_json(raw_text: str) -> dict:
    match = re.search(r'"triples"\s*:\s*\[', raw_text)
    if not match:
        return {"triples": []}
    array_start = match.end()
    depth = 0
    last_safe_end = None
    in_string = False
    escape = False
    for i in range(array_start, len(raw_text)):
        ch = raw_text[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                last_safe_end = i + 1
    if last_safe_end is None:
        return {"triples": []}

    salvaged_body = raw_text[array_start:last_safe_end].strip().rstrip(",").rstrip()
    reconstructed = "{" + '"triples": [' + salvaged_body + "]}"
    try:
        return json.loads(reconstructed)
    except json.JSONDecodeError:
        return {"triples": []}


def extract_facts_from_document(doc: CanonicalDocument, max_chars: int = 8000) -> dict:
    prompt = EXTRACTION_PROMPT.format(
        program=doc.program,
        entity_types=KNOWN_ENTITY_TYPES,
        relation_types=KNOWN_RELATION_TYPES,
        text=doc.markdown[:max_chars],
    )
    response = call_gemini_pooled(
        lambda client: client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": TRIPLE_EXTRACTION_SCHEMA,
                "temperature": 0.0,
            },
        )
    )
    try:
        return json.loads(response.text)
    except json.JSONDecodeError as e:
        print(f"    NOTE: response JSON truncated/malformed for '{doc.title[:40]}' -- salvaging ({e})")
        salvaged = _salvage_partial_triples_json(response.text)
        print(f"    Salvaged {len(salvaged.get('triples', []))} complete triple(s).")
        return salvaged


def select_top_docs_for_extraction(canonical_docs: list, min_docs: int = 8, max_docs: int = 10) -> dict:
    """
    Selects the top `max_docs` documents per program by composite score
    for extraction. min_docs is currently unused but kept as a parameter
    for backward compatibility with callers that still pass it -- at this
    higher cap (8-10), the old "expand if combined text looks thin" logic
    from the 2-3 doc days adds little value (that many top-scored docs are
    very unlikely to be collectively thin) and was dropped for simplicity.
    """
    by_program = defaultdict(list)
    for doc in canonical_docs:
        composite = (
            0.55 * (doc.authority_score or 0)
            + 0.25 * (doc.tavily_relevance_score or 0)
            + 0.20 * (doc.freshness_score or 0)
        )
        by_program[doc.program].append((composite, doc))

    selected = {}
    for program, scored_docs in by_program.items():
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        top = [d for _, d in scored_docs[:max_docs]]
        combined_chars = sum(len(d.markdown) for d in top)
        print(f"  {program}: using top {len(top)} docs ({combined_chars} chars combined, "
              f"{len(scored_docs)} unique docs available)")
        selected[program] = top

    return selected


def extract_one_document(doc: CanonicalDocument) -> tuple:
    try:
        facts = extract_facts_from_document(doc)
        return doc.doc_id, facts, None
    except Exception as e:
        return doc.doc_id, None, f"failed_after_retries ({type(e).__name__}: {e})"


def extract_all_facts_parallel(canonical_docs: list, extracted_facts: dict = None,
                                  min_docs: int = 8, max_docs: int = 10, on_progress=None,
                                  on_doc_extracted=None) -> dict:
    """
    on_doc_extracted: optional callback(doc, facts) called IMMEDIATELY
    after each document's extraction succeeds, before the next document
    even starts. This is what lets pipeline.py write each document's
    triples to Neo4j as they're produced, rather than waiting for the
    entire batch to finish extracting first -- if the whole process dies
    partway through (API outage, crash, etc.), everything extracted SO
    FAR is already durably in Neo4j, not sitting lost in this function's
    local extracted_facts dict.
    """
    if extracted_facts is None:
        extracted_facts = {}

    selected_by_program = select_top_docs_for_extraction(canonical_docs, min_docs, max_docs)
    docs_to_extract = [
        doc for docs in selected_by_program.values() for doc in docs
        if doc.doc_id not in extracted_facts
    ]
    msg = f"{len(docs_to_extract)} documents selected for extraction (across {len(selected_by_program)} programs)"
    print(msg)
    if on_progress:
        on_progress(msg)

    with ThreadPoolExecutor(max_workers=max(1, len(gemini_pool))) as pool:
        futures = {
            pool.submit(extract_one_document, doc): doc
            for doc in docs_to_extract
        }
        for future in as_completed(futures):
            doc = futures[future]
            doc_id, facts, error = future.result()
            if facts is not None:
                extracted_facts[doc_id] = facts
                triple_count = len(facts['triples'])
                if triple_count == 0:
                    line = f"  WARNING: 0 triples extracted  <-  {doc.title[:55] or doc.url[:55]} (check source content/prompt fit)"
                else:
                    line = f"  {triple_count:3d} triples  <-  {doc.title[:55]}"
                print(line)
                if on_progress:
                    on_progress(line)
                if on_doc_extracted:
                    on_doc_extracted(doc, facts)
            else:
                title_or_url = doc.title[:50] if doc.title else doc.url[:70]
                line = f"  FAILED: {title_or_url} ({error})"
                print(line)
                if on_progress:
                    on_progress(line)

    return extracted_facts