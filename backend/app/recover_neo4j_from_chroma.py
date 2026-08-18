"""
ONE-OFF RECOVERY SCRIPT -- not part of the normal pipeline.

Rebuilds CanonicalDocument objects directly from what's already in Chroma
(no re-scraping), then runs extraction + Neo4j writing on them. Use this
when Chroma is populated but Neo4j is empty/incomplete for some programs
-- e.g. because extraction was silently failing in an earlier run and
those programs are now marked "fresh" in the registry, so the normal
pipeline won't re-scrape OR re-extract for them.

Run with:  python -m app.recover_neo4j_from_chroma "Starbucks Rewards" "Dunkin' Rewards"
(omit program names to process every program currently in Chroma)
"""
import sys
from collections import defaultdict

from app.clients import collection
from app.documents import CanonicalDocument
from app.extraction import extract_all_facts_parallel
from app.graph_writer import write_triples_to_graph, MissingProvenanceError


def rebuild_canonical_docs_from_chroma(programs: list = None) -> list:
    """
    Pulls every chunk out of Chroma, regroups by doc_id, reassembles each
    document's full markdown from its ordered chunks, and reconstructs a
    CanonicalDocument per doc_id -- the same object shape extraction and
    graph-writing already expect, just built from stored chunks instead
    of a fresh scrape.
    """
    where = {"program": {"$in": programs}} if programs else None
    all_chunks = collection.get(where=where, include=["documents", "metadatas"])

    chunks_by_doc = defaultdict(list)
    for text, meta in zip(all_chunks["documents"], all_chunks["metadatas"]):
        chunks_by_doc[meta["doc_id"]].append((meta["chunk_index"], text, meta))

    canonical_docs = []
    for doc_id, chunks in chunks_by_doc.items():
        chunks.sort(key=lambda c: c[0])  # reorder by chunk_index
        full_markdown = "\n\n".join(text for _, text, _ in chunks)
        meta = chunks[0][2]  # metadata is identical across a doc's chunks except chunk_index/chunk_count

        raw = {
            "url": meta["url"],
            "domain": meta["domain"],
            "title": meta["title"],
            "markdown": full_markdown,
            "program": meta["program"],
            "source_type": meta["source_type"] or None,
            "label": meta["label"] or None,
            "scrape_method": meta["scrape_method"] or None,
            "authority_tier": meta["authority_tier"] if meta["authority_tier"] != -1 else None,
            "authority_score": meta["authority_score"] if meta["authority_score"] != -1.0 else None,
            "freshness_score": meta["freshness_score"] if meta["freshness_score"] != -1.0 else None,
            "tavily_relevance_score": meta["tavily_relevance_score"] if meta["tavily_relevance_score"] != -1.0 else None,
            "published_date": meta["published_date"] or None,
            "age_days": meta["age_days"] if meta["age_days"] != -1 else None,
        }
        canonical_docs.append(CanonicalDocument(raw))

    return canonical_docs


def main():
    programs = sys.argv[1:] if len(sys.argv) > 1 else None

    print(f"Rebuilding CanonicalDocuments from Chroma"
          f"{' for: ' + ', '.join(programs) if programs else ' (all programs)'}...")
    canonical_docs = rebuild_canonical_docs_from_chroma(programs)
    print(f"Rebuilt {len(canonical_docs)} documents from existing Chroma chunks.")

    if not canonical_docs:
        print("Nothing to do -- no matching documents found in Chroma. "
              "Check the program name matches exactly what's stored (case-sensitive).")
        return

    print("\nExtracting facts (this calls Gemini -- same cost as a normal extraction run)...")
    extracted_facts = extract_all_facts_parallel(canonical_docs)

    print("\nWriting to Neo4j...")
    total_triples = 0
    skipped = []
    for doc in canonical_docs:
        facts = extracted_facts.get(doc.doc_id)
        if facts:
            try:
                total_triples += write_triples_to_graph(doc, facts)
            except MissingProvenanceError as e:
                skipped.append(str(e))

    print(f"\nDone. Wrote {total_triples} triples to Neo4j.")
    if skipped:
        print(f"Skipped {len(skipped)} document(s) for missing provenance:")
        for s in skipped:
            print(f"  - {s}")


if __name__ == "__main__":
    main()
