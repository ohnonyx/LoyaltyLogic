"""
Retrieval from Chroma (vector) and Neo4j (graph). Ported unchanged from the
notebook's Cell D -- this logic was already sound, only the report-writing
step downstream changes (to structured JSON instead of free-text markdown).
"""
import re
from collections import defaultdict

from app.clients import collection, driver
from app.normalize import canonical_entity_key
from app.query_templates import SCHEMA_QUERY_TEMPLATES

GRAPH_AUTHORITY_WEIGHT = 0.55
GRAPH_FRESHNESS_WEIGHT = 0.45

PROGRAM_BASICS_SUBQUERIES = [
    "{program} loyalty program brand type industry what is {program}",
    "{program} geography countries regions markets operates available",
    "{program} members membership count size how many members",
]


def retrieve_vector_context(programs: list, facets: list, intent: str,
                              n_per_program: int = 6) -> dict:
    """
    Single-query retrieval -- still used by fact_lookup.py, where the
    question is narrow (one fact, not all 8 comparison categories), so one
    targeted query is the right tool. comparison.py uses
    retrieve_vector_context_by_category instead -- see that function's
    docstring for why a single query under-serves a full comparison.
    """
    query_text = f"{intent or ''} {' '.join(facets)}".strip() or "loyalty program overview"
    results_by_program = {}
    for program in programs:
        results = collection.query(
            query_texts=[query_text],
            n_results=n_per_program,
            where={"program": program},
        )
        chunks = []
        if results["documents"] and results["documents"][0]:
            for text, meta in zip(results["documents"][0], results["metadatas"][0]):
                chunks.append({
                    "text": text,
                    "url": meta.get("url"),
                    "domain": meta.get("domain"),
                    "authority_score": meta.get("authority_score"),
                    "freshness_score": meta.get("freshness_score"),
                    "is_regional": meta.get("is_regional", False),
                })
        results_by_program[program] = chunks
    return results_by_program


def retrieve_vector_context_by_category(programs: list, facets: list,
                                           n_per_category: int = 8) -> dict:
    """
    Runs ONE vector query PER MANDATORY CATEGORY per program (using the
    same SCHEMA_QUERY_TEMPLATES that drive scraping), instead of one
    generic query covering all categories at once.

    program_basics gets special treatment: three targeted sub-queries
    (brand/type, geography, membership count) are run separately and
    their results unioned. A single generic "overview" query for
    program_basics starves geography/membership facts because they get
    outranked by general overview content, especially for programs with
    fewer total chunks (e.g. Etihad vs Emirates where Emirates has more
    content and dominates generic semantic matches).
    """
    results_by_program = {}
    facet_text = " ".join(facets)

    for program in programs:
        by_category = {}

        for category, template in SCHEMA_QUERY_TEMPLATES.items():

            if category == "program_basics":
                # Union results from three targeted sub-queries so each
                # subfield cluster (brand, geography, membership) gets
                # its own retrieval budget instead of all competing for
                # the same 8 generic slots.
                seen_ids = set()
                combined_chunks = []

                for sub_template in PROGRAM_BASICS_SUBQUERIES:
                    sub_query = sub_template.format(program=program)
                    if facet_text:
                        sub_query = f"{sub_query} {facet_text}"

                    sub_results = collection.query(
                        query_texts=[sub_query],
                        n_results=4,  # 3 sub-queries × 4 = up to 12, deduped to n_per_category
                        where={"program": program},
                    )

                    if sub_results["documents"] and sub_results["documents"][0]:
                        for text, meta, doc_id in zip(
                            sub_results["documents"][0],
                            sub_results["metadatas"][0],
                            sub_results["ids"][0],
                        ):
                            if doc_id not in seen_ids:
                                seen_ids.add(doc_id)
                                combined_chunks.append({
                                    "text": text,
                                    "url": meta.get("url"),
                                    "domain": meta.get("domain"),
                                    "authority_score": meta.get("authority_score"),
                                    "freshness_score": meta.get("freshness_score"),
                                    "is_regional": meta.get("is_regional", False),
                                })

                by_category[category] = combined_chunks[:n_per_category]
                continue  # skip the normal single-query path below

            # Normal single-query path for all other categories
            query_text = template.format(program=program)
            if facet_text:
                query_text = f"{query_text} {facet_text}"

            results = collection.query(
                query_texts=[query_text],
                n_results=n_per_category,
                where={"program": program},
            )

            chunks = []
            if results["documents"] and results["documents"][0]:
                for text, meta in zip(results["documents"][0], results["metadatas"][0]):
                    chunks.append({
                        "text": text,
                        "url": meta.get("url"),
                        "domain": meta.get("domain"),
                        "authority_score": meta.get("authority_score"),
                        "freshness_score": meta.get("freshness_score"),
                        "is_regional": meta.get("is_regional", False),
                    })
            by_category[category] = chunks

        results_by_program[program] = by_category

    return results_by_program


def _facet_keywords(facet: str) -> set:
    """Splits a facet name like 'point_expiry_policy' into meaningful
    keywords {'point', 'expiry', 'policy'} for matching against a triple's
    text fields. Facet names are already descriptive snake_case phrases --
    this avoids hand-maintaining a second facet->entity/relation-type
    mapping that would drift out of sync with KNOWN_FACETS over time."""
    stopwords = {"value", "rate", "benefits", "options", "and", "or", "the"}
    return {w for w in facet.split("_") if w not in stopwords and len(w) > 2}


def _triple_matches_facets(triple: dict, facet_keyword_sets: list) -> bool:
    """True if ANY facet's keywords overlap with this triple's text fields."""
    if not facet_keyword_sets:
        return False
    haystack = " ".join(str(triple.get(f, "") or "") for f in
                          ["relation", "relation_detail", "detail", "subject_type", "object_type"]).lower()
    haystack_words = set(re.findall(r"[a-z]+", haystack))
    return any(keywords & haystack_words for keywords in facet_keyword_sets)


def retrieve_graph_context(programs: list, facets: list, max_per_program: int = 25) -> dict:
    facet_keyword_sets = [_facet_keywords(f) for f in (facets or [])]
    # Facet-relevant rows get a meaningful boost so they rank above
    # equally-authoritative but facet-irrelevant rows, without hard-
    # filtering out everything else -- a program's core facts (basics,
    # tiers) still surface even when they don't match the requested facet.
    FACET_MATCH_BOOST = 0.3

    results_by_program = {}
    with driver.session() as session:
        for program in programs:
            program_key = canonical_entity_key(program)
            result = session.run("""
                MATCH (s:Entity)-[r:RELATES_TO]->(o:Entity)
                WHERE s.name = $key OR o.name = $key OR r.program_context = $program
                RETURN s.display_name AS subject, s.entity_type AS subject_type,
                       r.relation_type AS relation, r.relation_detail AS relation_detail,
                       r.detail AS detail, r.tier_required AS tier_required,
                       o.display_name AS object, o.entity_type AS object_type,
                       r.source_url AS source_url, r.access_date AS access_date,
                       r.authority_score AS authority_score, r.freshness_score AS freshness_score,
                       r.domain AS domain
            """, key=program_key, program=program)

            triples = []
            for row in result:
                row = dict(row)
                composite = (
                    GRAPH_AUTHORITY_WEIGHT * (row["authority_score"] or 0)
                    + GRAPH_FRESHNESS_WEIGHT * (row["freshness_score"] or 0)
                )
                if _triple_matches_facets(row, facet_keyword_sets):
                    composite += FACET_MATCH_BOOST
                triples.append({**row, "composite_score": composite})

            triples.sort(key=lambda t: t["composite_score"], reverse=True)
            results_by_program[program] = triples[:max_per_program]

    return results_by_program


def retrieve_multihop_graph_context(entity_names: list, max_hops: int = 3, max_paths: int = 40) -> list:
    """
    For questions that need a CHAIN or INTERSECTION across entities --
    e.g. "which airline partners with both Marriott and Hilton" or
    "which card gives lounge access through its airline partner" --
    rather than retrieve_graph_context's direct "everything about ONE
    program" lookup.

    FIXED (Cypher syntax): `path.relationships` is not valid Cypher (no
    such property accessor exists on a Path value) -- replaced with the
    standalone `relationships(path)` function. Also removed `id(path)`,
    which is unsupported on Path values (only documented for
    nodes/relationships); per-path indexing is now generated via
    collect(path) + UNWIND range() + list-indexing instead, which
    sidesteps calling any ID function on a Path at all. Verified against
    a live Neo4j Aura instance -- returns real rows, no syntax error.

    NOW ALSO returns each hop's subject_type/object_type, so downstream
    reasoning (fact_lookup.py's multihop prompt) can distinguish a
    genuine shared third-party entity from two programs both merely
    relating to the same generic concept (e.g. both "offering" -> generic
    node "points" is NOT a shared partner, just similar wording).
    """
    all_paths = []
    seen_path_signatures = set()

    with driver.session() as session:
        for entity_name in entity_names:
            entity_key = canonical_entity_key(entity_name)
            result = session.run("""
                MATCH path = (start:Entity {name: $key})-[:RELATES_TO*1..%d]-(end:Entity)
                WITH collect(path) AS paths
                LIMIT $max_paths
                UNWIND range(0, size(paths) - 1) AS path_idx
                WITH path_idx, paths[path_idx] AS path
                UNWIND range(0, size(relationships(path)) - 1) AS i
                WITH path_idx, i, relationships(path) AS rels
                WITH path_idx, i, rels[i] AS r,
                     startNode(rels[i]) AS s, endNode(rels[i]) AS o
                RETURN path_idx AS path_id, i AS hop_index,
                       s.display_name AS subject, s.entity_type AS subject_type,
                       r.relation_type AS relation,
                       o.display_name AS object, o.entity_type AS object_type,
                       r.detail AS detail,
                       r.source_url AS source_url, r.domain AS domain,
                       r.authority_score AS authority_score
                ORDER BY path_id, hop_index
            """ % max_hops, key=entity_key, max_paths=max_paths)

            for row in result:
                row = dict(row)
                signature = (row["subject"], row["relation"], row["object"])
                if signature in seen_path_signatures:
                    continue  # same hop appears in multiple paths -- dedupe the underlying fact
                seen_path_signatures.add(signature)
                all_paths.append(row)

    return all_paths


def detect_conflicts(triples: list) -> tuple:
    """
    Groups triples by (subject, relation). If a group has more than one
    DISTINCT object/detail, that's a conflict. Returns (resolved, conflicts).

    FIXED: t.get("detail", "") only applies the "" default when the key is
    ABSENT -- if a triple has detail=None explicitly (key present, value
    None), .get() returns None, not "". This meant a triple with
    detail=None and one with detail="" were treated as two DISTINCT
    values, producing a false conflict. Normalized with `or ""` instead,
    which collapses both None and "" to the same empty-string value,
    everywhere detail is compared in this function.
    """
    groups = defaultdict(list)
    for t in triples:
        key = (t["subject"].lower(), t["relation"])
        groups[key].append(t)

    resolved = []
    conflicts = []

    for key, group in groups.items():
        group.sort(key=lambda t: t["composite_score"], reverse=True)
        distinct_objects = {(t["object"].lower(), t.get("detail") or "") for t in group}

        primary = group[0]
        resolved.append(primary)

        if len(distinct_objects) > 1:
            alternatives = [
                t for t in group[1:]
                if (t["object"].lower(), t.get("detail") or "") != (primary["object"].lower(), primary.get("detail") or "")
            ]
            if alternatives:
                conflicts.append({
                    "subject": primary["subject"], "relation": primary["relation"],
                    "primary": primary, "alternatives": alternatives,
                })

    return resolved, conflicts