"""
Writes extracted triples to Neo4j with compulsory provenance (source_url,
authority_score, freshness_score on every edge). Ported unchanged from
the notebook's Cell C, extended with fuzzy entity resolution so cross-
program/cross-document name variations ("Amex" vs "American Express
Card") merge into one node instead of fragmenting -- needed for multihop
chains to actually connect.
"""
from app.clients import driver
from app.normalize import canonical_entity_key, canonical_relation, find_fuzzy_match
from app.documents import CanonicalDocument


class MissingProvenanceError(Exception):
    pass


def setup_graph_constraints():
    with driver.session() as session:
        session.run("CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE")


# In-memory cache of every (entity_key, entity_type) pair currently in
# the graph, so fuzzy matching doesn't need to query Neo4j on every single
# triple write (that would be one extra round-trip per triple, multiplied
# across hundreds of triples per pipeline run). Refreshed once per
# write_triples_to_graph call (i.e. once per document, not once per
# triple) -- a brand-new entity created mid-document won't be fuzzy-
# matchable against by a LATER triple in the SAME document until the next
# document's call refreshes it, which is an acceptable tradeoff for not
# hitting the DB per-triple. entity_type is tracked alongside the key
# because fuzzy matching requires an exact type match as a hard gate (see
# normalize.find_fuzzy_match's docstring for why -- without it, "Hilton
# Honors Diamond" the TIER would silently merge into "Hilton Honors" the
# PROGRAM purely on string similarity).
_known_entities_cache = None


def _refresh_known_entities():
    global _known_entities_cache
    with driver.session() as session:
        result = session.run("MATCH (e:Entity) RETURN e.name AS name, e.entity_type AS entity_type")
        _known_entities_cache = [(row["name"], row["entity_type"]) for row in result]


def _resolve_or_register_key(raw_name: str, entity_type: str) -> str:
    """
    Returns the entity key to actually use for this name: either an
    existing similar entity's key (fuzzy match, same entity_type only,
    against the graph), or the candidate's own canonical key if nothing
    close enough already exists. Newly-used keys are added to the
    in-memory cache immediately so two triples in the SAME write call
    referencing the same new entity resolve to the same key, without
    needing a DB round-trip between them.
    """
    candidate_key = canonical_entity_key(raw_name)
    if _known_entities_cache is None:
        _refresh_known_entities()

    match = find_fuzzy_match(candidate_key, entity_type, _known_entities_cache)
    if match:
        return match

    _known_entities_cache.append((candidate_key, entity_type))
    return candidate_key


def write_triples_to_graph(doc: CanonicalDocument, facts: dict) -> int:
    triples = facts.get("triples", [])
    if not triples:
        return 0

    if not doc.url:
        raise MissingProvenanceError(f"doc_id={doc.doc_id} has no url -- refusing to write triples")
    if doc.authority_score is None:
        raise MissingProvenanceError(f"doc_id={doc.doc_id} has no authority_score -- refusing to write triples")
    if doc.freshness_score is None:
        raise MissingProvenanceError(f"doc_id={doc.doc_id} has no freshness_score -- refusing to write triples")

    # Refresh once per document (not once per triple) -- catches entities
    # written by OTHER documents/runs since this process started, while
    # keeping the per-triple cost to zero DB round-trips.
    _refresh_known_entities()

    with driver.session() as session:
        for t in triples:
            subj_key = _resolve_or_register_key(t["subject"], t.get("subject_type", "other"))
            obj_key = _resolve_or_register_key(t["object"], t.get("object_type", "other"))
            relation = canonical_relation(t["relation"])
            session.run("""
                MERGE (s:Entity {name: $subj_key})
                  ON CREATE SET s.display_name = $subj_display, s.entity_type = $subj_type
                MERGE (o:Entity {name: $obj_key})
                  ON CREATE SET o.display_name = $obj_display, o.entity_type = $obj_type
                MERGE (s)-[r:RELATES_TO {relation_type: $relation, doc_id: $doc_id}]->(o)
                SET r.detail = $detail,
                    r.relation_detail = $relation_detail,
                    r.tier_required = $tier_required,
                    r.source_url = $source_url,
                    r.access_date = $access_date,
                    r.program_context = $program,
                    r.authority_score = $authority_score,
                    r.authority_tier = $authority_tier,
                    r.freshness_score = $freshness_score,
                    r.domain = $domain
            """,
                subj_key=subj_key, subj_display=t["subject"], subj_type=t.get("subject_type", "other"),
                obj_key=obj_key, obj_display=t["object"], obj_type=t.get("object_type", "other"),
                relation=relation, doc_id=doc.doc_id,
                detail=t.get("detail", ""), relation_detail=t.get("relation_detail", ""),
                tier_required=t.get("tier_required"),
                source_url=doc.url, access_date=doc.ingested_at,
                program=doc.program,
                authority_score=doc.authority_score, authority_tier=doc.authority_tier,
                freshness_score=doc.freshness_score, domain=doc.domain,
            )
    return len(triples)


setup_graph_constraints()