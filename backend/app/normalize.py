"""
Name/relation string normalization. Ported unchanged from the notebook --
this is what makes graph lookups consistent regardless of how a program
name was capitalized/spelled when it was originally scraped.

EXTENDED for cross-program entity linking (multihop requirement): exact
normalized-string matching + a small hand-maintained alias dict catches
known cases ("amex" -> "american express"), but a real extraction
pipeline will keep producing variations the alias dict was never told
about ("Amex Card", "American Express®", "AmEx"). resolve_entity_key()
below fuzzy-matches a new entity name against names ALREADY in the graph
before deciding to create a new node, so multihop chains (e.g. Visa ->
Air India -> Lounge) don't silently break because "Air India" was written
slightly differently across two different source documents.
"""
import re

from rapidfuzz import fuzz

ENTITY_ALIASES = {
    "emirates skywards": "emirates",
    "ba": "british airways",
    "amex": "american express",
}
RELATION_ALIASES = {
    "has_partnership_with": "partners_with",
    "is_partnered_with": "partners_with",
    "grants": "unlocks",
    "provides": "offers",
    "includes": "offers",
}

# Fuzzy-match threshold for treating two entity names as the same node.
# Tuned conservatively high (90+) since merging two genuinely DIFFERENT
# entities into one node is a worse error than occasionally leaving two
# variants of the same entity as separate nodes -- false merges corrupt
# the graph silently, false negatives just mean slightly thinner multihop
# coverage, which is the safer failure direction.
FUZZY_MATCH_THRESHOLD = 90


def normalize_name(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"\s+", " ", name)
    name = re.sub(r"[^\w\s&-]", "", name)
    return name.strip()


def canonical_entity_key(raw_name: str) -> str:
    return ENTITY_ALIASES.get(normalize_name(raw_name), normalize_name(raw_name))


def canonical_relation(raw_relation: str) -> str:
    norm = raw_relation.strip().lower().replace(" ", "_")
    return RELATION_ALIASES.get(norm, norm)


def find_fuzzy_match(candidate_key: str, candidate_type: str, existing: list,
                       threshold: int = FUZZY_MATCH_THRESHOLD) -> str:
    """
    Returns the best-matching existing key if it's plausibly the same
    entity, else None. existing is a list of (key, entity_type) pairs.

    Two things had to be fixed after testing this against real cases:
      1. fuzz.ratio() under-scores genuine variants with extra words
         ("American Express Card" vs "American Express" only scores 86
         on plain ratio) -- token_set_ratio handles this correctly since
         it compares shared tokens rather than raw edit distance.
      2. token_set_ratio/partial_ratio score "Hilton Honors Diamond" vs
         "Hilton Honors" as a PERFECT 100 match -- but a membership TIER
         is a genuinely different entity than the PROGRAM itself (this is
         exactly what entity_type already distinguishes:
         "membership_tier" vs "loyalty_program"). String similarity alone
         would silently merge a tier into its parent program, corrupting
         the graph. Requiring candidate_type == existing_type as a hard
         gate before even scoring fixes this -- entities of different
         types never fuzzy-merge, no matter how similar their names look.
    """
    if not existing:
        return None
    best_key = None
    best_score = 0
    for key, entity_type in existing:
        if entity_type != candidate_type:
            continue  # hard gate -- never merge across different entity types
        if key == candidate_key:
            return key
        score = fuzz.token_set_ratio(candidate_key, key)
        if score > best_score:
            best_score = score
            best_key = key
    return best_key if best_score >= threshold else None