"""
Comparison report generation -- now returns STRUCTURED JSON instead of
free-text markdown. This is the fix for the malformed/concatenated-looking
output seen from the markdown version: asking an LLM to also format a table
in prose lets formatting and content quality vary together. Splitting them
-- LLM only judges/synthesizes content, code renders the table -- removes
an entire failure class (broken tables, truncated rows, inconsistent
markdown) and gives the frontend clean data instead of text to parse.
"""
import re
from typing import List, Literal

from pydantic import BaseModel

from app.clients import GEMINI_MODEL
from app.retry_utils import call_gemini_pooled
from app.query_understanding import ConversationState
from app.retrieval import retrieve_vector_context_by_category, retrieve_graph_context, detect_conflicts
from app.schema_utils import resolve_schema_refs


# ---------------------------------------------------------------
# Structured output schema. Each row is one comparable feature across
# all programs in scope. has_conflict + alternate_values lets the
# frontend render a visible "sources disagree" indicator instead of
# the LLM trying to express that in prose.
#
# NOTE: no Optional[...] anywhere below. Optional[X] becomes anyOf:[X, null]
# in the generated JSON schema, and the installed google-genai SDK's schema
# converter turns that null branch into the literal string "NULL", which
# Gemini's Type enum then rejects with a pydantic ValidationError before
# any API call happens. Using required fields with empty-string/-1
# sentinels instead avoids the null branch entirely. See
# query_understanding.py for the same fix with a longer explanation.
# ---------------------------------------------------------------
class SourceRef(BaseModel):
    url: str
    domain: str = ""
    authority_score: float = -1.0
    freshness_score: float = -1.0


# ---------------------------------------------------------------
# FLAT schema (replaces an earlier deeply-nested design: 8 separate
# category objects, each with several List[CitedSentence] fields, each
# CitedSentence carrying its own List[SourceRef]). That design hit a real
# Gemini API error: "schema produces a constraint that has too many
# states for serving" -- nesting one unbounded array inside another,
# repeated across ~28 fields x 2 programs, is combinatorially expensive
# for constrained decoding regardless of how clean the JSON Schema looks.
#
# This flat design asks for ONE repeated simple object instead: each Fact
# is one cited sentence, tagged with which program/category/subfield it
# belongs to. category and subfield are closed enums (same pattern as
# KNOWN_ENTITY_TYPES elsewhere) so "all 8 mandatory categories" is still
# enforced -- just via enum coverage, not via fixed nested schema shape.
# Measured: the old schema resolved to ~14KB; this one resolves to ~1KB.
# generate_comparison_report() below regroups the flat list into the same
# nested ProgramProfile shape the frontend already expects, so no
# frontend changes are needed for this fix.
# ---------------------------------------------------------------
MANDATORY_CATEGORIES = [
    "program_basics", "partnerships", "earn_mechanics", "digital_experience",
    "burn_mechanics", "member_sentiment", "tiers", "competitive_position",
]

SUBFIELDS_BY_CATEGORY = {
    "program_basics": ["name", "brand", "industry", "program_type", "geography", "membership_count"],
    "partnerships": ["partner_name", "partnership_type", "details"],
    "earn_mechanics": ["base_earn_rate", "bonus_categories", "non_transaction_earn"],
    "digital_experience": ["mobile_app", "app_ratings", "personalization", "gamification"],
    "burn_mechanics": ["redemption_options", "thresholds", "point_value", "expiry_policy"],
    "member_sentiment": ["ratings", "common_praise", "common_complaints", "source_checked"],
    "tiers": ["tier_names", "qualification_criteria", "benefits", "qualification_period"],
    "competitive_position": ["key_differentiators", "weaknesses", "closest_competitors"],
}
ALL_SUBFIELDS = sorted({s for subs in SUBFIELDS_BY_CATEGORY.values() for s in subs})


class Fact(BaseModel):
    program: str
    category: Literal[
        "program_basics", "partnerships", "earn_mechanics", "digital_experience",
        "burn_mechanics", "member_sentiment", "tiers", "competitive_position",
    ]
    subfield: str    # validity vs category checked in Python, not schema (see ALL_SUBFIELDS)
    text: str
    source_url: str = ""
    source_domain: str = ""


class ComparisonReport(BaseModel):
    summary: List[Fact]    # program="" / category="summary" / subfield="" for these
    programs: List[str]
    facts: List[Fact]


# ---------------------------------------------------------------
# Nested shapes used ONLY for re-grouping the flat response into what the
# frontend renders (ProgramProfileCard etc. in App.jsx) -- these are NOT
# sent to Gemini, so their nesting depth doesn't matter for the API limit.
# ---------------------------------------------------------------
class CitedSentence(BaseModel):
    text: str
    source_url: str = ""
    source_domain: str = ""


class Partnership(BaseModel):
    partner_name: str = ""
    partnership_type: str = ""
    details: List[CitedSentence] = []


class ProgramProfile(BaseModel):
    program: str
    program_basics: dict
    partnerships: List[Partnership] = []
    earn_mechanics: dict
    digital_experience: dict
    burn_mechanics: dict
    member_sentiment: dict
    tiers: dict
    competitive_position: dict


# ---------------------------------------------------------------
# Objective, rule-based scoring -- computed entirely in Python from
# already-cited Facts (post-regrouping), NOT a new LLM call. This is
# the direct response to mentor feedback #3: every point awarded here
# is backed by a stated, inspectable counting rule, not an LLM holistic
# "Program A is better" judgment. program_basics is intentionally
# excluded -- it's descriptive (name/geography/etc.), not a competitive
# dimension, so there's nothing meaningful to "win" there.
#
# Each rule operates on data that has ALREADY passed the citation-
# enforcement filter in generate_comparison_report() -- so a program
# can only score points for things it has real, sourced facts for.
# Sparse sourcing shows up as a LOW score, not a fabricated one.
#
# Must be defined BEFORE RenderedComparisonReport, since that class
# references ObjectiveScorecard as a field type.
# ---------------------------------------------------------------

class CategoryScore(BaseModel):
    category: str
    label: str
    rule: str
    program_scores: dict          # {program: float}
    program_counts: dict          # {program: raw count/metric}
    program_sources: dict         # {program: List[SourceRef]} -- the actual sourced facts behind each count
    winner: str
    reason: str


class ObjectiveScorecard(BaseModel):
    category_scores: List[CategoryScore]
    total_scores: dict
    overall_leader: str


def _award(counts: dict, metric_label: str) -> tuple:
    """Shared scoring primitive: higher count gets 1 point, tie gets 0.5
    each, lower gets 0. Builds a natural-language justification sentence
    naming the winner and the actual numbers."""
    if not counts:
        return {}, "", "No data available for this category."

    max_val = max(counts.values())
    winners = [p for p, v in counts.items() if v == max_val]
    programs = list(counts.keys())

    if len(winners) > 1 or max_val <= 0:
        scores = {p: 0.5 for p in counts}
        winner = ""
        if max_val <= 0:
            reason = f"Neither program has sourced data for {metric_label} yet -- no points awarded."
        else:
            reason = f"Tied -- both programs have {max_val} sourced {metric_label} ({', '.join(f'{p}: {v}' for p, v in counts.items())})."
    else:
        scores = {p: (1.0 if p == winners[0] else 0.0) for p in counts}
        winner = winners[0]
        loser = [p for p in programs if p != winner][0] if len(programs) > 1 else None
        if loser is not None:
            reason = (
                f"{winner} has more {metric_label} than {loser} "
                f"({counts[winner]} vs {counts[loser]}), so {winner} gets the point."
            )
        else:
            reason = f"{winner} leads on {metric_label} ({counts[winner]})."

    return scores, winner, reason


def _count_facts(profile: ProgramProfile, category: str, subfield: str) -> int:
    return len(getattr(profile, category)[subfield])


def _sources_for_facts(profile: ProgramProfile, category: str, subfield: str) -> List[SourceRef]:
    """Pulls the source_url/source_domain off each cited fact backing a
    count, deduped, so the scorecard can show exactly which sources
    justify a program's score -- not just the number."""
    facts = getattr(profile, category)[subfield]
    seen = set()
    refs = []
    for f in facts:
        url = f.get("source_url", "")
        if url and url not in seen:
            seen.add(url)
            refs.append(SourceRef(url=url, domain=f.get("source_domain", "")))
    return refs


def _sources_for_partnerships(profile: ProgramProfile) -> List[SourceRef]:
    seen = set()
    refs = []
    for partner in profile.partnerships:
        for d in partner.details:
            url = d.source_url
            if url and url not in seen:
                seen.add(url)
                refs.append(SourceRef(url=url, domain=d.source_domain))
    return refs


# ---------------------------------------------------------------
# FIXED: the old regex `r'(\d\.\d|\d)\s*(?:/\s*5|out of 5|stars?)?'` had a
# fully optional suffix and no word-boundary guards, so ANY bare digit
# 0-5 anywhere in a fact's text -- a year ("Updated in 2023" -> matches
# "2"), a percentage ("4.7% cashback" -> matches "4.7"), a tier count
# ("3 tier levels" -> matches "3") -- got silently extracted as if it
# were an app rating. That's a real risk to the objective scorecard's
# credibility: a wrong number feeding a "1 point to the higher-rated
# app" rule is exactly the kind of thing that undermines the "every
# point is grounded and inspectable" pitch.
#
# Fix: (?<!\d)...(?!\d) prevents matching a digit that's part of a
# longer number (so "2023"'s leading "2" can't match in isolation).
# A match is only accepted if it EITHER has an explicit rating suffix
# ("/5", "out of 5", "stars") OR the surrounding fact text contains an
# actual rating-context keyword ("rating", "rated", "app store",
# "google play", "play store"). A bare, contextless digit is rejected.
# Matches immediately followed by "%" are rejected outright (a
# percentage is never an app rating).
# ---------------------------------------------------------------
_RATING_RE = re.compile(
    r'(?<!\d)(\d(?:\.\d)?)(?!\d)\s*(/\s*5|out of 5|stars?)?',
    re.IGNORECASE,
)
_RATING_CONTEXT_WORDS = ("rating", "rated", "app store", "google play", "play store")


def _extract_numeric_rating_with_source(profile: ProgramProfile) -> tuple:
    """Same as before but also returns the SourceRef the rating was
    parsed from, so the rating-based score can still show its source."""
    for fact in profile.digital_experience.get("app_ratings", []):
        text = fact["text"]
        text_lower = text.lower()
        has_context = any(w in text_lower for w in _RATING_CONTEXT_WORDS)

        for m in _RATING_RE.finditer(text):
            val_str, suffix = m.group(1), m.group(2)
            end = m.end(1)
            if text[end:end + 1] == "%":
                continue  # percentage, not a rating -- reject outright
            has_suffix = bool(suffix)
            if not has_suffix and not has_context:
                continue  # bare digit with no rating context -- likely a false positive
            try:
                val = float(val_str)
            except ValueError:
                continue
            if 0 <= val <= 5:
                return val, SourceRef(url=fact.get("source_url", ""), domain=fact.get("source_domain", ""))
    return -1.0, None


def compute_objective_scorecard(profiles: List[ProgramProfile]) -> ObjectiveScorecard:
    programs = [p.program for p in profiles]
    category_scores: List[CategoryScore] = []

    def add_category(category, label, rule, counts, sources_by_program, metric_label):
        scores, winner, reason = _award(counts, metric_label)
        category_scores.append(CategoryScore(
            category=category, label=label, rule=rule,
            program_scores=scores, program_counts=counts,
            program_sources=sources_by_program,
            winner=winner, reason=reason,
        ))

    profile_by_program = {p.program: p for p in profiles}

    # 1. Partnerships
    add_category(
        "partnerships", "Partnership Breadth",
        "1 point to the program with more distinct sourced partner relationships.",
        {p.program: len(p.partnerships) for p in profiles},
        {p.program: [s.model_dump() for s in _sources_for_partnerships(p)] for p in profiles},
        "sourced partner relationships",
    )

    # 2. Earn flexibility
    add_category(
        "earn_mechanics", "Earn Flexibility",
        "1 point to the program with more distinct sourced bonus-earning categories.",
        {p.program: _count_facts(p, "earn_mechanics", "bonus_categories") for p in profiles},
        {p.program: [s.model_dump() for s in _sources_for_facts(p, "earn_mechanics", "bonus_categories")] for p in profiles},
        "sourced bonus-earning categories",
    )

    # 3. Redemption flexibility
    add_category(
        "burn_mechanics", "Redemption Flexibility",
        "1 point to the program with more distinct sourced redemption options.",
        {p.program: _count_facts(p, "burn_mechanics", "redemption_options") for p in profiles},
        {p.program: [s.model_dump() for s in _sources_for_facts(p, "burn_mechanics", "redemption_options")] for p in profiles},
        "sourced redemption options",
    )

    # 4. Digital experience -- numeric app rating if both available, else
    #    coverage-count fallback. `ratings_with_src` MUST be defined
    #    before the branch that reads it.
    ratings_with_src = {p.program: _extract_numeric_rating_with_source(p) for p in profiles}
    ratings = {prog: val for prog, (val, _src) in ratings_with_src.items()}

    if all(v >= 0 for v in ratings.values()):
        add_category(
            "digital_experience", "Digital Experience",
            "1 point to the program with the higher sourced app store rating (out of 5).",
            ratings,
            {prog: ([src.model_dump()] if src else []) for prog, (_val, src) in ratings_with_src.items()},
            "app store rating (out of 5)",
        )
    else:
        add_category(
            "digital_experience", "Digital Experience",
            "App ratings not available for both programs -- 1 point to the program with more sourced digital-experience facts overall (coverage proxy).",
            {p.program: sum(len(v) for v in p.digital_experience.values()) for p in profiles},
            {p.program: [s.model_dump() for sub in p.digital_experience for s in _sources_for_facts(p, "digital_experience", sub)] for p in profiles},
            "sourced digital-experience facts",
        )

    # 5. Member sentiment -- net praise minus complaints; sources shown
    #    are the union of both, since both contribute to the number.
    net_sentiment = {
        p.program: (
            _count_facts(p, "member_sentiment", "common_praise")
            - _count_facts(p, "member_sentiment", "common_complaints")
        ) for p in profiles
    }
    sentiment_sources = {}
    for p in profiles:
        praise_src = _sources_for_facts(p, "member_sentiment", "common_praise")
        complaint_src = _sources_for_facts(p, "member_sentiment", "common_complaints")
        seen = set()
        merged = []
        for s in praise_src + complaint_src:
            if s.url not in seen:
                seen.add(s.url)
                merged.append(s.model_dump())
        sentiment_sources[p.program] = merged
    add_category(
        "member_sentiment", "Member Sentiment",
        "1 point to the program with the higher (sourced praise mentions minus sourced complaint mentions).",
        net_sentiment,
        sentiment_sources,
        "net sentiment points (praise minus complaints)",
    )

    # 6. Tier structure
    add_category(
        "tiers", "Tier Structure",
        "1 point to the program with more distinct sourced membership tiers.",
        {p.program: _count_facts(p, "tiers", "tier_names") for p in profiles},
        {p.program: [s.model_dump() for s in _sources_for_facts(p, "tiers", "tier_names")] for p in profiles},
        "sourced membership tiers",
    )

    # 7. Competitive position
    add_category(
        "competitive_position", "Documented Differentiators",
        "1 point to the program with more distinct sourced differentiator claims (counts documented claims, not independently verified superiority).",
        {p.program: _count_facts(p, "competitive_position", "key_differentiators") for p in profiles},
        {p.program: [s.model_dump() for s in _sources_for_facts(p, "competitive_position", "key_differentiators")] for p in profiles},
        "sourced differentiator claims",
    )

    total_scores = {p: 0.0 for p in programs}
    for cs in category_scores:
        for p, v in cs.program_scores.items():
            total_scores[p] += v

    max_total = max(total_scores.values()) if total_scores else 0
    leaders = [p for p, v in total_scores.items() if v == max_total]
    overall_leader = leaders[0] if len(leaders) == 1 else ""

    return ObjectiveScorecard(
        category_scores=category_scores,
        total_scores=total_scores,
        overall_leader=overall_leader,
    )

class RenderedComparisonReport(BaseModel):
    """What generate_comparison_report() actually returns -- the flat
    ComparisonReport from Gemini, regrouped into per-program profiles."""
    summary: List[CitedSentence]
    programs: List[str]
    profiles: List[ProgramProfile]
    all_sources: List[SourceRef]
    scorecard: ObjectiveScorecard


def _source_ref(triple_or_chunk: dict) -> SourceRef:
    # .get(...) can legitimately return None when a key is missing from the
    # underlying Neo4j row / Chroma metadata -- substitute the same sentinel
    # defaults SourceRef itself uses, since the field types are now strict
    # (no Optional) and Pydantic will reject an explicit None.
    return SourceRef(
        url=triple_or_chunk.get("source_url") or triple_or_chunk.get("url") or "",
        domain=triple_or_chunk.get("domain") or "",
        authority_score=triple_or_chunk.get("authority_score") if triple_or_chunk.get("authority_score") is not None else -1.0,
        freshness_score=triple_or_chunk.get("freshness_score") if triple_or_chunk.get("freshness_score") is not None else -1.0,
    )


def build_context_blob(vector_ctx: dict, graph_ctx: dict) -> tuple:
    """Same context-assembly logic as the notebook, but returns plain text
    for the prompt AND a flat list of all source refs (for all_sources)."""
    sections = []
    all_sources = []

    for program in vector_ctx:
        lines = [f"## {program}"]
        program_triples = graph_ctx.get(program, [])
        resolved, conflicts = detect_conflicts(program_triples)

        lines.append("\n### Relevant facts (knowledge graph):")
        for t in resolved:
            tier_note = f" [requires tier: {t['tier_required']}]" if t.get("tier_required") else ""
            relation_note = f" ({t['relation_detail']})" if t.get("relation_detail") else ""
            lines.append(
                f"- {t['subject']} --{t['relation']}{relation_note}--> {t['object']}{tier_note}. "
                f"{t['detail']} (source_url: {t['source_url']}, domain: {t.get('domain')}, "
                f"authority={t['authority_score']:.2f}, freshness={t['freshness_score']:.2f})"
            )
            if t.get("source_url"):
                all_sources.append(_source_ref(t))

        if conflicts:
            lines.append("\n### CONFLICTING INFORMATION FOUND:")
            for c in conflicts:
                lines.append(f"\n- {c['subject']} -- {c['relation']}:")
                p = c["primary"]
                lines.append(
                    f"    PRIMARY (authority={p['authority_score']:.2f}, freshness={p['freshness_score']:.2f}): "
                    f"\"{p['object']}\" -- {p['detail']} (source_url: {p['source_url']}, domain: {p.get('domain')})"
                )
                for alt in c["alternatives"]:
                    lines.append(
                        f"    ALSO REPORTED (authority={alt['authority_score']:.2f}, freshness={alt['freshness_score']:.2f}): "
                        f"\"{alt['object']}\" -- {alt['detail']} (source_url: {alt['source_url']}, domain: {alt.get('domain')})"
                    )
                    if alt.get("source_url"):
                        all_sources.append(_source_ref(alt))

        lines.append("\n### Relevant page excerpts (vector search):")
        program_vector_ctx = vector_ctx.get(program, [])
        if isinstance(program_vector_ctx, dict):
            # Per-category shape from retrieve_vector_context_by_category --
            # group excerpts under their category so the LLM can see which
            # category each excerpt was actually retrieved for, instead of
            # one undifferentiated pile (helps it actually cover all 8
            # categories instead of over-indexing on whichever excerpts
            # happen to read as most "relevant" overall).
            #
            # FIXED: this branch was still truncating at 400 chars while
            # the flat-list branch below (fact_lookup.py's path) used 800
            # -- an inconsistency that silently dropped the second half of
            # longer chunks specifically on the comparison-report path
            # (the one that matters most for the 8-category schema
            # coverage). Now both branches truncate at 800 consistently.
            for category, chunks in program_vector_ctx.items():
                if not chunks:
                    continue
                lines.append(f"\n**For category '{category}':**")
                for c in chunks:
                    regional_flag = " [REGIONAL SITE -- see geographic scope caution above]" if c.get("is_regional") else ""
                    lines.append(f"- (source_url: {c['url']}, domain: {c.get('domain')}, authority={c['authority_score']:.2f}){regional_flag} {c['text'][:800]}")
                    if c.get("url"):
                        all_sources.append(_source_ref(c))
        else:
            # Flat-list shape from retrieve_vector_context (fact_lookup.py's path).
            for c in program_vector_ctx:
                regional_flag = " [REGIONAL SITE -- see geographic scope caution above]" if c.get("is_regional") else ""
                lines.append(f"- (source_url: {c['url']}, domain: {c.get('domain')}, authority={c['authority_score']:.2f}){regional_flag} {c['text'][:800]}")
                if c.get("url"):
                    all_sources.append(_source_ref(c))

        sections.append("\n".join(lines))

    # dedupe sources by URL
    seen = set()
    deduped = []
    for s in all_sources:
        if s.url and s.url not in seen:
            seen.add(s.url)
            deduped.append(s)

    return "\n\n".join(sections), deduped


COMPARISON_PROMPT = """You are comparing loyalty/rewards programs and must return
STRUCTURED data only -- a flat list of tagged facts, no nested objects, no
markdown, no prose tables.

User's request: "{resolved_query}"
Programs being compared: {programs}
Comparison angle / intent: {intent}
{persona_line}

You are given retrieved facts and excerpts below, each tagged with source_url,
domain, and authority/freshness scores.

Produce a flat list of Fact entries in `facts`. Each Fact is ONE sentence/claim,
tagged with which program it's about, which category it belongs to, and which
subfield within that category. Output MULTIPLE Fact entries to cover a program
fully -- do not cram several claims into one Fact's text.

MANDATORY CATEGORIES -- every program in {programs} MUST have at least an
attempt at EVERY category below (it's fine to end up with zero facts for a
subfield if sources genuinely don't cover it -- just don't skip trying):

1. category="program_basics", subfield one of: name, brand, industry, program_type, geography, membership_count
2. category="partnerships", subfield one of: partner_name, partnership_type, details
   (for partnership_type, the text should be exactly "earn", "burn", "both", or "unclear")
3. category="earn_mechanics", subfield one of: base_earn_rate, bonus_categories, non_transaction_earn
4. category="digital_experience", subfield one of: mobile_app, app_ratings, personalization, gamification
5. category="burn_mechanics", subfield one of: redemption_options, thresholds, point_value, expiry_policy
6. category="member_sentiment", subfield one of: ratings, common_praise, common_complaints, source_checked
7. category="tiers", subfield one of: tier_names, qualification_criteria, benefits, qualification_period
8. category="competitive_position", subfield one of: key_differentiators, weaknesses, closest_competitors

EVERY SINGLE FACT MUST HAVE A REAL SOURCE -- THIS IS ABSOLUTE, NO EXCEPTIONS:
  - source_url and source_domain must be the literal values from the retrieved
    context below that support THAT specific fact. Never invent a URL.
  - A Fact with empty/missing source_url is NOT ALLOWED. If you cannot point
    to a specific source_url from the retrieved context for a claim, DO NOT
    output that Fact at all -- skip it entirely rather than stating it
    without a citation. Every fact the reader sees must be clickable back
    to where it came from.
  - If retrieved sources DISAGREE on something (e.g. one says the program
    operates in the UAE, another says the US), do NOT pick a winner -- output
    TWO separate Fact entries, same program/category/subfield, each with its
    own text and its OWN real source, so the disagreement is visible rather
    than hidden.
  - If you genuinely find nothing for a subfield, simply don't output a Fact
    for it -- do not invent a "not available" fact with no source.

GEOGRAPHIC SCOPE CAUTION: many brands operate region-specific websites
(e.g. a domain ending in a country code like .ae, .uk, .in, or a country
name/code in the URL path). A fact sourced from ONE region's site --
geography served, currency, age requirements, specific promotions, legal
terms -- describes THAT region, not necessarily the program globally,
even if no other source contradicts it. Phrase such facts as scoped to
that region (e.g. "Operates in the UAE" cited to starbucks.ae) rather
than stating it as the program's only/overall geography, UNLESS multiple
independent sources confirm the same scope or the program is explicitly
single-region.

For `summary`: 2-4 Fact entries giving the overall verdict (use
category="program_basics", subfield="name" as a placeholder tag for these --
they're handled separately from the per-category facts below).

IMPORTANT: Extract EVERY distinct fact you can find in the retrieved 
context for EVERY category. Do not skip facts because they seem minor 
or redundant -- completeness is more important than brevity here. A 
fact present in the context that is NOT in your output is a miss.

Do not invent facts not present in the retrieved context below.

RETRIEVED CONTEXT:
{context_blob}
"""


def _regroup_facts_into_profiles(facts: List[Fact], programs: List[str]) -> List[ProgramProfile]:
    """Turns the flat Gemini response back into the nested shape the
    frontend already renders (App.jsx's ProgramProfileCard etc.) -- this
    regrouping happens in Python, not in the schema sent to Gemini, so it
    doesn't count against the API's nested-array complexity limit."""

    def empty_category_dict(category: str) -> dict:
        return {sub: [] for sub in SUBFIELDS_BY_CATEGORY[category]}

    def cited(f: Fact) -> dict:
        return {"text": f.text, "source_url": f.source_url, "source_domain": f.source_domain}

    profiles = []
    for program in programs:
        program_facts = [f for f in facts if f.program == program]
        by_category = {cat: empty_category_dict(cat) for cat in MANDATORY_CATEGORIES}

        partnerships_by_name: dict = {}

        for f in program_facts:
            if f.category not in by_category:
                continue  # model drifted outside the enum somehow -- drop rather than crash
            if f.category == "partnerships":
                # partnerships need special handling: group facts by partner_name
                # text (the model outputs partner_name as its own Fact per partner)
                if f.subfield == "partner_name":
                    partnerships_by_name.setdefault(f.text, {"partner_name": f.text, "partnership_type": "", "details": []})
                elif f.subfield == "partnership_type":
                    # applies to the most recently named partner -- best effort,
                    # since the flat format has no explicit grouping key
                    if partnerships_by_name:
                        list(partnerships_by_name.values())[-1]["partnership_type"] = f.text
                elif f.subfield == "details":
                    if partnerships_by_name:
                        list(partnerships_by_name.values())[-1]["details"].append(cited(f))
                continue
            if f.subfield in by_category[f.category]:
                by_category[f.category][f.subfield].append(cited(f))

        profiles.append(ProgramProfile(
            program=program,
            program_basics=by_category["program_basics"],
            partnerships=[Partnership(**p) for p in partnerships_by_name.values()],
            earn_mechanics=by_category["earn_mechanics"],
            digital_experience=by_category["digital_experience"],
            burn_mechanics=by_category["burn_mechanics"],
            member_sentiment=by_category["member_sentiment"],
            tiers=by_category["tiers"],
            competitive_position=by_category["competitive_position"],
        ))

    return profiles


def generate_comparison_report(state: ConversationState) -> RenderedComparisonReport:
    vector_ctx = retrieve_vector_context_by_category(state.programs, state.facets)
    graph_ctx = retrieve_graph_context(state.programs, state.facets)
    context_blob, all_sources = build_context_blob(vector_ctx, graph_ctx)

    persona_line = f"Traveler persona: {state.persona}" if state.persona else ""

    prompt = COMPARISON_PROMPT.format(
        resolved_query=state.last_resolved_query,
        programs=state.programs,
        intent=state.intent,
        persona_line=persona_line,
        context_blob=context_blob,
    )

    response = call_gemini_pooled(
        lambda client: client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": resolve_schema_refs(ComparisonReport),
            },
        )
    )

    flat_report = ComparisonReport.model_validate_json(response.text)

    # HARD ENFORCEMENT of "every sentence needs a clickable source" --
    # the prompt asks for this, but the schema itself can't require a
    # non-empty source_url (it's just a str field with a "" default), so
    # the model COULD slip through a fact with no citation despite being
    # told not to. This filters any such fact out in Python before it
    # ever reaches the rendered report, so an uncited claim can never
    # actually appear to the user, even if the LLM doesn't follow the
    # instruction perfectly every time.
    def _is_cited(fact) -> bool:
        return bool(fact.source_url and fact.source_url.strip())

    uncited_facts = [f for f in flat_report.facts if not _is_cited(f)]
    if uncited_facts:
        print(f"WARNING: dropped {len(uncited_facts)} fact(s) with no source_url "
              f"(model did not follow the citation requirement): "
              f"{[(f.program, f.category, f.subfield, f.text[:40]) for f in uncited_facts]}")
    cited_facts = [f for f in flat_report.facts if _is_cited(f)]

    uncited_summary = [s for s in flat_report.summary if not _is_cited(s)]
    if uncited_summary:
        print(f"WARNING: dropped {len(uncited_summary)} summary sentence(s) with no source_url")
    cited_summary = [s for s in flat_report.summary if _is_cited(s)]

    profiles = _regroup_facts_into_profiles(cited_facts, state.programs)
    summary = [
        CitedSentence(text=f.text, source_url=f.source_url, source_domain=f.source_domain)
        for f in cited_summary
    ]

    scorecard = compute_objective_scorecard(profiles)

    return RenderedComparisonReport(
        summary=summary,
        programs=state.programs,
        profiles=profiles,
        all_sources=all_sources,
        scorecard=scorecard,
    )