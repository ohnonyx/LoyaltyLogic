"""
Standalone answer generation: handles questions about ONE program
(standalone_simple) or questions requiring a chain/intersection across
multiple entities (standalone_multihop) -- as opposed to comparison.py's
multi-program side-by-side comparisons. Routed here based on
ConversationState.query_type -- see query_understanding.py.
"""
from typing import List

from pydantic import BaseModel

from app.clients import GEMINI_MODEL
from app.retry_utils import call_gemini_pooled
from app.query_understanding import ConversationState
from app.retrieval import retrieve_vector_context, retrieve_graph_context, retrieve_multihop_graph_context
from app.comparison import build_context_blob
from app.schema_utils import resolve_schema_refs


class FactSourceRef(BaseModel):
    url: str
    domain: str = ""


class FactAnswer(BaseModel):
    question: str
    program: str
    explanation: str    # the actual answer, as direct prose -- this IS the
                          # answer now, not a separate yes/no/unknown field.
                          # Removed the old `answer` field entirely: it was
                          # forcing every question into yes/no/unknown even
                          # when the explanation already contained a real,
                          # complete answer (e.g. "what are X's tiers"
                          # producing answer="unknown" alongside an
                          # explanation that correctly listed all 5 tiers --
                          # self-contradictory and useless to the reader).
    confidence: str      # still a genuinely useful signal on its own --
                          # "how well-supported is this" -- kept separate
                          # from the contradictory answer field that's gone.
    sources: List[FactSourceRef] = []


STANDALONE_SIMPLE_PROMPT = """You are answering a question about ONE specific
loyalty/rewards program. Return STRUCTURED data only.

Question: "{resolved_query}"
Program: {program}

You are given retrieved facts and excerpts below, each tagged with source_url
and domain.

Answer fields:
- explanation: the actual, direct answer to the question, as 1-4 sentences
  grounded ONLY in the retrieved context below. This IS the answer -- write
  it as a complete, direct response (e.g. for "what are X's tiers": "X's
  tiers are Silver, Gold, Platinum, Titanium, and Ambassador Elite."), not
  a vague summary around the answer. If the retrieved context below
  genuinely contains nothing relevant to the question, say so plainly
  (e.g. "The retrieved sources don't mention this.") -- do NOT guess or
  use outside/parametric knowledge to fill the gap, even if you believe
  you know the real answer.
- confidence: "high" if multiple sources agree or one highly authoritative
  source is explicit and unambiguous; "medium" if only one source addresses
  it, or sources partially conflict; "low" if you're inferring rather than
  reading an explicit statement, or if nothing relevant was found at all.
- sources: every source_url that informed your answer. Empty list only if
  nothing relevant was found.

IMPORTANT: it is far better to say plainly that the sources don't address
the question than to guess or state something not grounded in the
retrieved context below.

RETRIEVED CONTEXT:
{context_blob}
"""


STANDALONE_MULTIHOP_PROMPT = """You are answering a question that requires
connecting facts across MULTIPLE entities through a chain of relationships --
not a direct property of one entity, but a PATH or INTERSECTION across
several. Return STRUCTURED data only.

Question: "{resolved_query}"

You are given a set of graph PATHS below -- each line is one hop
(subject --relation--> object), tagged with its source_url and domain.
Multiple consecutive lines sharing entities form a chain; look across
ALL the lines together to find paths or intersections that answer the
question (e.g. for "which airline partners with both Marriott and
Hilton", look for an airline entity that appears as the object/subject
of a partners_with-type relation originating from BOTH Marriott and
Hilton in the lines below).

Each entity is tagged with its type in brackets, e.g. [partner_program],
[credit_card], [benefit], [reward_currency]. When answering a "shared
partner" or "common connection" question, ONLY treat a match as a real
answer if the shared object is a genuine named third-party entity (an
airline, hotel brand, card issuer, or similar organization/product) --
NOT a generic concept both programs happen to describe with similar
wording, such as "points," "exclusive benefits," "Lounge Access," or
other reward-currency/benefit-category nodes. Two programs both having a
relation to "points" or "exclusive benefits" is NOT a shared partner --
it just means both programs use similar generic language to describe
their own separate reward systems. If the only matches you find are
generic concept nodes like these, say so plainly and report that no
genuine shared-partner entity was found, rather than naming a generic
concept as if it were an answer.

Answer fields:
- explanation: the actual, direct answer -- name the specific
  airline/card/entity found (or state plainly that no path in the data
  connects the entities the question asks about, if that's the case),
  then describe the SPECIFIC chain of hops (in order) that led to that
  answer. Grounded ONLY in the lines below -- if no complete chain
  exists in the data, say so plainly rather than guessing at a
  connection that isn't actually there.
- confidence: "high" if a complete, unambiguous chain/intersection
  through a genuine named entity is present in the data; "medium" if
  you're combining partial chains across several lines; "low" if you're
  inferring a connection not explicitly spelled out as a complete chain,
  or if no path was found at all.
- sources: every source_url from the hops that formed the chain you used.
  Empty list only if no relevant path was found.

IMPORTANT: it is far better to say plainly that no connection was found
than to guess at one the data doesn't actually show as a complete chain,
or to report a generic shared concept (like "points") as if it were a
real shared partner.

GRAPH PATHS:
{paths_blob}
"""


def _build_paths_blob(paths: list) -> tuple:
    """Formats raw multihop path rows into the text blob Gemini reasons
    over, and collects distinct sources for the final FactAnswer.

    Includes each entity's type in brackets (e.g. [partner_program] vs
    [reward_currency]) so Gemini can distinguish a genuine shared
    third-party entity from two programs both having a relation to the
    same generic concept (e.g. both programs "offer" -> "points"). Without
    this, "points" or "exclusive benefits" can look structurally identical
    to a real shared partner like "W Hotels" -- same shape, wrong answer.
    """
    lines = []
    sources = []
    seen_urls = set()
    for p in paths:
        subj_type = p.get("subject_type") or "unknown"
        obj_type = p.get("object_type") or "unknown"
        lines.append(
            f"- {p['subject']} [{subj_type}] --{p['relation']}--> "
            f"{p['object']} [{obj_type}]. "
            f"{p.get('detail') or ''} (source_url: {p.get('source_url')}, domain: {p.get('domain')})"
        )
        url = p.get("source_url")
        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append(FactSourceRef(url=url, domain=p.get("domain") or ""))
    return "\n".join(lines), sources


def generate_fact_answer(state: ConversationState) -> FactAnswer:
    """Routes to the simple or multihop answer path based on state.query_type."""
    if state.query_type == "standalone_multihop":
        return _generate_multihop_answer(state)
    return _generate_simple_answer(state)


def _generate_simple_answer(state: ConversationState) -> FactAnswer:
    program = state.standalone_program or state.programs[0]

    vector_ctx = retrieve_vector_context([program], state.facets, state.intent)
    graph_ctx = retrieve_graph_context([program], state.facets)
    context_blob, _all_sources = build_context_blob(vector_ctx, graph_ctx)

    prompt = STANDALONE_SIMPLE_PROMPT.format(
        resolved_query=state.last_resolved_query,
        program=program,
        context_blob=context_blob,
    )

    response = call_gemini_pooled(
        lambda client: client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": resolve_schema_refs(FactAnswer),
            },
        )
    )

    return FactAnswer.model_validate_json(response.text)


def _generate_multihop_answer(state: ConversationState) -> FactAnswer:
    # Multihop questions aren't scoped to one program -- seed the traversal
    # from every program/entity actually named in the query.
    entity_names = state.programs if state.programs else ([state.standalone_program] if state.standalone_program else [])
    paths = retrieve_multihop_graph_context(entity_names)
    paths_blob, sources = _build_paths_blob(paths)

    prompt = STANDALONE_MULTIHOP_PROMPT.format(
        resolved_query=state.last_resolved_query,
        paths_blob=paths_blob or "(no graph paths found for these entities)",
    )

    response = call_gemini_pooled(
        lambda client: client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": resolve_schema_refs(FactAnswer),
            },
        )
    )

    answer = FactAnswer.model_validate_json(response.text)
    # program field on FactAnswer doesn't map cleanly to a multihop
    # question (it's not about one program) -- use a joined label instead.
    answer.program = " & ".join(entity_names) if entity_names else "multiple entities"
    return answer