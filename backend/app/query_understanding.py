"""
Query understanding + conversational memory. Ported from the Colab notebook,
unchanged in logic -- this is the layer that turns "add ramadas also" into
an updated, resolved set of programs/facets to retrieve and compare.
"""
import json
import time
from dataclasses import dataclass, field
from typing import List, Optional

from pydantic import BaseModel

from app.retry_utils import call_gemini_pooled

KNOWN_FACETS = [
    # --- earn_mechanics facets ---
    "bonus_category_spend", "non_transactional_earn", "credit_card_multiplier",
    "promotional_earn_events", "cashback_rate",
    # --- burn_mechanics facets ---
    "hotel_stay_redemption", "room_upgrade_value", "dining_redemption",
    "merchandise_redemption", "experience_redemption", "point_expiry_policy",
    "minimum_redemption_threshold",
    # --- partnerships facets ---
    "airline_transfer_partners", "hotel_transfer_partners", "retail_shopping_partners",
    "dining_partners", "rideshare_delivery_partners", "financial_partners",
    # --- tier_system / status facets ---
    "status_match", "lifetime_status", "tier_qualification_speed", "tier_benefit_generosity",
    # --- frequent-flyer-adjacent facets ---
    "lounge_access", "flight_upgrades", "companion_benefits", "priority_boarding_checkin",
    "baggage_benefits", "mileage_expiry_policy", "codeshare_partner_earning",
    "seat_upgrade_priority", "award_flight_availability",
    "geographic_availability",
    # --- digital_experience facets ---
    "mobile_app_quality", "personalization_features", "gamification_features",
    "booking_flexibility",
    # --- member_sentiment facets ---
    "customer_service_quality", "redemption_ease_complaints", "value_perception",
    # --- competitive_position / persona-driven facets ---
    "luxury_experience", "business_travel_value", "family_benefits",
    "budget_traveler_value", "sustainability_program",
    # --- restaurant / dining-program facets ---
    "restaurant_punch_card_value", "exclusive_menu_access", "reservation_priority",
    "birthday_or_anniversary_perk", "delivery_app_integration",
    # --- automotive / EV-program facets ---
    "ev_charging_rewards", "service_discount_value", "roadside_assistance_perk",
    "fuel_rewards_rate", "vehicle_upgrade_or_loaner_perk",
    # --- generic retail / cross-domain facets ---
    "tiered_discount_value", "free_shipping_threshold", "signup_bonus_value",
    "referral_bonus_value", "point_transfer_flexibility", "charitable_donation_option",
    "online_shopping_portal", "early_access_sales",
    # --- banking / fintech facets ---
    "statement_credit_value", "annual_fee_value_ratio", "purchase_protection_benefits",
    # --- grocery / CPG facets ---
    "grocery_points_rate", "subscription_bundling",
    # --- entertainment / streaming facets ---
    "streaming_bundle_value", "event_ticket_access",
    # --- coalition / cross-brand facets ---
    "coalition_partner_breadth", "point_pooling",
]

MAX_FACETS = 4


class QueryUnderstanding(BaseModel):
    """
    NOTE: persona/new_facet_suggested/historical_target_program are plain
    `str`, not `Optional[str]`. Optional[str] becomes anyOf:[string, null]
    in the generated JSON schema, and the installed google-genai SDK's
    schema converter turns that null branch into the literal string "NULL"
    -- which Gemini's own Type enum then rejects (it only knows
    STRING/NUMBER/INTEGER/BOOLEAN/ARRAY/OBJECT/TYPE_UNSPECIFIED), causing
    a pydantic ValidationError before any API call is even made. Using
    plain str + "use empty string for none" in the prompt avoids the null
    branch entirely; understand_query() below converts "" back to None
    after parsing so callers still see None.
    """
    programs: List[str]
    query_type: str  # "comparison", "standalone_simple", "standalone_multihop", or "historical_comparison"
    intent: str
    persona: str
    facets: List[str]
    new_facet_suggested: str
    # Historical comparison fields -- only populated when query_type is
    # "historical_comparison". Empty string / 0 sentinel for all others.
    historical_target_program: str   # the program being compared across time, e.g. "Marriott Bonvoy"
    historical_offset_days: int      # how many days back the "older" snapshot should be, e.g. 180 for 6 months


def understand_query(user_query: str, max_retries: int = 3) -> dict:
    prompt = f"""You are a query parser for a loyalty-program comparison tool.

Given a user's natural language query, extract:
1. programs: every distinct loyalty program or brand mentioned. If the
   user misspells or abbreviates a name (e.g. "ramonds", "marriot",
   "delta skymiles"), correct it to the real, official program name
   (e.g. "Ramada Rewards", "Marriott Bonvoy", "Delta SkyMiles"). Use
   your knowledge of real loyalty programs to resolve typos and partial
   names. If a name is too ambiguous or unrecognizable to confidently
   resolve, keep the user's original spelling rather than guessing.

2. query_type: exactly one of "comparison", "standalone_simple",
   "standalone_multihop", or "historical_comparison".

   - "comparison": the user wants two or more programs compared side by
     side. This is the default/most common case when 2+ programs are
     named and the user wants a broad multi-category breakdown of them.
     This includes GENERAL similarity/difference questions about two or
     more named programs' own attributes (e.g. "how are X and Y
     similar", "what do X and Y have in common", "differences between
     X and Y's benefits") -- as long as the question does NOT name a
     specific category of shared THIRD-PARTY entity to search for. See
     the standalone_multihop entry below for the sharp test that
     separates these two cases -- read it before defaulting to
     comparison whenever two programs are named.

   - "standalone_simple": the user wants information about/from ONE
     program (or asks a yes/no/existence question about one program),
     answerable by looking up that program's own facts directly --
     "what are X's tiers", "does X exist in India", "what's X's earn
     rate", "is X worth it". The defining feature: answering this does
     NOT require connecting facts ACROSS multiple different entities.

   - "standalone_multihop": the question requires CONNECTING separate
     facts through a chain of relationships to answer -- the answer is
     a PATH or INTERSECTION across entities, resolving to one or more
     SPECIFIC named third-party entities (a partner, hotel brand,
     airline, card, or benefit that connects the named programs), not a
     description of each program's own separate attributes.

     THE SHARP TEST (use this whenever the question mentions two or more
     programs AND uses language like "have in common", "share",
     "shared", "both work with", "in common"): would the ANSWER be a
     list of specific named entities (e.g. "W Hotels, St. Regis"), or
     would it be generic shared traits (e.g. "both have tiers, both
     have mobile apps")? If the question NAMES A CATEGORY of entity to
     search for -- "which HOTELS do X and Y have in common", "which
     PARTNERS do X and Y share", "what AIRLINES do both X and Y work
     with", "which CARD gives benefits through both X and Y" -- the
     answer is necessarily a list of specific named entities, so this
     IS standalone_multihop, even though the wording ("have in common",
     "share") sounds similar to a general similarity question. Only
     treat it as comparison when NO specific entity category is named
     and the question is genuinely asking about each program's own
     general traits side by side.

     Examples:
       "which hotels does Emirates Skywards and Marriott Bonvoy have in
       common" -> standalone_multihop (names a specific entity category:
       hotels; answer is specific hotel brand names)
       "which partner do Marriott and Hilton share" -> standalone_multihop
       "is there an airline that partners with both X and Y" -> standalone_multihop
       "what do Emirates Skywards and Marriott Bonvoy have in common" ->
       comparison (no entity category named; answer would be generic
       traits like "both are travel loyalty programs, both have tiers")
       "how are X and Y similar" -> comparison (same reasoning)

   - "historical_comparison": the user wants to compare ONE program
     against its OWN PAST STATE -- i.e. "how has X changed", "X now
     vs N months ago", "compare X today and 6 months back", "what
     changed in X over the last year". The defining feature: one
     program, two POINTS IN TIME (now vs some past date), not two
     different programs. This is completely different from a side-by-side
     "comparison" of two programs. Phrases that signal this:
       - "now vs [N months/years] ago"
       - "compare [program] today and [time] back"
       - "how has [program] changed over the last [N] months/years"
       - "[program] [time] ago vs now"
       - "what changed in [program] since [time]"
       - "show me [program]'s history"
       - "has [program] improved/gotten worse"
     For this query_type, populate historical_target_program with the
     program name and historical_offset_days with the number of days
     back (e.g. "4 months ago" = 120, "6 months" = 180, "1 year" = 365,
     "2 years" = 730, "3 weeks" = 21, "90 days" = 90). If no time
     offset is stated, default to 180 days.

   If genuinely unsure between standalone_simple and standalone_multihop,
   prefer standalone_simple. For comparison vs standalone_multihop when
   2+ programs are named, apply THE SHARP TEST above rather than
   defaulting to comparison automatically -- comparison is the fallback
   only after that test says the question isn't asking for specific
   connecting entities.

3. intent: a short snake_case label summarizing what comparison angle
   they want (e.g. "frequent_flyer", "luxury_stay", "family_travel"), or
   for standalone queries, what specific fact/question is being asked
   about (e.g. "geographic_availability", "signup_bonus_value"), or for
   historical queries, "historical_change_analysis".

4. persona: a short human-readable description of the traveler type, if
   the query implies one (e.g. "frequent flyer", "luxury traveller").
   Use an empty string "" if no persona is implied.

5. facets: choose facets from this fixed list that the query's intent
   maps to: {KNOWN_FACETS}
   Order the list with the MOST relevant facet first. Only include facets
   that are genuinely relevant; empty list is fine, fewer than {MAX_FACETS}
   is fine. Do not pad the list with marginal matches.
   For historical_comparison queries, use facets that reflect what the
   user seems most interested in knowing changed (or leave empty if
   general change tracking).

6. new_facet_suggested: if you believe the query needs a facet NOT in the
   list above, suggest ONE new snake_case facet name here. Otherwise use
   an empty string "".

7. historical_target_program: ONLY for historical_comparison queries --
   the canonical (typo-corrected) name of the ONE program being compared
   across time (e.g. "Marriott Bonvoy"). Use empty string "" for all
   other query types.

8. historical_offset_days: ONLY for historical_comparison queries -- the
   number of days back to look for the older snapshot. Convert natural
   language time references:
     "1 month" or "a month" = 30
     "2 months" = 60
     "3 months" = 90
     "4 months" = 120
     "5 months" = 150
     "6 months" = 180
     "9 months" = 270
     "1 year" or "a year" = 365
     "2 years" = 730
     "3 weeks" = 21
     "last week" = 7
   If no time offset is stated, use 180 as the default.
   Use 0 for all non-historical query types.

User query: "{user_query}"

Return ONLY the structured fields requested, nothing else."""

    last_error = None
    attempt_in_key = 0
    total_attempts = 0
    MAX_TEMPERATURE = 1.8

    while attempt_in_key < max_retries:

        try:
            temperature = 0.0 if attempt_in_key == 0 else 0.3 + (0.2 * attempt_in_key)
            temperature = min(temperature, MAX_TEMPERATURE)

            response = call_gemini_pooled(
                lambda client: client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": QueryUnderstanding,
                        "temperature": temperature,
                    },
                )
            )

            if len(response.text) > 2000:
                raise ValueError(
                    f"Response abnormally long ({len(response.text)} chars) -- "
                    f"likely a degenerate repetition loop, not valid JSON."
                )

            result: QueryUnderstanding = response.parsed
            parsed_dict = result.model_dump()

            parsed_dict["persona"] = parsed_dict["persona"] or None
            parsed_dict["new_facet_suggested"] = parsed_dict["new_facet_suggested"] or None
            parsed_dict["historical_target_program"] = parsed_dict["historical_target_program"] or None

            valid_query_types = (
                "comparison", "standalone_simple",
                "standalone_multihop", "historical_comparison",
            )
            if parsed_dict.get("query_type") not in valid_query_types:
                parsed_dict["query_type"] = "comparison"

            if len(parsed_dict["facets"]) > MAX_FACETS:
                parsed_dict["facets"] = parsed_dict["facets"][:MAX_FACETS]

            # For historical queries, ensure offset has a sensible default
            # if the model returned 0 (meaning it didn't fill it in).
            if parsed_dict["query_type"] == "historical_comparison":
                if not parsed_dict.get("historical_offset_days"):
                    parsed_dict["historical_offset_days"] = 180

            return parsed_dict

        except Exception as e:
            last_error = e
            total_attempts += 1
            print(f"  understand_query attempt {attempt_in_key + 1}/{max_retries} "
                  f"({total_attempts} total) failed: {e}")
            attempt_in_key += 1

    raise RuntimeError(
        f"Could not parse the query after {total_attempts} total attempts "
        f"using the Gemini key pool "
        f"(model likely hit a repetition-loop failure, or the API key(s) are unreachable). "
        f"Last error: {last_error}"
    )


@dataclass
class ConversationState:
    """One per chat session. Holds what's currently 'in scope' so follow-up
    turns can be resolved without re-stating everything."""
    programs: list = field(default_factory=list)
    query_type: str = "comparison"
    standalone_program: str = None
    intent: str = None
    persona: str = None
    facets: list = field(default_factory=list)
    last_resolved_query: str = None
    # Historical comparison fields -- None/0 when not in a historical turn.
    historical_target_program: str = None
    historical_offset_days: int = 0

    def to_dict(self) -> dict:
        return {
            "programs": self.programs,
            "query_type": self.query_type,
            "standalone_program": self.standalone_program,
            "intent": self.intent,
            "persona": self.persona,
            "facets": self.facets,
            "last_resolved_query": self.last_resolved_query,
            "historical_target_program": self.historical_target_program,
            "historical_offset_days": self.historical_offset_days,
        }

    @staticmethod
    def from_dict(data: dict) -> "ConversationState":
        state = ConversationState()
        state.programs = data.get("programs", [])
        state.query_type = data.get("query_type", "comparison")
        state.standalone_program = data.get("standalone_program")
        state.intent = data.get("intent")
        state.persona = data.get("persona")
        state.facets = data.get("facets", [])
        state.last_resolved_query = data.get("last_resolved_query")
        state.historical_target_program = data.get("historical_target_program")
        state.historical_offset_days = data.get("historical_offset_days", 0)
        return state


CONTEXTUAL_RESOLVER_PROMPT = """You are resolving a follow-up message in an ongoing
loyalty-program comparison conversation. You are given the CURRENT STATE (what
programs/facets are already in scope) and a NEW USER MESSAGE. Decide how the
new message changes that state.

Current state:
  programs in scope: {programs}
  current query type: {query_type}
  current intent: {intent}
  current facets: {facets}

New user message: "{user_message}"

Return ONLY this JSON structure:
{{
  "action": one of ["add_program", "remove_program", "replace_topic", "refine_facets", "standalone_aside", "historical_aside", "general_question"],
  "programs_to_add": [canonical program names to add, typo-corrected, empty list if none],
  "programs_to_remove": [canonical program names to remove, empty list if none],
  "new_intent": short snake_case intent label, or null to keep current intent,
  "facets_to_add": [facet names to add, empty list if none],
  "is_new_topic": true if this message abandons prior context entirely,
  "is_standalone_aside": true if the new message is a standalone question
    about ONE program's own current facts (not a historical question) --
    e.g. "what are X's tiers", "is X available in India". Also true if it
    asks for a SPECIFIC shared/connecting entity across the programs in
    scope -- e.g. "which hotels do X and Y have in common", "which
    partner do X and Y share" (use standalone_query_type=
    "standalone_multihop" for these). Does NOT change which programs
    are in the broader conversation scope.
  "standalone_query_type": if is_standalone_aside is true, either
    "standalone_simple" or "standalone_multihop". Otherwise null.
    Use the SHARP TEST: if the message names a specific category of
    entity to find (hotels, partners, airlines, cards) shared between
    the named programs, the answer is a list of specific named
    entities -> standalone_multihop, even if phrased as "have in
    common" or "share". Only treat a "have in common"/"similar" style
    question as an ordinary comparison (not an aside at all -- leave
    is_standalone_aside false) when NO specific entity category is
    named and the question is really asking about each program's own
    general traits side by side (e.g. "what do X and Y have in
    common" with no entity type specified, "how are X and Y similar").
  "standalone_program": if is_standalone_aside is true AND it's a
    standalone_simple question about ONE specific program, that program's
    canonical name. Otherwise null.
  "is_historical_aside": true if the new message is asking about ONE
    program's OWN CHANGE OVER TIME -- e.g. "how has Marriott changed
    over the last 6 months", "Hilton now vs 4 months ago", "what changed
    in X since last year", "has X improved". This is a one-off historical
    lookup, NOT a side-by-side comparison of two different programs.
    Does NOT change which programs are in the broader conversation scope.
  "historical_target_program": if is_historical_aside is true, the
    canonical (typo-corrected) name of the ONE program being compared
    across time. Otherwise null.
  "historical_offset_days": if is_historical_aside is true, the number
    of days back for the older snapshot. Convert natural language:
      "1 month"/"a month" = 30, "2 months" = 60, "3 months" = 90,
      "4 months" = 120, "5 months" = 150, "6 months" = 180,
      "9 months" = 270, "1 year"/"a year" = 365, "2 years" = 730,
      "last week" = 7, "3 weeks" = 21.
    Default to 180 if no time offset is stated. Use 0 for non-historical.
}}

Correct typos/abbreviations in program names the same way as before.
If is_new_topic is true, programs_to_remove should reflect clearing
everything currently in scope.
If is_standalone_aside is true, action should be "standalone_aside" and
programs_to_add/programs_to_remove should normally be empty.
If is_historical_aside is true, action should be "historical_aside" and
programs_to_add/programs_to_remove should normally be empty -- the aside
doesn't change the broader comparison scope.
Only one of is_standalone_aside / is_historical_aside can be true at once.
"""


def resolve_conversational_query(state: ConversationState, user_message: str) -> ConversationState:
    """Updates and returns the ConversationState based on the new message.
    Falls back to a fresh understand_query() call if state is empty (turn 1)."""
    if not state.programs:
        parsed = understand_query(user_message)
        state.programs = parsed["programs"]
        state.query_type = parsed.get("query_type", "comparison")
        state.standalone_program = (
            parsed["programs"][0]
            if state.query_type == "standalone_simple" and parsed["programs"]
            else None
        )
        state.intent = parsed["intent"]
        state.persona = parsed.get("persona")
        state.facets = parsed["facets"]
        state.last_resolved_query = user_message
        # Populate historical fields for turn-1 historical queries
        state.historical_target_program = parsed.get("historical_target_program")
        state.historical_offset_days = parsed.get("historical_offset_days", 0)
        return state

    prompt = CONTEXTUAL_RESOLVER_PROMPT.format(
        programs=state.programs, query_type=state.query_type, intent=state.intent,
        facets=state.facets, user_message=user_message,
    )
    response = call_gemini_pooled(
        lambda client: client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
    )
    delta = json.loads(response.text)

    if delta.get("is_new_topic"):
        state.programs = []
        state.facets = []
        state.query_type = "comparison"
        state.historical_target_program = None
        state.historical_offset_days = 0

    for p in delta.get("programs_to_remove", []):
        state.programs = [e for e in state.programs if e.lower() != p.lower()]

    for p in delta.get("programs_to_add", []):
        if p.lower() not in [e.lower() for e in state.programs]:
            state.programs.append(p)

    if delta.get("is_historical_aside"):
        # Historical aside: one program, compared to its own past state.
        # Does NOT disturb state.programs (broader comparison still in
        # scope for the next non-historical turn).
        state.query_type = "historical_comparison"
        state.historical_target_program = delta.get("historical_target_program")
        state.historical_offset_days = delta.get("historical_offset_days") or 180
        state.standalone_program = None

    elif delta.get("is_standalone_aside"):
        # Standalone aside: one program, current facts, not a comparison.
        state.query_type = delta.get("standalone_query_type") or "standalone_simple"
        state.standalone_program = delta.get("standalone_program")
        state.historical_target_program = None
        state.historical_offset_days = 0

    elif state.query_type in ("standalone_simple", "standalone_multihop", "historical_comparison"):
        # A normal follow-up after any non-comparison turn snaps back to
        # comparison mode (the aside was a one-off, not a lasting state).
        state.query_type = "comparison"
        state.standalone_program = None
        state.historical_target_program = None
        state.historical_offset_days = 0

    # If a standalone_simple conversation gained 2+ programs via a real
    # add (not an aside), flip to comparison.
    if state.query_type == "standalone_simple" and len(state.programs) >= 2 and not delta.get("is_standalone_aside"):
        state.query_type = "comparison"
        state.standalone_program = None

    if delta.get("new_intent"):
        state.intent = delta["new_intent"]

    for f in delta.get("facets_to_add", []):
        if f not in state.facets and f in KNOWN_FACETS:
            state.facets.append(f)
    if len(state.facets) > MAX_FACETS:
        state.facets = state.facets[:MAX_FACETS]

    if state.query_type == "comparison":
        state.last_resolved_query = f"Compare {', '.join(state.programs)}" if state.programs else user_message
        if state.intent:
            state.last_resolved_query += f" (intent: {state.intent})"
    else:
        state.last_resolved_query = user_message

    return state