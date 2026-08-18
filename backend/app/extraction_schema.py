"""
Fixed entity/relation taxonomy + triple extraction schema. Ported
unchanged from the notebook's Cell B -- a closed vocabulary, enforced by
JSON schema at extraction time, prevents Gemini from fragmenting the same
concept into near-duplicate types (e.g. "loyalty_program" vs
"rewards_program" for the same kind of entity).
"""

KNOWN_ENTITY_TYPES = [
    "loyalty_program", "membership_tier", "partner_brand", "redemption_option",
    "earning_method", "benefit", "fee", "policy", "credit_card", "currency",
    "digital_feature", "geography", "other",
]

KNOWN_RELATION_TYPES = [
    "partners_with", "offers", "requires", "unlocks", "costs", "expires_after",
    "is_tier_of", "transfers_to", "earns_at_rate", "redeemable_for",
    "applies_to_region", "other",
]

TRIPLE_EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "triples": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "subject_type": {"type": "string", "enum": KNOWN_ENTITY_TYPES},
                    "relation": {"type": "string", "enum": KNOWN_RELATION_TYPES},
                    "relation_detail": {"type": "string"},
                    "object": {"type": "string"},
                    "object_type": {"type": "string", "enum": KNOWN_ENTITY_TYPES},
                    # NOTE: was {"type": ["string", "null"]} -- same null-type-array
                    # pattern that broke QueryUnderstanding's response_schema earlier
                    # (the SDK's Type enum has no NULL member). Use empty string ""
                    # as the "no tier required" sentinel instead; the prompt below
                    # tells the model to do this, and downstream code (graph_writer.py)
                    # already treats falsy tier_required as "no tier" either way.
                    "tier_required": {"type": "string"},
                    "detail": {"type": "string"},
                },
                "required": ["subject", "subject_type", "relation", "object", "object_type", "detail"],
            },
        }
    },
    "required": ["triples"],
}

EXTRACTION_PROMPT = """You are extracting structured facts from a loyalty/rewards program web page, for a knowledge graph that must work consistently across ANY domain -- hotels, airlines, coffee shops, retail, e-commerce, credit cards, anything.

Program being described: "{program}"

Extract every explicit factual relationship as a (subject, relation, object) triple.

IMPORTANT - use ONLY these fixed categories, do not invent new ones:

entity types (for subject_type and object_type): {entity_types}
relation types (for relation): {relation_types}

Pick the CLOSEST matching category even if imperfect -- consistency across documents
matters more than a perfect label. Use "other" only when truly nothing fits.
If the relation needs more nuance than the fixed list captures, put that nuance in
relation_detail (free text) rather than inventing a new relation category.

Rules:
- subject/object: canonical real-world name, consistent capitalization.
- The program itself should consistently be subject_type/object_type "loyalty_program" --
  e.g. "Marriott Bonvoy" is always "loyalty_program", never "rewards_program" or any
  other variant. Same applies to every other category: pick ONE name from the fixed
  list and use it the same way every time, regardless of the source wording.
- tier_required: empty string "" if not gated by a tier.
- Empty list if nothing factual/explicit is present in the text.

TEXT:
{text}
""" 