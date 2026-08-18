"""
Diff Engine -- computes a structured field-level diff between two
ProgramProfile snapshots in pure Python, BEFORE anything reaches Gemini.
This is deliberate: feeding Gemini two full JSONs and asking it to "find
the differences" is both expensive and a hallucination risk (it could
invent a change, or miss one). Instead Python does the literal diffing
(cheap, deterministic, zero hallucination risk), and Gemini's only job
is to turn an already-correct list of changes into readable prose.
"""
from typing import List

from pydantic import BaseModel

from app.clients import GEMINI_MODEL
from app.retry_utils import call_gemini_pooled
from app.schema_utils import resolve_schema_refs

# Subfields worth diffing -- mirrors SUBFIELDS_BY_CATEGORY in comparison.py,
# excluding program_basics (rarely changes meaningfully turn to turn) and
# treating each as a list of cited-sentence texts (set-comparison, not
# positional -- order doesn't matter, content does).
DIFFABLE_CATEGORIES = [
    "earn_mechanics", "digital_experience", "burn_mechanics",
    "member_sentiment", "tiers", "competitive_position",
]


class FieldChange(BaseModel):
    category: str
    subfield: str
    added: List[str] = []      # texts present in new but not old
    removed: List[str] = []    # texts present in old but not new


class DiffResult(BaseModel):
    program: str
    old_date: str
    new_date: str
    changes: List[FieldChange]
    has_changes: bool


def _texts(profile_dict: dict, category: str, subfield: str) -> set:
    facts = profile_dict.get(category, {}).get(subfield, [])
    return {f["text"] for f in facts if isinstance(f, dict) and f.get("text")}


def compute_diff(old_snapshot: dict, new_snapshot: dict) -> DiffResult:
    old_profile = old_snapshot["profile"]
    new_profile = new_snapshot["profile"]
    program = new_snapshot["program"]

    changes = []
    for category in DIFFABLE_CATEGORIES:
        subfields = set(old_profile.get(category, {}).keys()) | set(new_profile.get(category, {}).keys())
        for subfield in subfields:
            old_texts = _texts(old_profile, category, subfield)
            new_texts = _texts(new_profile, category, subfield)
            added = sorted(new_texts - old_texts)
            removed = sorted(old_texts - new_texts)
            if added or removed:
                changes.append(FieldChange(
                    category=category, subfield=subfield,
                    added=added, removed=removed,
                ))

    # Partnerships are a List[Partnership], not a dict -- diff by partner_name set
    old_partners = {p["partner_name"] for p in old_profile.get("partnerships", []) if p.get("partner_name")}
    new_partners = {p["partner_name"] for p in new_profile.get("partnerships", []) if p.get("partner_name")}
    added_partners = sorted(new_partners - old_partners)
    removed_partners = sorted(old_partners - new_partners)
    if added_partners or removed_partners:
        changes.append(FieldChange(
            category="partnerships", subfield="partner_name",
            added=added_partners, removed=removed_partners,
        ))

    return DiffResult(
        program=program,
        old_date=old_snapshot["snapshot_date"],
        new_date=new_snapshot["snapshot_date"],
        changes=changes,
        has_changes=len(changes) > 0,
    )


class DiffSummary(BaseModel):
    summary: str   # plain prose, no Optional per the existing schema convention


DIFF_SUMMARY_PROMPT = """You are summarizing CONFIRMED changes to a loyalty
program between two dates. Every change below is already verified by direct
comparison -- do not second-guess, invent, or add anything not listed here.

Program: {program}
Comparing: {old_date} -> {new_date}

CONFIRMED CHANGES:
{changes_blob}

Write a short, readable summary (3-6 sentences) of what changed, focusing on
the most meaningful shifts for a member (new/removed partners, tier changes,
earn/burn rate changes, sentiment shifts). Do not state anything not present
in the CONFIRMED CHANGES above. If a category shows additions and removals
that look like a rephrasing rather than a real change, you may note that
uncertainty rather than asserting a hard change.
"""


def _changes_to_blob(diff: DiffResult) -> str:
    lines = []
    for c in diff.changes:
        lines.append(f"\n{c.category} / {c.subfield}:")
        for a in c.added:
            lines.append(f"  + ADDED: {a}")
        for r in c.removed:
            lines.append(f"  - REMOVED: {r}")
    return "\n".join(lines) if lines else "No changes detected."


def generate_diff_summary(diff: DiffResult) -> DiffSummary:
    if not diff.has_changes:
        return DiffSummary(summary=f"No meaningful changes detected for {diff.program} between {diff.old_date} and {diff.new_date}.")

    prompt = DIFF_SUMMARY_PROMPT.format(
        program=diff.program,
        old_date=diff.old_date,
        new_date=diff.new_date,
        changes_blob=_changes_to_blob(diff),
    )

    response = call_gemini_pooled(
        lambda client: client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": resolve_schema_refs(DiffSummary),
            },
        )
    )

    return DiffSummary.model_validate_json(response.text)