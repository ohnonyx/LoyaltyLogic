"""
Authority + freshness scoring. Ported unchanged from the notebook's Cell 4
(authority) and Cell 5 (freshness) -- domain-agnostic, no hardcoded
per-program dictionary, so it works for any program name without being
told about it in advance.
"""
import re
from urllib.parse import urlparse
from datetime import datetime, timezone

from dateutil import parser as date_parser
from rapidfuzz import fuzz

# Known higher-authority third-party domains (major review/travel/news
# outlets). Fine to hardcode -- unlike official brand domains (which scale
# 1:1 with the number of programs supported), credible third-party
# publishers are a small, slow-changing, genuinely enumerable set.
TIER_2_DOMAINS = [
    "nerdwallet.com", "thepointsguy.com", "forbes.com", "reuters.com",
    "bloomberg.com", "wsj.com", "cnbc.com", "usatoday.com",
    "businessinsider.com", "investopedia.com", "cntraveler.com",
    "travelandleisure.com", "skift.com", "creditkarma.com", "prnewswire.com",
]

AUTHORITY_SCORES = {
    1: 1.0,   # official brand domain (computed, not looked up)
    2: 0.7,   # known major review/news/travel outlet
    3: 0.4,   # everything else (blog, forum, unrecognized domain)
}

# Below this similarity threshold, a domain is NOT considered official,
# even if it's the highest-scoring candidate.
OFFICIAL_MATCH_THRESHOLD = 80


def get_domain(url: str) -> str:
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc.replace("www.", "")
    except Exception:
        return ""


# Country-code TLDs (ccTLDs) indicate a REGIONAL version of a site, not
# necessarily the brand's primary/global site. starbucks.ae and
# starbucks.com both match "starbucks" by domain-root similarity equally
# well, but they are NOT equally representative of the program globally --
# a regional site's claims (geography, currency, age requirements, local
# promotions) can be entirely true for that region and entirely wrong as
# a general statement about the program. This list isn't exhaustive, but
# covers the common ones; "generic" TLDs (.com, .org, .net, .io, .co) are
# deliberately NOT in this list since they don't imply regional scope.
COUNTRY_CODE_TLDS = {
    "ae", "uk", "ca", "au", "in", "sg", "jp", "cn", "de", "fr", "es", "it",
    "nl", "se", "no", "dk", "fi", "br", "mx", "za", "nz", "ie", "ch", "at",
    "be", "pl", "ru", "kr", "hk", "tw", "th", "my", "ph", "id", "vn", "tr",
    "sa", "qa", "kw", "bh", "om", "eg", "ng", "ke", "co.uk", "co.in", "com.au",
}


def is_regional_domain(domain: str) -> bool:
    """True if the domain's TLD is a country-code TLD, suggesting this is
    a region-specific version of a site rather than the brand's primary/
    global presence (e.g. starbucks.ae vs starbucks.com)."""
    if not domain:
        return False
    parts = domain.split(".")
    if len(parts) < 2:
        return False
    last_part = parts[-1]
    last_two = ".".join(parts[-2:])
    return last_part in COUNTRY_CODE_TLDS or last_two in COUNTRY_CODE_TLDS


def normalize_for_matching(text: str) -> str:
    """Lowercase, strip non-alphanumeric chars, drop generic loyalty-program
    words that would otherwise inflate false-positive similarity."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9]', '', text)
    for noise_word in ["rewards", "loyalty", "program", "club", "bonvoy",
                        "honors", "miles", "points", "elite"]:
        text = text.replace(noise_word, "")
    return text


def is_official_domain(domain: str, program: str) -> tuple:
    """
    Computes whether `domain` is plausibly the program's own official site,
    using fuzzy string similarity between the domain root and the program
    name -- no dictionary lookup, works for any program name.
    """
    if not domain:
        return False, 0

    domain_root = domain.split(".")[0]
    domain_root_norm = normalize_for_matching(domain_root)

    program_words = [normalize_for_matching(w) for w in program.split()]
    program_words = [w for w in program_words if len(w) >= 3]

    if not program_words or not domain_root_norm:
        return False, 0

    best_similarity = max(
        fuzz.ratio(domain_root_norm, word) for word in program_words
    )

    return best_similarity >= OFFICIAL_MATCH_THRESHOLD, best_similarity


def score_authority(url: str, program: str) -> dict:
    domain = get_domain(url)
    official, similarity = is_official_domain(domain, program)
    regional = is_regional_domain(domain)

    if official:
        tier = 1
    elif any(domain == d or domain.endswith("." + d) for d in TIER_2_DOMAINS):
        tier = 2
    else:
        tier = 3

    authority_score = AUTHORITY_SCORES[tier]
    if official and regional:
        # Still a genuine official source (real tier-1 trust for facts
        # about THAT region), but slightly below a same-tier global domain
        # so that when both exist for a program, ranking/selection prefers
        # the global one as more representative of the program overall.
        authority_score = round(authority_score - 0.05, 4)

    return {
        "tier": tier,
        "authority_score": authority_score,
        "domain": domain,
        "official_match_similarity": similarity,
        "is_regional": official and regional,
    }



def score_freshness(published_date_str: str, reference_date=None) -> dict:
    """
    Returns a freshness score in [0, 1]. Newer = higher. No date available
    -> lowest non-zero score ('unknown age', not 'definitely stale').
    """
    if reference_date is None:
        reference_date = datetime.now(timezone.utc)

    if not published_date_str:
        return {"freshness_score": 0.3, "age_days": None, "note": "no date available"}

    try:
        parsed_date = date_parser.parse(published_date_str)
        if parsed_date.tzinfo is None:
            parsed_date = parsed_date.replace(tzinfo=timezone.utc)
    except Exception:
        return {"freshness_score": 0.3, "age_days": None, "note": "unparseable date"}

    age_days = (reference_date - parsed_date).days

    if age_days < 0:
        score = 1.0
    elif age_days <= 30:
        score = 1.0
    elif age_days <= 90:
        score = 0.85
    elif age_days <= 180:
        score = 0.65
    elif age_days <= 365:
        score = 0.45
    else:
        score = 0.2

    return {"freshness_score": score, "age_days": age_days, "note": "ok"}
