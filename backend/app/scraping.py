"""
Search + three-tier scraping (Tavily Extract -> Firecrawl -> Playwright).
Ported unchanged from the notebook's Cells 6-10. These are the two real
entry points everything else calls:
  - run_search_for_plan(query_plan)  -> list of candidate URLs, scored
  - run_scrape_for_results(results)  -> list of scraped CanonicalDocument-ready dicts
Everything else in this file is plumbing those two depend on.
"""
import os
import re
import time
import asyncio
import sys

# Windows-specific fix: Playwright needs subprocess support to launch its
# browser binary, which only the Proactor event loop implements on
# Windows -- the Selector loop (sometimes left active by uvicorn's
# reload-watcher process, or after nest_asyncio patches the loop) raises
# NotImplementedError the moment Playwright tries to launch a subprocess.
# This must run before nest_asyncio.apply() / any event loop starts.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
from datetime import datetime, timezone

import nest_asyncio
from bs4 import BeautifulSoup
from tavily import TavilyClient
from playwright.async_api import async_playwright

from app.scoring import score_authority, score_freshness
from app.retry_utils import call_with_retry

# Firecrawl's SDK has shipped under two different package/class names at
# different times (firecrawl-py exposing FirecrawlApp historically, and
# the current firecrawl/firecrawl-py releases exposing Firecrawl) -- which
# one you get from `pip install` depends on exactly which package/version
# resolved on your machine. Try the current name first, fall back to the
# older one, so this works regardless of which got installed.
try:
    from firecrawl import Firecrawl as _FirecrawlClient
except ImportError:
    from firecrawl import FirecrawlApp as _FirecrawlClient

nest_asyncio.apply()

TAVILY_API_KEY = os.environ["TAVILY_API_KEY"]
FIRECRAWL_API_KEY = os.environ["FIRECRAWL_API_KEY"]

tavily_client = TavilyClient(api_key=TAVILY_API_KEY)
firecrawl = _FirecrawlClient(api_key=FIRECRAWL_API_KEY)

PIPELINE_TEST_MODE = os.environ.get("PIPELINE_TEST_MODE", "false").lower() == "true"

FIRECRAWL_PRIORITY_CATEGORIES = {"tier_system", "earn_mechanics", "burn_mechanics"}

HARD_FAILURE_SIGNALS = [
    "enable javascript", "javascript is required", "access denied",
    "403 forbidden", "404 not found", "page not found",
    "captcha", "are you human", "verify you are human",
]
SOFT_FAILURE_SIGNALS = [
    "please log in", "please sign in", "log in to continue",
    "subscribe to continue", "create a free account",
]
MIN_CONTENT_LENGTH = 500


def search_query(program: str, label: str, query_text: str, source_type: str,
                   fetch_count: int = 8, keep_count: int = 4) -> list:
    """
    fetch_count: how many candidate URLs to request FROM Tavily.
    keep_count: how many of those survive AFTER local composite scoring --
    this is the number that actually gets scraped/stored downstream.
    These are deliberately separate (not "fetch more, keep all"): Tavily's
    own relevance ranking is only one ingredient in the composite score,
    so fetching extra candidates and re-ranking locally (by authority +
    relevance + freshness together) finds better sources than trusting
    Tavily's ranking alone for the cut.
    """
    AUTHORITY_WEIGHT = 0.55
    RELEVANCE_WEIGHT = 0.25
    FRESHNESS_WEIGHT = 0.2

    response = call_with_retry(
        lambda: tavily_client.search(
            query=query_text,
            max_results=fetch_count,
            search_depth="advanced",
        ),
        label=f"Tavily search ({label})",
    )

    results = []
    for item in response.get("results", []):
        url = item.get("url")
        authority = score_authority(url, program)
        freshness = score_freshness(item.get("published_date"))

        relevance = item.get("score")
        relevance = max(0.0, min(1.0, relevance)) if relevance is not None else 0.0

        composite_score = (
            AUTHORITY_WEIGHT * authority["authority_score"]
            + RELEVANCE_WEIGHT * relevance
            + FRESHNESS_WEIGHT * freshness["freshness_score"]
        )

        results.append({
            "program": program,
            "source_type": source_type,
            "label": label,
            "title": item.get("title"),
            "url": url,
            "tavily_relevance_score": item.get("score"),
            "raw_content_snippet": item.get("content"),
            "published_date": item.get("published_date"),
            "authority_tier": authority["tier"],
            "authority_score": authority["authority_score"],
            "domain": authority["domain"],
            "is_regional": authority["is_regional"],
            "freshness_score": freshness["freshness_score"],
            "age_days": freshness["age_days"],
            "composite_score": round(composite_score, 4),
        })

    results.sort(key=lambda r: r["composite_score"], reverse=True)
    return results[:keep_count]


def run_search_for_plan(query_plan: dict, fetch_count: int = 8, keep_count: int = 4, on_progress=None) -> list:
    all_results = []
    for program, sections in query_plan.items():
        for category, query_text in sections["core"].items():
            msg = f"[CORE]  {program} | {category} -> searching..."
            print(msg)
            if on_progress:
                on_progress(msg)
            all_results.extend(search_query(program, category, query_text, "core", fetch_count, keep_count))

        for facet, query_text in sections["facets"].items():
            msg = f"[FACET] {program} | {facet} -> searching..."
            print(msg)
            if on_progress:
                on_progress(msg)
            all_results.extend(search_query(program, facet, query_text, "facet", fetch_count, keep_count))

    # Dedupe by (program, url) -- the same page commonly shows up across
    # multiple category searches (e.g. a program's main overview page is
    # relevant to program_basics, earn_mechanics, AND competitive_position
    # searches alike). Without this, the same URL gets scraped multiple
    # times and gets extracted multiple times too -- pure wasted cost, not
    # genuine extra coverage. Keep the highest composite_score occurrence.
    deduped = {}
    for r in all_results:
        key = (r["program"], r["url"])
        if key not in deduped or r["composite_score"] > deduped[key]["composite_score"]:
            deduped[key] = r

    deduped_results = list(deduped.values())
    if len(deduped_results) < len(all_results) and on_progress:
        on_progress(f"Deduplicated {len(all_results)} search results down to {len(deduped_results)} unique URLs")
    print(f"Search results: {len(all_results)} total, {len(deduped_results)} unique URLs after dedup")

    return deduped_results


def is_extraction_good(markdown_text: str, keywords: list = None) -> tuple:
    if not markdown_text or len(markdown_text.strip()) < MIN_CONTENT_LENGTH:
        return False, "too_short"

    lowered = markdown_text.lower()

    for signal in HARD_FAILURE_SIGNALS:
        if signal in lowered:
            return False, f"hard_failure:{signal}"

    for signal in SOFT_FAILURE_SIGNALS:
        if signal in lowered:
            return False, f"soft_failure:{signal}"

    if keywords:
        if not any(kw.lower() in lowered for kw in keywords):
            return False, "no_keyword_overlap"

    return True, "ok"


async def _scrape_with_playwright_async(url: str, timeout_ms: int = 15000) -> dict:
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        try:
            page = await browser.new_page()
            await page.goto(url, timeout=timeout_ms, wait_until="domcontentloaded")
            html = await page.content()
            title = await page.title()
        finally:
            await browser.close()

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    return {"url": url, "title": title, "markdown": text}


def scrape_with_playwright(url: str, timeout_ms: int = 15000) -> dict:
    try:
        return asyncio.run(_scrape_with_playwright_async(url, timeout_ms))
    except Exception as e:
        print(f"PLAYWRIGHT ERROR ({url}):", e)
        return None


def clean_markdown(raw_text: str) -> str:
    if not raw_text:
        return ""

    text = re.sub(r'data:image/[a-zA-Z+]+;base64,[A-Za-z0-9+/=]+', '', raw_text)
    text = re.sub(r'!\[\]\([^)]*\)', '', text)
    text = re.sub(r'!\[[^\]]{0,2}\]\([^)]*\)', '', text)
    text = BeautifulSoup(text, "html.parser").get_text()
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def _extract_title_from_metadata(metadata) -> str:
    """
    Handles metadata being EITHER a dict OR an object, independently of
    whatever shape the top-level scrape result came back as. This is the
    actual fix for: 'dict' object has no attribute 'title'.

    Root cause: the installed firecrawl-py version returns a top-level
    result that is itself an object (so isinstance(result, dict) is
    False), but result.metadata on that object is a plain dict rather
    than a nested metadata object. The old code assumed "if the outer
    result is an object, metadata is also an object" and called
    metadata.title directly, which crashes the moment metadata is a dict.
    """
    if metadata is None:
        return None
    if isinstance(metadata, dict):
        return metadata.get("title")
    return getattr(metadata, "title", None)


def scrape_with_firecrawl(url: str) -> dict:
    """
    Tries multiple calling conventions since Firecrawl's Python SDK has
    shipped genuinely different shapes across versions:
      - current: firecrawl.scrape(url, formats=[...])
      - older:   firecrawl.scrape_url(url, formats=[...])  -- NOT wrapped
                 in params=, since the current backend API rejects a
                 top-level "params" key outright (confirmed: passing
                 params={"formats": [...]} produces a 400 "Unrecognized
                 key: params" error, even though the SDK method itself
                 still exists under the old name).
    Tries the no-params call first; only falls back to the params= form
    if that itself raises a TypeError (i.e. the installed method doesn't
    accept formats as a direct kwarg at all).
    """
    try:
        if hasattr(firecrawl, "scrape"):
            result = call_with_retry(
                lambda: firecrawl.scrape(url, formats=["markdown"]),
                label=f"Firecrawl scrape ({url[:40]})",
            )
        else:
            try:
                result = call_with_retry(
                    lambda: firecrawl.scrape_url(url, formats=["markdown"]),
                    label=f"Firecrawl scrape_url ({url[:40]})",
                    non_retryable=(TypeError,),
                )
            except TypeError:
                # last resort -- some genuinely old versions only accept
                # this shape; if even this 400s, the error will surface
                # clearly rather than being silently swallowed. NOT
                # retried via call_with_retry -- a TypeError here means
                # the installed SDK genuinely doesn't accept this calling
                # shape, which won't change no matter how long we wait.
                result = firecrawl.scrape_url(url, params={"formats": ["markdown"]})

        if isinstance(result, dict):
            metadata = result.get("metadata")
            title = _extract_title_from_metadata(metadata)
            markdown = result.get("markdown", "")
        else:
            metadata = getattr(result, "metadata", None)
            title = _extract_title_from_metadata(metadata)
            markdown = getattr(result, "markdown", "") or ""

        return {"url": url, "title": title, "markdown": markdown}
    except Exception as e:
        print(f"  FIRECRAWL ERROR ({url}):", e)
        return None


def scrape_with_tavily_extract(url: str, extract_depth: str = "advanced") -> dict:
    try:
        response = call_with_retry(
            lambda: tavily_client.extract(urls=[url], extract_depth=extract_depth),
            label=f"Tavily extract ({url[:40]})",
        )
        results = response.get("results", [])
        if not results:
            return None
        result = results[0]
        return {"url": url, "title": None, "markdown": result.get("raw_content", "")}
    except Exception as e:
        print(f"  TAVILY EXTRACT ERROR ({url}):", e)
        return None


def scrape_page_three_tier(url: str, keywords: list = None, category: str = None) -> dict:
    use_firecrawl_first = category in FIRECRAWL_PRIORITY_CATEGORIES

    if use_firecrawl_first:
        doc = scrape_with_firecrawl(url)
        method_used = "firecrawl"
    else:
        doc = scrape_with_tavily_extract(url, extract_depth="advanced")
        method_used = "tavily_extract"

    if doc is not None:
        good, reason = is_extraction_good(doc["markdown"], keywords)
        if not good:
            print(f"  {method_used} failed validation ({reason}) -> trying next tier")
            doc = None

    if doc is None:
        if use_firecrawl_first:
            doc = scrape_with_tavily_extract(url, extract_depth="advanced")
            method_used = "tavily_extract"
        else:
            doc = scrape_with_firecrawl(url)
            method_used = "firecrawl"
        if doc is not None:
            good, reason = is_extraction_good(doc["markdown"], keywords)
            if not good:
                print(f"  {method_used} also failed validation ({reason}) -> trying Playwright")
                doc = None

    if doc is None:
        doc = scrape_with_playwright(url)
        method_used = "playwright"
        if doc is not None:
            good, reason = is_extraction_good(doc["markdown"], keywords)
            if not good:
                print(f"  Playwright ALSO failed validation ({reason}) -> giving up on this URL")
                return None

    if doc is None:
        return None

    doc["markdown"] = clean_markdown(doc["markdown"])
    doc["scrape_method"] = method_used
    doc["access_date"] = datetime.now(timezone.utc).isoformat()
    return doc


def run_scrape_for_results(search_results: list, sleep_between: float = 1.0, on_progress=None) -> list:
    scraped_documents = []

    for i, item in enumerate(search_results):
        url = item["url"]
        program = item["program"]
        msg = f"[{i+1}/{len(search_results)}] Scraping {url}"
        print(msg)
        if on_progress:
            on_progress(msg)

        keywords = [program.split()[0], item["label"].replace("_", " ")]
        doc = scrape_page_three_tier(url, keywords=keywords, category=item["label"])

        if doc is None:
            print(f"  -> SKIPPED (failed all three scraping tiers)")
            time.sleep(sleep_between)
            continue

        scraped_documents.append({
            **doc,
            "program": program,
            "source_type": item["source_type"],
            "label": item["label"],
            "published_date": item["published_date"],
            "authority_tier": item["authority_tier"],
            "authority_score": item["authority_score"],
            "domain": item["domain"],
            "is_regional": item["is_regional"],
            "freshness_score": item["freshness_score"],
            "age_days": item["age_days"],
            "tavily_relevance_score": item["tavily_relevance_score"],
        })

        time.sleep(sleep_between)

    return scraped_documents