"""
Retry/failover helpers.

call_gemini_pooled(): universal wrapper for every Gemini call site
(query_understanding.py, extraction.py, comparison.py, fact_lookup.py) --
uses the multi-key GeminiKeyPool, distinguishes per-key quota errors
(429) from shared-infrastructure overload errors (503) since they need
different handling (see docstring below).

call_with_retry(): generic exponential-backoff retry for single-key,
non-pooled APIs (Tavily search/extract, Firecrawl) -- used by
scraping.py. No key pool involved, since Tavily/Firecrawl each only
have one configured key; this just retries the same call with
increasing delay.
"""
import time

from app.clients import gemini_pool
from app.quota_tracker import record_call


# ---------------------------------------------------------------
# Gemini-specific, pooled across GEMINI_API_KEY_1..N
# ---------------------------------------------------------------

def _classify_error(err_str: str) -> str:
    """
    Two genuinely different failure types need genuinely different
    handling:

    - "quota": 429 RESOURCE_EXHAUSTED -- PER-KEY quota exhaustion.
      Switching to a different key actually fixes this. No point
      waiting on the same key; move on immediately.

    - "overloaded": 503 UNAVAILABLE / "currently experiencing high
      demand" -- Google's SHARED backend capacity, independent of which
      key is used. Every key in the pool will hit the same wall at
      roughly the same time. Switching keys does NOT help here --
      hammering through the whole pool with zero delay just burns
      through every key in under a second and then raises with nothing
      left to try. A short wait before retrying is what actually helps,
      since the overload is typically transient.

    - "other": anything else -- immediate failover, no assumption about
      whether waiting or switching helps, so we just try the next key
      right away (original fast-failover behavior).
    """
    if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
        return "quota"
    if "503" in err_str or "UNAVAILABLE" in err_str or "overloaded" in err_str.lower() or "high demand" in err_str.lower():
        return "overloaded"
    return "other"


def call_gemini_pooled(call_fn, max_total_seconds: float = 90, non_retryable: tuple = (),
                         overload_backoff_seconds: float = 3.0, max_pool_passes: int = 3):
    """
    Tries every key in the pool. Behavior depends on WHY a call failed:

    - quota (429): mark that key exhausted for the rest of the day,
      move to the next key immediately, no delay.
    - overloaded (503): NOT key-specific, so cycling through the whole
      pool instantly just wastes every key on the same transient
      problem. After a full pass through the pool still fails with
      overload errors, wait `overload_backoff_seconds` (escalating
      slightly each pass) and try the WHOLE POOL again, up to
      `max_pool_passes` times.
    - anything else: immediate failover to the next key, no delay.

    call_fn: a ONE-argument callable taking the client to use, e.g.:
        call_gemini_pooled(
            lambda client: client.models.generate_content(
                model="gemini-2.5-flash", contents=prompt, config=cfg
            )
        )

    non_retryable: exception types that should raise immediately instead
    of failing over (e.g. a malformed-request TypeError that won't be
    fixed by trying a different key or waiting).
    """
    start = time.time()
    last_error = None
    n = len(gemini_pool)

    for pool_pass in range(max_pool_passes):
        any_overloaded_this_pass = False
        tried_this_pass = set()

        for _ in range(n):
            if time.time() - start > max_total_seconds:
                raise last_error or RuntimeError(
                    "Gemini key pool: exceeded max_total_seconds without a successful call."
                )

            client, label = gemini_pool.next_client()
            if label in tried_this_pass:
                continue
            tried_this_pass.add(label)

            try:
                record_call(label)
                return call_fn(client)
            except non_retryable:
                raise
            except Exception as e:
                last_error = e
                err_str = str(e)
                kind = _classify_error(err_str)

                if kind == "quota":
                    gemini_pool.mark_exhausted(label)
                    continue
                elif kind == "overloaded":
                    any_overloaded_this_pass = True
                    continue
                else:
                    continue

        if any_overloaded_this_pass and pool_pass < max_pool_passes - 1:
            wait = overload_backoff_seconds * (pool_pass + 1)
            remaining = max_total_seconds - (time.time() - start)
            if remaining <= 0:
                break
            time.sleep(min(wait, remaining))
        elif not any_overloaded_this_pass:
            break

    raise last_error or RuntimeError("All Gemini API keys in the pool failed or are exhausted.")


# ---------------------------------------------------------------
# Generic single-key retry -- Tavily search/extract, Firecrawl. No key
# pool involved (these APIs each have exactly one configured key), just
# exponential backoff with a fast-fail path for errors that waiting
# won't fix.
# ---------------------------------------------------------------

def call_with_retry(call_fn, max_total_seconds: float = 60, non_retryable: tuple = (),
                      base_delay: float = 1.0, label: str = None):
    """
    Retries call_fn() with exponential backoff until max_total_seconds
    elapses.

    call_fn: a ZERO-argument callable, e.g.:
        call_with_retry(lambda: tavily_client.search(query=..., max_results=...))

    label: optional description used in retry/error logging by callers.

    non_retryable: exception types that should raise immediately instead
    of retrying -- e.g. a wrong-calling-convention TypeError from an SDK
    version mismatch won't fix itself by waiting, so failing fast avoids
    burning the whole retry window pointlessly on something that will
    never succeed no matter how many times it's retried.
    """
    start = time.time()
    attempt = 0
    last_error = None

    while True:
        try:
            return call_fn()
        except non_retryable:
            raise
        except Exception as e:
            last_error = e
            if label:
                print(f"  RETRYABLE ERROR ({label}):", e)
            elapsed = time.time() - start
            if elapsed >= max_total_seconds:
                raise
            delay = min(base_delay * (2 ** attempt), max_total_seconds - elapsed)
            if delay <= 0:
                raise
            time.sleep(delay)
            attempt += 1