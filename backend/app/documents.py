"""
The canonical document contract every scraped page gets converted into,
regardless of which scraper produced it. Ported unchanged from the
notebook -- this is what keeps Chroma and Neo4j consistent with each
other, since they're both just different views of the same object,
joined by doc_id.
"""
import hashlib
import re
from datetime import datetime, timezone


def make_doc_id(url: str) -> str:
    """Same URL -> same ID, every time, forever. This is what makes
    re-ingestion safe: scrape a program today, scrape it again in 3
    months, both produce the same doc_id, so writes upsert instead of
    duplicating the same source."""
    normalized = url.strip().rstrip("/").lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def make_chunk_id(doc_id: str, chunk_index: int) -> str:
    return f"{doc_id}:chunk:{chunk_index:04d}"


def domain_from_url(url: str) -> str:
    m = re.search(r"https?://(?:www\.)?([^/]+)", url)
    return m.group(1) if m else url


class CanonicalDocument:
    def __init__(self, raw: dict, query_text: str = None, generated_at_utc: str = None):
        self.url = raw["url"]
        self.doc_id = make_doc_id(self.url)
        self.domain = raw.get("domain") or domain_from_url(self.url)
        self.title = (raw.get("title") or "").strip()
        self.markdown = raw.get("markdown", "")
        self.program = raw.get("program", "unknown")
        self.source_type = raw.get("source_type")
        self.label = raw.get("label")
        self.scrape_method = raw.get("scrape_method")
        self.authority_tier = raw.get("authority_tier")
        self.is_regional = raw.get("is_regional", False)
        self.authority_score = raw.get("authority_score")
        self.freshness_score = raw.get("freshness_score")
        self.tavily_relevance_score = raw.get("tavily_relevance_score")
        self.published_date = raw.get("published_date")
        self.age_days = raw.get("age_days")
        self.query_text = query_text
        self.generated_at_utc = generated_at_utc
        self.ingested_at = datetime.now(timezone.utc).isoformat()

    def to_metadata_dict(self) -> dict:
        """Flat, scalar-only dict (Chroma requires this -- no nested
        objects, no None values). This is the provenance packet that
        travels with every chunk."""
        return {
            "doc_id": self.doc_id,
            "url": self.url,
            "domain": self.domain,
            "title": self.title,
            "program": self.program,
            "source_type": self.source_type or "",
            "label": self.label or "",
            "scrape_method": self.scrape_method or "",
            "authority_tier": self.authority_tier if self.authority_tier is not None else -1,
            "is_regional": bool(self.is_regional),
            "authority_score": self.authority_score if self.authority_score is not None else -1.0,
            "freshness_score": self.freshness_score if self.freshness_score is not None else -1.0,
            "tavily_relevance_score": self.tavily_relevance_score if self.tavily_relevance_score is not None else -1.0,
            "published_date": self.published_date or "",
            "age_days": self.age_days if self.age_days is not None else -1,
            "ingested_at": self.ingested_at,
        }


def chunk_markdown(markdown: str, chunk_size: int = 1200, overlap: int = 150) -> list:
    """Splits long page text into overlapping windows for embedding."""
    if not markdown:
        return []
    blocks = [b.strip() for b in re.split(r"\n\s*\n", markdown) if b.strip()]
    chunks, current = [], ""
    for block in blocks:
        if len(current) + len(block) + 1 <= chunk_size:
            current = f"{current}\n\n{block}".strip()
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if current else ""
            current = f"{tail}\n\n{block}".strip() if tail else block
            while len(current) > chunk_size:
                chunks.append(current[:chunk_size])
                current = current[chunk_size - overlap:]
    if current:
        chunks.append(current)
    return chunks if chunks else [markdown[:chunk_size]]


def upsert_document_chunks(doc: CanonicalDocument) -> int:
    """Embeds + stores one document's chunks into Chroma. Imports collection
    lazily (inside the function) to avoid a circular import with clients.py."""
    from app.clients import collection

    chunks = chunk_markdown(doc.markdown)
    if not chunks:
        return 0
    ids = [make_chunk_id(doc.doc_id, i) for i in range(len(chunks))]
    metadatas = []
    for i in range(len(chunks)):
        md = doc.to_metadata_dict()
        md["chunk_index"] = i
        md["chunk_count"] = len(chunks)
        metadatas.append(md)
    collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
    return len(chunks)
