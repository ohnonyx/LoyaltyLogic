# Loyalty Logic

**Competitive Intelligence Research Agent**

Loyalty Logic compares loyalty programs side by side — grounding every claim in a real, cited source, scoring programs against objective counting rules (not LLM vibes), and tracking how programs change over time.

---

## The Problem

Loyalty program intelligence today requires manual research across dozens of sites, produces stale and unverified claims, and can't track how programs change over time. On top of that:

- LLMs hallucinate facts when knowledge is missing
- Regional sites over-generalize local facts as global (e.g. a `.ae` domain claim isn't necessarily worldwide)
- Nested LLM output schemas crash constrained decoding at scale
- Created rubric: an honest null scores **+0.5**, a hallucination costs **−3** — a 3× penalty that makes precision non-negotiable

## Our Key Insight

Separate retrieval, extraction, and judgment into distinct, verifiable layers. Ground every claim in a real URL *before* Gemini ever sees it. Use plain Python to enforce properties a prompt alone can't guarantee.

- **Flat `Fact` schema (1 KB)** replaced a nested Pydantic schema (14 KB) that was crashing Gemini's decoder
- **Python-level citation filter** — zero uncited facts ever reach the user
- **Rule-based scorecard** — every point is traceable to a counting rule + source URL, not an LLM's judgment call

### Data quality findings (from live scraping, 29–44 sources per comparison run)

- Regional TLDs (`.ae`, `.uk`) overgeneralize local facts as global → added geographic-scope caution to the extraction prompt
- Tavily Extract drops bullet lists on tier/earn pages → Firecrawl is routed first for those categories
- Duplicate URLs surface across category queries → deduplicated on `(program, url)`, keeping the highest composite score

---

## Architecture

```
User Query
  → Query Understanding (Gemini 2.5 Flash)
  → ConversationState: comparison | standalone | historical

IF comparison:
  Registry TTL check
  → Tavily Search (8 fetched / 4 kept, composite ranking)
  → 3-tier scraper: Tavily Extract → Firecrawl → Playwright
  → ChromaDB + Neo4j
  → retrieve_vector_context_by_category (8 queries/program) + retrieve_graph_context
  → Gemini flat Fact extraction
  → Python citation filter
  → Regroup
  → Objective Scorecard + Cross-Source Agreement

IF historical:
  Snapshot Store
  → Python set-diff
  → Gemini narrative (no scraping)

→ FastAPI SSE stream → React/Vite frontend (DiffTable + ScoreCard + HistoricalDiffCard)
```

### Key tech choices

| Component | Why |
|---|---|
| Gemini 2.5 Flash | Structured JSON via `response_schema` |
| ChromaDB | Per-category vector retrieval |
| Neo4j | Partner-chain graph traversal |
| Tavily | Metadata-rich search |
| Firecrawl | Preserves bullet lists that Tavily Extract drops |
| FastAPI SSE | Live pipeline progress streaming |
| RapidFuzz | Domain-agnostic authority scoring |

---

## Results

8 mandatory schema categories are extracted per program, with every claim cited to a `source_url` + `access_date`.

- **Objective Scorecard** — 7 rule-based scores, each backed by a counting rule and source URLs
- **Cross-Source Agreement** — per-field domain count, surfaced as "confirmed by N independent sources"
- **Historical Diff** — Python set-diff between snapshots, plus a Gemini narrative of confirmed changes only

Verified across 5+ full pipeline runs, including Emirates Skywards vs. Etihad Guest and Marriott Bonvoy vs. Hilton Honors.

- Schema completeness: all 8 mandatory categories present in every report; **0 uncited facts** reach the frontend
- Source diversity: 29–44 distinct URLs per comparison; fields flagged ✓ confirmed or ⚠ conflict
- Persona-aware: the same two programs compared for "luxury traveller" vs. "frequent flyer" produce different facet weightings


## Demo Walkthrough


<a href="./FINAL_REPORT.pdf">
  <img src="https://upload.wikimedia.org/wikipedia/commons/8/87/PDF_file_icon.svg" alt="Full report PDF" width="60"/>
  <br/>Open the full report
</a>

---

## How to Run

> The stack is a Python/FastAPI backend (Gemini, ChromaDB, Neo4j, Tavily, Firecrawl) with a React/Vite frontend. Fill in exact package names, ports, and repo paths as needed — the steps below reflect the architecture described above.

**1. Clone and set up the backend**
```bash
git clone <repo-url>
cd loyalty-logic/backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

**2. Configure environment variables**
```bash
cp .env.example .env
# Set: GEMINI_API_KEY, TAVILY_API_KEY, FIRECRAWL_API_KEY,
#      NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, CHROMADB_PATH
```

**3. Start Neo4j** (local or Docker)
```bash
docker run -d -p 7474:7474 -p 7687:7687 neo4j:latest
```

**4. Run the backend**
```bash
uvicorn main:app --reload --port 8000
```

**5. Set up and run the frontend**
```bash
cd ../frontend
npm install
npm run dev
```

**6. Try it out**
Open the frontend in your browser and enter a query, e.g.:
```
Emirates Skywards vs Etihad Guest for a frequent flyer
```

## API Endpoints

- `POST /api/compare` - One-turn comparison request.
- `GET /api/compare/stream` - Streaming comparison pipeline.
- `GET /api/cache-preview` - Cheap cache check for the frontend.
- `GET /api/historical/{program}` - Historical diff between snapshots.
- `GET /api/conversation/{session_id}` - Load saved conversation state.
- `DELETE /api/conversation/{session_id}` - Reset a conversation.
- `GET /api/health` - Health check.


## Notes

- The backend creates and reads local conversation and snapshot files under `backend/data/`.
- Some comparison features depend on the presence of ChromaDB and Neo4j data.

## Authors

* Nishita Singh [ohnonyx](https://github.com/ohnonyx)
* Nithya Prashaanthi. R [nithya-1385](https://github.com/nithya-1385)
