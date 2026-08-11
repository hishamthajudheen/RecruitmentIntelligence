# AI-Powered Resume Intelligence and Candidate Matching System

An end-to-end AI recruitment platform that understands recruiter requirements expressed in natural language, retrieves the most relevant candidates using hybrid search, evaluates them with a parallelised multi-agent pipeline, surfaces explainable ranked recommendations through a Streamlit UI and a FastAPI backend, and benchmarks pipeline quality with a comprehensive DeepEval evaluation dashboard.

---

## Architecture Overview

```
Resume Files / CSV / Pasted Text
        │
        ▼
  Parsing (PDF · DOCX · TXT · HTML · JSON · CSV)
  + Pre-processing + LLM field extraction (gpt-4o-mini)
  + Location inference (explicit → college/university city)
  + YOE always resolved to int >= 0
        │
        ▼
  Cleaning · Deduplication · Chunking (500 / 100 overlap)
        │
        ▼
  Embeddings (text-embedding-3-small) → ChromaDB (cosine, + location/YOE metadata)
                                         BM25 index (rank-bm25)
                                                │
Job Description ──► Job Understanding Agent ──►│
                        (gpt-4o-mini)           │
                        extracts location +     │
                        min_years_of_experience ▼
                              Metadata Pre-filter
                         (applied to BOTH search legs)
                         ChromaDB: where clause
                         BM25: candidate-id allowlist
                                                │
                                                ▼
                              Hybrid RRF Search
                         (Reciprocal Rank Fusion — 1/(k+rank))
                                                │
                                                ▼
                              Reranker — gpt-4o-mini  [parallelised]
                                                │
                                                ▼
                     ┌─── LangGraph Evaluation Graph (agents/graph.py) ───┐
                     │                                                      │
                     │  rrf_score < 0.005 ──► [skip — no LLM calls]       │
                     │                                                      │
                     │  [skill_node]      (gpt-4o) ─┐                      │
                     │  [exp_node]        (gpt-4o)   │  parallel Send       │
                     │  [tech_node]       (gpt-4o)   │  fan-out + join      │
                     │  [culture_node]    (gpt-4o)   │                      │
                     │  [judge_node]      (gpt-4o) ──┘                      │
                     │          │                                            │
                     │     [rank_node]  (deterministic weighted formula)    │
                     │          │                                            │
                     │  [recommendation_node]  (gpt-4o-mini)                │
                     └────────────────────────────────────────────────────┘
                                        │
                                        ▼
                                        │
                              Query Guardrails (guardrails/)
                         type · length · unicode · injection
                         jailbreak · script · PII · topic · repetition
                                        │
                       FastAPI JSON response  /  Streamlit UI (3 pages + Evaluation Dashboard)
```

---

## Project Structure

```
├── app.py                        # Root entry point  (python app.py ui|api|both)
├── pipeline.py                   # End-to-end orchestrator
├── models.py                     # Pydantic data models
├── utils.py                      # Shared: env config, logging, OpenAI client factory
│
├── guardrails/
│   ├── __init__.py               # Package exports
│   └── query_guardrails.py       # Input validation (9 checks) — called before any LLM
│
├── ingestion/
│   ├── parser.py                 # PDF/DOCX/TXT/HTML/JSON/CSV parser (gpt-4o-mini)
│   │                             #   — gzip + multi-encoding CSV support
│   ├── cleaner.py                # Unicode normalisation, skill aliasing, deduplication
│   ├── chunking.py               # RecursiveCharacterTextSplitter (500 / 100)
│   └── embeddings.py             # OpenAI text-embedding-3-small (batched)
│
├── retrieval/
│   ├── vector_store.py           # ChromaDB cosine store (cached client)
│   ├── bm25_search.py            # BM25Okapi keyword index (rank-bm25)
│   ├── hybrid_search.py          # Reciprocal Rank Fusion (RRF) over semantic + BM25 legs
│   └── reranker.py               # gpt-4o-mini relevance scorer (parallelised)
│
├── agents/
│   ├── graph.py                  # LangGraph StateGraph — parallel fan-out + conditional skip
│   ├── job_agent.py              # Job Understanding  (gpt-4o-mini)
│   ├── skill_agent.py            # Skill Matching     (gpt-4o)
│   ├── experience_agent.py       # Experience Depth   (gpt-4o)
│   ├── technical_agent.py        # Technical Depth    (gpt-4o)
│   ├── culture_agent.py          # Culture Fit        (gpt-4o)
│   ├── llm_judge.py              # Holistic Judge     (gpt-4o)
│   ├── ranking_agent.py          # Weighted score aggregation (deterministic)
│   ├── recommendation_agent.py   # Recommendation text (gpt-4o-mini)
│   └── bias_agent.py             # Fairness audit     (gpt-4o)  [standalone tool]
│
├── analytics/
│   ├── dashboard.py              # Plotly chart generators (6 chart types)
│   └── eval_charts.py            # DeepEval result chart generators (bar, radar, heatmap)
│
├── evaluation/
│   ├── metrics.py                # Recall@K, Precision@K, NDCG, MRR, skill coverage
│   │                             #   compute_search_eval() — live post-search metrics
│   │                             #   skill_coverage() — fuzzy multi-strategy matching
│   ├── deepeval_runner.py        # Comprehensive DeepEval benchmark (triggered from UI)
│   ├── ground_truth_generator.py # gpt-4o ground truth generation (parallel)
│   └── result_store.py           # JSON persistence for eval runs (data/eval_results/)
│
├── api/
│   └── main.py                   # FastAPI backend (6 endpoints)
│
├── streamlit/
│   ├── app.py                    # Streamlit UI — main app (3 pages)
│   ├── pages/
│   │   └── evaluation.py         # Evaluation Dashboard (separate browser tab)
│   └── ui_logger.py              # Live log bridge: Python logging → st.status panel
│
├── tests/
│   ├── test_smoke.py             # Import + pipeline smoke test
│   ├── test_openai_only.py       # Asserts no local model packages
│   ├── test_resume_text_ingest.py# Parser + chunking end-to-end (no LLM)
│   ├── test_format_adaptation.py # Format parsing, HTML extraction, _flatten_list
│   └── test_query_guardrails.py  # Guardrails unit tests (42 cases, no LLM)
│
├── data/
│   ├── candidates.db             # SQLite candidate persistence for warm-starts
│   ├── chroma/                   # ChromaDB persistence for chunk embeddings + metadata
│   ├── eval_results/             # JSON files for each DeepEval evaluation run
│   └── resumes/                  # Sample resume files
├── storage/
│   ├── __init__.py               # Persistence package marker
│   └── candidate_store.py        # SQLite-backed candidate store
├── resumes/uploads/              # Runtime upload staging directory
├── requirements.txt
├── pyproject.toml
└── .env.example
```

---

## Quick Start

### 1. Clone & install

```bash
# Recommended — uses the pinned lockfile
uv sync

# Or plain pip
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Open .env and set OPENAI_API_KEY=sk-...
```

### 3. Launch

```bash
# Streamlit UI only  →  http://127.0.0.1:8501
python app.py ui

# FastAPI backend only  →  http://127.0.0.1:8000/docs
python app.py api

# Both simultaneously
python app.py both

# FastAPI with auto-reload (development)
python app.py api --reload
```

---

## Streamlit UI — Pages

| Page                     | Description                                                                                                                                                           |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Candidate Search**     | Enter a job description; runs the full pipeline and displays ranked candidates with a live progress log, score charts, and per-candidate summaries                    |
| **Candidate Details**    | Deep-dive on any candidate: skills, experience, education, projects, and score breakdown radar chart                                                                  |
| **Analytics Dashboard**  | System-wide charts: top skills, industry distribution, experience depth, hiring funnel, skills-gap analysis                                                           |
| **Evaluation Dashboard** | Separate browser tab (`streamlit/pages/evaluation.py`); trigger a DeepEval evaluation run, browse history, inspect per-metric scores and auto-generated ground truths |

### Ingesting Resumes (Sidebar)

| Method                 | Formats                 | Notes                                                                                |
| ---------------------- | ----------------------- | ------------------------------------------------------------------------------------ |
| **Batch (CSV / Dir)**  | CSV, directory of files | Live path preview shows file count before ingesting; gzip + non-UTF-8 CSVs supported |
| **Single File Upload** | PDF, TXT, DOCX          | Parsed immediately                                                                   |
| **Paste Text**         | Any plain text          | Parsed via LLM; skills preview shown on success                                      |

After every ingest the result is shown as a persistent static banner (success / warning / error) that stays visible across reruns. It reports: candidates ingested, total in system, duplicates dropped (currently email-based), and any files that failed to parse with their filenames listed.

---

## API Reference

| Method | Endpoint            | Description                                   |
| ------ | ------------------- | --------------------------------------------- |
| `GET`  | `/health`           | Status + candidate count                      |
| `POST` | `/upload-resume`    | Upload a single resume (PDF / TXT)            |
| `POST` | `/ingest`           | Batch ingest from `directory` or `csv` path   |
| `POST` | `/match-candidates` | Job description → ranked candidate list       |
| `GET`  | `/candidate/{id}`   | Fetch a candidate profile by ID               |
| `GET`  | `/analytics`        | Top skills, industry & location distributions |

Interactive docs: **http://127.0.0.1:8000/docs**

---

## Retrieval Architecture

### Metadata Pre-filtering

Before any search runs, the `JobUnderstandingAgent` extracts a `location` and `min_years_of_experience` from the job description. If either is present, a pre-filter is applied to **both** retrieval legs simultaneously:

| Leg                 | Filter mechanism                                                             |
| ------------------- | ---------------------------------------------------------------------------- |
| Semantic (ChromaDB) | `where` clause on stored `location` and `years_of_experience` chunk metadata |
| BM25 (in-memory)    | Candidate-id allowlist derived by scanning the in-memory `Candidate` store   |

Candidates with an **unknown location** (empty string) are excluded when a location filter is active — they cannot be confirmed as matching and are filtered out. Both legs enforce identical constraints.

### Score Fusion — Reciprocal Rank Fusion (RRF)

Results from the two filtered legs are fused using **Reciprocal Rank Fusion**:

```
rrf_score(d) = Σ  1 / (k + rank(d))    k = 60
```

Each candidate's score is derived from its 1-based rank position in the semantic list, the BM25 list, or both. Candidates appearing in only one list are still scored from that list's rank alone.

---

## Scoring Formula

| Dimension   | Weight  | Agent                       |
| ----------- | ------- | --------------------------- |
| Skill Match | **40%** | `SkillMatchingAgent`        |
| Experience  | **25%** | `ExperienceEvaluationAgent` |
| Technical   | **20%** | `TechnicalEvaluationAgent`  |
| LLM Judge   | **10%** | `LLMJudgeAgent`             |
| Culture Fit | **5%**  | `CultureFitAgent`           |

All five agents run **concurrently** per candidate via the LangGraph `StateGraph` (`agents/graph.py`). The graph uses a `Send`-based parallel fan-out: all five nodes are dispatched simultaneously and joined automatically before `rank_node` fires. Candidates with `rrf_score < 0.005` are short-circuited by a conditional edge before any LLM call — they are excluded from results entirely.

The `CandidateScore` produced by `rank_node` also carries `retrieved_chunks` — the actual semantically-ranked ChromaDB chunk texts for that candidate — so they are available to the DeepEval evaluator without re-running retrieval.

---

## LLM & Embedding Models

| Role                                                        | Model                                |
| ----------------------------------------------------------- | ------------------------------------ |
| Resume field extraction                                     | `gpt-4o-mini`                        |
| Job description parsing                                     | `gpt-4o-mini`                        |
| Reranking                                                   | `gpt-4o-mini` (parallelised)         |
| Recommendation generation                                   | `gpt-4o-mini`                        |
| Skill / Experience / Technical / Culture / Judge evaluation | `gpt-4o` (5 parallel calls)          |
| Bias audit (standalone)                                     | `gpt-4o`                             |
| Embeddings                                                  | `text-embedding-3-small` — 1536 dims |

All agents share a single `OpenAI` client instance (one connection pool) via `utils.get_openai_client()`.

---

## Supported Input Formats

| Format          | Notes                                                                                                   |
| --------------- | ------------------------------------------------------------------------------------------------------- |
| **PDF**         | PyMuPDF primary; pdfplumber fallback for complex layouts                                                |
| **DOCX**        | python-docx                                                                                             |
| **TXT / MD**    | Encoding-tolerant                                                                                       |
| **HTML**        | Script/style tags stripped                                                                              |
| **JSON**        | JSON Resume schema supported                                                                            |
| **CSV**         | Flexible column detection; gzip-compressed and non-UTF-8 (latin-1 / cp1252) files handled automatically |
| **Pasted text** | Direct paste via UI or API                                                                              |

---

## Persistence & Startup Flow

The application now persists candidate records and embeddings separately so a restart does **not** require re-ingesting resumes.

### What is persisted

| Store           | Path                 | Contents                                       | Purpose                                                   |
| --------------- | -------------------- | ---------------------------------------------- | --------------------------------------------------------- |
| Candidate store | `data/candidates.db` | SQLite table of serialized `Candidate` objects | Restores the in-memory candidate catalog on startup       |
| Vector store    | `data/chroma/`       | ChromaDB collection files                      | Reuses previously generated chunk embeddings and metadata |

### Startup / warm-start flow

```text
Application starts
→ RecruitmentPipeline() initializes
→ load_candidates() reads data/candidates.db
→ load_candidates_from_store() restores candidates into memory
→ BM25 index marked dirty
→ first match_candidates() call triggers _ensure_bm25()
→ BM25 rebuilt once from restored resume_text values
→ Chroma embeddings are reused from data/chroma/ without re-embedding
```

### Ingest flow with persistence

```text
New resume ingest
→ parse + clean + chunk + embed
→ upsert chunks into ChromaDB
→ save full candidate set into SQLite
→ future restarts reload candidates from SQLite
```

## Performance Optimisations

| Area                    | Optimisation                                                                                                                                                  |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Agent evaluation        | LangGraph `StateGraph` fans out to 5 nodes in parallel via `Send`; compiled graph reused across all candidates                                                |
| Conditional skip        | Candidates with `rrf_score < 0.005` are short-circuited before any LLM call (LangGraph conditional edge; threshold recalibrated for RRF score range ~0–0.033) |
| Ground truth generation | Up to 3 parallel `gpt-4o` calls via `ThreadPoolExecutor`                                                                                                      |
| Retrieved chunks        | ChromaDB chunk texts carried on `CandidateScore.retrieved_chunks` — no re-retrieval needed at eval time                                                       |
| Reranker                | All candidates scored concurrently (`ThreadPoolExecutor`)                                                                                                     |
| OpenAI client           | Single shared instance with one connection pool (`lru_cache`)                                                                                                 |
| ChromaDB                | `PersistentClient` + collection cached (`lru_cache`)                                                                                                          |
| BM25 index              | Lazy rebuild — only rebuilt before the next search, not on every file upload                                                                                  |
| Text splitter           | `RecursiveCharacterTextSplitter` instance cached (`lru_cache`)                                                                                                |

---

## Live Progress Logging

Every pipeline operation (ingest, match, parse) streams its log output into a `st.status` panel in the Streamlit UI via `streamlit/ui_logger.py`. The handler attaches to Python's root logger for the duration of the operation and detaches cleanly on completion or error.

Once an ingest completes, the result is stored in session state and rendered as a static `st.success` / `st.warning` / `st.error` banner. This banner persists across all subsequent reruns and cannot be accidentally collapsed by clicking.

---

## Evaluation Metrics (Post-Search)

After every candidate search, `evaluation/metrics.compute_search_eval()` computes the following **instantly** (no LLM calls, no ground truth required):

- Average scores across all 5 evaluation dimensions
- Skill coverage — required skills found in each candidate's profile (fuzzy multi-strategy matching)
- Final score distribution across 5 buckets (0.0–1.0)
- Recommendation breakdown (Strong Hire / Hire / Consider / Do Not Hire)

Results are displayed in the **Search Quality Metrics** expander on the Candidate Search page.

### Skill Coverage — Fuzzy Matching

`skill_coverage()` uses multi-strategy matching to bridge vocabulary gaps between the job agent (verbose phrases like "machine learning") and the resume parser (abbreviations like "ML"):

1. Exact lowercase match
2. Full-phrase substring containment either way
3. Any individual word from either phrase appears in the other
4. Initialism match (`"machine learning"` → `"ml"`, `"deep learning"` → `"dl"`)

### DeepEval Evaluation Dashboard (`evaluation/deepeval_runner.py`)

A comprehensive LLM-as-judge benchmark accessible from the **Evaluation Dashboard** browser tab. Triggered manually after a candidate search — never runs automatically during pipeline operation.

#### How it works

1. **Ground truth generation** — `evaluation/ground_truth_generator.py` calls `gpt-4o` in parallel (up to 3 concurrent calls) to generate a reference-quality recruiter summary for each candidate. If custom ground truths are provided in the UI they are used instead.

2. **Test case construction** — each `LLMTestCase` is built from:
   - `input`: the job description query
   - `actual_output`: the AI summary produced by the pipeline
   - `expected_output`: the gpt-4o generated ground truth
   - `retrieval_context`: the actual ChromaDB chunk texts retrieved for that candidate (semantically ordered), threaded through from `hybrid_search` → `CandidateScore.retrieved_chunks`

3. **Metric evaluation** — DeepEval evaluates each test case sequentially (`run_async=False`) against 5 metrics, all judged by `gpt-4o`:

| Metric                   | Threshold | What it measures                                               |
| ------------------------ | --------- | -------------------------------------------------------------- |
| `AnswerRelevancyMetric`  | 0.7       | Is the pipeline's output relevant to the job query?            |
| `FaithfulnessMetric`     | 0.7       | Does the output stay faithful to the retrieved profile chunks? |
| `ContextualRecallMetric` | 0.5       | Does the retrieved context contain the information needed?     |
| `BiasMetric`             | 0.5       | Does the output contain hiring bias? (lower is better)         |
| `ToxicityMetric`         | 0.5       | Does the output contain toxic language? (lower is better)      |

4. **Results** — per-metric averages, pass rates, per-candidate breakdowns, and the generated ground truths are persisted to `data/eval_results/eval_<run_id>.json` and displayed in the Evaluation Dashboard.

---

## Query Guardrails

Job description inputs are validated by `guardrails/query_guardrails.py` **before any LLM call is made**. The module runs 9 checks in sequence and either rejects the input (hard fail → `GuardrailViolation`) or flags it (soft warn → `GuardrailResult.warnings`).

| #   | Check                   | Behaviour                                                                | Error code                     |
| --- | ----------------------- | ------------------------------------------------------------------------ | ------------------------------ |
| 1   | Type & emptiness        | Must be a non-empty string                                               | `INVALID_TYPE` / `EMPTY_QUERY` |
| 2   | Length limits           | 20–8 000 characters                                                      | `TOO_SHORT` / `TOO_LONG`       |
| 3   | Unicode sanitisation    | Strips null bytes, NFC-normalises (homoglyph prevention)                 | — silent                       |
| 4   | Prompt injection        | Detects role-hijack, delimiter injection, instruction-override patterns  | `PROMPT_INJECTION`             |
| 5   | Jailbreak               | Detects DAN, uncensored/developer mode, bypass-safety phrases            | `JAILBREAK_ATTEMPT`            |
| 6   | Script / code injection | `<script>`, `javascript:`, shell subshells, SQL `SELECT/DROP/UNION`, PHP | `SCRIPT_INJECTION`             |
| 7   | PII detection           | SSN, credit card numbers, `password:` tokens — **soft flag only**        | warning string                 |
| 8   | Topic relevance         | At least one recruitment-domain keyword required                         | `OFF_TOPIC`                    |
| 9   | Repetition guard        | Rejects inputs where >60% of non-space characters are the same           | `REPETITIVE_CONTENT`           |

Validation is enforced at two independent layers:

- **Pydantic** — `MatchRequest.job_description` field validator rejects bad input at HTTP parse time (HTTP 422)
- **Pipeline** — `RecruitmentPipeline.match_candidates()` re-validates as step 0, so programmatic callers that bypass the API layer are also protected (raises `GuardrailViolation` → HTTP 400 in the API handler)

---

## Security

- All secrets loaded from environment variables — never hardcoded
- API bound to `127.0.0.1` (localhost only, not `0.0.0.0`)
- CORS restricted to `http://localhost:8501` / `http://127.0.0.1:8501`
- No sensitive data (keys, tokens, PII) written to logs
- File uploads validated by content type before processing
- Job description inputs validated by query guardrails before any LLM call (see above)
