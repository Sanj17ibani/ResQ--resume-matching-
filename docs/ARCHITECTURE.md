# ResQ — System Architecture & Technical Design

> **Tagline:** *Match Smarter. Grow Further.*  
> **System:** Explainable AI-Powered Resume Matching System Using Hybrid RAG and Google Gemini

---

## 1. Architectural Principles

1. **Strict Separation of Concerns:** The Streamlit presentation layer (`app.py`, `ui/`) never calls ChromaDB, BM25, or Gemini directly. All workflows flow through one typed facade: [`MatchingEngine`](../modules/matching_engine.py).
2. **Deterministic Math + Grounded AI:** Compatibility scores are computed deterministically in Python (`modules/scoring_engine.py`) so every score is 100% reproducible. Google Gemini (`modules/llm_client.py`) is used strictly for structured extraction and evidence-cited narrative synthesis.
3. **Zero Fabrication & Explicit Uncertainty:** If evidence for a requirement is missing, ResQ states *"Insufficient evidence found in the resume."* Related-but-distinct tools (e.g., `MySQL` vs. `PostgreSQL`) are classified as *transferable*, never falsely equated.
4. **Offline-First Resilience:** Every pipeline stage works offline via deterministic fallbacks when `GEMINI_API_KEY` is absent, rate-limited, or disabled.

---

## 2. End-to-End Data & Control Flow

```mermaid
flowchart TD
    IN1["Resume File (.pdf / .docx / .txt)"] --> VAL["File & Magic-Byte Validator\n(utils/validator.py)"]
    VAL --> RP["Resume Parser\n(modules/resume_parser.py)"]
    RP --> PR["ParsedResume (schemas/resume.py)"]

    IN2["Job Description Text"] --> JA["Job Analyzer\n(modules/job_analyzer.py)"]
    JA --> PJ["ParsedJobDescription (schemas/job.py)"]

    PR --> CHK["Section-Aware Chunker\n(modules/vector_store.py)"]
    CHK --> EMB["EmbeddingService\n(BAAI/bge-small-en-v1.5)"]
    EMB --> CHROMA["ChromaDB PersistentClient\n(hnsw:space = cosine)"]
    CHK --> BM25["BM25Plus Keyword Index\n(modules/retriever.py)"]

    PJ --> Q["Requirement Query Builder"]
    Q --> BM25
    Q --> CHROMA
    BM25 --> RRF["Reciprocal Rank Fusion (RRF)\n+ Optional CrossEncoder Reranker"]
    CHROMA --> RRF
    RRF --> CITE["Citation Builder & Verifier\n([E1]..[Ek] in modules/rag_pipeline.py)"]

    PR --> SCORE["Scoring Engine\n(40% Skill | 30% Exp | 20% Proj | 10% Qual)"]
    PJ --> SCORE
    SCORE --> GAP["Skill Gap Analyzer\n(Matched / Partial / Transferable / Missing)"]

    CITE --> LLM["GeminiClient\n(Retries, Token/Cost Tracking, XML Guards)"]
    SCORE --> LLM
    GAP --> REC["Recommendation Engine\n(Rewrites vs. Future Projects + Role Catalog)"]
    LLM --> REC

    SCORE --> BUNDLE["AnalysisBundle (modules/matching_engine.py)"]
    GAP --> BUNDLE
    CITE --> BUNDLE
    REC --> BUNDLE
    BUNDLE --> UI["Streamlit 9-Page SaaS UI & .md/.json Exports"]
```

---

## 3. Layer-by-Layer Component Breakdown

### 3.1 Data Contracts (`schemas/`)
All modules communicate through validated **Pydantic v2** models:
- **`schemas/resume.py`:** `ParsedResume`, `ExperienceEntry`, `ProjectEntry`, `EducationEntry` (retains `raw_text` per entry for evidence traceability).
- **`schemas/job.py`:** `JobExtractionPayload`, `ParsedJobDescription`, `ExperienceRequirement` (enforces deduplication, removes `required`/`preferred` overlap, and auto-corrects inverted year bounds via `@model_validator`).
- **`schemas/matching.py`:** `SkillMatchResult`, `DocumentChunk`, `RetrievedChunk`, `CitedEvidence`, `RAGResponse`, `ScoringWeights`, `ComponentScore`, `MatchScoreBreakdown`, `SkillGapReport`, `RecommendationReport`.

### 3.2 Ingestion & Parsing (`utils/validator.py`, `modules/resume_parser.py`, `modules/job_analyzer.py`)
- **Security Checks:** Extension allowlist (`.pdf`, `.docx`, `.txt`), configurable MB limit (`MAX_UPLOAD_SIZE_MB`), non-empty check, and magic-byte header verification (`%PDF` / `PK`).
- **Scanned PDF Detection:** Inspects extracted character count alongside embedded page images (`pymupdf`) and raises `ScannedPDFError` with actionable guidance rather than silently returning blank text.
- **DOCX Layout Support:** Extracts both body paragraphs and table cells (deduplicating merged horizontal cells).
- **Experience Merging:** Merges overlapping `(start_year, end_year)` intervals so concurrent roles or internships are never double-counted.

### 3.3 Hybrid Retrieval & RAG (`modules/embeddings.py`, `modules/vector_store.py`, `modules/retriever.py`, `modules/rag_pipeline.py`)
- **Section-Aware Chunking:** Splits inside canonical sections (`summary`, `skills`, `experience`, `projects`, `education`, `certifications`) up to `450` characters with line-boundary preservation and `60`-character overlap. Deterministic chunk IDs follow `<resume_id>__<section>__<idx>`.
- **Duplicate & Update Safety:** `ResumeVectorStore.index_resume` checks `doc_hash` to skip identical re-uploads and deletes prior chunks for `resume_id` before upserting updates so fewer chunks never leave orphan vectors.
- **Hybrid Fusion (RRF):** Combines `BM25Plus` (with an explicit token-overlap guard preventing baseline-delta false hits on tiny corpora) and ChromaDB cosine similarity via:
  $$\text{RRF}(d) = \frac{0.45}{60 + \text{rank}_{\text{bm25}}(d)} + \frac{0.55}{60 + \text{rank}_{\text{vector}}(d)}$$
- **Optional Reranking:** `CrossEncoderReranker` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) jointly scores `(query, chunk)` pairs when `mode="reranked"`.
- **Citation Verification:** `verify_citations` extracts `[E#]` tags from generated text and separates `verified_citation_ids` from any hallucinated `unverified_citation_ids`.

### 3.4 4-Stage Skill Matching & Deterministic Scoring (`modules/skill_extractor.py`, `modules/scoring_engine.py`)
Each job skill is evaluated in strict order:
1. **Exact Match (`1.0`):** Case-insensitive literal presence on the resume.
2. **Taxonomy Synonym (`1.0`):** Canonical alias match via `data/processed/skill_taxonomy.json` (e.g., `NLP` ≡ `Natural Language Processing`).
3. **Transferable Sibling Guardrail (`0.60`):** Checked *before* semantic embeddings so related tools (`MySQL` ↔ `PostgreSQL`, `Docker` ↔ `Kubernetes`) receive partial transferable credit without false equivalence.
4. **Semantic Sentence Evidence (`min(0.95, sim)`):** Applied *only* to conceptual skills (e.g., `Natural Language Processing` evidenced by *"text classification application using transformer models"*), never specific named tools.
5. **Missing (`0.0`):** Explicitly marked missing.

**Overall Score Formula:**
$$\text{Overall} = 100 \times (0.40 \cdot S_{\text{skill}} + 0.30 \cdot S_{\text{exp}} + 0.20 \cdot S_{\text{proj}} + 0.10 \cdot S_{\text{qual}})$$
- Required skills carry `85%` share and preferred skills `15%` share inside $S_{\text{skill}}$.
- Experience ($S_{\text{exp}}$) combines years fit and rescaled domain relevance so unrelated experience cannot earn full credit on years alone.
- Omitted JD criteria (`applicable=False`) trigger transparent weight renormalization across remaining components.

### 3.5 Centralized Gemini Integration (`modules/llm_client.py`, `prompts/`)
- Uses the official `google-genai` SDK (`client.interactions.create`) with `gemini-3.5-flash-lite` for structured extraction and `gemini-3.8-flash` for grounded reasoning.
- Implements exponential backoff with random jitter on transient errors (`429`, `500`, `502`, `503`, `504`), fail-fast `LLMAuthError` on `401`/`403`/`400`, session `TokenUsage` tracking, USD cost estimation, and `<untrusted_data>` XML delimiters in all `.txt` prompt templates.

### 3.6 Frontend & State Architecture (`app.py`, `ui/`)
- **Design System (`ui/styles.py`, `ui/icons.py`, `.streamlit/config.toml`):** Dark charcoal sidebar (`#14161A`), soft light-grey workspace (`#F3F4F6`), white rounded cards (`#FFFFFF`), lime-green (`#B7F34D`) primary CTAs/active states, and subtle lavender (`#EDE9FE`) secondary accents.
- **Session & Integrity (`ui/state.py`):** Tracks real user activity logs, matching history, and live SHA-256 checksums across processed datasets (`skill_taxonomy.json`, `resumes_clean.jsonl`, `jobs_clean.jsonl`, `job_roles_catalog.json`, `eval_pairs.json`).
- **Views:** `ui/shell.py` (sidebar + top header), `ui/dashboard.py` (8-card Dashboard, Upload, JD Input), `ui/resume_analysis.py`, `ui/matching_results.py` (Matching, Skill Gaps, XAI), `ui/recommendations.py` (Improvement Suggestions, Role Recommendations).

---

## 4. Security, Privacy & Responsible AI Boundaries

- **Secret Isolation:** API keys live strictly in `.env` (gitignored) and are read via `config/settings.py` without ever being logged.
- **Prompt-Injection Defense:** Resume and JD text are wrapped inside `<resume_evidence>`, `<job_description>`, and `<evidence_context>` tags with explicit untrusted-data system rules.
- **Fairness:** Protected demographic attributes are never parsed as ranking features or passed to scoring formulas.
- **Data Deletion:** Users can delete their session state and stored ChromaDB vectors in one click from the Settings menu.
