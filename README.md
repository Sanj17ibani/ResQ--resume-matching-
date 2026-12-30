<div align="center">
  <img src="assets/resq_logo.svg" alt="ResQ Logo" width="72" />
  <h1>ResQ</h1>
  <p><strong>Match Smarter. Grow Further.</strong></p>
  <p>An Explainable AI-Powered Resume Matching System Using Hybrid RAG and Google Gemini</p>
</div>

---

## Overview

Traditional Applicant Tracking Systems (ATS) rely on brittle keyword matching — missing qualified candidates whose resumes describe concepts differently (for example, *"Developed a text classification application using transformer models"* vs. *"Experience in Natural Language Processing"*), while naive LLM wrappers invent qualifications or output irreproducible scores.

**ResQ** solves both problems by combining deterministic NLP parsing, **Hybrid Retrieval (BM25 + ChromaDB Vector Search fused with Reciprocal Rank Fusion + optional Cross-Encoder Reranking)**, reproducible multi-pillar scoring, and **evidence-grounded Google Gemini reasoning**.

> **Responsible AI Guarantee:** ResQ evaluates *documented textual alignment* between a resume and a job description. It never fabricates candidate qualifications, never uses protected demographic traits, and its compatibility score is **not** a hiring probability.

---

## Key Capabilities

- **Automated Resume Parsing (`modules/resume_parser.py`):** Extracts text, sections, skills, merged non-overlapping work experience years, projects, education, and certifications from `.pdf`, `.docx` (paragraphs + tables), and `.txt` files into validated Pydantic JSON (`schemas/resume.py`), with magic-byte checks and scanned-PDF detection.
- **Job Description Analyzer (`modules/job_analyzer.py`):** Separates required vs. preferred skills, experience bounds, qualifications, responsibilities, and soft skills using deterministic rules or structured `google-genai` JSON output (`gemini-3.5-flash-lite`) with automatic fallback.
- **NLP & Semantic Skill Matching (`modules/skill_extractor.py`):** 4-stage matcher (`Exact` → `Taxonomy Synonym` → `Transferable Sibling Guardrail` → `Semantic Sentence Evidence`) using spaCy and `BAAI/bge-small-en-v1.5` embeddings so related tools (e.g., `MySQL` vs. `PostgreSQL`) are flagged as *transferable* rather than falsely equated.
- **Hybrid RAG Pipeline (`modules/retriever.py`, `modules/rag_pipeline.py`):** Section-aware chunking into persistent ChromaDB + `BM25Plus` lexical search, fused via Reciprocal Rank Fusion (`RRF`), optional Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`), prompt-injection XML delimiters, and `[E#]` citation verification.
- **Explainable Scoring Engine (`modules/scoring_engine.py`):** Deterministic, reproducible weighted alignment score:
  $$\text{Overall Score} = 100 \times (0.40 \cdot \text{Skill} + 0.30 \cdot \text{Experience} + 0.20 \cdot \text{Project} + 0.10 \cdot \text{Qualification})$$
  with transparent weight renormalization when a JD omits a criterion.
- **Skill Gap Analysis & Ethical Recommendations (`modules/skill_gap_analyzer.py`, `modules/recommendation_engine.py`):** Prioritizes gaps (`High` / `Medium` / `Low`), maps real project evidence, separates *rewriting existing resume bullets* from *future skills/projects to learn*, attaches verified free learning resources, and ranks suitable roles from `data/processed/job_roles_catalog.json`.
- **9-Page SaaS Web Interface (`app.py`, `ui/`):** Dark-charcoal & lime-accented Streamlit workspace featuring an 8-card Career Intelligence Dashboard, Plotly gauges/charts, interactive RAG Q&A, SHA-256 dataset integrity verification, and downloadable `.md` / `.json` audit reports.

---

## System Architecture

```mermaid
flowchart LR
    U["User / Candidate"] --> UI["Streamlit 9-Page SaaS UI (app.py, ui/)"]
    UI --> ME["MatchingEngine Facade (modules/matching_engine.py)"]

    subgraph Ingestion["1. Document Parsing & Structuring"]
        ME --> RP["Resume Parser\n(PyMuPDF / python-docx + spaCy)"]
        ME --> JA["Job Analyzer\n(Rules / Gemini Flash-Lite + Pydantic)"]
    end

    subgraph Retrieval["2. Hybrid RAG & Evidence Verification"]
        RP --> CH["Section-Aware Chunker"]
        CH --> BM["BM25Plus Keyword Index"]
        CH --> VEC["Sentence Transformers + ChromaDB"]
        JA --> RRF["Reciprocal Rank Fusion\n(+ Optional Cross-Encoder)"]
        BM --> RRF
        VEC --> RRF
        RRF --> RAG["RAG Context & [E#] Verifier\n(Gemini 3.8 Flash / Extractive Fallback)"]
    end

    subgraph Intelligence["3. Scoring, Gaps & Ethical Advisory"]
        RP --> SC["Deterministic Scoring Engine\n(40% Skill | 30% Exp | 20% Proj | 10% Qual)"]
        JA --> SC
        SC --> GAP["Skill Gap Analyzer"]
        GAP --> REC["Ethical Recommendation Engine\n(Rewrites vs. Future Projects + Role Catalog)"]
    end

    RAG --> UI
    SC --> UI
    GAP --> UI
    REC --> UI
```

For a deep-dive technical specification (data contracts, chunking strategy, RRF math, scoring edge cases, and security boundaries), see **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## Project Structure

```text
ResQ/
├── app.py                          # Streamlit 9-page entry point
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
├── .streamlit/config.toml          # Streamlit theme & upload config
├── assets/                         # Custom SVG logo & favicon
├── config/settings.py              # Pydantic Settings configuration
├── schemas/                        # Shared Pydantic v2 data contracts
│   ├── resume.py
│   ├── job.py
│   └── matching.py
├── modules/                        # Core AI, NLP, RAG & scoring backend
│   ├── resume_parser.py
│   ├── job_analyzer.py
│   ├── skill_extractor.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── rag_pipeline.py
│   ├── llm_client.py
│   ├── scoring_engine.py
│   ├── skill_gap_analyzer.py
│   ├── recommendation_engine.py
│   └── matching_engine.py
├── prompts/                        # Injection-safe Gemini prompt templates
├── ui/                             # Modular SaaS frontend components & pages
├── utils/                          # File validators & report exporters
├── scripts/                        # Data prep, sample generation & CLI demos
├── data/
│   ├── processed/                  # Skill taxonomy, clean JSONL & role catalog
│   └── evaluation/                 # Gold-standard annotated evaluation pairs
├── docs/ARCHITECTURE.md            # Detailed system architecture document
└── tests/                          # Automated Pytest suite (58 tests)
```

---

## Quick Start

### 1. Clone & Create Virtual Environment
```powershell
git clone https://github.com/Sanj17ibani/ResQ--resume-matching-.git
cd ResQ--resume-matching-

python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(Linux/macOS: `python3 -m venv .venv && source .venv/bin/activate`)*

### 2. Install Dependencies & spaCy Model
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 3. Configure Environment Variables
```powershell
Copy-Item .env.example .env
```
ResQ runs **100% offline** in deterministic mode out of the box. To enable live **Google Gemini** structured extraction and reasoning, paste a free API key from [Google AI Studio](https://aistudio.google.com/apikey) into `.env`:
```env
GEMINI_API_KEY=your_actual_key_here
```

### 4. Verify with Automated Tests
```powershell
python -m pytest -v
```
All **58 tests** across parsing, job analysis, skill matching, vector persistence, hybrid retrieval, LLM client resilience, scoring, skill gaps, recommendations, end-to-end integration, and UI helpers should pass.

### 5. Launch ResQ
```powershell
streamlit run app.py
```
Open `http://localhost:8501` — click **Load Sample & Run Full Analysis** on the Dashboard (or upload your own PDF/DOCX/TXT resume) to explore all 9 pages.

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python 3.11+ |
| **Frontend & Charts** | Streamlit, Plotly, Pandas |
| **LLM & SDK** | Google Gemini (`gemini-3.5-flash-lite`, `gemini-3.8-flash`) via `google-genai` |
| **Embeddings & Reranking** | Sentence Transformers (`BAAI/bge-small-en-v1.5`, `ms-marco-MiniLM-L-6-v2`) |
| **Hybrid Retrieval** | `rank-bm25` (`BM25Plus`) + ChromaDB (`PersistentClient`) + RRF |
| **NLP & Parsing** | spaCy (`en_core_web_sm`), PyMuPDF (`pymupdf`), `python-docx` |
| **Validation & Testing** | Pydantic v2, Pydantic Settings, Pytest |

---

## License & Privacy Notice

- Do not commit `.env`, `.venv/`, or un-anonymized personal resumes to version control (`.gitignore` excludes `.env`, `.venv/`, `data/chroma_db/`, and `data/raw/`).
- When using the Gemini API Free Tier, test strictly with anonymized or synthetic resumes.
