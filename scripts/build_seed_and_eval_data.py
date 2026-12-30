"""Build ResQ's starter skill taxonomy, synthetic clean datasets, and
manually structured ground-truth evaluation dataset (zero real PII).
"""

from __future__ import annotations

import json
from pathlib import Path

from config.settings import PROJECT_ROOT
from scripts.prepare_datasets import prepare_records, save_jsonl

SKILL_TAXONOMY = {
    "version": "1.0.0",
    "description": "Curated canonical skill taxonomy distinguishing true aliases from related transferable skills.",
    "skills": [
        {
            "canonical": "Python",
            "category": "Programming Language",
            "aliases": ["python3", "py", "python programming"],
            "related_transferable": ["R", "Scala", "Go"],
        },
        {
            "canonical": "Natural Language Processing",
            "category": "AI / Machine Learning",
            "aliases": ["nlp", "text mining", "computational linguistics", "text processing"],
            "related_transferable": ["Large Language Models", "Transformers", "Information Retrieval"],
        },
        {
            "canonical": "Large Language Models",
            "category": "AI / Machine Learning",
            "aliases": ["llm", "llms", "generative ai", "genai", "foundation models"],
            "related_transferable": ["Natural Language Processing", "RAG", "Prompt Engineering"],
        },
        {
            "canonical": "RAG",
            "category": "AI / Machine Learning",
            "aliases": ["retrieval-augmented generation", "retrieval augmented generation", "hybrid rag"],
            "related_transferable": ["Vector Databases", "Information Retrieval", "Large Language Models"],
        },
        {
            "canonical": "PyTorch",
            "category": "ML Framework",
            "aliases": ["torch", "pytorch lightning"],
            "related_transferable": ["TensorFlow", "JAX", "Keras"],
        },
        {
            "canonical": "TensorFlow",
            "category": "ML Framework",
            "aliases": ["tf", "tf2", "tensorflow 2"],
            "related_transferable": ["PyTorch", "Keras", "JAX"],
        },
        {
            "canonical": "scikit-learn",
            "category": "ML Framework",
            "aliases": ["sklearn", "scikit learn"],
            "related_transferable": ["XGBoost", "LightGBM", "Statsmodels"],
        },
        {
            "canonical": "SQL",
            "category": "Database",
            "aliases": ["structured query language", "sql queries"],
            "related_transferable": ["PostgreSQL", "MySQL", "SQLite"],
        },
        {
            "canonical": "PostgreSQL",
            "category": "Database",
            "aliases": ["postgres", "psql"],
            "related_transferable": ["MySQL", "SQL", "SQLite"],
        },
        {
            "canonical": "MySQL",
            "category": "Database",
            "aliases": ["mariadb"],
            "related_transferable": ["PostgreSQL", "SQL", "SQLite"],
        },
        {
            "canonical": "Docker",
            "category": "DevOps & Cloud",
            "aliases": ["docker containers", "containerization", "dockerfile"],
            "related_transferable": ["Kubernetes", "Podman", "CI/CD"],
        },
        {
            "canonical": "Kubernetes",
            "category": "DevOps & Cloud",
            "aliases": ["k8s", "helm", "container orchestration"],
            "related_transferable": ["Docker", "AWS", "Terraform"],
        },
        {
            "canonical": "FastAPI",
            "category": "Backend Framework",
            "aliases": ["fast api"],
            "related_transferable": ["Flask", "Django", "REST APIs"],
        },
        {
            "canonical": "Streamlit",
            "category": "Frontend / Data Apps",
            "aliases": ["streamlit cloud"],
            "related_transferable": ["Gradio", "Dash", "React"],
        },
        {
            "canonical": "Vector Databases",
            "category": "Database",
            "aliases": ["chromadb", "chroma", "faiss", "pinecone", "qdrant", "weaviate", "vector store"],
            "related_transferable": ["Elasticsearch", "Information Retrieval", "RAG"],
        },
        {
            "canonical": "AWS",
            "category": "DevOps & Cloud",
            "aliases": ["amazon web services", "aws cloud", "ec2", "s3", "sagemaker"],
            "related_transferable": ["GCP", "Azure"],
        },
        {
            "canonical": "React",
            "category": "Frontend",
            "aliases": ["reactjs", "react.js"],
            "related_transferable": ["Vue.js", "Angular", "TypeScript"],
        },
    ],
}

SYNTHETIC_RESUMES = [
    {
        "category": "AI/ML Engineer",
        "text": (
            "CANDIDATE A (Synthetic Profile)\n"
            "Email: candidate.a@example.com | Phone: +1 (555) 234-5678 | linkedin.com/in/candidate-a\n\n"
            "SUMMARY\n"
            "Machine Learning Engineer with 3 years of experience building document intelligence and text "
            "classification applications using Python, PyTorch, and transformer models.\n\n"
            "SKILLS\n"
            "Python, PyTorch, scikit-learn, Hugging Face Transformers, ChromaDB, SQL, PostgreSQL, FastAPI, Docker, Git\n\n"
            "EXPERIENCE\n"
            "ML Engineer — SynthLabs Inc. (2022 - 2025)\n"
            "- Developed a multi-class text classification application using transformer models (BERT/DeBERTa) achieving 0.91 F1.\n"
            "- Built a Retrieval-Augmented Generation (RAG) prototype indexing 40,000 internal policy documents in ChromaDB.\n"
            "- Deployed inference APIs using FastAPI and Docker containers with automated Pytest test suites.\n\n"
            "PROJECTS\n"
            "Explainable Document Search Engine: Combined BM25 lexical search with dense sentence embeddings to cut search latency by 35%.\n\n"
            "EDUCATION\n"
            "B.S. in Computer Science — State Technical University (2018 - 2022)\n"
        ),
    },
    {
        "category": "Data Analyst",
        "text": (
            "CANDIDATE B (Synthetic Profile)\n"
            "Email: analyst.b@example.org | Phone: +91-9876543210\n\n"
            "SUMMARY\n"
            "Data Analyst with 2 years of experience analyzing sales funnels, writing complex MySQL queries, "
            "and building interactive dashboards in Python and Plotly.\n\n"
            "SKILLS\n"
            "Python, Pandas, MySQL, SQL, Plotly, Excel, Streamlit, scikit-learn\n\n"
            "EXPERIENCE\n"
            "Junior Data Analyst — RetailMetrics Co. (2023 - 2025)\n"
            "- Wrote complex MySQL joins and window functions to track weekly customer retention across 120 stores.\n"
            "- Created an internal Streamlit KPI dashboard used by 25 regional managers.\n"
            "- Trained a baseline customer churn classifier using scikit-learn logistic regression.\n\n"
            "PROJECTS\n"
            "E-Commerce Cohort Tracker: Automated CSV cleaning and Plotly visualizations in Python.\n\n"
            "EDUCATION\n"
            "B.Sc. in Statistics — Metro University (2020 - 2023)\n"
        ),
    },
    {
        "category": "Frontend Developer",
        "text": (
            "CANDIDATE C (Synthetic Profile)\n"
            "Email: dev.c@example.net | github.com/dev-c-synth\n\n"
            "SUMMARY\n"
            "Frontend Software Engineer with 4 years of experience building responsive SPAs with React and TypeScript.\n\n"
            "SKILLS\n"
            "React, TypeScript, JavaScript, HTML, CSS, Tailwind CSS, Jest, Git, REST APIs\n\n"
            "EXPERIENCE\n"
            "Frontend Engineer — WebCraft Studio (2021 - 2025)\n"
            "- Architected a component library in React and TypeScript serving 50,000 monthly active users.\n"
            "- Improved Core Web Vitals LCP by 42% through code splitting and lazy loading.\n\n"
            "EDUCATION\n"
            "B.A. in Interactive Media — City College (2017 - 2021)\n"
        ),
    },
]

SYNTHETIC_JOBS = [
    {
        "category": "AI/ML Engineer",
        "text": (
            "Job Title: Applied NLP & RAG Engineer\n"
            "Experience Required: 2+ years in machine learning or applied AI.\n"
            "Education: Bachelor's degree in Computer Science, Data Science, or related quantitative field.\n\n"
            "Required Skills:\n"
            "- Strong proficiency in Python and SQL\n"
            "- Experience in Natural Language Processing and transformer models\n"
            "- Hands-on experience with RAG pipelines and Vector Databases\n"
            "- Containerization with Docker and REST API development (FastAPI preferred)\n\n"
            "Preferred Skills:\n"
            "- Kubernetes orchestration\n"
            "- AWS cloud deployment experience\n\n"
            "Responsibilities:\n"
            "- Design, evaluate, and deploy explainable document retrieval and LLM workflows.\n"
            "- Collaborate with product teams to measure retrieval accuracy and reduce hallucinations.\n"
        ),
    },
    {
        "category": "Data Scientist",
        "text": (
            "Job Title: Junior Data Scientist\n"
            "Experience Required: 1-3 years in analytics or data science.\n"
            "Education: Bachelor's degree in Statistics, Computer Science, Mathematics, or equivalent.\n\n"
            "Required Skills:\n"
            "- Python (Pandas, scikit-learn)\n"
            "- PostgreSQL and SQL analytics\n"
            "- Data visualization and stakeholder communication\n\n"
            "Preferred Skills:\n"
            "- Natural Language Processing\n"
            "- Docker and cloud deployment (AWS)\n\n"
            "Responsibilities:\n"
            "- Build predictive churn and forecasting models and present findings via dashboards.\n"
        ),
    },
]


def build_eval_pairs(resumes: list[dict], jobs: list[dict]) -> list[dict]:
    """Construct manually reviewed ground-truth Resume-JD evaluation pairs."""
    res_ml, res_da, res_fe = resumes[0], resumes[1], resumes[2]
    job_nlp, job_ds = jobs[0], jobs[1]

    return [
        {
            "pair_id": "eval_001",
            "label_quality": "Strong Match (with Semantic NLP Evidence)",
            "expected_score_band": [75, 92],
            "resume_id": res_ml["id"],
            "job_id": job_nlp["id"],
            "resume_text": res_ml["text"],
            "job_text": job_nlp["text"],
            "gold_matched_required_skills": [
                "Python",
                "SQL",
                "Natural Language Processing",
                "RAG",
                "Vector Databases",
                "Docker",
                "FastAPI",
            ],
            "gold_missing_required_skills": [],
            "gold_missing_preferred_skills": ["Kubernetes", "AWS"],
            "gold_transferable_skills": [],
            "gold_evidence_snippets": [
                "Developed a multi-class text classification application using transformer models (BERT/DeBERTa) achieving 0.91 F1.",
                "Built a Retrieval-Augmented Generation (RAG) prototype indexing 40,000 internal policy documents in ChromaDB.",
                "Deployed inference APIs using FastAPI and Docker containers with automated Pytest test suites.",
            ],
            "reviewer_notes": "Tests semantic recognition: resume never writes 'Natural Language Processing' verbatim, but proves it via BERT text classification.",
        },
        {
            "pair_id": "eval_002",
            "label_quality": "Strong-to-Moderate Match (Transferable DB Skill: MySQL -> PostgreSQL)",
            "expected_score_band": [68, 86],
            "resume_id": res_da["id"],
            "job_id": job_ds["id"],
            "resume_text": res_da["text"],
            "job_text": job_ds["text"],
            "gold_matched_required_skills": ["Python", "scikit-learn", "SQL"],
            "gold_missing_required_skills": ["PostgreSQL"],
            "gold_missing_preferred_skills": ["Natural Language Processing", "Docker", "AWS"],
            "gold_transferable_skills": ["MySQL -> PostgreSQL"],
            "gold_evidence_snippets": [
                "Wrote complex MySQL joins and window functions to track weekly customer retention across 120 stores.",
                "Trained a baseline customer churn classifier using scikit-learn logistic regression.",
            ],
            "reviewer_notes": "Tests precision: MySQL is transferable to PostgreSQL, NOT an exact match. System must flag PostgreSQL as partial/transferable.",
        },
        {
            "pair_id": "eval_003",
            "label_quality": "Weak Match (Domain Mismatch: Frontend -> Applied NLP)",
            "expected_score_band": [5, 25],
            "resume_id": res_fe["id"],
            "job_id": job_nlp["id"],
            "resume_text": res_fe["text"],
            "job_text": job_nlp["text"],
            "gold_matched_required_skills": [],
            "gold_missing_required_skills": [
                "Python",
                "SQL",
                "Natural Language Processing",
                "RAG",
                "Vector Databases",
                "Docker",
                "FastAPI",
            ],
            "gold_missing_preferred_skills": ["Kubernetes", "AWS"],
            "gold_transferable_skills": ["REST APIs -> FastAPI"],
            "gold_evidence_snippets": [],
            "reviewer_notes": "Negative control: ensures scoring engine and LLM do NOT hallucinate AI skills for a pure frontend developer.",
        },
        {
            "pair_id": "eval_004",
            "label_quality": "Moderate Match (AI Engineer -> Junior Data Scientist)",
            "expected_score_band": [65, 85],
            "resume_id": res_ml["id"],
            "job_id": job_ds["id"],
            "resume_text": res_ml["text"],
            "job_text": job_ds["text"],
            "gold_matched_required_skills": ["Python", "scikit-learn", "PostgreSQL", "SQL"],
            "gold_missing_required_skills": [],
            "gold_missing_preferred_skills": ["AWS"],
            "gold_transferable_skills": [],
            "gold_evidence_snippets": [
                "Python, PyTorch, scikit-learn, Hugging Face Transformers, ChromaDB, SQL, PostgreSQL, FastAPI, Docker, Git"
            ],
            "reviewer_notes": "Candidate matches technical stack strongly, though visualization/dashboarding evidence is limited (should be noted honestly).",
        },
        {
            "pair_id": "eval_005",
            "label_quality": "Partial Match (Data Analyst -> Applied NLP Engineer)",
            "expected_score_band": [25, 45],
            "resume_id": res_da["id"],
            "job_id": job_nlp["id"],
            "resume_text": res_da["text"],
            "job_text": job_nlp["text"],
            "gold_matched_required_skills": ["Python", "SQL"],
            "gold_missing_required_skills": [
                "Natural Language Processing",
                "RAG",
                "Vector Databases",
                "Docker",
                "FastAPI",
            ],
            "gold_missing_preferred_skills": ["Kubernetes", "AWS"],
            "gold_transferable_skills": ["scikit-learn -> ML Fundamentals"],
            "gold_evidence_snippets": [
                "Trained a baseline customer churn classifier using scikit-learn logistic regression."
            ],
            "reviewer_notes": "Good test case for Phase 11/12 upskilling recommendations: candidate has Python/SQL foundation and needs NLP/RAG/Docker.",
        },
    ]


def main() -> None:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    eval_dir = PROJECT_ROOT / "data" / "evaluation"
    processed_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save curated skill taxonomy
    taxonomy_path = processed_dir / "skill_taxonomy.json"
    taxonomy_path.write_text(json.dumps(SKILL_TAXONOMY, indent=2), encoding="utf-8")

    # 2. Run synthetic resumes & jobs through our real cleaning + PII scrubbing pipeline
    clean_resumes, r_stats = prepare_records(
        SYNTHETIC_RESUMES, record_type="resume", text_col="text", category_col="category", scrub_pii=True
    )
    clean_jobs, j_stats = prepare_records(
        SYNTHETIC_JOBS, record_type="job", text_col="text", category_col="category", scrub_pii=False
    )

    resumes_path = processed_dir / "resumes_clean.jsonl"
    jobs_path = processed_dir / "jobs_clean.jsonl"
    save_jsonl(clean_resumes, resumes_path)
    save_jsonl(clean_jobs, jobs_path)

    # 3. Build & save manually structured gold evaluation pairs
    eval_pairs = build_eval_pairs(clean_resumes, clean_jobs)
    eval_path = eval_dir / "eval_pairs.json"
    eval_path.write_text(json.dumps(eval_pairs, indent=2), encoding="utf-8")

    print(f"✅ Saved skill taxonomy ({len(SKILL_TAXONOMY['skills'])} canonical skills) -> {taxonomy_path}")
    print(f"✅ Saved clean synthetic resumes ({r_stats['kept']} kept) -> {resumes_path}")
    print(f"✅ Saved clean synthetic jobs ({j_stats['kept']} kept) -> {jobs_path}")
    print(f"✅ Saved gold evaluation dataset ({len(eval_pairs)} pairs) -> {eval_path}")


if __name__ == "__main__":
    main()

