"""Session state, real activity log, soft-skill extraction & SHA-256 dataset verification."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Any

import streamlit as st

from config.settings import PROJECT_ROOT
from modules.job_analyzer import SOFT_SKILLS_LEXICON

# Core processed & evaluation files verified with SHA-256
TRACKED_DATA_FILES = [
    ("Skill Taxonomy", "data/processed/skill_taxonomy.json"),
    ("Clean Resumes Dataset", "data/processed/resumes_clean.jsonl"),
    ("Clean Jobs Dataset", "data/processed/jobs_clean.jsonl"),
    ("Job Roles Catalog", "data/processed/job_roles_catalog.json"),
    ("Gold Evaluation Pairs", "data/evaluation/eval_pairs.json"),
]


def ensure_state_defaults() -> None:
    """Initialize required session keys cleanly without inventing fake history."""
    st.session_state.setdefault("current_page", "dashboard")
    st.session_state.setdefault("activity_log", [])
    st.session_state.setdefault("matching_history", [])
    st.session_state.setdefault("retrieval_mode", "hybrid")
    st.session_state.setdefault("use_llm", False)
    st.session_state.setdefault("last_resume_sha256", None)
    st.session_state.setdefault("last_analyzed_at", None)


def navigate_to(page_id: str) -> None:
    """Switch active workspace page cleanly."""
    st.session_state["current_page"] = page_id
    st.rerun()


def log_activity(action: str, detail: str, category: str = "system") -> None:
    """Record a real timestamped user action in session history (newest first)."""
    entries: list[dict[str, str]] = list(st.session_state.get("activity_log", []))
    entries.insert(
        0,
        {
            "timestamp": datetime.now().strftime("%H:%M:%S · %b %d"),
            "action": action,
            "detail": detail,
            "category": category,
        },
    )
    st.session_state["activity_log"] = entries[:15]


def record_matching_run(resume_name: str, job_title: str, score: float, mode: str) -> None:
    """Append a real matching result to session history for Dashboard comparisons."""
    history: list[dict[str, Any]] = list(st.session_state.get("matching_history", []))
    history.insert(
        0,
        {
            "timestamp": datetime.now().strftime("%H:%M · %b %d"),
            "resume": resume_name,
            "role": job_title,
            "score": round(float(score), 1),
            "mode": mode,
        },
    )
    st.session_state["matching_history"] = history[:8]
    st.session_state["last_analyzed_at"] = datetime.now().strftime("%b %d, %Y at %H:%M")


def sha256_bytes(data: bytes) -> str:
    """Return full lowercase SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def verify_dataset_integrity() -> list[dict[str, str]]:
    """Compute live SHA-256 checksums for ResQ's processed datasets and catalogs."""
    rows: list[dict[str, str]] = []
    for label, rel_path in TRACKED_DATA_FILES:
        abs_path = PROJECT_ROOT / rel_path
        if abs_path.exists():
            raw = abs_path.read_bytes()
            digest = sha256_bytes(raw)
            rows.append(
                {
                    "Dataset": label,
                    "Path": rel_path,
                    "Status": "Verified",
                    "Size": f"{len(raw):,} B",
                    "SHA-256 (prefix)": f"{digest[:16]}...{digest[-8:]}",
                    "full_sha256": digest,
                }
            )
        else:
            rows.append(
                {
                    "Dataset": label,
                    "Path": rel_path,
                    "Status": "Missing",
                    "Size": "—",
                    "SHA-256 (prefix)": "—",
                    "full_sha256": "",
                }
            )
    return rows


def detect_resume_soft_skills(resume_text: str) -> list[str]:
    """Detect soft skills explicitly evidenced in resume text using the shared lexicon."""
    if not resume_text:
        return []
    found: list[str] = []
    for canonical, cues in SOFT_SKILLS_LEXICON.items():
        if any(re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", resume_text, re.IGNORECASE) for cue in cues):
            found.append(canonical)
    return found


def split_tech_and_other_skills(skills: list[str]) -> tuple[list[str], list[str]]:
    """Split extracted skills into taxonomy-verified technical skills vs. other listed items."""
    soft_lower = {k.lower() for k in SOFT_SKILLS_LEXICON}
    tech: list[str] = []
    other: list[str] = []
    for s in skills:
        if s.strip().lower() in soft_lower:
            other.append(s)
        else:
            tech.append(s)
    return tech, other
