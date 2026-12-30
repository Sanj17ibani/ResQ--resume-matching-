"""Phase 3 tests for text cleaning, PII anonymization, deduplication, and seed/eval data."""

import json

from config.settings import PROJECT_ROOT
from scripts.prepare_datasets import anonymize_pii, clean_text, prepare_records


def test_clean_text_removes_html_and_extra_whitespace() -> None:
    raw = "<p>Senior&nbsp;Python   Developer</p>\r\n\r\n\r\nBuilt   NLP models."
    cleaned = clean_text(raw)
    assert "<p>" not in cleaned
    assert "&nbsp;" not in cleaned
    assert "Senior Python Developer" in cleaned
    assert "\n\n\n" not in cleaned


def test_anonymize_pii_redacts_contact_info_but_keeps_dates() -> None:
    sample = (
        "Contact: jane.doe@example.com | Phone: +1 (555) 234-5678 | "
        "Alt: +91-9876543210 | linkedin.com/in/janedoe\n"
        "Address: 420 Oak Avenue\n"
        "ML Engineer (2021 - 2024) | Intern (05/2020 - 08/2020)"
    )
    scrubbed = anonymize_pii(sample)

    assert "jane.doe@example.com" not in scrubbed
    assert "555" not in scrubbed
    assert "9876543210" not in scrubbed
    assert "janedoe" not in scrubbed
    assert "420 Oak Avenue" not in scrubbed

    assert "[REDACTED_EMAIL]" in scrubbed
    assert "[REDACTED_PHONE]" in scrubbed
    assert "[REDACTED_PROFILE_URL]" in scrubbed
    assert "[REDACTED_ADDRESS]" in scrubbed

    # Critical check: employment dates must NOT be damaged!
    assert "2021 - 2024" in scrubbed
    assert "05/2020 - 08/2020" in scrubbed


def test_prepare_records_deduplicates_and_filters_short_rows() -> None:
    raw_rows = [
        {"body": "Too short", "role": "AI"},
        {"body": "Experienced Python engineer building scalable RAG pipelines and FastAPI services for enterprise search.", "role": "AI"},
        # Whitespace/case variant of the exact same resume -> must be deduplicated!
        {"body": "  EXPERIENCED python engineer   building scalable RAG pipelines and FastAPI services for enterprise search.  ", "role": "AI"},
    ]
    cleaned, stats = prepare_records(raw_rows, record_type="resume", text_col="body", category_col="role", min_chars=50)

    assert stats["total_input"] == 3
    assert stats["dropped_empty_or_short"] == 1
    assert stats["dropped_duplicates"] == 1
    assert stats["kept"] == 1
    assert len(cleaned) == 1
    assert cleaned[0]["id"].startswith("resume_")


def test_seed_and_eval_artifacts_valid_if_generated() -> None:
    """Verify generated Phase 3 artifacts follow expected schema and contain no raw emails."""
    eval_path = PROJECT_ROOT / "data" / "evaluation" / "eval_pairs.json"
    taxonomy_path = PROJECT_ROOT / "data" / "processed" / "skill_taxonomy.json"

    assert taxonomy_path.exists(), "Run `python -m scripts.build_seed_and_eval_data` first!"
    assert eval_path.exists(), "Run `python -m scripts.build_seed_and_eval_data` first!"

    taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    eval_pairs = json.loads(eval_path.read_text(encoding="utf-8"))

    assert len(taxonomy["skills"]) >= 15
    assert len(eval_pairs) >= 5
    for pair in eval_pairs:
        assert "@" not in pair["resume_text"], f"Unredacted email found in {pair['pair_id']}!"
        assert pair["expected_score_band"][0] < pair["expected_score_band"][1]