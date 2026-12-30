"""Clean, anonymize (PII-scrub), deduplicate, and standardize raw resume or job datasets.

Outputs newline-delimited JSON (.jsonl) where every record follows a consistent schema:
    {"id": "...", "record_type": "resume|job", "category": "...", "text": "...", "char_length": 1234}
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from scripts.inspect_dataset import load_raw_dataframe

# --- Regex Patterns for Cleaning & PII Anonymization ---
HTML_TAG_RE = re.compile(r"<[^>]+>")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Careful phone pattern: matches international/local phone numbers (10-15 digits)
# WITHOUT matching employment date ranges like "2021 - 2024" or "05/2020 - 08/2023".
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{3,4}[\s.-])\d{3,4}[\s.-]\d{3,4}(?!\d)"
    r"|(?<!\d)(?:\+\d{1,3}[\s.-]?)?\d{10,12}(?!\d)"
)

SOCIAL_PROFILE_RE = re.compile(
    r"(?:https?://)?(?:www\.)?(?:linkedin\.com/in/|github\.com/|twitter\.com/|x\.com/)[A-Za-z0-9_\-./]+",
    re.IGNORECASE,
)

# Simple heuristic for common street address lines (e.g., "123 Maple Street")
STREET_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Z][A-Za-z0-9.\s]{1,35}\s(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|Lane|Ln\.?|Drive|Dr\.?)\b"
)


def clean_text(raw_text: str) -> str:
    """Normalize unicode, unescape HTML entities, strip tags, and tidy whitespace."""
    if not isinstance(raw_text, str):
        return ""

    # 1. Normalize unicode forms (e.g., smart quotes/ligatures -> standard characters)
    text = html.unescape(raw_text)
    text = HTML_TAG_RE.sub(" ", text)  
    # 2. Decode HTML entities like &amp; or &nbsp; and remove raw HTML tags
    text = unicodedata.normalize("NFKC", text)
    # 3. Normalize line endings and collapse excessive spaces/blank lines
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def anonymize_pii(text: str) -> str:
    """Redact common personal identifiers while preserving technical content and dates."""
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = SOCIAL_PROFILE_RE.sub("[REDACTED_PROFILE_URL]", text)
    text = PHONE_RE.sub("[REDACTED_PHONE]", text)
    text = STREET_ADDRESS_RE.sub("[REDACTED_ADDRESS]", text)
    return text


def compute_content_hash(text: str) -> str:
    """Compute a normalized SHA-256 fingerprint for exact and whitespace-invariant deduplication."""
    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def prepare_records(
    records: list[dict[str, Any]],
    record_type: str,
    text_col: str,
    category_col: str | None = None,
    min_chars: int = 80,
    scrub_pii: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Clean, anonymize, filter short junk rows, and deduplicate a list of raw dicts."""
    cleaned_records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    stats = {
        "total_input": len(records),
        "dropped_empty_or_short": 0,
        "dropped_duplicates": 0,
        "kept": 0,
    }

    for row in records:
        if text_col not in row:
            raise KeyError(
                f"Column '{text_col}' not found. Run scripts/inspect_dataset.py first to verify column names."
            )

        text = clean_text(str(row.get(text_col, "") or ""))
        if len(text) < min_chars:
            stats["dropped_empty_or_short"] += 1
            continue

        if scrub_pii:
            text = anonymize_pii(text)

        content_hash = compute_content_hash(text)
        if content_hash in seen_hashes:
            stats["dropped_duplicates"] += 1
            continue
        seen_hashes.add(content_hash)

        category = "General"
        if category_col and category_col in row and row[category_col] is not None:
            cat_val = clean_text(str(row[category_col]))
            if cat_val and cat_val.lower() != "nan":
                category = cat_val

        cleaned_records.append(
            {
                "id": f"{record_type}_{content_hash[:12]}",
                "record_type": record_type,
                "category": category,
                "text": text,
                "char_length": len(text),
            }
        )
        stats["kept"] += 1

    return cleaned_records, stats


def save_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    """Write records as UTF-8 JSON Lines (.jsonl)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, anonymize, and deduplicate raw datasets.")
    parser.add_argument("--input", type=Path, required=True, help="Raw input file (.csv/.json/.jsonl/.parquet)")
    parser.add_argument("--output", type=Path, required=True, help="Clean output .jsonl file")
    parser.add_argument("--type", choices=["resume", "job"], required=True, help="Dataset record type")
    parser.add_argument("--text-col", required=True, help="Column containing resume or job text")
    parser.add_argument("--category-col", default=None, help="Optional column containing role/category")
    parser.add_argument("--min-chars", type=int, default=80, help="Drop records shorter than this length")
    parser.add_argument("--no-pii-scrub", action="store_true", help="Disable PII scrubbing (not recommended for resumes)")
    args = parser.parse_args()

    df = load_raw_dataframe(args.input)
    raw_records = df.to_dict(orient="records")

    cleaned, stats = prepare_records(
        records=raw_records,
        record_type=args.type,
        text_col=args.text_col,
        category_col=args.category_col,
        min_chars=args.min_chars,
        scrub_pii=not args.no_pii_scrub,
    )
    save_jsonl(cleaned, args.output)

    print("Dataset preparation complete:")
    for key, val in stats.items():
        print(f"  {key:<25}: {val:,}")
    print(f"Saved clean dataset to: {args.output}")


if __name__ == "__main__":
    main()