"""Inspect the structure of a raw dataset file (CSV, JSON, JSONL, or Parquet)
before running cleaning scripts — never assume column names blindly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def load_raw_dataframe(file_path: Path) -> pd.DataFrame:
    """Load a raw tabular dataset based on its file extension."""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path, encoding="utf-8", on_bad_lines="skip")
    if suffix == ".jsonl":
        return pd.read_json(file_path, lines=True)
    if suffix == ".json":
        return pd.read_json(file_path)
    if suffix == ".parquet":
        return pd.read_parquet(file_path)
    raise ValueError(
        f"Unsupported file format '{suffix}'. Supported: .csv, .json, .jsonl, .parquet"
    )


def inspect_file(file_path: Path, sample_rows: int = 3) -> None:
    """Print schema summary, null counts, and truncated sample records."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    df = load_raw_dataframe(file_path)

    print("=" * 72)
    print(f"Dataset File : {file_path}")
    print(f"Shape        : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("=" * 72)
    print("\n--- Column Schema & Missing Values ---")
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        null_pct = (null_count / len(df) * 100) if len(df) > 0 else 0.0
        print(f"  - {col:<28} | dtype={str(df[col].dtype):<10} | nulls={null_count:,} ({null_pct:.1f}%)")

    print(f"\n--- First {min(sample_rows, len(df))} Sample Rows (truncated to 120 chars/field) ---")
    for idx, row in df.head(sample_rows).iterrows():
        print(f"\n[Row {idx}]")
        for col in df.columns:
            val = str(row[col]).replace("\n", " ").strip()
            preview = val[:120] + ("..." if len(val) > 120 else "")
            print(f"  {col}: {preview}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect raw dataset structure safely.")
    parser.add_argument("path", type=Path, help="Path to raw CSV/JSON/JSONL/Parquet file")
    parser.add_argument("--rows", type=int, default=3, help="Number of sample rows to display")
    args = parser.parse_args()
    inspect_file(args.path, sample_rows=args.rows)


if __name__ == "__main__":
    main()