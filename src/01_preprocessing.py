"""
Question 1: clean the three raw datasets without fitting global scalers.

Inputs:  data/raw/{stroke,heart,cirrhosis}.csv
Outputs: data/processed/*_processed.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from project_utils import (
    PROCESSED_DIR,
    RAW_DIR,
    cirrhosis_death_target,
    clean_missing_tokens,
    ensure_project_dirs,
    require_columns,
    require_file,
)


def preprocess_stroke(path: Path) -> pd.DataFrame:
    frame = clean_missing_tokens(pd.read_csv(require_file(path, "stroke dataset")))
    require_columns(frame, ["bmi", "stroke"], "stroke dataset")
    frame = frame.drop(columns=["id"], errors="ignore")
    frame["bmi"] = pd.to_numeric(frame["bmi"], errors="coerce")
    return frame


def preprocess_heart(path: Path) -> pd.DataFrame:
    frame = clean_missing_tokens(pd.read_csv(require_file(path, "heart dataset")))
    require_columns(frame, ["Age", "HeartDisease"], "heart dataset")
    return frame


def preprocess_cirrhosis(path: Path) -> pd.DataFrame:
    frame = clean_missing_tokens(pd.read_csv(require_file(path, "cirrhosis dataset")))
    require_columns(frame, ["Age", "Status"], "cirrhosis dataset")
    frame = frame.drop(columns=["ID"], errors="ignore")
    frame["Status"] = cirrhosis_death_target(frame["Status"])
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_project_dirs()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "stroke_processed.csv": preprocess_stroke(args.raw_dir / "stroke.csv"),
        "heart_processed.csv": preprocess_heart(args.raw_dir / "heart.csv"),
        "cirrhosis_processed.csv": preprocess_cirrhosis(
            args.raw_dir / "cirrhosis.csv"
        ),
    }
    for filename, frame in datasets.items():
        output_path = args.output_dir / filename
        frame.to_csv(output_path, index=False)
        print(f"Saved {len(frame):,} rows x {len(frame.columns):,} columns -> {output_path}")

    print(
        "Note: imputation, encoding, and scaling are fitted inside each training "
        "pipeline to prevent test-set leakage."
    )


if __name__ == "__main__":
    main()
