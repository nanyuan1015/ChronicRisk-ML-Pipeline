"""Question 2: compare 12 machine-learning models for heart-disease prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

from model_comparison_common import run_experiment
from project_utils import PROCESSED_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=PROCESSED_DIR / "heart_processed.csv"
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_experiment(
        args.input,
        target_column="HeartDisease",
        disease_slug="heart",
        display_name="Heart disease",
        test_size=args.test_size,
    )


if __name__ == "__main__":
    main()
