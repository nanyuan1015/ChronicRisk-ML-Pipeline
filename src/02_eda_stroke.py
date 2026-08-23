"""
Question 1 EDA: stroke cohort distributions and Spearman associations.

Input:  data/raw/stroke.csv
Output: results/figures/stroke_*.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from eda_utils import numeric_target_correlations
from project_utils import (
    RAW_DIR,
    SOFT_PALETTE,
    clean_missing_tokens,
    configure_plotting,
    require_columns,
    require_file,
    save_figure,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_DIR / "stroke.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_plotting()
    frame = clean_missing_tokens(pd.read_csv(require_file(args.input, "stroke dataset")))
    require_columns(
        frame, ["age", "avg_glucose_level", "bmi", "stroke"], "stroke dataset"
    )
    frame["bmi"] = pd.to_numeric(frame["bmi"], errors="coerce")

    for feature, label, filename in [
        ("age", "Age", "stroke_age_boxplot.png"),
        ("avg_glucose_level", "Average glucose level", "stroke_glucose_boxplot.png"),
        ("bmi", "BMI", "stroke_bmi_boxplot.png"),
    ]:
        figure, axis = plt.subplots(figsize=(7, 5))
        sns.boxplot(
            data=frame,
            x="stroke",
            y=feature,
            hue="stroke",
            palette=SOFT_PALETTE[:2],
            legend=False,
            ax=axis,
        )
        axis.set_title(f"Stroke status and {label.lower()}")
        axis.set_xlabel("Stroke label")
        axis.set_ylabel(label)
        print(f"Saved {save_figure(filename, figure)}")

    correlations = numeric_target_correlations(frame.drop(columns=["stroke"]), frame["stroke"])
    figure, axis = plt.subplots(figsize=(8, 6))
    colors = [SOFT_PALETTE[0] if value >= 0 else SOFT_PALETTE[6] for value in correlations]
    correlations.plot.barh(ax=axis, color=colors)
    axis.axvline(0, color="#444444", linewidth=0.8)
    axis.set_title("Numeric-feature Spearman correlations with stroke")
    axis.set_xlabel("Spearman rho")
    print(f"Saved {save_figure('stroke_spearman_correlations.png', figure)}")


if __name__ == "__main__":
    main()
