"""
Question 1 EDA: cirrhosis-cohort distributions and outcome associations.

Input:  data/raw/cirrhosis.csv
Output: results/figures/cirrhosis_*.png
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
    cirrhosis_death_target,
    clean_missing_tokens,
    configure_plotting,
    require_columns,
    require_file,
    save_figure,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_DIR / "cirrhosis.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_plotting()
    frame = clean_missing_tokens(pd.read_csv(require_file(args.input, "cirrhosis dataset")))
    require_columns(frame, ["Sex", "Status"], "cirrhosis dataset")
    death = cirrhosis_death_target(frame["Status"])

    figure, axis = plt.subplots(figsize=(6, 5))
    sns.countplot(data=frame, x="Sex", hue="Sex", palette=SOFT_PALETTE[:2], legend=False, ax=axis)
    axis.set_title("Sex distribution in the cirrhosis cohort")
    print(f"Saved {save_figure('cirrhosis_sex_distribution.png', figure)}")

    status_order = [value for value in ["C", "CL", "D"] if value in frame["Status"].astype(str).unique()]
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.countplot(
        data=frame,
        x="Status",
        order=status_order or None,
        hue="Status",
        palette=SOFT_PALETTE[:3],
        legend=False,
        ax=axis,
    )
    axis.set_title("Cirrhosis-cohort outcome distribution")
    print(f"Saved {save_figure('cirrhosis_status_distribution.png', figure)}")

    correlations = numeric_target_correlations(frame.drop(columns=["Status"]), death)
    strongest = correlations.reindex(correlations.abs().sort_values().tail(15).index)
    figure, axis = plt.subplots(figsize=(8, 7))
    colors = [SOFT_PALETTE[0] if value >= 0 else SOFT_PALETTE[6] for value in strongest]
    strongest.plot.barh(ax=axis, color=colors)
    axis.axvline(0, color="#444444", linewidth=0.8)
    axis.set_title("Top numeric Spearman correlations with death outcome")
    axis.set_xlabel("Spearman rho")
    print(f"Saved {save_figure('cirrhosis_death_spearman.png', figure)}")


if __name__ == "__main__":
    main()
