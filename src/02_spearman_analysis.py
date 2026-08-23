"""
Question 1: unified Spearman analysis with Bonferroni correction.

Inputs:  data/processed/*_processed.csv
Outputs: results/metrics/spearman_results.csv
         results/figures/spearman_significant_features.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from project_utils import (
    METRICS_DIR,
    PROCESSED_DIR,
    SOFT_PALETTE,
    configure_plotting,
    ensure_project_dirs,
    require_columns,
    require_file,
    save_figure,
)


DATASETS = {
    "Stroke": ("stroke_processed.csv", "stroke"),
    "HeartDisease": ("heart_processed.csv", "HeartDisease"),
    "CirrhosisOutcome": ("cirrhosis_processed.csv", "Status"),
}


def analyze_dataset(
    frame: pd.DataFrame, target_column: str, disease: str, alpha: float
) -> pd.DataFrame:
    require_columns(frame, [target_column], disease)
    target = pd.to_numeric(frame[target_column], errors="coerce")
    features = pd.get_dummies(
        frame.drop(columns=[target_column]),
        drop_first=True,
        dummy_na=False,
        dtype=float,
    )

    records: list[dict[str, float | str | bool | int]] = []
    for column in features.columns:
        values = pd.to_numeric(features[column], errors="coerce")
        valid = values.notna() & target.notna()
        if valid.sum() < 5 or values[valid].nunique() < 2:
            continue
        coefficient, p_value = spearmanr(values[valid], target[valid])
        if not np.isfinite(coefficient) or not np.isfinite(p_value):
            continue
        records.append(
            {
                "disease": disease,
                "feature": column,
                "spearman_rho": float(coefficient),
                "p_value": float(p_value),
                "n_complete": int(valid.sum()),
            }
        )

    results = pd.DataFrame.from_records(records)
    if results.empty:
        return results
    tests = len(results)
    results["p_value_bonferroni"] = (results["p_value"] * tests).clip(upper=1.0)
    results["significant"] = results["p_value_bonferroni"] < alpha
    return results.sort_values("spearman_rho", key=lambda values: values.abs(), ascending=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.01,
        help="Family-wise significance threshold after Bonferroni correction.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.alpha < 1:
        raise ValueError("--alpha must be between 0 and 1")
    configure_plotting()
    ensure_project_dirs()

    results: list[pd.DataFrame] = []
    for disease, (filename, target) in DATASETS.items():
        path = require_file(args.processed_dir / filename, f"processed {disease} dataset")
        analyzed = analyze_dataset(pd.read_csv(path), target, disease, args.alpha)
        results.append(analyzed)
        significant_count = int(analyzed.get("significant", pd.Series(dtype=bool)).sum())
        print(f"{disease}: {significant_count} significant encoded features")

    combined = pd.concat(results, ignore_index=True)
    output_path = METRICS_DIR / "spearman_results.csv"
    combined.to_csv(output_path, index=False)
    print(f"Saved {output_path}")

    plotted: list[pd.DataFrame] = []
    for disease, group in combined.groupby("disease"):
        subset = group[group["significant"]].copy()
        if subset.empty:
            subset = group.head(8).copy()
            subset["feature"] = subset["feature"] + " (top, not significant)"
        plotted.append(subset.head(12))
    plot_data = pd.concat(plotted, ignore_index=True)
    plot_data["label"] = plot_data["disease"] + " | " + plot_data["feature"]
    plot_data = plot_data.sort_values("spearman_rho")

    figure, axis = plt.subplots(figsize=(10, max(6, len(plot_data) * 0.3)))
    color_map = dict(zip(DATASETS, SOFT_PALETTE[: len(DATASETS)]))
    axis.barh(
        plot_data["label"],
        plot_data["spearman_rho"],
        color=plot_data["disease"].map(color_map),
    )
    axis.axvline(0, color="#444444", linewidth=0.8)
    axis.set_xlabel("Spearman rho")
    axis.set_title(f"Spearman associations (Bonferroni alpha={args.alpha:g})")
    print(f"Saved {save_figure('spearman_significant_features.png', figure)}")


if __name__ == "__main__":
    main()
