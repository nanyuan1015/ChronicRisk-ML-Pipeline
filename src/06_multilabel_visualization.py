"""
Question 3 visualization for a validated patient-level multilabel dataset.

Run 05_multilabel_prediction.py first to generate metrics and feature importance.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from project_utils import (
    METRICS_DIR,
    PROCESSED_DIR,
    SOFT_PALETTE,
    configure_plotting,
    require_columns,
    require_file,
    save_figure,
)


LABELS = ["HeartDisease", "Stroke", "Cirrhosis"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=PROCESSED_DIR / "comorbidity_patient_level.csv",
    )
    parser.add_argument(
        "--metrics", type=Path, default=METRICS_DIR / "multilabel_metrics.csv"
    )
    parser.add_argument(
        "--importance",
        type=Path,
        default=METRICS_DIR / "multilabel_feature_importance.csv",
    )
    return parser.parse_args()


def plot_label_distribution(labels: pd.DataFrame) -> None:
    counts = labels.sum().reindex(LABELS)
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.bar(counts.index, counts.values, color=SOFT_PALETTE[:3], alpha=0.9)
    axis.set_title("Positive-label distribution")
    axis.set_ylabel("Patients")
    for index, value in enumerate(counts.values):
        axis.text(index, value, f"{int(value)}", ha="center", va="bottom")
    print(f"Saved {save_figure('multilabel_label_distribution.png', figure)}")


def plot_label_correlation(labels: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(6, 5))
    color_map = sns.light_palette(SOFT_PALETTE[0], as_cmap=True, reverse=True)
    sns.heatmap(
        labels.corr(),
        annot=True,
        fmt=".2f",
        cmap=color_map,
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        square=True,
        ax=axis,
    )
    axis.set_title("Patient-level disease-label correlations")
    print(f"Saved {save_figure('multilabel_label_correlation.png', figure)}")


def plot_combinations(labels: pd.DataFrame) -> None:
    combinations = pd.Series(
        ["".join(map(str, row)) for row in labels[LABELS].astype(int).to_numpy()]
    ).value_counts()
    all_codes = ["".join(map(str, bits)) for bits in product([0, 1], repeat=3)]
    combinations = combinations.reindex(all_codes, fill_value=0)
    readable = {
        "000": "None",
        "100": "Heart only",
        "010": "Stroke only",
        "001": "Cirrhosis only",
        "110": "Heart + Stroke",
        "101": "Heart + Cirrhosis",
        "011": "Stroke + Cirrhosis",
        "111": "All three",
    }
    combinations.index = [readable[code] for code in combinations.index]
    combinations = combinations.sort_values(ascending=False)
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(combinations.index, combinations.values, color=SOFT_PALETTE[:8])
    axis.set_title("Observed patient-level disease combinations")
    axis.set_ylabel("Patients")
    axis.tick_params(axis="x", rotation=30)
    print(f"Saved {save_figure('multilabel_combination_distribution.png', figure)}")


def plot_metric_radar(metrics: pd.DataFrame) -> None:
    label_metrics = metrics[metrics["scope"] == "label"].set_index("label")
    require_columns(label_metrics, ["precision", "recall", "f1"], "multilabel metrics")
    metric_names = ["precision", "recall", "f1"]
    angles = np.linspace(0, 2 * np.pi, len(metric_names), endpoint=False).tolist()
    closed_angles = angles + angles[:1]
    figure, axis = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    for index, label in enumerate(LABELS):
        values = label_metrics.loc[label, metric_names].astype(float).tolist()
        closed_values = values + values[:1]
        axis.plot(closed_angles, closed_values, color=SOFT_PALETTE[index], linewidth=2, label=label)
        axis.fill(closed_angles, closed_values, color=SOFT_PALETTE[index], alpha=0.12)
    axis.set_xticks(angles)
    axis.set_xticklabels(["Precision", "Recall", "F1"])
    axis.set_ylim(0, 1)
    axis.set_title("Multilabel test-set performance", pad=20)
    axis.legend(loc="upper right", bbox_to_anchor=(1.25, 1.10))
    print(f"Saved {save_figure('multilabel_performance_radar.png', figure)}")


def plot_feature_importance(importance: pd.DataFrame) -> None:
    require_columns(importance, ["label", "feature", "importance"], "feature importance")
    figure, axes = plt.subplots(3, 1, figsize=(11, 13))
    for index, (axis, label) in enumerate(zip(axes, LABELS)):
        top = (
            importance[importance["label"] == label]
            .nlargest(12, "importance")
            .sort_values("importance")
        )
        axis.barh(top["feature"], top["importance"], color=SOFT_PALETTE[index])
        axis.set_title(f"{label}: top feature importance")
        axis.set_xlabel("Random Forest importance")
    print(f"Saved {save_figure('multilabel_feature_importance.png', figure)}")


def main() -> None:
    args = parse_args()
    configure_plotting()
    frame = pd.read_csv(require_file(args.input, "patient-level multilabel dataset"))
    require_columns(frame, LABELS, "patient-level multilabel dataset")
    labels = frame[LABELS].apply(pd.to_numeric, errors="raise").astype(int)
    metrics = pd.read_csv(require_file(args.metrics, "multilabel metrics"))
    importance = pd.read_csv(require_file(args.importance, "multilabel feature importance"))

    plot_label_distribution(labels)
    plot_label_correlation(labels)
    plot_combinations(labels)
    plot_metric_radar(metrics)
    plot_feature_importance(importance)


if __name__ == "__main__":
    main()
