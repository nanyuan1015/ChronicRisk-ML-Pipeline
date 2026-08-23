"""
Question 1 EDA: heart-disease distributions and normalized group profile.

Input:  data/raw/heart.csv
Output: results/figures/heart_*.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from project_utils import (
    RAW_DIR,
    SOFT_PALETTE,
    configure_plotting,
    require_columns,
    require_file,
    save_figure,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_DIR / "heart.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_plotting()
    frame = pd.read_csv(require_file(args.input, "heart dataset"))
    require_columns(
        frame,
        [
            "Age",
            "Sex",
            "ChestPainType",
            "MaxHR",
            "Oldpeak",
            "HeartDisease",
        ],
        "heart dataset",
    )
    frame["Disease status"] = frame["HeartDisease"].map(
        {0: "No heart disease", 1: "Heart disease"}
    )

    for feature, filename, title in [
        ("Sex", "heart_sex_distribution.png", "Heart disease by sex"),
        (
            "ChestPainType",
            "heart_chest_pain_distribution.png",
            "Heart disease by chest-pain type",
        ),
    ]:
        table = pd.crosstab(frame[feature], frame["Disease status"])
        axis = table.plot.bar(figsize=(8, 5), color=SOFT_PALETTE[:2], edgecolor="white")
        axis.set_title(title)
        axis.set_xlabel(feature)
        axis.set_ylabel("Count")
        axis.tick_params(axis="x", rotation=0)
        print(f"Saved {save_figure(filename, axis.figure)}")

    figure, axis = plt.subplots(figsize=(7, 5))
    sns.violinplot(
        data=frame,
        x="Disease status",
        y="Age",
        hue="Disease status",
        palette=SOFT_PALETTE[:2],
        legend=False,
        inner="quartile",
        ax=axis,
    )
    axis.set_title("Age distribution by heart-disease status")
    print(f"Saved {save_figure('heart_age_violin.png', figure)}")

    figure, axis = plt.subplots(figsize=(7, 5))
    sns.scatterplot(
        data=frame,
        x="MaxHR",
        y="Oldpeak",
        hue="Disease status",
        palette=SOFT_PALETTE[:2],
        alpha=0.75,
        ax=axis,
    )
    axis.set_title("Maximum heart rate and ST depression")
    print(f"Saved {save_figure('heart_maxhr_oldpeak_scatter.png', figure)}")

    radar_columns = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
    require_columns(frame, radar_columns, "heart dataset")
    means = frame.groupby("Disease status")[radar_columns].mean()
    ranges = means.max(axis=0) - means.min(axis=0)
    normalized = (means - means.min(axis=0)) / ranges.replace(0, 1)
    angles = np.linspace(0, 2 * np.pi, len(radar_columns), endpoint=False).tolist()
    closed_angles = angles + angles[:1]
    figure, axis = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    for index, (label, values) in enumerate(normalized.iterrows()):
        closed_values = values.tolist() + values.tolist()[:1]
        axis.plot(closed_angles, closed_values, label=label, color=SOFT_PALETTE[index], linewidth=2)
        axis.fill(closed_angles, closed_values, color=SOFT_PALETTE[index], alpha=0.15)
    axis.set_xticks(angles)
    axis.set_xticklabels(radar_columns)
    axis.set_ylim(0, 1)
    axis.set_title("Normalized mean clinical profile", pad=20)
    axis.legend(loc="upper right", bbox_to_anchor=(1.25, 1.10))
    print(f"Saved {save_figure('heart_normalized_profile_radar.png', figure)}")


if __name__ == "__main__":
    main()
