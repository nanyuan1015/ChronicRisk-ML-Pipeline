"""Shared paths, validation, plotting, and metric helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

RANDOM_STATE = 42
SOFT_PALETTE = [
    "#BF8D7A",
    "#DDBEA9",
    "#A5A58D",
    "#B7B7A4",
    "#A98467",
    "#D6CCC2",
    "#6F735F",
    "#CBB7A0",
    "#9D9785",
    "#EAD8C3",
    "#D2CFC4",
    "#B89B8A",
]


def ensure_project_dirs() -> None:
    """Create directories used by generated outputs."""
    for directory in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR, METRICS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def require_file(path: Path, purpose: str = "input data") -> Path:
    """Return a resolved path or raise an actionable error."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Missing {purpose}: {resolved}\n"
            "See data/README.md for the expected filenames and schemas."
        )
    return resolved


def require_columns(
    frame: pd.DataFrame, required: Iterable[str], dataset_name: str
) -> None:
    """Validate that a data frame contains all required columns."""
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: {', '.join(missing)}"
        )


def configure_plotting() -> None:
    """Apply a restrained, portable plotting style."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
        }
    )


def save_figure(filename: str, figure: plt.Figure | None = None) -> Path:
    """Save and close a figure under results/figures."""
    ensure_project_dirs()
    output_path = FIGURES_DIR / filename
    target = figure if figure is not None else plt.gcf()
    target.tight_layout()
    target.savefig(output_path, bbox_inches="tight")
    plt.close(target)
    return output_path


def clean_missing_tokens(frame: pd.DataFrame) -> pd.DataFrame:
    """Standardize common textual missing-value tokens without imputing."""
    cleaned = frame.copy()
    return cleaned.replace(
        {
            "?": np.nan,
            "NA": np.nan,
            "N/A": np.nan,
            "na": np.nan,
            "n/a": np.nan,
            "": np.nan,
        }
    )


def cirrhosis_death_target(series: pd.Series) -> pd.Series:
    """Map UCI cirrhosis Status to death (1) versus censored/other (0)."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all() and set(numeric.astype(int).unique()).issubset({0, 1}):
        return numeric.astype(int)
    normalized = series.astype("string").str.strip().str.upper()
    unknown = sorted(set(normalized.dropna().unique()) - {"D", "C", "CL"})
    if unknown:
        raise ValueError(f"Unexpected cirrhosis Status values: {unknown}")
    return normalized.eq("D").astype(int)


def specificity_score(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    """Compute true-negative rate for binary labels."""
    truth = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    negatives = truth == 0
    if not negatives.any():
        return float("nan")
    return float((prediction[negatives] == 0).mean())
