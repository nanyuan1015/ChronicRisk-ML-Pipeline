"""Helpers shared by the exploratory-analysis scripts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def numeric_target_correlations(
    frame: pd.DataFrame, target: pd.Series
) -> pd.Series:
    """Return absolute Spearman correlations for numeric features."""
    results: dict[str, float] = {}
    for column in frame.select_dtypes(include=np.number).columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        valid = values.notna() & target.notna()
        if valid.sum() < 3 or values[valid].nunique() < 2:
            continue
        coefficient, _ = spearmanr(values[valid], target[valid])
        if np.isfinite(coefficient):
            results[column] = float(coefficient)
    return pd.Series(results, dtype=float).sort_values()
