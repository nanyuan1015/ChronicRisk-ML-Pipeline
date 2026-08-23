"""
Question 3: patient-level multilabel prediction for three disease labels.

Input:  data/processed/comorbidity_patient_level.csv
Outputs: results/metrics/multilabel_metrics.csv
         results/metrics/multilabel_predictions.csv
         results/metrics/multilabel_feature_importance.csv

The input must contain aligned labels for the same patient in every row.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    jaccard_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier

from model_comparison_common import build_preprocessor
from project_utils import (
    METRICS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    ensure_project_dirs,
    require_columns,
    require_file,
)


LABELS = ["HeartDisease", "Stroke", "Cirrhosis"]
IDENTIFIER_COLUMNS = {"id", "ID", "patient_id", "PatientID", "record_id"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=PROCESSED_DIR / "comorbidity_patient_level.csv",
    )
    parser.add_argument("--test-size", type=float, default=0.25)
    return parser.parse_args()


def validate_labels(labels: pd.DataFrame) -> pd.DataFrame:
    numeric = labels.apply(pd.to_numeric, errors="raise").astype(int)
    for column in numeric.columns:
        values = set(numeric[column].unique())
        if not values.issubset({0, 1}) or len(values) < 2:
            raise ValueError(
                f"Label {column} must contain both binary classes 0 and 1; "
                f"found {sorted(values)}"
            )
    return numeric


def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size must be between 0 and 1")
    ensure_project_dirs()
    frame = pd.read_csv(require_file(args.input, "patient-level multilabel dataset"))
    require_columns(frame, LABELS, "patient-level multilabel dataset")
    if len(frame) < 40:
        raise ValueError("At least 40 aligned patient rows are required for a train/test split")

    labels = validate_labels(frame[LABELS])
    identifier_columns = [column for column in frame.columns if column in IDENTIFIER_COLUMNS]
    features = frame.drop(columns=LABELS + identifier_columns)
    if features.empty:
        raise ValueError("No predictor columns remain after removing labels and identifiers")

    row_indices = np.arange(len(frame))
    x_train, x_test, y_train, y_test, _, test_indices = train_test_split(
        features,
        labels,
        row_indices,
        test_size=args.test_size,
        random_state=RANDOM_STATE,
    )
    preprocessor = build_preprocessor(x_train)
    x_train_transformed = preprocessor.fit_transform(x_train)
    x_test_transformed = preprocessor.transform(x_test)

    model = MultiOutputClassifier(
        RandomForestClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    )
    model.fit(x_train_transformed, y_train)
    predictions = model.predict(x_test_transformed)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test,
        predictions,
        average=None,
        zero_division=0,
    )
    metric_records: list[dict[str, float | str | int]] = []
    for index, label in enumerate(LABELS):
        metric_records.append(
            {
                "scope": "label",
                "label": label,
                "precision": precision[index],
                "recall": recall[index],
                "f1": f1[index],
                "positive_support": int(support[index]),
                "hamming_loss": np.nan,
                "jaccard_samples": np.nan,
                "subset_accuracy": np.nan,
            }
        )

    metric_records.append(
        {
            "scope": "aggregate",
            "label": "macro_average",
            "precision": float(np.mean(precision)),
            "recall": float(np.mean(recall)),
            "f1": f1_score(y_test, predictions, average="macro", zero_division=0),
            "positive_support": int(support.sum()),
            "hamming_loss": hamming_loss(y_test, predictions),
            "jaccard_samples": jaccard_score(
                y_test, predictions, average="samples", zero_division=0
            ),
            "subset_accuracy": accuracy_score(y_test, predictions),
        }
    )
    metrics = pd.DataFrame.from_records(metric_records)

    prediction_frame = pd.DataFrame({"source_row": test_indices})
    for index, label in enumerate(LABELS):
        prediction_frame[f"true_{label}"] = y_test.iloc[:, index].to_numpy()
        prediction_frame[f"pred_{label}"] = predictions[:, index]

    feature_names = preprocessor.get_feature_names_out()
    importance_frames: list[pd.DataFrame] = []
    for label, estimator in zip(LABELS, model.estimators_):
        importance_frames.append(
            pd.DataFrame(
                {
                    "label": label,
                    "feature": feature_names,
                    "importance": estimator.feature_importances_,
                }
            ).sort_values("importance", ascending=False)
        )
    feature_importance = pd.concat(importance_frames, ignore_index=True)

    metrics_path = METRICS_DIR / "multilabel_metrics.csv"
    predictions_path = METRICS_DIR / "multilabel_predictions.csv"
    importance_path = METRICS_DIR / "multilabel_feature_importance.csv"
    metrics.to_csv(metrics_path, index=False)
    prediction_frame.sort_values("source_row").to_csv(predictions_path, index=False)
    feature_importance.to_csv(importance_path, index=False)

    aggregate = metrics.loc[metrics["scope"] == "aggregate"].iloc[0]
    print(f"Macro F1: {aggregate['f1']:.4f}")
    print(f"Hamming loss: {aggregate['hamming_loss']:.4f}")
    print(f"Sample Jaccard: {aggregate['jaccard_samples']:.4f}")
    print(f"Subset accuracy: {aggregate['subset_accuracy']:.4f}")
    print(f"Saved {metrics_path}")
    print(f"Saved {predictions_path}")
    print(f"Saved {importance_path}")


if __name__ == "__main__":
    main()
