"""
Question 2 validation: Random Forest evaluation with train-only SMOTE.

Inputs:  data/processed/*_processed.csv
Outputs: results/metrics/smote_evaluation.csv
         results/metrics/smote_feature_importance.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from model_comparison_common import build_preprocessor
from project_utils import (
    METRICS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    ensure_project_dirs,
    require_columns,
    require_file,
    specificity_score,
)


DATASETS = {
    "Stroke": ("stroke_processed.csv", "stroke"),
    "Heart disease": ("heart_processed.csv", "HeartDisease"),
    "Cirrhosis cohort death outcome": ("cirrhosis_processed.csv", "Status"),
}


def evaluate_one(
    path: Path, target_column: str, display_name: str
) -> tuple[dict[str, float | str | int], pd.DataFrame]:
    frame = pd.read_csv(require_file(path, f"processed {display_name} data"))
    require_columns(frame, [target_column], display_name)
    frame = frame.dropna(subset=[target_column]).copy()
    target = pd.to_numeric(frame.pop(target_column), errors="raise").astype(int)
    if set(target.unique()) != {0, 1}:
        raise ValueError(f"{display_name} target must contain binary classes 0 and 1")

    x_train, x_test, y_train, y_test = train_test_split(
        frame,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    preprocessor = build_preprocessor(x_train)
    x_train_transformed = preprocessor.fit_transform(x_train)
    x_test_transformed = preprocessor.transform(x_test)

    minority_count = int(y_train.value_counts().min())
    if minority_count < 2:
        raise ValueError(
            f"{display_name} has only {minority_count} minority sample(s) in training; "
            "SMOTE requires at least 2."
        )
    neighbors = min(5, minority_count - 1)
    sampler = SMOTE(random_state=RANDOM_STATE, k_neighbors=neighbors)
    x_resampled, y_resampled = sampler.fit_resample(x_train_transformed, y_train)

    model = RandomForestClassifier(
        n_estimators=400,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(x_resampled, y_resampled)
    prediction = model.predict(x_test_transformed)
    probability = model.predict_proba(x_test_transformed)[:, 1]

    record: dict[str, float | str | int] = {
        "disease": display_name,
        "roc_auc": roc_auc_score(y_test, probability),
        "accuracy": accuracy_score(y_test, prediction),
        "balanced_accuracy": balanced_accuracy_score(y_test, prediction),
        "precision": precision_score(y_test, prediction, zero_division=0),
        "recall_sensitivity": recall_score(y_test, prediction, zero_division=0),
        "specificity": specificity_score(y_test, prediction),
        "f1": f1_score(y_test, prediction, zero_division=0),
        "train_samples_before_smote": len(y_train),
        "train_samples_after_smote": len(y_resampled),
        "test_samples": len(y_test),
        "smote_k_neighbors": neighbors,
    }

    feature_names = preprocessor.get_feature_names_out()
    importance = pd.DataFrame(
        {
            "disease": display_name,
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    return record, importance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_project_dirs()
    records: list[dict[str, float | str | int]] = []
    importance_frames: list[pd.DataFrame] = []
    for display_name, (filename, target_column) in DATASETS.items():
        record, importance = evaluate_one(
            args.processed_dir / filename, target_column, display_name
        )
        records.append(record)
        importance_frames.append(importance)
        print(
            f"{display_name}: AUC={record['roc_auc']:.4f}, "
            f"sensitivity={record['recall_sensitivity']:.4f}, "
            f"specificity={record['specificity']:.4f}"
        )

    metrics_path = METRICS_DIR / "smote_evaluation.csv"
    importance_path = METRICS_DIR / "smote_feature_importance.csv"
    pd.DataFrame.from_records(records).to_csv(metrics_path, index=False)
    pd.concat(importance_frames, ignore_index=True).to_csv(importance_path, index=False)
    print(f"Saved {metrics_path}")
    print(f"Saved {importance_path}")


if __name__ == "__main__":
    main()
