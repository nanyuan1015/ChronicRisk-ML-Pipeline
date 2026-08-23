"""Leakage-aware utilities for comparing 12 binary classifiers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from project_utils import (
    METRICS_DIR,
    RANDOM_STATE,
    SOFT_PALETTE,
    configure_plotting,
    ensure_project_dirs,
    require_columns,
    require_file,
    save_figure,
    specificity_score,
)


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Create a train-fitted transformer for mixed numeric/categorical data."""
    numeric_columns = features.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = [
        column for column in features.columns if column not in numeric_columns
    ]
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "one_hot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_models() -> dict[str, object]:
    """Return the 12 candidate classifiers used by all disease tracks."""
    svm_rbf = CalibratedClassifierCV(
        SVC(
            kernel="rbf",
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        method="sigmoid",
        cv=3,
        ensemble=False,
    )
    svm_linear = CalibratedClassifierCV(
        SVC(
            kernel="linear",
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        method="sigmoid",
        cv=3,
        ensemble=False,
    )
    return {
        "Logistic": LogisticRegression(
            max_iter=2_000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "SVM-RBF": svm_rbf,
        "SVM-Linear": svm_linear,
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "DecisionTree": DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_STATE
        ),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=200, learning_rate=0.05, random_state=RANDOM_STATE
        ),
        "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "NaiveBayes": GaussianNB(),
        "NeuralNet": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=1_500,
            early_stopping=True,
            random_state=RANDOM_STATE,
        ),
        "Voting": VotingClassifier(
            estimators=[
                (
                    "lr",
                    LogisticRegression(
                        max_iter=2_000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=250,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
                (
                    "svc",
                    clone(svm_rbf),
                ),
            ],
            voting="soft",
        ),
    }


def run_experiment(
    input_path: Path,
    target_column: str,
    disease_slug: str,
    display_name: str,
    test_size: float = 0.2,
) -> pd.DataFrame:
    """Train, evaluate, plot, and persist a 12-model comparison."""
    configure_plotting()
    ensure_project_dirs()
    frame = pd.read_csv(require_file(input_path, f"processed {display_name} data"))
    require_columns(frame, [target_column], display_name)
    frame = frame.dropna(subset=[target_column]).copy()
    target = pd.to_numeric(frame.pop(target_column), errors="raise").astype(int)
    if set(target.unique()) != {0, 1}:
        raise ValueError(
            f"{display_name} target must contain both binary classes 0 and 1; "
            f"found {sorted(target.unique())}"
        )
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    x_train, x_test, y_train, y_test = train_test_split(
        frame,
        target,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    preprocessor = build_preprocessor(x_train)
    records: list[dict[str, float | str | int]] = []
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for name, estimator in build_models().items():
        pipeline = Pipeline(
            [("preprocess", clone(preprocessor)), ("model", clone(estimator))]
        )
        pipeline.fit(x_train, y_train)
        prediction = pipeline.predict(x_test)
        probability = pipeline.predict_proba(x_test)[:, 1]
        auc_value = roc_auc_score(y_test, probability)
        false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probability)
        roc_curves[name] = (false_positive_rate, true_positive_rate, auc_value)
        records.append(
            {
                "disease": display_name,
                "model": name,
                "roc_auc": auc_value,
                "accuracy": accuracy_score(y_test, prediction),
                "balanced_accuracy": balanced_accuracy_score(y_test, prediction),
                "precision": precision_score(y_test, prediction, zero_division=0),
                "recall_sensitivity": recall_score(y_test, prediction, zero_division=0),
                "specificity": specificity_score(y_test, prediction),
                "f1": f1_score(y_test, prediction, zero_division=0),
                "test_samples": len(y_test),
            }
        )
        print(f"{display_name:24s} | {name:16s} | AUC={auc_value:.4f}")

    metrics = pd.DataFrame.from_records(records).sort_values("roc_auc", ascending=False)
    metrics_path = METRICS_DIR / f"model_comparison_{disease_slug}.csv"
    metrics.to_csv(metrics_path, index=False)

    figure, axis = plt.subplots(figsize=(10, 7))
    for index, (name, (false_positive_rate, true_positive_rate, auc_value)) in enumerate(
        roc_curves.items()
    ):
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{name} (AUC={auc_value:.3f})",
            linewidth=1.8,
            color=SOFT_PALETTE[index % len(SOFT_PALETTE)],
        )
    axis.plot([0, 1], [0, 1], "--", color="#555555", linewidth=1)
    axis.set_xlabel("False positive rate (1 - specificity)")
    axis.set_ylabel("True positive rate (sensitivity)")
    axis.set_title(f"{display_name}: ROC comparison on held-out test data")
    axis.legend(loc="lower right", ncol=2)
    figure_path = save_figure(f"{disease_slug}_roc_comparison.png", figure)
    print(f"Saved {metrics_path}")
    print(f"Saved {figure_path}")
    return metrics
