"""Candidate model training, 5-fold cross-validation, edge profiling, and strategy comparison."""

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CANDIDATE_MODEL_DIR,
    CV_FOLDS,
    RANDOM_STATE,
    REPORT_DIR,
)
from src.decision_engine import decide_pump_action
from src.evaluate import format_classification_metrics, plot_confusion_matrix
from src.preprocessing import build_preprocessor, validate_input_features


class XGBoostStringClassifier(BaseEstimator, ClassifierMixin):
    """Drop-in scikit-learn wrapper for XGBClassifier that supports string target

    labels seamlessly and exposes standard classifier properties.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        random_state: int = RANDOM_STATE,
        n_jobs: int = -1,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.classifier_ = None
        self.label_encoder_ = None
        self.classes_ = None

    def fit(self, X, y):
        from xgboost import XGBClassifier
        self.label_encoder_ = LabelEncoder()
        y_enc = self.label_encoder_.fit_transform(y)
        self.classes_ = self.label_encoder_.classes_

        self.classifier_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            eval_metric="mlogloss",
            n_jobs=self.n_jobs,
        )
        self.classifier_.fit(X, y_enc)
        return self

    def predict(self, X):
        y_pred = self.classifier_.predict(X)
        return self.label_encoder_.inverse_transform(y_pred)

    def predict_proba(self, X):
        return self.classifier_.predict_proba(X)

    @property
    def feature_importances_(self):
        if self.classifier_ is not None and hasattr(self.classifier_, "feature_importances_"):
            return self.classifier_.feature_importances_
        return None


def get_candidate_models() -> Dict[str, Pipeline]:
    """Instantiates candidate models inside scikit-learn Pipelines with appropriate

    preprocessing.
    """
    models = {}

    # 1. Logistic Regression (requires scaled numerical features)
    models["Logistic Regression"] = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=True)),
        ("classifier", LogisticRegression(max_iter=1500, random_state=RANDOM_STATE)),
    ])

    # 2. Decision Tree
    models["Decision Tree"] = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False)),
        ("classifier", DecisionTreeClassifier(max_depth=12, random_state=RANDOM_STATE)),
    ])

    # 3. Random Forest
    models["Random Forest"] = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False)),
        ("classifier", RandomForestClassifier(n_estimators=100, max_depth=14, random_state=RANDOM_STATE, n_jobs=-1)),
    ])

    # 4. Extra Trees
    models["Extra Trees"] = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False)),
        ("classifier", ExtraTreesClassifier(n_estimators=100, max_depth=14, random_state=RANDOM_STATE, n_jobs=-1)),
    ])

    # 5. HistGradientBoosting
    models["HistGradientBoosting"] = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False)),
        ("classifier", HistGradientBoostingClassifier(random_state=RANDOM_STATE, max_iter=100)),
    ])

    # 6. XGBoost
    try:
        import xgboost
        models["XGBoost"] = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("classifier", XGBoostStringClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ])
    except ImportError:
        print("[WARNING] XGBoost not available in environment.")

    return models


def evaluate_condition_candidates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline], str]:
    """Runs 5-fold Stratified CV on training set, fits on train set, evaluates on

    untouched test set, and measures edge deployment profile (inference time, model
    size).
    """
    validate_input_features(X_train)
    validate_input_features(X_test)

    CANDIDATE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    candidates = get_candidate_models()
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    results = []
    fitted_candidates = {}

    print("\n" + "=" * 75)
    print(f"EVALUATING {len(candidates)} CANDIDATE MODELS ({CV_FOLDS}-FOLD STRATIFIED CV + TEST)")
    print("=" * 75)

    for name, pipeline in candidates.items():
        print(f"\nEvaluating: {name} ...")

        # 5-fold CV on X_train, y_train
        fold_accuracies = []
        fold_macro_f1s = []
        fold_weighted_f1s = []
        fold_bal_accuracies = []
        fold_recalls = []

        for train_idx, val_idx in skf.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            pipeline.fit(X_tr, y_tr)
            y_val_pred = pipeline.predict(X_val)

            fold_accuracies.append(accuracy_score(y_val, y_val_pred))
            fold_macro_f1s.append(f1_score(y_val, y_val_pred, average="macro", zero_division=0))
            fold_weighted_f1s.append(f1_score(y_val, y_val_pred, average="weighted", zero_division=0))
            fold_bal_accuracies.append(balanced_accuracy_score(y_val, y_val_pred))
            fold_recalls.append(recall_score(y_val, y_val_pred, average="macro", zero_division=0))

        # Train on full X_train
        pipeline.fit(X_train, y_train)
        fitted_candidates[name] = pipeline

        # Save candidate model artifact
        safe_name = name.lower().replace(" ", "_")
        candidate_path = CANDIDATE_MODEL_DIR / f"{safe_name}.joblib"
        joblib.dump(pipeline, candidate_path)
        model_size_kb = os.path.getsize(candidate_path) / 1024.0

        # Benchmark inference time on test set (ms per sample)
        start_t = time.perf_counter()
        y_test_pred = pipeline.predict(X_test)
        elapsed_t = time.perf_counter() - start_t
        inference_time_ms = (elapsed_t / len(X_test)) * 1000.0

        # Test set evaluation
        test_acc = accuracy_score(y_test, y_test_pred)
        test_macro_f1 = f1_score(y_test, y_test_pred, average="macro", zero_division=0)
        test_bal_acc = balanced_accuracy_score(y_test, y_test_pred)

        results.append({
            "Model": name,
            "CV Accuracy Mean": round(np.mean(fold_accuracies) * 100, 2),
            "CV Accuracy Std": round(np.std(fold_accuracies) * 100, 2),
            "CV Macro F1 Mean": round(np.mean(fold_macro_f1s) * 100, 2),
            "CV Macro F1 Std": round(np.std(fold_macro_f1s) * 100, 2),
            "CV Balanced Accuracy": round(np.mean(fold_bal_accuracies) * 100, 2),
            "CV Mean Recall": round(np.mean(fold_recalls) * 100, 2),
            "Test Accuracy": round(test_acc * 100, 2),
            "Test Macro F1": round(test_macro_f1 * 100, 2),
            "Test Balanced Accuracy": round(test_bal_acc * 100, 2),
            "Inference Time (ms/sample)": round(inference_time_ms, 3),
            "Model Size (KB)": round(model_size_kb, 1),
        })

    df_results = pd.DataFrame(results)
    # Save CSV
    csv_path = REPORT_DIR / "model_comparison.csv"
    df_results.to_csv(csv_path, index=False)
    print(f"\nModel comparison saved to: {csv_path}")

    # Select best model: highest CV Macro F1 with tie-breaker Balanced Accuracy and Edge feasibility
    df_sorted = df_results.sort_values(
        by=["CV Macro F1 Mean", "CV Balanced Accuracy", "Test Macro F1"],
        ascending=False,
    ).reset_index(drop=True)

    best_model_name = df_sorted.iloc[0]["Model"]

    return df_results, fitted_candidates, best_model_name


def compare_pump_strategies(
    condition_model: Pipeline,
    X_train: pd.DataFrame,
    y_pump_train: pd.Series,
    X_test: pd.DataFrame,
    y_pump_test: pd.Series,
) -> Tuple[Pipeline, str]:
    """Evaluates Strategy A (Condition Model + Decision Engine with Rain sensor) vs

    Strategy B (Direct ML Pump Classifier).
    """
    validate_input_features(X_train)
    validate_input_features(X_test)

    print("\n" + "=" * 75)
    print("PUMP ACTION: STRATEGY COMPARISON")
    print("=" * 75)

    # ---------------------------------------------------------
    # STRATEGY A: Condition Model -> Decision Engine
    # ---------------------------------------------------------
    cond_pred = condition_model.predict(X_test)

    strat_a_pump_preds = []
    rain_series = X_test["Rain_Detected"].values
    for c, r in zip(cond_pred, rain_series):
        decision = decide_pump_action(c, r)
        strat_a_pump_preds.append(decision["numeric_action"])

    strat_a_acc = accuracy_score(y_pump_test, strat_a_pump_preds) * 100
    strat_a_f1 = f1_score(y_pump_test, strat_a_pump_preds, zero_division=0) * 100
    strat_a_prec = precision_score(y_pump_test, strat_a_pump_preds, zero_division=0) * 100
    strat_a_rec = recall_score(y_pump_test, strat_a_pump_preds, zero_division=0) * 100
    strat_a_bal_acc = balanced_accuracy_score(y_pump_test, strat_a_pump_preds) * 100

    # ---------------------------------------------------------
    # STRATEGY B: Direct ML Pump Classifier
    # ---------------------------------------------------------
    pump_pipeline = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False)),
        ("classifier", RandomForestClassifier(n_estimators=100, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    pump_pipeline.fit(X_train, y_pump_train)
    strat_b_pump_preds = pump_pipeline.predict(X_test)

    strat_b_acc = accuracy_score(y_pump_test, strat_b_pump_preds) * 100
    strat_b_f1 = f1_score(y_pump_test, strat_b_pump_preds, zero_division=0) * 100
    strat_b_prec = precision_score(y_pump_test, strat_b_pump_preds, zero_division=0) * 100
    strat_b_rec = recall_score(y_pump_test, strat_b_pump_preds, zero_division=0) * 100
    strat_b_bal_acc = balanced_accuracy_score(y_pump_test, strat_b_pump_preds) * 100

    lines = [
        "=" * 70,
        "PUMP ACTION STRATEGY BENCHMARK REPORT",
        "=" * 70,
        f"{'Metric':<25} {'Strategy A (Decision Engine)':>20} {'Strategy B (Direct Pump ML)':>22}",
        "-" * 70,
        f"{'Accuracy':<25} {strat_a_acc:>19.2f}% {strat_b_acc:>21.2f}%",
        f"{'Balanced Accuracy':<25} {strat_a_bal_acc:>19.2f}% {strat_b_bal_acc:>21.2f}%",
        f"{'Precision (Pump ON)':<25} {strat_a_prec:>19.2f}% {strat_b_prec:>21.2f}%",
        f"{'Recall (Pump ON)':<25} {strat_a_rec:>19.2f}% {strat_b_rec:>21.2f}%",
        f"{'F1-Score (Pump ON)':<25} {strat_a_f1:>19.2f}% {strat_b_f1:>21.2f}%",
        "-" * 70,
    ]

    if strat_a_f1 >= strat_b_f1:
        best_strategy = "Strategy A (Condition Model -> Agronomic Decision Engine)"
        reason = "Provides superior or equal agronomic consistency with zero risk of contradictory decisions."
    else:
        best_strategy = "Strategy B (Direct ML Pump Classifier)"
        reason = "Direct classifier demonstrates higher empirical F1 on test split."

    lines.append(f"SELECTED STRATEGY: {best_strategy}")
    lines.append(f"RATIONALE        : {reason}")
    lines.append("=" * 70)

    report_text = "\n".join(lines)
    print("\n" + report_text)

    # Save pump report
    pump_report_path = REPORT_DIR / "pump_report.txt"
    with open(pump_report_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")

    return pump_pipeline, best_strategy
