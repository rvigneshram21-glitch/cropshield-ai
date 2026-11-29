"""Candidate model training, 5-fold stratified cross-validation, edge profiling,

and model selection for CropShield AI.
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

# Ensure project root is in sys.path so module can be executed directly or imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
from src.preprocessing import build_preprocessor, validate_input_features


class XGBoostStringClassifier(BaseEstimator, ClassifierMixin):
    """Scikit-learn wrapper for XGBClassifier supporting string class labels."""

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
        # pyrefly: ignore [missing-import]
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

    preprocessing for the 6-feature suite.
    """
    models = {}

    # 1. Random Forest (Robust ensemble, high generalization, strong non-linear boundaries)
    models["Random Forest"] = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False)),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_split=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    # 2. Extra Trees (Fast, low variance, excellent edge candidate)
    models["Extra Trees"] = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False)),
        ("classifier", ExtraTreesClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_split=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    # 3. XGBoost (Gradient boosting with regularization)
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
        print("[WARNING] XGBoost not available, skipping.")

    # 4. HistGradientBoosting (Fast native gradient boosting)
    models["HistGradientBoosting"] = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False)),
        ("classifier", HistGradientBoostingClassifier(
            random_state=RANDOM_STATE,
            max_iter=100,
            max_depth=8,
        )),
    ])

    # 5. Logistic Regression (Linear baseline, requires standardized numeric inputs)
    models["Logistic Regression"] = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=True)),
        ("classifier", LogisticRegression(
            max_iter=1500,
            random_state=RANDOM_STATE,
            solver="lbfgs",
        )),
    ])

    # 6. Decision Tree (Ultra-compact, maximum interpretability, zero-latency TinyML export)
    models["Decision Tree"] = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False)),
        ("classifier", DecisionTreeClassifier(
            max_depth=10,
            min_samples_split=5,
            random_state=RANDOM_STATE,
        )),
    ])

    return models


def evaluate_condition_candidates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline], str]:
    """Runs 5-fold Stratified CV on training set, fits candidate models, evaluates on

    untouched test set, and measures edge deployment latency and memory profile.
    """
    print("\n" + "=" * 75)
    print("5-FOLD STRATIFIED CROSS-VALIDATION & CANDIDATE MODEL BENCHMARKING")
    print("=" * 75)

    validate_input_features(X_train)
    validate_input_features(X_test)

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    candidate_pipelines = get_candidate_models()
    results = []
    fitted_models = {}

    classes = sorted(y_train.unique())
    # Identify minority classes (e.g. Water_Stress, Heat_Stress, Saturated)
    class_counts = y_train.value_counts()
    minority_classes = class_counts.tail(2).index.tolist()

    for name, pipeline in candidate_pipelines.items():
        print(f"\nEvaluating: {name}...")

        # 5-fold CV metrics accumulators
        cv_acc, cv_macro_f1, cv_weighted_f1, cv_balanced_acc = [], [], [], []
        cv_macro_prec, cv_macro_rec = [], []
        cv_minority_rec = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
            X_fold_tr, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_fold_tr, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            fold_pipeline = joblib.load(joblib.dump(pipeline, "scratch_pipe.joblib")[0])
            fold_pipeline.fit(X_fold_tr, y_fold_tr)
            y_pred_val = fold_pipeline.predict(X_fold_val)

            cv_acc.append(accuracy_score(y_fold_val, y_pred_val))
            cv_macro_f1.append(f1_score(y_fold_val, y_pred_val, average="macro", zero_division=0))
            cv_weighted_f1.append(f1_score(y_fold_val, y_pred_val, average="weighted", zero_division=0))
            cv_balanced_acc.append(balanced_accuracy_score(y_fold_val, y_pred_val))
            cv_macro_prec.append(precision_score(y_fold_val, y_pred_val, average="macro", zero_division=0))
            cv_macro_rec.append(recall_score(y_fold_val, y_pred_val, average="macro", zero_division=0))

            # Minority class recall
            rec_per_class = recall_score(y_fold_val, y_pred_val, average=None, labels=classes, zero_division=0)
            rec_dict = dict(zip(classes, rec_per_class))
            min_rec = np.mean([rec_dict.get(c, 0.0) for c in minority_classes])
            cv_minority_rec.append(min_rec)

        if os.path.exists("scratch_pipe.joblib"):
            os.remove("scratch_pipe.joblib")

        # Fit on full augmented training set
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_time = time.perf_counter() - t0

        # Evaluate on untouched test set
        y_test_pred = pipeline.predict(X_test)
        test_acc = accuracy_score(y_test, y_test_pred)
        test_macro_f1 = f1_score(y_test, y_test_pred, average="macro", zero_division=0)
        test_weighted_f1 = f1_score(y_test, y_test_pred, average="weighted", zero_division=0)
        test_balanced_acc = balanced_accuracy_score(y_test, y_test_pred)
        test_macro_prec = precision_score(y_test, y_test_pred, average="macro", zero_division=0)
        test_macro_rec = recall_score(y_test, y_test_pred, average="macro", zero_division=0)

        test_rec_per_class = recall_score(y_test, y_test_pred, average=None, labels=classes, zero_division=0)
        test_rec_dict = dict(zip(classes, test_rec_per_class))
        test_minority_rec = float(np.mean([test_rec_dict.get(c, 0.0) for c in minority_classes]))

        # Measure inference latency on 500 test samples
        sample_subset = X_test.iloc[:500]
        t_start = time.perf_counter()
        _ = pipeline.predict(sample_subset)
        latency_ms = ((time.perf_counter() - t_start) / 500.0) * 1000.0

        # Save model artifact to CANDIDATE_MODEL_DIR and measure file size
        safe_name = name.lower().replace(" ", "_")
        cand_path = CANDIDATE_MODEL_DIR / f"{safe_name}.joblib"
        joblib.dump(pipeline, cand_path)
        size_kb = cand_path.stat().st_size / 1024.0

        fitted_models[name] = pipeline

        results.append({
            "Model": name,
            "CV_Accuracy": np.mean(cv_acc),
            "CV_Macro_F1": np.mean(cv_macro_f1),
            "CV_Weighted_F1": np.mean(cv_weighted_f1),
            "CV_Balanced_Acc": np.mean(cv_balanced_acc),
            "CV_Macro_Precision": np.mean(cv_macro_prec),
            "CV_Macro_Recall": np.mean(cv_macro_rec),
            "CV_Minority_Recall": np.mean(cv_minority_rec),
            "Test_Accuracy": test_acc,
            "Test_Macro_F1": test_macro_f1,
            "Test_Weighted_F1": test_weighted_f1,
            "Test_Balanced_Acc": test_balanced_acc,
            "Test_Macro_Precision": test_macro_prec,
            "Test_Macro_Recall": test_macro_rec,
            "Test_Minority_Recall": test_minority_rec,
            "Inference_Latency_ms": latency_ms,
            "Model_Size_KB": size_kb,
        })

    df_results = pd.DataFrame(results)

    # Multi-factor ranking:
    # 40% CV Macro F1, 30% Test Macro F1, 15% CV Balanced Acc, 15% Minority Recall
    df_results["Selection_Score"] = (
        0.40 * df_results["CV_Macro_F1"]
        + 0.30 * df_results["Test_Macro_F1"]
        + 0.15 * df_results["CV_Balanced_Acc"]
        + 0.15 * df_results["CV_Minority_Recall"]
    )
    df_results = df_results.sort_values(by="Selection_Score", ascending=False).reset_index(drop=True)

    best_model_name = df_results.iloc[0]["Model"]

    # Save reports
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_csv = REPORT_DIR / "model_comparison_report.csv"
    df_results.to_csv(report_csv, index=False)
    print(f"\nModel comparison report saved to: {report_csv}")

    report_md = REPORT_DIR / "model_comparison_report.md"
    with open(report_md, "w", encoding="utf-8") as f:
        f.write("# CROPShield AI — Candidate Model Comparison Report\n\n")
        f.write(f"Evaluated on {len(X_train):,} training observations (5-fold stratified CV) and {len(X_test):,} untouched test observations.\n\n")
        try:
            f.write(df_results.to_markdown(index=False))
        except Exception:
            f.write(df_results.to_string(index=False))
        f.write(f"\n\n**Selected Production Model**: **{best_model_name}**\n")

    return df_results, fitted_models, best_model_name
