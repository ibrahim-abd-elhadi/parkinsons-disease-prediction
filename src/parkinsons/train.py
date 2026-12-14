"""Train, compare and persist Parkinson's diagnosis models.

Usage:
    python -m parkinsons.train            # from the src/ directory, or
    python src/parkinsons/train.py

Writes models/model.joblib, models/metrics.json and figures in reports/figures/.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay, accuracy_score,
    average_precision_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parkinsons.data import ASSESSMENT_SCORES, FEATURES, ROOT, load_dataset  # noqa: E402

SEED = 42
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
SCORING = ["roc_auc", "average_precision", "accuracy", "f1", "recall"]


def candidate_models() -> dict:
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random Forest": RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1),
        "LightGBM": LGBMClassifier(random_state=SEED, verbose=-1),
    }


def compare_models(X: pd.DataFrame, y: pd.Series, cv) -> pd.DataFrame:
    rows = []
    for name, model in candidate_models().items():
        scores = cross_validate(model, X, y, cv=cv, scoring=SCORING, n_jobs=-1)
        row = {"model": name}
        for metric in SCORING:
            vals = scores[f"test_{metric}"]
            row[metric] = vals.mean()
            row[f"{metric}_std"] = vals.std()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)


def tune_xgboost(X: pd.DataFrame, y: pd.Series, cv) -> XGBClassifier:
    search = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1),
        param_distributions={
            "n_estimators": [200, 300, 500, 800],
            "max_depth": [2, 3, 4, 5, 6],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "subsample": [0.6, 0.8, 1.0],
            "colsample_bytree": [0.5, 0.6, 0.8, 1.0],
            "min_child_weight": [1, 3, 5],
            "gamma": [0, 0.1, 0.3],
            "reg_lambda": [1, 2, 5],
        },
        n_iter=40, scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=-1,
    )
    search.fit(X, y)
    print(f"Best CV ROC-AUC: {search.best_score_:.4f}\nBest params: {search.best_params_}")
    return search.best_estimator_


def best_f1_threshold(y_true, proba) -> float:
    thresholds = np.linspace(0.1, 0.9, 81)
    f1s = [f1_score(y_true, proba >= t) for t in thresholds]
    return float(thresholds[int(np.argmax(f1s))])


def holdout_metrics(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": round(threshold, 3),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
    }


def save_figures(model, X_test, y_test, proba, threshold, comparison: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    RocCurveDisplay.from_predictions(y_test, proba, ax=axes[0], name="Tuned XGBoost")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("ROC curve (hold-out)")
    PrecisionRecallDisplay.from_predictions(y_test, proba, ax=axes[1], name="Tuned XGBoost")
    axes[1].set_title("Precision-recall (hold-out)")
    ConfusionMatrixDisplay.from_predictions(
        y_test, (proba >= threshold).astype(int), ax=axes[2], cmap="Blues",
        display_labels=["No PD", "PD"], colorbar=False,
    )
    axes[2].set_title(f"Confusion matrix (threshold {threshold:.2f})")
    axes[2].grid(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "evaluation.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    c = comparison.sort_values("roc_auc")
    ax.barh(c["model"], c["roc_auc"], xerr=c["roc_auc_std"], color="#4C72B0", capsize=4)
    ax.set_xlim(0.75, 1.0)
    ax.set_xlabel("ROC-AUC (5-fold stratified CV, mean ± sd)")
    ax.set_title("Model comparison")
    for i, v in enumerate(c["roc_auc"]):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    import shap

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)
    plt.figure()
    shap.plots.beeswarm(shap_values, max_display=15, show=False)
    plt.title("What drives the prediction (SHAP, hold-out set)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close("all")


def main() -> None:
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print("== 5-fold CV comparison on the training split")
    comparison = compare_models(X_train, y_train, cv)
    print(comparison[["model"] + SCORING].round(4).to_string(index=False))

    print("\n== Tuning XGBoost")
    model = tune_xgboost(X_train, y_train, cv)

    # Pick the decision threshold on out-of-fold training predictions, never on the test set.
    oof = np.zeros(len(y_train))
    for tr, va in cv.split(X_train, y_train):
        m = clone(model).fit(X_train.iloc[tr], y_train.iloc[tr])
        oof[va] = m.predict_proba(X_train.iloc[va])[:, 1]
    threshold = best_f1_threshold(y_train, oof)

    proba = model.predict_proba(X_test)[:, 1]
    holdout = holdout_metrics(y_test, proba, threshold)
    print("\n== Hold-out test set (20%, untouched until now)")
    print(json.dumps({k: round(v, 4) for k, v in holdout.items()}, indent=2))

    # Ablation: how good is a screening model without the clinician-scored assessments?
    screening_cols = [c for c in FEATURES if c not in ASSESSMENT_SCORES]
    screening = clone(model).fit(X_train[screening_cols], y_train)
    screening_auc = roc_auc_score(y_test, screening.predict_proba(X_test[screening_cols])[:, 1])
    print(f"\nScreening model (no UPDRS/MoCA/FunctionalAssessment) hold-out ROC-AUC: {screening_auc:.4f}")

    # Refit on all data for the shipped model.
    final = clone(model).fit(X, y)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": final, "features": FEATURES, "threshold": threshold}, MODELS_DIR / "model.joblib")

    metrics = {
        "cv_comparison": comparison.round(4).to_dict(orient="records"),
        "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in model.get_params().items()
                        if k in ["n_estimators", "max_depth", "learning_rate", "subsample",
                                 "colsample_bytree", "min_child_weight", "gamma", "reg_lambda"]},
        "holdout": {k: round(v, 4) for k, v in holdout.items()},
        "screening_model_holdout_roc_auc": round(screening_auc, 4),
        "n_train": len(y_train), "n_test": len(y_test),
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    save_figures(model, X_test, y_test, proba, threshold, comparison)
    print(f"\nSaved model, metrics and figures under {ROOT}")


if __name__ == "__main__":
    main()
