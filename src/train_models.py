import os
import sys
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

sys.path.insert(0, os.path.dirname(__file__))
from data_prep import load_and_split, build_preprocessor

RANDOM_STATE = 42


def make_pipeline(estimator):
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("clf", estimator),
    ])


def candidate_configs():
    """Small, explicit, defensible hyperparameter grid per model."""
    configs = []

    for C in [0.1, 1.0]:
        configs.append((
            "LogisticRegression", f"C={C}",
            LogisticRegression(C=C, max_iter=2000, class_weight=None, random_state=RANDOM_STATE),
        ))

    for n_est, max_depth in [(300, 6), (500, 10)]:
        configs.append((
            "RandomForest", f"n_estimators={n_est},max_depth={max_depth}",
            RandomForestClassifier(
                n_estimators=n_est, max_depth=max_depth, min_samples_leaf=20,
                random_state=RANDOM_STATE, n_jobs=-1,
            ),
        ))

    for n_est, max_depth, lr in [(200, 3, 0.1), (300, 4, 0.05)]:
        configs.append((
            "XGBoost", f"n_estimators={n_est},max_depth={max_depth},lr={lr}",
            XGBClassifier(
                n_estimators=n_est, max_depth=max_depth, learning_rate=lr,
                subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                random_state=RANDOM_STATE, n_jobs=-1,
            ),
        ))

    return configs


def evaluate(y_true, y_prob):
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
    }


def run(verbose=True):
    d = load_and_split()
    X_train, y_train = d["X_train"], d["y_train"]
    X_val, y_val = d["X_val"], d["y_val"]

    all_results = []
    fitted_pipelines = {}

    for model_family, config_desc, estimator in candidate_configs():
        pipe = make_pipeline(estimator)
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        metrics = evaluate(y_val, val_prob)
        key = f"{model_family} ({config_desc})"
        fitted_pipelines[key] = pipe
        result = {"model_family": model_family, "config": config_desc, **metrics}
        all_results.append(result)
        if verbose:
            print(f"[{model_family:18s}] {config_desc:35s} "
                  f"ROC-AUC={metrics['roc_auc']:.4f}  PR-AUC={metrics['pr_auc']:.4f}  "
                  f"Brier={metrics['brier']:.4f}  LogLoss={metrics['log_loss']:.4f}")

    # Selection: best validation ROC-AUC, tie-break on PR-AUC
    best = max(all_results, key=lambda r: (r["roc_auc"], r["pr_auc"]))
    best_key = f"{best['model_family']} ({best['config']})"
    best_pipeline = fitted_pipelines[best_key]

    # Also report best-per-family for the comparison table/report
    best_per_family = {}
    for fam in ["LogisticRegression", "RandomForest", "XGBoost"]:
        fam_results = [r for r in all_results if r["model_family"] == fam]
        best_fam = max(fam_results, key=lambda r: (r["roc_auc"], r["pr_auc"]))
        best_per_family[fam] = best_fam

    if verbose:
        print(f"\nSelected model (best validation ROC-AUC): {best_key}")
        print(f"  Validation metrics: {best}")

    return {
        "all_results": all_results,
        "best_per_family": best_per_family,
        "selected_key": best_key,
        "selected_metrics": best,
        "selected_pipeline": best_pipeline,
        "split_info": d["split_info"],
        "data": d,
    }


if __name__ == "__main__":
    run()