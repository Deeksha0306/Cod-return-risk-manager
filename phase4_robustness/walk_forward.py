import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
from data_prep import build_preprocessor, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, MODELING_PATH
from sklearn.pipeline import Pipeline

N_CHUNKS = 5
FROZEN_C = 0.1  # matches the Phase 2 selected model exactly — not re-tuned per fold


def make_frozen_pipeline():
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("clf", LogisticRegression(C=FROZEN_C, max_iter=2000, random_state=42)),
    ])


def run(verbose=True):
    df = pd.read_csv(MODELING_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    chunk_size = n // N_CHUNKS
    chunk_bounds = [i * chunk_size for i in range(N_CHUNKS)] + [n]

    feature_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    fold_results = []

    for k in range(1, N_CHUNKS):
        train_df = df.iloc[:chunk_bounds[k]]
        eval_df = df.iloc[chunk_bounds[k]:chunk_bounds[k + 1]]

        X_train, y_train = train_df[feature_cols], train_df[TARGET]
        X_eval, y_eval = eval_df[feature_cols], eval_df[TARGET]

        pipe = make_frozen_pipeline()
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_eval)[:, 1]

        result = {
            "fold": k,
            "train_rows": len(train_df),
            "eval_rows": len(eval_df),
            "train_period": f"{train_df['timestamp'].min().date()} to {train_df['timestamp'].max().date()}",
            "eval_period": f"{eval_df['timestamp'].min().date()} to {eval_df['timestamp'].max().date()}",
            "eval_rto_rate": float(y_eval.mean()),
            "roc_auc": float(roc_auc_score(y_eval, prob)),
            "pr_auc": float(average_precision_score(y_eval, prob)),
            "brier": float(brier_score_loss(y_eval, prob)),
            "log_loss": float(log_loss(y_eval, prob)),
        }
        fold_results.append(result)
        if verbose:
            print(f"Fold {k}: train={result['train_rows']:5d} eval={result['eval_rows']:5d} "
                  f"({result['eval_period']})  ROC-AUC={result['roc_auc']:.4f}  "
                  f"PR-AUC={result['pr_auc']:.4f}  Brier={result['brier']:.4f}")

    roc_aucs = [r["roc_auc"] for r in fold_results]
    stability = {
        "roc_auc_mean": float(np.mean(roc_aucs)),
        "roc_auc_std": float(np.std(roc_aucs)),
        "roc_auc_min": float(np.min(roc_aucs)),
        "roc_auc_max": float(np.max(roc_aucs)),
        "roc_auc_range": float(np.max(roc_aucs) - np.min(roc_aucs)),
    }
    if verbose:
        print(f"\nStability across {len(fold_results)} folds: "
              f"ROC-AUC mean={stability['roc_auc_mean']:.4f}, std={stability['roc_auc_std']:.4f}, "
              f"range=[{stability['roc_auc_min']:.4f}, {stability['roc_auc_max']:.4f}]")

    return {"fold_results": fold_results, "stability": stability}


if __name__ == "__main__":
    run()