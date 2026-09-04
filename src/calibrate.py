import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss, roc_curve, precision_recall_curve

sys.path.insert(0, os.path.dirname(__file__))
from train_models import run as run_training

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")


def evaluate(y_true, y_prob):
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
    }


def run(verbose=True):
    os.makedirs(FIG_DIR, exist_ok=True)
    train_out = run_training(verbose=verbose)
    d = train_out["data"]
    uncalibrated_pipeline = train_out["selected_pipeline"]  # already fit on X_train/y_train

    X_val, y_val = d["X_val"], d["y_val"]
    X_test, y_test = d["X_test"], d["y_test"]

    # ---- Uncalibrated metrics (for before/after comparison) ----
    val_prob_raw = uncalibrated_pipeline.predict_proba(X_val)[:, 1]
    test_prob_raw = uncalibrated_pipeline.predict_proba(X_test)[:, 1]
    uncal_val_metrics = evaluate(y_val, val_prob_raw)
    uncal_test_metrics = evaluate(y_test, test_prob_raw)

    # ---- Platt scaling: fit calibrator on validation set only ----
    calibrated = CalibratedClassifierCV(estimator=FrozenEstimator(uncalibrated_pipeline), method="sigmoid")
    calibrated.fit(X_val, y_val)

    val_prob_cal = calibrated.predict_proba(X_val)[:, 1]
    test_prob_cal = calibrated.predict_proba(X_test)[:, 1]
    cal_val_metrics = evaluate(y_val, val_prob_cal)
    cal_test_metrics = evaluate(y_test, test_prob_cal)

    if verbose:
        print("\n--- Uncalibrated ---")
        print(f"  Validation: {uncal_val_metrics}")
        print(f"  Test:       {uncal_test_metrics}")
        print("--- Calibrated (Platt / sigmoid, fit on validation) ---")
        print(f"  Validation: {cal_val_metrics}  (in-sample for calibrator — expect optimistic Brier)")
        print(f"  Test:       {cal_test_metrics}  (true held-out calibration quality)")

    # ---- Reliability diagrams (before/after), on TEST set (the honest one) ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, prob, title in [
        (axes[0], test_prob_raw, "Uncalibrated (test set)"),
        (axes[1], test_prob_cal, "Platt-calibrated (test set)"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=10, strategy="quantile")
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        ax.plot(mean_pred, frac_pos, marker="o", label="Model")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed RTO rate")
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "08_calibration_curves_before_after.png"), dpi=110)
    plt.close(fig)

    # ---- ROC + PR curves on test set (final model) ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fpr, tpr, _ = roc_curve(y_test, test_prob_cal)
    axes[0].plot(fpr, tpr, label=f"ROC-AUC={cal_test_metrics['roc_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC curve (test set, final calibrated model)")
    axes[0].legend()

    prec, rec, _ = precision_recall_curve(y_test, test_prob_cal)
    axes[1].plot(rec, prec, label=f"PR-AUC={cal_test_metrics['pr_auc']:.3f}")
    axes[1].axhline(y_test.mean(), color="gray", linestyle="--", label=f"Base rate={y_test.mean():.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall curve (test set, final calibrated model)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "07_roc_pr_curves.png"), dpi=110)
    plt.close(fig)

    # ---- Model comparison bar chart (validation, all candidates) ----
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"{r['model_family']}\n{r['config']}" for r in train_out["all_results"]]
    roc_vals = [r["roc_auc"] for r in train_out["all_results"]]
    colors = ["seagreen" if lbl == train_out["selected_key"].replace(" (", "\n").replace(")", "") else "steelblue"
              for lbl in labels]
    ax.bar(range(len(labels)), roc_vals, color="steelblue")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Validation ROC-AUC")
    ax.set_ylim(0.6, 0.75)
    ax.set_title("Model comparison — validation ROC-AUC (selected model in bold text)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "09_model_comparison_val_metrics.png"), dpi=110)
    plt.close(fig)

    return {
        "train_out": train_out,
        "uncal_val_metrics": uncal_val_metrics,
        "uncal_test_metrics": uncal_test_metrics,
        "cal_val_metrics": cal_val_metrics,
        "cal_test_metrics": cal_test_metrics,
        "calibrated_model": calibrated,
        "uncalibrated_pipeline": uncalibrated_pipeline,
    }


if __name__ == "__main__":
    run()