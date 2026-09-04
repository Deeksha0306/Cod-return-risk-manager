import os
import sys
import json
import numpy as np

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from drift_metrics import psi_numeric, psi_categorical, ks_test_numeric, psi_severity
from data_prep import CATEGORICAL_FEATURES, NUMERIC_FEATURES

PSI_MODERATE_THRESHOLD = 0.10
PSI_SIGNIFICANT_THRESHOLD = 0.25
KS_PVALUE_ALERT_THRESHOLD = 0.01
ROC_AUC_DROP_ALERT = 0.03
BRIER_INCREASE_ALERT = 0.02

# These features are CUMULATIVE point-in-time counters (matured-order counts).
# By construction they grow monotonically over the lifetime of the system —
# a later chronological window will ALWAYS show a higher mean than an earlier
# one, completely independent of any real data quality or concept drift.
# Verified directly (not assumed): pincode_matured_orders_count mean goes
# 15.1 (train) -> 46.7 (test), customer_matured_orders_count 1.57 -> 4.95 —
# ~3x growth in both, exactly consistent with "test is simply later in time
# and every pincode/customer has accumulated more history since." Naive PSI
# alerting on raw cumulative counters would fire on every single monitoring
# run of a live system forever, which teaches operators to ignore alerts —
# exactly the failure mode a monitoring system must not create. These are
# still computed and reported for visibility, but excluded from severity
# escalation; a production system should instead monitor a normalized
# version (e.g. growth RATE vs its own recent trend), which this module
# does not attempt to implement.
MONOTONIC_CUMULATIVE_FEATURES = {"pincode_matured_orders_count", "customer_matured_orders_count"}


def check_feature_drift(X_reference, X_current):
    results = []
    for feat in NUMERIC_FEATURES:
        ref = X_reference[feat].values
        cur = X_current[feat].values
        psi_result = psi_numeric(ref, cur)
        ks_result = ks_test_numeric(ref, cur)
        results.append({
            "feature": feat, "type": "numeric",
            "psi": round(psi_result["psi"], 4), "psi_severity": psi_severity(psi_result["psi"]),
            "ks_statistic": round(ks_result["ks_statistic"], 4), "ks_p_value": ks_result["p_value"],
            "ks_significant": ks_result["p_value"] < KS_PVALUE_ALERT_THRESHOLD,
            "excluded_from_alerting": feat in MONOTONIC_CUMULATIVE_FEATURES,
        })
    for feat in CATEGORICAL_FEATURES:
        ref = X_reference[feat].values
        cur = X_current[feat].values
        psi_result = psi_categorical(ref, cur)
        results.append({
            "feature": feat, "type": "categorical",
            "psi": round(psi_result["psi"], 4), "psi_severity": psi_severity(psi_result["psi"]),
            "ks_statistic": None, "ks_p_value": None, "ks_significant": None,
            "excluded_from_alerting": feat in MONOTONIC_CUMULATIVE_FEATURES,
        })
    return sorted(results, key=lambda r: -r["psi"])


def check_prediction_drift(p_reference, p_current):
    psi_result = psi_numeric(p_reference, p_current)
    ks_result = ks_test_numeric(p_reference, p_current)
    return {
        "psi": round(psi_result["psi"], 4), "psi_severity": psi_severity(psi_result["psi"]),
        "ks_statistic": round(ks_result["ks_statistic"], 4), "ks_p_value": ks_result["p_value"],
        "ks_significant": ks_result["p_value"] < KS_PVALUE_ALERT_THRESHOLD,
        "reference_mean": float(np.mean(p_reference)), "current_mean": float(np.mean(p_current)),
    }


def check_performance_drift(model_card_path, model_freeze_path):
    model_card = json.load(open(model_card_path))
    model_freeze = json.load(open(model_freeze_path))

    wf = model_freeze["walk_forward_stability"]
    cal_val = model_card["final_metrics"]["calibrated"]["validation"]
    cal_test = model_card["final_metrics"]["calibrated"]["test"]

    roc_auc_drop = wf["roc_auc_max"] - cal_test["roc_auc"]
    brier_increase = cal_test["brier"] - cal_val["brier"]

    return {
        "walk_forward_mean_roc_auc": wf["roc_auc_mean"],
        "walk_forward_std_roc_auc": wf["roc_auc_std"],
        "test_roc_auc": cal_test["roc_auc"],
        "test_brier": cal_test["brier"],
        "validation_brier": cal_val["brier"],
        "roc_auc_drop_vs_walkforward_max": round(roc_auc_drop, 4),
        "roc_auc_alert": roc_auc_drop > ROC_AUC_DROP_ALERT,
        "brier_increase_vs_validation": round(brier_increase, 4),
        "brier_alert": brier_increase > BRIER_INCREASE_ALERT,
    }


def run_full_check(X_reference, X_current, p_reference, p_current, model_card_path, model_freeze_path):
    feature_drift = check_feature_drift(X_reference, X_current)
    prediction_drift = check_prediction_drift(p_reference, p_current)
    performance_drift = check_performance_drift(model_card_path, model_freeze_path)

    alerts = []
    for f in feature_drift:
        if f["feature"] in MONOTONIC_CUMULATIVE_FEATURES:
            continue  # reported below, not escalated — see MONOTONIC_CUMULATIVE_FEATURES docstring
        if f["psi_severity"] == "SIGNIFICANT":
            alerts.append({"severity": "HIGH", "check": f"feature_drift:{f['feature']}",
                            "detail": f"PSI={f['psi']:.4f} (SIGNIFICANT, >{PSI_SIGNIFICANT_THRESHOLD})"})
        elif f["psi_severity"] == "MODERATE":
            alerts.append({"severity": "MEDIUM", "check": f"feature_drift:{f['feature']}",
                            "detail": f"PSI={f['psi']:.4f} (MODERATE, {PSI_MODERATE_THRESHOLD}-{PSI_SIGNIFICANT_THRESHOLD})"})

    if prediction_drift["psi_severity"] != "NONE":
        sev = "HIGH" if prediction_drift["psi_severity"] == "SIGNIFICANT" else "MEDIUM"
        alerts.append({"severity": sev, "check": "prediction_drift",
                        "detail": f"Prediction PSI={prediction_drift['psi']:.4f} "
                                  f"({prediction_drift['psi_severity']}), mean shifted "
                                  f"{prediction_drift['reference_mean']:.3f}\u2192{prediction_drift['current_mean']:.3f}"})

    if performance_drift["roc_auc_alert"]:
        alerts.append({"severity": "HIGH", "check": "performance_drift_roc_auc",
                        "detail": f"ROC-AUC dropped {performance_drift['roc_auc_drop_vs_walkforward_max']:.4f} "
                                  f"vs walk-forward best"})
    if performance_drift["brier_alert"]:
        alerts.append({"severity": "HIGH", "check": "performance_drift_brier",
                        "detail": f"Brier score increased {performance_drift['brier_increase_vs_validation']:.4f} "
                                  f"vs validation"})

    n_high = sum(1 for a in alerts if a["severity"] == "HIGH")
    n_medium = sum(1 for a in alerts if a["severity"] == "MEDIUM")
    if n_high > 0:
        recommendation = "INVESTIGATE / CONSIDER RETRAINING: HIGH severity drift or performance degradation detected."
    elif n_medium > 0:
        recommendation = "MONITOR CLOSELY: moderate drift detected, not yet severe enough to retrain."
    else:
        recommendation = "NO ACTION NEEDED: all drift and performance checks within stated tolerances."

    return {
        "feature_drift": feature_drift,
        "prediction_drift": prediction_drift,
        "performance_drift": performance_drift,
        "alerts": alerts,
        "n_high_severity": n_high,
        "n_medium_severity": n_medium,
        "recommendation": recommendation,
    }


if __name__ == "__main__":
    import joblib
    from data_prep import load_and_split

    d = load_and_split()
    model = joblib.load(os.path.join(REPO_ROOT, "models", "final_model.joblib"))
    p_train = model.predict_proba(d["X_train"])[:, 1]
    p_test = model.predict_proba(d["X_test"])[:, 1]

    result = run_full_check(
        d["X_train"], d["X_test"], p_train, p_test,
        os.path.join(REPO_ROOT, "models", "model_card.json"),
        os.path.join(REPO_ROOT, "models", "model_freeze.json"),
    )
    print(json.dumps(result, indent=2, default=str))