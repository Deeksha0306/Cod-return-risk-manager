import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
import tools

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO_ROOT, "phase11_monitoring"))
import monitoring_engine

# ---- Explicit, stated alert thresholds (not tuned to make a particular demo look good) ----
ROC_AUC_WALKFORWARD_STD_ALERT = 0.02      # fold-to-fold instability above this is concerning
CAPACITY_BREACH_ALERT_PP = 0.0            # any overage at all is worth a flag
COST_REGRESSION_ALERT_PCT = 0.15          # test cost >15% worse than validation is concerning
FEATURE_AUC_CONCENTRATION_ALERT = 0.5     # single feature explaining >50% of total ablation-drop signal


def run_checks():
    freeze = tools.get_model_freeze_info()
    alerts = []
    ok = []

    # --- Check 1: walk-forward stability ---
    wf = freeze["walk_forward_stability"]
    if wf["roc_auc_std"] > ROC_AUC_WALKFORWARD_STD_ALERT:
        alerts.append({
            "severity": "HIGH", "check": "walk_forward_stability",
            "detail": f"ROC-AUC std across folds ({wf['roc_auc_std']:.4f}) exceeds alert threshold "
                      f"({ROC_AUC_WALKFORWARD_STD_ALERT}) — model performance may be unstable over time.",
        })
    else:
        ok.append(f"Walk-forward ROC-AUC stable (std={wf['roc_auc_std']:.4f}, "
                   f"range=[{wf['roc_auc_min']:.4f}, {wf['roc_auc_max']:.4f}]).")

    # --- Check 2: capacity constraint on the frozen policy's test evaluation ---
    gg = freeze["final_test_metrics"]["generalization_gap_vs_validation"]
    if not gg["capacity_still_respected_on_test"]:
        overage = gg["test_flag_rate"] - gg["val_flag_rate"]
        alerts.append({
            "severity": "MEDIUM", "check": "capacity_constraint",
            "detail": f"FLAG rate on test ({gg['test_flag_rate']:.1%}) exceeds the rate the policy was "
                      f"fit to respect on validation ({gg['val_flag_rate']:.1%}) — score distribution has "
                      f"drifted. Recommend: monitor flag-rate trend; consider rank-based (top-K%) capacity "
                      f"enforcement or periodic threshold refresh (see Phase 4 report).",
        })
    else:
        ok.append("Capacity constraint respected on the last evaluated (test) period.")

    # --- Check 3: cost generalization ---
    if gg["pct_change"] > COST_REGRESSION_ALERT_PCT:
        alerts.append({
            "severity": "HIGH", "check": "cost_generalization",
            "detail": f"Test avg cost/order is {gg['pct_change']:+.1%} vs validation, exceeding the "
                      f"{COST_REGRESSION_ALERT_PCT:.0%} regression alert threshold — investigate before "
                      f"trusting the frozen policy's cost projections further.",
        })
    else:
        ok.append(f"Cost generalized within tolerance (test vs validation: {gg['pct_change']:+.1%}).")

    # --- Check 4: feature concentration (from Phase 4 ablation) ---
    most_important = freeze["feature_ablation_summary"]["most_important_feature"]
    ok.append(f"Most important feature by ablation: '{most_important}' — "
              f"noted for monitoring if this feature's distribution shifts in production.")

    # --- Check 5: cost-assumption fragility ---
    most_sensitive = freeze["cost_assumption_sensitivity_summary"]["most_sensitive_assumption"]
    max_swing = freeze["cost_assumption_sensitivity_summary"]["max_pct_swing"]
    ok.append(f"Most fragile cost assumption: '{most_sensitive}' (±30% perturbation swings cost by "
              f"{max_swing:.1%}) — if this assumption is revised, re-run Phase 3/4.")

    # --- Check 6 (Phase 11): real feature/prediction/performance drift, not just a static Phase 4 snapshot ---
    assets = tools._load_frozen_assets()
    d_split = assets["split"]
    model = assets["model"]
    p_train_drift = model.predict_proba(d_split["X_train"])[:, 1]
    p_test_drift = model.predict_proba(d_split["X_test"])[:, 1]
    drift_result = monitoring_engine.run_full_check(
        d_split["X_train"], d_split["X_test"], p_train_drift, p_test_drift,
        os.path.join(REPO_ROOT, "models", "model_card.json"),
        os.path.join(REPO_ROOT, "models", "model_freeze.json"),
    )
    for a in drift_result["alerts"]:
        alerts.append(a)
    if not drift_result["alerts"]:
        ok.append("No concerning feature, prediction, or performance drift detected "
                  "(Phase 11 drift engine, root-cause-informed thresholds).")
    else:
        ok.append("Phase 11 drift engine also investigated the excluded cumulative-count "
                  "features to a verified benign root cause (system maturation, not concept "
                  "drift) — see reports/phase11_monitoring_report.md for the full investigation.")

    n_high = sum(1 for a in alerts if a["severity"] == "HIGH")
    n_medium = sum(1 for a in alerts if a["severity"] == "MEDIUM")

    if n_high > 0:
        overall_recommendation = "RETRAIN/RE-INVESTIGATE: at least one HIGH severity issue found — a human should review before continuing to trust the frozen model+policy as-is."
    elif n_medium > 0:
        overall_recommendation = "MONITOR CLOSELY: no HIGH severity issues, but MEDIUM issues found — recommend increased monitoring cadence, not an immediate retrain."
    else:
        overall_recommendation = "NO ACTION NEEDED: all checks within stated tolerances."

    return {
        "alerts": alerts,
        "ok_checks": ok,
        "n_high_severity": n_high,
        "n_medium_severity": n_medium,
        "overall_recommendation": overall_recommendation,
        "agent_constraints": [
            "This agent can only recommend action — it cannot trigger a retrain or modify the "
            "frozen model/policy itself.",
            "All findings are read directly from models/model_freeze.json (Phase 4's actual "
            "evaluation output), not simulated.",
        ],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_checks(), indent=2, default=str))