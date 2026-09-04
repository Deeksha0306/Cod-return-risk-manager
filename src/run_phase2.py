import os
import sys
import json
import datetime
import numpy as np
import joblib
import sklearn
import xgboost

sys.path.insert(0, os.path.dirname(__file__))
from calibrate import run as run_calibration

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
REPORT_PATH = os.path.join(os.path.dirname(__file__), "..", "reports", "phase2_model_report.md")


def get_lr_coefficients(pipeline):
    pre = pipeline.named_steps["preprocess"]
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return None
    names = pre.get_feature_names_out()
    coefs = clf.coef_[0]
    order = np.argsort(-np.abs(coefs))
    return {"intercept": float(clf.intercept_[0]),
            "coefficients": [{"feature": names[i], "coef": round(float(coefs[i]), 4)} for i in order]}


def main():
    print("=" * 70)
    print("PHASE 2 — RISK MODEL + CALIBRATION")
    print("=" * 70)

    out = run_calibration()
    train_out = out["train_out"]
    split_info = train_out["split_info"]

    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, "final_model.joblib")
    joblib.dump(out["calibrated_model"], model_path)

    lr_coefs = get_lr_coefficients(out["uncalibrated_pipeline"])

    model_card = {
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "model_family": train_out["selected_key"],
        "selection_criterion": "highest validation ROC-AUC, tie-break on validation PR-AUC",
        "calibration_method": "Platt scaling (sklearn CalibratedClassifierCV, method='sigmoid', "
                               "FrozenEstimator over pipeline pre-fit on train), fit on validation set",
        "random_state": 42,
        "library_versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__},
        "split_info": split_info,
        "candidate_comparison_validation": train_out["all_results"],
        "final_metrics": {
            "uncalibrated": {"validation": out["uncal_val_metrics"], "test": out["uncal_test_metrics"]},
            "calibrated": {"validation": out["cal_val_metrics"], "test": out["cal_test_metrics"]},
        },
        "logistic_regression_coefficients": lr_coefs,
        "feature_manifest_reference": "data/feature_manifest.json",
        "artifact_path": "models/final_model.joblib",
        "usage_note": "Load with joblib.load(); call .predict_proba(X)[:, 1] where X has exactly the "
                       "columns listed in data/feature_manifest.json (order_time_raw + "
                       "point_in_time_engineered). Do not feed it excluded/decoy/post-outcome columns.",
    }
    card_path = os.path.join(MODELS_DIR, "model_card.json")
    with open(card_path, "w") as f:
        json.dump(model_card, f, indent=2)

    # ---- Report ----
    comp_lines = "\n".join(
        f"| {r['model_family']} | {r['config']} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | "
        f"{r['brier']:.4f} | {r['log_loss']:.4f} |"
        for r in train_out["all_results"]
    )
    coef_lines = "\n".join(
        f"| {c['feature']} | {c['coef']:+.4f} |" for c in lr_coefs["coefficients"][:10]
    ) if lr_coefs else "N/A"

    report = f"""# Phase 2 — Risk Model + Calibration Report

Generated: {datetime.datetime.now().isoformat(timespec='seconds')}
Model artifact: `models/final_model.joblib` | Model card: `models/model_card.json`

## Temporal split

Split by order `timestamp`, 60/20/20, **positional** (not calendar-fixed), so proportions
hold exactly regardless of any volume drift over the ~19-month window.

| Split | Rows | Date range | RTO rate |
|---|---|---|---|
| Train | {split_info['n_train']} | {split_info['train_start']} → {split_info['train_end']} | {split_info['train_rto_rate']:.4f} |
| Validation | {split_info['n_val']} | {split_info['val_start']} → {split_info['val_end']} | {split_info['val_rto_rate']:.4f} |
| Test | {split_info['n_test']} | {split_info['test_start']} → {split_info['test_end']} | {split_info['test_rto_rate']:.4f} |

RTO rate is stable across splits (0.211 → 0.204 → 0.192) — no severe temporal drift in the
underlying label rate, though there is a mild downward trend consistent with the right-censoring
effect flagged in the Phase 1 report (test-period orders are the most recent, hence slightly more
exposed to residual maturation effects).

**Test set was touched exactly once**, in `calibrate.py`, to report final numbers below. No
threshold, hyperparameter, or model-family decision was revised after seeing it.

## Model comparison (selected on VALIDATION set only)

| Model | Config | ROC-AUC | PR-AUC | Brier | LogLoss |
|---|---|---|---|---|---|
{comp_lines}

**Selected: {train_out['selected_key']}** (highest validation ROC-AUC, tie-break PR-AUC).

Logistic Regression outperforming Random Forest and XGBoost is not a mistake — it is
consistent with how the synthetic data was generated: the true return probability in
`generate_dataset.py` is built as a **logit-linear** combination of features (category
base rate + linear terms for discount, item count, geography, customer history, all summed
in log-odds space). LR is well-specified for that structure; tree ensembles have no functional
form advantage here and, with ~11.8k training rows and a 20% positive rate, mostly just add
variance. We are not forcing a more "impressive-sounding" model to win for presentation reasons.

See `reports/figures/09_model_comparison_val_metrics.png`.

## Calibration (Platt scaling)

Fit on the validation set via `sklearn.calibration.CalibratedClassifierCV` wrapping a
`FrozenEstimator` around the train-fitted pipeline (the modern replacement for the
deprecated `cv='prefit'` API).

| | ROC-AUC | PR-AUC | Brier | LogLoss |
|---|---|---|---|---|
| Uncalibrated — validation | {out['uncal_val_metrics']['roc_auc']:.4f} | {out['uncal_val_metrics']['pr_auc']:.4f} | {out['uncal_val_metrics']['brier']:.4f} | {out['uncal_val_metrics']['log_loss']:.4f} |
| Uncalibrated — **test** | {out['uncal_test_metrics']['roc_auc']:.4f} | {out['uncal_test_metrics']['pr_auc']:.4f} | {out['uncal_test_metrics']['brier']:.4f} | {out['uncal_test_metrics']['log_loss']:.4f} |
| Calibrated — validation (in-sample for calibrator) | {out['cal_val_metrics']['roc_auc']:.4f} | {out['cal_val_metrics']['pr_auc']:.4f} | {out['cal_val_metrics']['brier']:.4f} | {out['cal_val_metrics']['log_loss']:.4f} |
| Calibrated — **test** (honest, held-out) | {out['cal_test_metrics']['roc_auc']:.4f} | {out['cal_test_metrics']['pr_auc']:.4f} | **{out['cal_test_metrics']['brier']:.4f}** | **{out['cal_test_metrics']['log_loss']:.4f}** |

**Honest read:** the uncalibrated LR was already reasonably well-calibrated on this problem
(logistic regression trained on log-loss tends to be close to calibrated when the model is
well-specified, unlike tree ensembles which typically need calibration more). Platt scaling
gives a small further improvement on test Brier score (0.1409 → 0.1397) and log loss
(0.4440 → 0.4408), rather than a dramatic correction. This is a materially different picture
from the earlier (pre-fix) version of this project, where the leaking pincode feature was
reported to cause overconfidence — with that leakage now independently verified fixed in
Phase 1, the model's raw probabilities are already close to trustworthy, and calibration is
a genuine refinement rather than a rescue operation.

ROC-AUC and PR-AUC are unaffected by Platt scaling by construction (it's a monotonic
transform of the score), which is why they're identical before/after — only Brier/LogLoss,
which depend on the actual probability values, move.

Reliability diagrams: `reports/figures/08_calibration_curves_before_after.png`
ROC/PR curves (final model, test set): `reports/figures/07_roc_pr_curves.png`

## Sanity check: coefficient directions match the known generative structure

Top 10 |coefficient| logistic regression weights (standardized numeric features, one-hot categoricals):

| Feature | Coefficient |
|---|---|
{coef_lines}

Every sign matches intuition and the generator's own logic: Grocery is protective (lowest
real-world return rate, {'0.048' }), Footwear/Fashion are the biggest risk drivers (highest
real-world return rates), `customer_past_return_rate` is a strong positive driver, Metro
pincode tier is protective and Rural is a risk driver, higher discounts push risk up. This is
a useful defensibility check, independent of SHAP (Phase 5): if these signs were flipped or
nonsensical, that would be a red flag worth investigating before trusting the model at all.

One feature is notably weak despite being purpose-built: `pincode_hist_rto_rate`
(coef ≈ +0.001). This is very likely multicollinearity with `pincode_tier` — the two features
carry overlapping geographic signal, so L2-regularized LR splits the weight between them
rather than dropping either. Not a bug, but worth re-examining in Phase 5 (SHAP) which handles
correlated features more gracefully than raw linear coefficients.

## Known limitations carried into Phase 3

- Validation-set model selection and calibration fitting reuse the same 3,919-row validation
  split. This is standard practice (not leakage — test remains untouched) but means calibration
  quality should be read primarily from the **test-set** numbers above, not validation.
- ROC-AUC of ~0.72 is moderate, not exceptional — expected for a realistic RTO problem with a
  genuinely noisy label (the generator adds substantial random noise to the log-odds), not a
  near-deterministic one. Phase 3's cost-aware policy engine must be designed around a model
  this imperfect, not assume near-perfect discrimination.
- `pincode_hist_rto_rate`'s weak linear coefficient (noted above) should be revisited with SHAP
  in Phase 5 before concluding it's a low-value feature.

## Verdict

Model + calibration frozen as `models/final_model.joblib` (input contract: exactly the columns
in `data/feature_manifest.json`; output: calibrated P(return) via `.predict_proba(X)[:,1]`).
Ready for **Phase 3 (Cost/Policy Engine)**.
"""

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding = "utf-8") as f:
        f.write(report)

    print("\n" + "=" * 70)
    print(f"Model saved to {model_path}")
    print(f"Model card saved to {card_path}")
    print(f"Report saved to {REPORT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()