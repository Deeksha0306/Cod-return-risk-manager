import os
import sys
import copy
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "phase3_policy_engine"))

from data_prep import load_and_split, CATEGORICAL_FEATURES, NUMERIC_FEATURES
import phase3_policy_engine.cost_config as cc
from phase3_policy_engine.threshold_optimizer import optimize_thresholds

PERTURBATION_PCT = 0.30  # +/- 30%

PERTURBABLE_ASSUMPTIONS = [
    "FIXED_LOGISTICS_COST_RTO", "DAMAGE_RATE", "MARGIN_RATE",
    "BLOCK_RECOVERY_RATE", "REVIEW_COST", "REVIEW_EFFECTIVENESS",
]


def _cost_functions_with_overrides(overrides):
    """Build rto_cost/block_good_cost/review_cost closures using a modified assumption dict."""
    def rto_cost(v):
        return overrides["FIXED_LOGISTICS_COST_RTO"] + overrides["DAMAGE_RATE"] * v

    def block_good_cost(v):
        return overrides["MARGIN_RATE"] * v * (1 - overrides["BLOCK_RECOVERY_RATE"])

    def review_cost(v=None):
        return overrides["REVIEW_COST"]

    return rto_cost, block_good_cost, review_cost


def _optimize_with_overrides(p_val, y_val, order_val, overrides, grid_step=0.02):
    """Re-implements the capacity-constrained grid search with overridden cost fns,
    without mutating the global cost_config module (keeps this test side-effect-free)."""
    rto_cost, block_good_cost, review_cost = _cost_functions_with_overrides(overrides)
    review_eff = overrides["REVIEW_EFFECTIVENESS"]
    capacity = overrides.get("REVIEW_CAPACITY_FRACTION", cc.REVIEW_CAPACITY_FRACTION)

    grid = np.round(np.arange(0.0, 1.0 + 1e-9, grid_step), 4)
    c_rto = rto_cost(order_val)
    c_block = block_good_cost(order_val)
    c_rev = review_cost()

    best = None
    for t1 in grid:
        for t2 in grid:
            if t2 < t1:
                continue
            decisions = np.where(p_val < t1, "APPROVE", np.where(p_val < t2, "FLAG", "BLOCK"))
            flag_rate = np.mean(decisions == "FLAG")
            if flag_rate > capacity + 1e-9:
                continue
            cost = np.zeros(len(p_val))
            cost[decisions == "APPROVE"] = (y_val * c_rto)[decisions == "APPROVE"]
            cost[decisions == "BLOCK"] = ((1 - y_val) * c_block)[decisions == "BLOCK"]
            cost[decisions == "FLAG"] = (c_rev + y_val * (1 - review_eff) * c_rto)[decisions == "FLAG"]
            total = float(np.sum(cost))
            if best is None or total < best["total_cost"]:
                best = {"t1": float(t1), "t2": float(t2), "total_cost": total,
                        "avg_cost": total / len(p_val), "flag_rate": float(flag_rate)}
    return best


def cost_assumption_sensitivity(p_val, y_val, order_val, verbose=True):
    baseline_overrides = cc.as_dict()
    baseline_result = _optimize_with_overrides(p_val, y_val, order_val, baseline_overrides)
    baseline_cost = baseline_result["avg_cost"]

    results = []
    for name in PERTURBABLE_ASSUMPTIONS:
        for direction, mult in [("low", 1 - PERTURBATION_PCT), ("high", 1 + PERTURBATION_PCT)]:
            overrides = copy.deepcopy(baseline_overrides)
            overrides[name] = overrides[name] * mult
            # keep REVIEW_EFFECTIVENESS within [0,1]
            if name == "REVIEW_EFFECTIVENESS":
                overrides[name] = float(np.clip(overrides[name], 0, 1))
            if name == "BLOCK_RECOVERY_RATE":
                overrides[name] = float(np.clip(overrides[name], 0, 1))
            r = _optimize_with_overrides(p_val, y_val, order_val, overrides)
            pct_change = (r["avg_cost"] - baseline_cost) / baseline_cost
            results.append({
                "assumption": name, "direction": direction, "perturbed_value": overrides[name],
                "avg_cost": r["avg_cost"], "pct_change_vs_baseline": pct_change,
                "t1": r["t1"], "t2": r["t2"], "flag_rate": r["flag_rate"],
            })
            if verbose:
                print(f"  {name:28s} {direction:5s} ({overrides[name]:.3f}): "
                      f"avg_cost={r['avg_cost']:.2f} ({pct_change:+.1%}), "
                      f"thresholds=({r['t1']:.2f},{r['t2']:.2f})")

    return {"baseline_avg_cost": baseline_cost, "baseline_thresholds": (baseline_result["t1"], baseline_result["t2"]),
            "perturbations": results}


def feature_ablation_sensitivity(verbose=True):
    d = load_and_split()
    X_train, y_train = d["X_train"], d["y_train"]
    X_val, y_val = d["X_val"], d["y_val"]

    ablatable = ["customer_past_return_rate", "pincode_hist_rto_rate", "pincode_tier",
                 "category", "customer_matured_orders_count", "pincode_matured_orders_count"]
    # Special combo ablation: both pincode features together, to test whether
    # their individually-tiny ablation effects (Phase 2 flagged this) are due
    # to redundancy/multicollinearity between them.
    COMBO_ABLATION = ["pincode_hist_rto_rate", "pincode_tier"]

    def build_pipeline(numeric_feats, categorical_feats):
        numeric_pipe = Pipeline([("impute", SimpleImputer(strategy="mean")), ("scale", StandardScaler())])
        categorical_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                      ("onehot", OneHotEncoder(handle_unknown="ignore"))])
        transformers = []
        if numeric_feats:
            transformers.append(("num", numeric_pipe, numeric_feats))
        if categorical_feats:
            transformers.append(("cat", categorical_pipe, categorical_feats))
        pre = ColumnTransformer(transformers)
        return Pipeline([("preprocess", pre), ("clf", LogisticRegression(C=0.1, max_iter=2000, random_state=42))])

    full_numeric = [f for f in NUMERIC_FEATURES]
    full_categorical = [f for f in CATEGORICAL_FEATURES]

    full_pipe = build_pipeline(full_numeric, full_categorical)
    full_pipe.fit(X_train[full_numeric + full_categorical], y_train)
    full_auc = roc_auc_score(y_val, full_pipe.predict_proba(X_val[full_numeric + full_categorical])[:, 1])

    results = [{"ablated_feature": "(none - full model)", "val_roc_auc": float(full_auc), "auc_drop": 0.0}]
    for feat in ablatable:
        num_feats = [f for f in full_numeric if f != feat]
        cat_feats = [f for f in full_categorical if f != feat]
        pipe = build_pipeline(num_feats, cat_feats)
        pipe.fit(X_train[num_feats + cat_feats], y_train)
        auc = roc_auc_score(y_val, pipe.predict_proba(X_val[num_feats + cat_feats])[:, 1])
        results.append({"ablated_feature": feat, "val_roc_auc": float(auc), "auc_drop": float(full_auc - auc)})
        if verbose:
            print(f"  Without {feat:32s}: ROC-AUC={auc:.4f} (drop={full_auc - auc:+.4f})")

    # Combo ablation: both pincode features removed together
    num_feats = [f for f in full_numeric if f not in COMBO_ABLATION]
    cat_feats = [f for f in full_categorical if f not in COMBO_ABLATION]
    pipe = build_pipeline(num_feats, cat_feats)
    pipe.fit(X_train[num_feats + cat_feats], y_train)
    combo_auc = roc_auc_score(y_val, pipe.predict_proba(X_val[num_feats + cat_feats])[:, 1])
    combo_result = {"ablated_feature": "BOTH pincode_hist_rto_rate + pincode_tier",
                     "val_roc_auc": float(combo_auc), "auc_drop": float(full_auc - combo_auc)}
    results.append(combo_result)
    if verbose:
        print(f"  Without BOTH pincode features    : ROC-AUC={combo_auc:.4f} (drop={full_auc - combo_auc:+.4f}) "
              f"<- tests the multicollinearity hypothesis from Phase 2")

    return {"full_model_auc": float(full_auc), "ablations": results}


def prediction_stability_check(verbose=True):
    """Small input jitter -> small probability change? Sanity check for numerical stability,
    not a robustness guarantee against adversarial input."""
    model = joblib.load(os.path.join(REPO_ROOT, "models", "final_model.joblib"))
    d = load_and_split()
    X_val = d["X_val"].copy()

    base_prob = model.predict_proba(X_val)[:, 1]

    jittered = X_val.copy()
    rng = np.random.default_rng(0)
    jittered["order_value"] = jittered["order_value"] * (1 + rng.normal(0, 0.02, len(jittered)))  # +/-2% noise
    jittered["discount_percent"] = np.clip(
        jittered["discount_percent"] + rng.normal(0, 0.5, len(jittered)), 0, 70
    )
    jitter_prob = model.predict_proba(jittered)[:, 1]

    diff = np.abs(jitter_prob - base_prob)
    result = {
        "max_abs_prob_change": float(diff.max()),
        "mean_abs_prob_change": float(diff.mean()),
        "p95_abs_prob_change": float(np.percentile(diff, 95)),
    }
    if verbose:
        print(f"  Small input jitter (order_value +/-2%, discount +/-0.5pt): "
              f"mean|Δp|={result['mean_abs_prob_change']:.5f}, max|Δp|={result['max_abs_prob_change']:.5f}")
    return result


if __name__ == "__main__":
    import joblib as _j
    d = load_and_split()
    model = _j.load(os.path.join(REPO_ROOT, "models", "final_model.joblib"))
    p_val = model.predict_proba(d["X_val"])[:, 1]
    order_val = d["X_val"]["order_value"].values

    print("--- Cost assumption sensitivity ---")
    cost_assumption_sensitivity(p_val, d["y_val"].values, order_val)
    print("\n--- Feature ablation sensitivity ---")
    feature_ablation_sensitivity()
    print("\n--- Prediction stability check ---")
    prediction_stability_check()