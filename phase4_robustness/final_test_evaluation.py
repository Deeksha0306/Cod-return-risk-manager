import os
import sys
import json
import joblib
import numpy as np

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "phase3_policy_engine"))

from data_prep import load_and_split
import phase3_policy_engine.cost_config as cc
from phase3_policy_engine.policy_engine import decide, realized_cost
from phase3_policy_engine.baselines import run_all


def run(verbose=True):
    d = load_and_split()
    model = joblib.load(os.path.join(REPO_ROOT, "models", "final_model.joblib"))
    policy_config = json.load(open(os.path.join(REPO_ROOT, "models", "policy_config.json")))
    t1 = policy_config["thresholds"]["t_approve_flag"]
    t2 = policy_config["thresholds"]["t_flag_block"]

    X_test, y_test = d["X_test"], d["y_test"].values
    p_test = model.predict_proba(X_test)[:, 1]
    order_test = X_test["order_value"].values
    category_test = X_test["category"].values
    tier_test = X_test["pincode_tier"].values

    decisions = decide(p_test, order_test, t1, t2)
    cost = realized_cost(decisions, y_test, order_test)

    action_rates = {
        "approve_rate": float(np.mean(decisions == "APPROVE")),
        "flag_rate": float(np.mean(decisions == "FLAG")),
        "block_rate": float(np.mean(decisions == "BLOCK")),
    }
    frozen_policy_result = {
        "total_cost": float(np.sum(cost)),
        "avg_cost_per_order": float(np.mean(cost)),
        **action_rates,
    }

    baseline_results = run_all(p_test, y_test, order_test, category_test, tier_test, action_rates)
    approve_all_cost = next(b["avg_cost_per_order"] for b in baseline_results if "Approve All" in b["name"])
    savings_vs_status_quo = (approve_all_cost - frozen_policy_result["avg_cost_per_order"]) / approve_all_cost

    # Compare test-set cost/rates against the validation-set numbers the policy was TUNED on —
    # the single most important robustness number in this phase.
    val_avg_cost = policy_config["optimization"]["validation_avg_cost_per_order"]
    val_flag_rate = policy_config["optimization"]["validation_action_rates"]["flag_rate"]
    generalization_gap = {
        "val_avg_cost_per_order": val_avg_cost,
        "test_avg_cost_per_order": frozen_policy_result["avg_cost_per_order"],
        "pct_change": (frozen_policy_result["avg_cost_per_order"] - val_avg_cost) / val_avg_cost,
        "val_flag_rate": val_flag_rate,
        "test_flag_rate": action_rates["flag_rate"],
        "capacity_still_respected_on_test": action_rates["flag_rate"] <= cc.REVIEW_CAPACITY_FRACTION + 1e-9,
    }

    n_good_blocked = int(((decisions == "BLOCK") & (y_test == 0)).sum())
    n_rto_missed = int(((decisions == "APPROVE") & (y_test == 1)).sum())
    n_rto_caught = int(((decisions != "APPROVE") & (y_test == 1)).sum())
    total_rto = int(y_test.sum())

    if verbose:
        print(f"Frozen policy on TEST (first touch): avg_cost/order=₹{frozen_policy_result['avg_cost_per_order']:.2f}, "
              f"rates={action_rates}")
        print(f"Validation avg_cost was ₹{val_avg_cost:.2f} -> test is "
              f"{generalization_gap['pct_change']:+.1%} vs validation")
        print(f"Capacity respected on test: {generalization_gap['capacity_still_respected_on_test']}")
        print(f"Savings vs Approve-All (test): {savings_vs_status_quo:.1%}")

    return {
        "frozen_policy_test_result": frozen_policy_result,
        "baseline_results_test": baseline_results,
        "savings_vs_status_quo_test": savings_vs_status_quo,
        "generalization_gap": generalization_gap,
        "decision_breakdown": {
            "n_good_orders_blocked": n_good_blocked,
            "n_rto_orders_missed_by_approve": n_rto_missed,
            "n_rto_orders_caught_by_flag_or_block": n_rto_caught,
            "total_rto_orders_in_test": total_rto,
        },
        "thresholds_used": {"t_approve_flag": t1, "t_flag_block": t2},
        "p_test": p_test, "y_test": y_test, "decisions": decisions, "order_test": order_test,
    }


if __name__ == "__main__":
    run()