import os
import sys
import numpy as np

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO_ROOT, "phase3_policy_engine"))
import cost_config as cc


def _cost_fns(overrides):
    def rto_cost(v):
        return overrides["FIXED_LOGISTICS_COST_RTO"] + overrides["DAMAGE_RATE"] * v

    def block_good_cost(v):
        return overrides["MARGIN_RATE"] * v * (1 - overrides["BLOCK_RECOVERY_RATE"])

    return rto_cost, block_good_cost, overrides["REVIEW_COST"], overrides["REVIEW_EFFECTIVENESS"]


def run_scenario(p, y, order_value, cost_overrides=None, grid_step=0.01):
    """
    Full capacity-constrained grid search under the given cost assumptions.

    p, y, order_value: 1D numpy arrays (model probability, true label,
        order value) for the evaluation set — row-level data, not
        aggregates, so this is an exact re-optimization, not an estimate.
    cost_overrides: dict, any subset of cost_config's keys. Missing keys
        keep the frozen default from cost_config.py.

    Returns a dict with the full business-impact metrics needed by the
    spec: thresholds, decision volume (counts + rates), recall (of true
    RTO orders caught by FLAG or BLOCK), blocked-good-orders count, and
    cost (total + avg/order).
    """
    overrides = cc.as_dict()
    if cost_overrides:
        overrides.update(cost_overrides)
    rto_cost, block_good_cost, review_cost, review_eff = _cost_fns(overrides)
    capacity = overrides["REVIEW_CAPACITY_FRACTION"]

    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    order_value = np.asarray(order_value, dtype=float)
    n = len(p)
    total_rto = float(y.sum())

    c_rto = rto_cost(order_value)
    c_block = block_good_cost(order_value)

    grid = np.round(np.arange(0.0, 1.0 + 1e-9, grid_step), 4)
    best = None

    for t1 in grid:
        for t2 in grid:
            if t2 < t1:
                continue
            decisions = np.where(p < t1, "APPROVE", np.where(p < t2, "FLAG", "BLOCK"))
            flag_rate = float(np.mean(decisions == "FLAG"))
            if flag_rate > capacity + 1e-9:
                continue

            cost = np.zeros(n)
            cost[decisions == "APPROVE"] = (y * c_rto)[decisions == "APPROVE"]
            cost[decisions == "BLOCK"] = ((1 - y) * c_block)[decisions == "BLOCK"]
            cost[decisions == "FLAG"] = (review_cost + y * (1 - review_eff) * c_rto)[decisions == "FLAG"]
            total_cost = float(np.sum(cost))

            if best is None or total_cost < best["total_cost"]:
                n_approve = int(np.sum(decisions == "APPROVE"))
                n_flag = int(np.sum(decisions == "FLAG"))
                n_block = int(np.sum(decisions == "BLOCK"))
                rto_caught = float(np.sum((decisions != "APPROVE") & (y == 1)))
                n_good_blocked = int(np.sum((decisions == "BLOCK") & (y == 0)))
                best = {
                    "t_approve_flag": float(t1), "t_flag_block": float(t2),
                    "total_cost": total_cost, "avg_cost_per_order": total_cost / n,
                    "n_approve": n_approve, "n_flag": n_flag, "n_block": n_block,
                    "approve_rate": n_approve / n, "flag_rate": n_flag / n, "block_rate": n_block / n,
                    "recall": (rto_caught / total_rto) if total_rto > 0 else None,
                    "n_good_orders_blocked": n_good_blocked,
                    "n_total_rto": int(total_rto),
                }

    best["cost_overrides_applied"] = cost_overrides or {}
    return best


def compare_scenarios(p, y, order_value, scenario_overrides, baseline_overrides=None, grid_step=0.01):
    """
    Runs the baseline (frozen defaults, or an explicit baseline_overrides)
    and the scenario side by side and returns both plus a deltas block —
    exactly the "threshold, volume, recall, blocked-good-orders,
    expected-cost changes" comparison the spec asks for.
    """
    baseline = run_scenario(p, y, order_value, baseline_overrides, grid_step)
    scenario = run_scenario(p, y, order_value, scenario_overrides, grid_step)

    deltas = {
        "threshold_changed": (baseline["t_approve_flag"], baseline["t_flag_block"]) !=
                              (scenario["t_approve_flag"], scenario["t_flag_block"]),
        "avg_cost_per_order_pct_change": (
            (scenario["avg_cost_per_order"] - baseline["avg_cost_per_order"]) / baseline["avg_cost_per_order"]
        ),
        "recall_change_pp": (
            (scenario["recall"] - baseline["recall"]) * 100
            if baseline["recall"] is not None and scenario["recall"] is not None else None
        ),
        "flag_rate_change_pp": (scenario["flag_rate"] - baseline["flag_rate"]) * 100,
        "block_rate_change_pp": (scenario["block_rate"] - baseline["block_rate"]) * 100,
        "n_good_orders_blocked_change": scenario["n_good_orders_blocked"] - baseline["n_good_orders_blocked"],
    }

    return {"baseline": baseline, "scenario": scenario, "deltas": deltas}


if __name__ == "__main__":
    import json
    import joblib
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
    from data_prep import load_and_split

    d = load_and_split()
    model = joblib.load(os.path.join(REPO_ROOT, "models", "final_model.joblib"))
    p_val = model.predict_proba(d["X_val"])[:, 1]
    y_val = d["y_val"].values
    order_val = d["X_val"]["order_value"].values

    result = compare_scenarios(p_val, y_val, order_val, {"REVIEW_CAPACITY_FRACTION": 0.30})
    print(json.dumps(result, indent=2, default=str))