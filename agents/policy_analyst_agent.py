import os
import sys
import joblib

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "phase3_policy_engine"))
sys.path.insert(0, os.path.join(REPO_ROOT, "phase10_whatif_simulator"))

from data_prep import load_and_split
from simulator_core import compare_scenarios
import tools


def analyze_scenario(scenario_name, overrides):
    """
    overrides: dict of {ASSUMPTION_NAME: new_value}, any subset of
    cost_config's keys (FIXED_LOGISTICS_COST_RTO, DAMAGE_RATE, MARGIN_RATE,
    BLOCK_RECOVERY_RATE, REVIEW_COST, REVIEW_EFFECTIVENESS,
    REVIEW_CAPACITY_FRACTION). Unspecified keys keep their frozen value.
    """
    d = load_and_split()
    model = joblib.load(os.path.join(REPO_ROOT, "models", "final_model.joblib"))
    p_val = model.predict_proba(d["X_val"])[:, 1]
    y_val = d["y_val"].values
    order_val = d["X_val"]["order_value"].values

    result = compare_scenarios(p_val, y_val, order_val, overrides)
    baseline, scenario, deltas = result["baseline"], result["scenario"], result["deltas"]

    change_desc = "; ".join(f"{k}\u2192{v}" for k, v in overrides.items())
    threshold_shift = (
        f"thresholds move from ({baseline['t_approve_flag']:.2f}, {baseline['t_flag_block']:.2f}) to "
        f"({scenario['t_approve_flag']:.2f}, {scenario['t_flag_block']:.2f})"
        if deltas["threshold_changed"] else "thresholds are unchanged"
    )

    narrative = (
        f"Scenario '{scenario_name}' ({change_desc}): avg cost/order moves from "
        f"\u20b9{baseline['avg_cost_per_order']:.2f} to \u20b9{scenario['avg_cost_per_order']:.2f} "
        f"({deltas['avg_cost_per_order_pct_change']:+.1%}), {threshold_shift}. "
        f"Flag rate moves from {baseline['flag_rate']:.1%} to {scenario['flag_rate']:.1%}. "
        f"Recall (fraction of true RTO orders caught by FLAG or BLOCK) moves from "
        f"{baseline['recall']:.1%} to {scenario['recall']:.1%} ({deltas['recall_change_pp']:+.1f}pp). "
        f"Good orders wrongly blocked: {baseline['n_good_orders_blocked']} to "
        f"{scenario['n_good_orders_blocked']} ({deltas['n_good_orders_blocked_change']:+d})."
    )

    cost_pct_change = deltas["avg_cost_per_order_pct_change"]
    if cost_pct_change < -0.01:
        recommendation = "This scenario looks favorable on cost \u2014 worth validating the assumption changes are realistic before adopting."
    elif cost_pct_change > 0.01:
        recommendation = "This scenario increases cost \u2014 only adopt if the assumption change reflects a real operational constraint, not a preference."
    else:
        recommendation = "This scenario is roughly cost-neutral versus the current frozen policy."

    return {
        "scenario_name": scenario_name,
        "overrides_applied": overrides,
        "baseline": {
            "thresholds": (baseline["t_approve_flag"], baseline["t_flag_block"]),
            "avg_cost_per_order": baseline["avg_cost_per_order"],
            "flag_rate": baseline["flag_rate"], "approve_rate": baseline["approve_rate"],
            "block_rate": baseline["block_rate"], "recall": baseline["recall"],
            "n_good_orders_blocked": baseline["n_good_orders_blocked"],
        },
        "scenario": {
            "thresholds": (scenario["t_approve_flag"], scenario["t_flag_block"]),
            "avg_cost_per_order": scenario["avg_cost_per_order"],
            "flag_rate": scenario["flag_rate"], "approve_rate": scenario["approve_rate"],
            "block_rate": scenario["block_rate"], "recall": scenario["recall"],
            "n_good_orders_blocked": scenario["n_good_orders_blocked"],
        },
        "cost_pct_change": cost_pct_change,
        "recall_change_pp": deltas["recall_change_pp"],
        "n_good_orders_blocked_change": deltas["n_good_orders_blocked_change"],
        "narrative": narrative,
        "recommendation": recommendation,
        "agent_constraints": [
            "This agent only analyzes hypothetical scenarios \u2014 it never writes to the frozen "
            "models/policy_config.json.",
            "All numbers come from phase10_whatif_simulator.simulator_core, the single canonical "
            "re-optimizer used across Phase 6/7/10, not an approximate or independently-derived calculation.",
        ],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(analyze_scenario("Increase review capacity to 30%", {"REVIEW_CAPACITY_FRACTION": 0.30}),
                      indent=2, default=str))