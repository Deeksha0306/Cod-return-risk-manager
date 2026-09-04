import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
import cost_config as cc
from policy_engine import realized_cost


def _summarize(name, decisions, y_true, order_value, seed_note=""):
    decisions = np.asarray(decisions)
    cost = realized_cost(decisions, y_true, order_value)
    return {
        "name": name,
        "total_cost": float(np.sum(cost)),
        "avg_cost_per_order": float(np.mean(cost)),
        "approve_rate": float(np.mean(decisions == "APPROVE")),
        "flag_rate": float(np.mean(decisions == "FLAG")),
        "block_rate": float(np.mean(decisions == "BLOCK")),
        "note": seed_note,
    }


def approve_all(y_true, order_value):
    decisions = np.full(len(y_true), "APPROVE")
    return _summarize("Approve All (status quo)", decisions, y_true, order_value)


def block_all(y_true, order_value):
    decisions = np.full(len(y_true), "BLOCK")
    return _summarize("Block All (extreme, unrealistic)", decisions, y_true, order_value)


def naive_fixed_threshold(p, y_true, order_value, t=0.5):
    decisions = np.where(p >= t, "BLOCK", "APPROVE")
    return _summarize(f"Naive fixed threshold (t={t}, no FLAG, untuned)", decisions, y_true, order_value)


def rule_based_heuristic(category, pincode_tier, y_true, order_value):
    """
    A plausible pre-ML business rule an ops team might use: category and
    geography alone (no model score). Two risky signals -> BLOCK, one ->
    FLAG, none -> APPROVE. Uses NO probability model at all.
    """
    high_risk_cat = np.isin(category, ["Footwear", "Fashion"])
    high_risk_geo = np.isin(pincode_tier, ["Rural", "Tier3"])
    risk_count = high_risk_cat.astype(int) + high_risk_geo.astype(int)
    decisions = np.where(risk_count == 2, "BLOCK", np.where(risk_count == 1, "FLAG", "APPROVE"))
    return _summarize("Rule-based heuristic (category+geography, no ML)", decisions, y_true, order_value)


def random_matched(y_true, order_value, approve_rate, flag_rate, block_rate, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    decisions = rng.choice(
        ["APPROVE", "FLAG", "BLOCK"], size=n, p=[approve_rate, flag_rate, block_rate]
    )
    return _summarize(
        "Random policy (matched action rates)", decisions, y_true, order_value,
        seed_note=f"rates matched to optimized policy: A={approve_rate:.3f} F={flag_rate:.3f} B={block_rate:.3f}",
    )


def run_all(p_val, y_val, order_value_val, category_val, pincode_tier_val, optimized_rates):
    results = []
    results.append(approve_all(y_val, order_value_val))
    results.append(block_all(y_val, order_value_val))
    results.append(naive_fixed_threshold(p_val, y_val, order_value_val, t=0.5))
    results.append(rule_based_heuristic(category_val, pincode_tier_val, y_val, order_value_val))
    results.append(random_matched(
        y_val, order_value_val,
        optimized_rates["approve_rate"], optimized_rates["flag_rate"], optimized_rates["block_rate"],
    ))
    return results