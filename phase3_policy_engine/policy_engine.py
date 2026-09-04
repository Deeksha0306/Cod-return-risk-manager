import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
import cost_config as cc


def expected_costs(p, order_value):
    """
    Vectorized expected cost of each action, given predicted P(return)=p
    and order_value. Returns dict of arrays.
    """
    p = np.asarray(p, dtype=float)
    v = np.asarray(order_value, dtype=float)

    c_rto = cc.rto_cost(v)
    c_block = cc.block_good_cost(v)
    c_review = cc.review_cost()

    e_approve = p * c_rto
    e_block = (1 - p) * c_block
    e_flag = c_review + p * (1 - cc.REVIEW_EFFECTIVENESS) * c_rto

    return {"APPROVE": e_approve, "FLAG": e_flag, "BLOCK": e_block}


def realized_cost(decision, y_true, order_value):
    """
    Vectorized REALIZED cost given the decision actually taken and the
    ground-truth outcome (used only for offline evaluation — never
    available at decision time in production).
    """
    decision = np.asarray(decision)
    y_true = np.asarray(y_true, dtype=float)
    v = np.asarray(order_value, dtype=float)

    c_rto = cc.rto_cost(v)
    c_block = cc.block_good_cost(v)
    c_review = cc.review_cost()

    cost = np.zeros(len(decision), dtype=float)
    cost[decision == "APPROVE"] = (y_true * c_rto)[decision == "APPROVE"]
    cost[decision == "BLOCK"] = ((1 - y_true) * c_block)[decision == "BLOCK"]
    cost[decision == "FLAG"] = (c_review + y_true * (1 - cc.REVIEW_EFFECTIVENESS) * c_rto)[decision == "FLAG"]
    return cost


def decide(p, order_value, t_approve_flag, t_flag_block):
    """
    Vectorized (or scalar) decision function.
      p < t_approve_flag                      -> APPROVE
      t_approve_flag <= p < t_flag_block       -> FLAG
      p >= t_flag_block                        -> BLOCK
    """
    p = np.asarray(p, dtype=float)
    decisions = np.where(
        p < t_approve_flag, "APPROVE",
        np.where(p < t_flag_block, "FLAG", "BLOCK"),
    )
    return decisions


def decide_single(p, order_value, t_approve_flag, t_flag_block):
    """Scalar convenience wrapper for API use (Phase 7)."""
    if p < t_approve_flag:
        decision = "APPROVE"
    elif p < t_flag_block:
        decision = "FLAG"
    else:
        decision = "BLOCK"

    ec = expected_costs(np.array([p]), np.array([order_value]))
    return {
        "decision": decision,
        "risk_score": float(p),
        "thresholds": {"approve_flag": t_approve_flag, "flag_block": t_flag_block},
        "expected_cost": {
            "APPROVE": round(float(ec["APPROVE"][0]), 2),
            "FLAG": round(float(ec["FLAG"][0]), 2),
            "BLOCK": round(float(ec["BLOCK"][0]), 2),
        },
    }