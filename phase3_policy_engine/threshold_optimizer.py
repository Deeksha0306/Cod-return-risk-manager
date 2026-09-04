import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import cost_config as cc
from policy_engine import decide, realized_cost


def optimize_thresholds(p_val, y_val, order_value_val, grid_step=0.01, verbose=True):
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, grid_step), 4)

    best = None
    n_val = len(p_val)

    for t1 in grid:
        for t2 in grid:
            if t2 < t1:
                continue
            decisions = decide(p_val, order_value_val, t1, t2)
            flag_rate = float(np.mean(decisions == "FLAG"))
            if flag_rate > cc.REVIEW_CAPACITY_FRACTION + 1e-9:
                continue  # capacity constraint violated — inadmissible
            total_cost = float(np.sum(realized_cost(decisions, y_val, order_value_val)))
            if best is None or total_cost < best["total_cost"]:
                best = {
                    "t_approve_flag": float(t1),
                    "t_flag_block": float(t2),
                    "total_cost": total_cost,
                    "avg_cost_per_order": total_cost / n_val,
                    "flag_rate": flag_rate,
                    "block_rate": float(np.mean(decisions == "BLOCK")),
                    "approve_rate": float(np.mean(decisions == "APPROVE")),
                }

    if verbose:
        print(f"Optimal thresholds (validation, capacity<={cc.REVIEW_CAPACITY_FRACTION:.0%}): {best}")

    return best


def optimize_two_way_threshold(p_val, y_val, order_value_val, grid_step=0.01, verbose=True):
    """
    Baseline ablation: best SINGLE threshold Approve/Block policy, no FLAG
    option at all (t_approve_flag == t_flag_block). Shows whether the FLAG
    action earns its keep versus a simpler 2-way policy.
    """
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, grid_step), 4)
    best = None
    n_val = len(p_val)
    for t in grid:
        decisions = decide(p_val, order_value_val, t, t)  # no flag zone
        total_cost = float(np.sum(realized_cost(decisions, y_val, order_value_val)))
        if best is None or total_cost < best["total_cost"]:
            best = {
                "threshold": float(t),
                "total_cost": total_cost,
                "avg_cost_per_order": total_cost / n_val,
                "block_rate": float(np.mean(decisions == "BLOCK")),
                "approve_rate": float(np.mean(decisions == "APPROVE")),
            }
    if verbose:
        print(f"Optimal 2-way (Approve/Block only) threshold: {best}")
    return best