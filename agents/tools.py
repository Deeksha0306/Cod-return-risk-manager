import os
import sys
import json
import numpy as np
import pandas as pd
import joblib

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "phase3_policy_engine"))
sys.path.insert(0, os.path.join(REPO_ROOT, "phase5_explainability"))

from data_prep import load_and_split
import phase3_policy_engine.cost_config as cc
from phase3_policy_engine.policy_engine import decide_single, expected_costs
from phase5_explainability.shap_explainer import explain_batch
from reason_generator import build_explanation

_CACHE = {}


def _load_frozen_assets():
    """Lazy-load and cache the frozen model + configs + full dataset (read-only tools)."""
    if "loaded" in _CACHE:
        return _CACHE
    _CACHE["model"] = joblib.load(os.path.join(REPO_ROOT, "models", "final_model.joblib"))
    _CACHE["policy_config"] = json.load(open(os.path.join(REPO_ROOT, "models", "policy_config.json")))
    _CACHE["model_freeze"] = json.load(open(os.path.join(REPO_ROOT, "models", "model_freeze.json")))
    _CACHE["feature_manifest"] = json.load(open(os.path.join(REPO_ROOT, "data", "feature_manifest.json")))
    _CACHE["raw_df"] = pd.read_csv(
        os.path.join(REPO_ROOT, "data", "cod_return_risk_dataset.csv"),
        parse_dates=["timestamp", "finalized_date"],
    )
    d = load_and_split()
    _CACHE["split"] = d
    _CACHE["background"] = d["X_train"].sample(n=200, random_state=42)
    _CACHE["loaded"] = True
    return _CACHE


def get_order_record(split, idx):
    """
    split: 'train' | 'val' | 'test'
    idx: positional index within that split
    Returns raw feature row, identifiers, true label (if available), and
    the frozen model's risk score + frozen policy's decision for this order.
    """
    assets = _load_frozen_assets()
    d = assets["split"]
    X = d[f"X_{split}"]
    y = d[f"y_{split}"]
    ids = d[f"identifiers_{split}"]

    row = X.iloc[[idx]]
    order_id = int(ids.iloc[idx]["order_id"])
    customer_id = ids.iloc[idx]["customer_id"]
    pincode = ids.iloc[idx]["delivery_pincode"]
    order_ts = ids.iloc[idx]["timestamp"]

    p = float(assets["model"].predict_proba(row)[:, 1][0])
    t1 = assets["policy_config"]["thresholds"]["t_approve_flag"]
    t2 = assets["policy_config"]["thresholds"]["t_flag_block"]
    decision_info = decide_single(p, row["order_value"].values[0], t1, t2)

    return {
        "order_id": order_id,
        "customer_id": customer_id,
        "delivery_pincode": pincode,
        "order_timestamp": str(order_ts),
        "features": row.iloc[0].to_dict(),
        "true_label_returned": int(y.iloc[idx]),
        "risk_score": p,
        "decision": decision_info["decision"],
        "thresholds": decision_info["thresholds"],
        "expected_cost_by_action": decision_info["expected_cost"],
    }


def get_shap_reasons(split, idx):
    """SHAP-based reasons for a specific order — reuses Phase 5 exactly."""
    assets = _load_frozen_assets()
    d = assets["split"]
    X = d[f"X_{split}"]
    row_df = X.iloc[[idx]]

    shap_row_df, base_value, check = explain_batch(assets["model"], assets["background"], row_df)
    shap_row = shap_row_df.iloc[0]
    raw_row = row_df.iloc[0]

    p = float(assets["model"].predict_proba(row_df)[:, 1][0])
    t1 = assets["policy_config"]["thresholds"]["t_approve_flag"]
    t2 = assets["policy_config"]["thresholds"]["t_flag_block"]
    decision_info = decide_single(p, row_df["order_value"].values[0], t1, t2)

    explanation = build_explanation(
        order_id=None, decision=decision_info["decision"], risk_score=p,
        shap_row=shap_row, raw_row=raw_row, thresholds={"t_approve_flag": t1, "t_flag_block": t2},
    )
    explanation["reconstruction_check"] = check
    return explanation


def get_customer_history(customer_id, as_of_timestamp, max_orders=5):
    """Point-in-time-safe customer order history — real past orders, not just a summary stat."""
    assets = _load_frozen_assets()
    raw = assets["raw_df"]
    as_of_timestamp = pd.Timestamp(as_of_timestamp)

    cust_orders = raw[raw["customer_id"] == customer_id].copy()
    matured_mask = (cust_orders["timestamp"] < as_of_timestamp) & (cust_orders["finalized_date"] <= as_of_timestamp)
    past = cust_orders[matured_mask].sort_values("timestamp", ascending=False)
    recent = past.head(max_orders)

    history = [
        {
            "order_id": int(r["order_id"]),
            "timestamp": str(r["timestamp"]),
            "category": r["category"],
            "order_value": float(r["order_value"]),
            "returned": bool(r["returned"]),
        }
        for _, r in recent.iterrows()
    ]
    return_rate = float(past["returned"].mean()) if len(past) else None
    return {
        "customer_id": customer_id,
        "total_matured_orders_as_of": int(matured_mask.sum()),
        "recent_orders_shown": len(history),
        "recent_orders": history,
        "historical_return_rate_as_of": return_rate,
        "note": "Point-in-time safe: only orders placed and matured strictly before this "
                "order's own timestamp are shown, matching the model's own feature rule.",
    }


def get_pincode_history(pincode, as_of_timestamp, max_orders=5):
    """Point-in-time-safe pincode history — same discipline as customer history."""
    assets = _load_frozen_assets()
    raw = assets["raw_df"]
    as_of_timestamp = pd.Timestamp(as_of_timestamp)

    pin_orders = raw[raw["delivery_pincode"] == pincode].copy()
    matured_mask = (pin_orders["timestamp"] < as_of_timestamp) & (pin_orders["finalized_date"] <= as_of_timestamp)
    past = pin_orders[matured_mask].sort_values("timestamp", ascending=False)
    tier = pin_orders["pincode_tier"].iloc[0] if len(pin_orders) else None
    recent = past.head(max_orders)

    recent_list = [
        {"order_id": int(r["order_id"]), "timestamp": str(r["timestamp"]),
         "category": r["category"], "returned": bool(r["returned"])}
        for _, r in recent.iterrows()
    ]
    return {
        "pincode": pincode,
        "pincode_tier": tier,
        "total_matured_orders_as_of": int(matured_mask.sum()),
        "historical_rto_rate_as_of": float(past["returned"].mean()) if len(past) else None,
        "recent_orders": recent_list,
    }


def get_policy_context():
    """Policy/cost context for the Policy Analyst Agent — re-exposes Phase 3/4 config as-is."""
    assets = _load_frozen_assets()
    return {
        "thresholds": assets["policy_config"]["thresholds"],
        "cost_assumptions": cc.as_dict(),
        "validation_action_rates": assets["policy_config"]["optimization"]["validation_action_rates"],
        "validation_avg_cost_per_order": assets["policy_config"]["optimization"]["validation_avg_cost_per_order"],
        "baseline_comparison_validation": assets["policy_config"]["baseline_comparison_validation"],
    }


def get_model_freeze_info():
    assets = _load_frozen_assets()
    return assets["model_freeze"]