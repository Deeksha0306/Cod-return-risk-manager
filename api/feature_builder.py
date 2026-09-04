import os
import sys
import numpy as np
import pandas as pd

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO_ROOT, "phase1_data_integrity"))
from leakage_audit import TIER_BASE_RTO_RATE, MIN_MATURED_FOR_TRUST  # noqa: E402


def compute_point_in_time_features(raw_df, customer_id, delivery_pincode, pincode_tier, as_of_ts):
    """
    Mirrors generate_dataset.py's own history-construction rule exactly:
    a history entry counts only if it was PLACED strictly before this
    order AND already FINALIZED (matured) by this order's timestamp.
    """
    as_of_ts = pd.Timestamp(as_of_ts)

    cust_orders = raw_df[raw_df["customer_id"] == customer_id]
    cust_matured = cust_orders[
        (cust_orders["timestamp"] < as_of_ts) & (cust_orders["finalized_date"] <= as_of_ts)
    ]
    is_first_order = int(len(cust_matured) == 0)
    customer_matured_orders_count = int(len(cust_matured))
    customer_past_return_rate = float(cust_matured["returned"].mean()) if len(cust_matured) else np.nan

    pin_orders = raw_df[raw_df["delivery_pincode"] == delivery_pincode]
    pin_matured = pin_orders[
        (pin_orders["timestamp"] < as_of_ts) & (pin_orders["finalized_date"] <= as_of_ts)
    ]
    pincode_matured_orders_count = int(len(pin_matured))
    if pincode_matured_orders_count >= MIN_MATURED_FOR_TRUST:
        pincode_hist_rto_rate = float(pin_matured["returned"].mean())
        pincode_rate_is_estimated = 1
    else:
        pincode_hist_rto_rate = TIER_BASE_RTO_RATE[pincode_tier]
        pincode_rate_is_estimated = 0

    return {
        "is_first_order": is_first_order,
        "customer_matured_orders_count": customer_matured_orders_count,
        "customer_past_return_rate": customer_past_return_rate,
        "pincode_matured_orders_count": pincode_matured_orders_count,
        "pincode_hist_rto_rate": pincode_hist_rto_rate,
        "pincode_rate_is_estimated": pincode_rate_is_estimated,
    }


def build_feature_row(req, raw_df):
    """req: ScoreRequest. Returns (feature_row_dict, resolved_timestamp)."""
    ts = req.order_timestamp or pd.Timestamp.utcnow().tz_localize(None)
    ts = pd.Timestamp(ts)

    pit_feats = compute_point_in_time_features(
        raw_df, req.customer_id, req.delivery_pincode, req.pincode_tier, ts
    )

    row = {
        "category": req.category,
        "device_type": req.device_type,
        "pincode_tier": req.pincode_tier,
        "order_value": req.order_value,
        "discount_percent": req.discount_percent,
        "item_count": req.item_count,
        "coupon_used": int(req.coupon_used),
        "hour_of_day": ts.hour,
        "day_of_week": ts.weekday(),
        **pit_feats,
    }
    return row, ts