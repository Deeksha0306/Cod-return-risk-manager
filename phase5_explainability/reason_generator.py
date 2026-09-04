import os
import sys

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO_ROOT, "phase1_data_integrity"))
import json

FEATURE_MANIFEST = json.load(open(os.path.join(REPO_ROOT, "data", "feature_manifest.json")))


def _fmt_pct(x):
    return f"{x * 100:.1f}%"


TEMPLATES = {
    "category": lambda v, row: f"Order category is '{v}'",
    "device_type": lambda v, row: f"Order placed via {v}",
    "pincode_tier": lambda v, row: f"Delivery pincode is in the '{v}' tier",
    "order_value": lambda v, row: f"Order value is ₹{v:.0f}",
    "discount_percent": lambda v, row: f"Order used a {v:.0f}% discount",
    "item_count": lambda v, row: f"Order contains {int(v)} item(s)",
    "coupon_used": lambda v, row: "A coupon was used" if v == 1 else "No coupon was used",
    "hour_of_day": lambda v, row: f"Order placed at {int(v)}:00",
    "day_of_week": lambda v, row: f"Order placed on {['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][int(v)]}",
    "is_first_order": lambda v, row: (
        "This is the customer's first order (no purchase history)" if v == 1
        else "This is a repeat customer"
    ),
    "customer_matured_orders_count": lambda v, row: f"Customer has {int(v)} prior matured order(s)",
    "customer_past_return_rate": lambda v, row: (
        f"Customer's historical return rate is {_fmt_pct(v)}" if v == v else "Customer has no return history yet"
    ),
    "pincode_matured_orders_count": lambda v, row: f"This pincode has {int(v)} prior matured order(s) on record",
    "pincode_hist_rto_rate": lambda v, row: f"This pincode's historical RTO rate is {_fmt_pct(v)}",
    "pincode_rate_is_estimated": lambda v, row: (
        "based on actual pincode history" if v == 1
        else "based on a tier-level estimate (pincode has too little history yet)"
    ),
}


def render_reason(feature, shap_value, raw_value, row):
    """Returns a single human-readable sentence for one feature's contribution."""
    template = TEMPLATES.get(feature)
    base_text = template(raw_value, row) if template else f"{feature} = {raw_value}"
    direction = "increases" if shap_value > 0 else "decreases"
    return f"{base_text} — {direction} return risk (impact: {shap_value:+.3f} logit)"


def top_reasons(shap_row, raw_row, k=4):
    """
    shap_row: pandas Series, {feature: signed shap value in logit space}
    raw_row: pandas Series, the original raw feature values for this order
    Returns (risk_increasing_reasons, risk_decreasing_reasons), each a list
    of rendered sentences, sorted by |impact| descending, top k each.
    """
    sorted_feats = shap_row.abs().sort_values(ascending=False).index.tolist()

    increasing, decreasing = [], []
    for feat in sorted_feats:
        val = shap_row[feat]
        if abs(val) < 1e-4:
            continue
        sentence = render_reason(feat, val, raw_row[feat], raw_row)
        if val > 0 and len(increasing) < k:
            increasing.append(sentence)
        elif val < 0 and len(decreasing) < k:
            decreasing.append(sentence)
        if len(increasing) >= k and len(decreasing) >= k:
            break

    return increasing, decreasing


def build_explanation(order_id, decision, risk_score, shap_row, raw_row, thresholds):
    increasing, decreasing = top_reasons(shap_row, raw_row)
    return {
        "order_id": int(order_id) if order_id is not None else None,
        "decision": decision,
        "risk_score": round(float(risk_score), 4),
        "thresholds": thresholds,
        "risk_increasing_factors": increasing,
        "risk_decreasing_factors": decreasing,
        "disclaimer": "Generated directly from this order's own feature values and the frozen "
                      "model's SHAP attribution. No external or fabricated evidence is used.",
    }