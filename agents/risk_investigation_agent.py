import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
import tools


def _customer_narrative(order, history):
    if history["total_matured_orders_as_of"] == 0:
        return "This is the customer's first matured order — no purchase history is available to assess."
    recent = history["recent_orders"]
    n_returned = sum(1 for o in recent if o["returned"])
    lines = [
        f"Customer has {history['total_matured_orders_as_of']} matured order(s) as of this order's "
        f"placement time, with a historical return rate of {history['historical_return_rate_as_of']:.1%}.",
        f"Of the {len(recent)} most recent (shown), {n_returned} were returned: " + ", ".join(
            f"{o['category']} order (₹{o['order_value']:.0f}, {'returned' if o['returned'] else 'kept'})"
            for o in recent
        ) + ".",
    ]
    return " ".join(lines)


def _pincode_narrative(pincode_info):
    if pincode_info["total_matured_orders_as_of"] == 0:
        return (f"Delivery pincode {pincode_info['pincode']} ({pincode_info['pincode_tier']} tier) has no "
                f"matured order history yet as of this order's placement time — risk relies on the tier-level prior.")
    return (
        f"Delivery pincode {pincode_info['pincode']} ({pincode_info['pincode_tier']} tier) has "
        f"{pincode_info['total_matured_orders_as_of']} matured order(s) on record, with a historical RTO "
        f"rate of {pincode_info['historical_rto_rate_as_of']:.1%}."
    )


def assert_no_override(report):
    """Runtime guarantee: the agent's reported decision is exactly the engine's decision."""
    engine_decision = report["_engine_decision_raw"]
    agent_decision = report["decision"]
    assert engine_decision == agent_decision, (
        "INTEGRITY VIOLATION: Risk Investigation Agent must never alter the deterministic "
        "policy engine's decision. This should be structurally impossible — investigate immediately."
    )
    return True


def investigate(split, idx):
    order = tools.get_order_record(split, idx)
    shap_explanation = tools.get_shap_reasons(split, idx)
    customer_history = tools.get_customer_history(order["customer_id"], order["order_timestamp"])
    pincode_history = tools.get_pincode_history(order["delivery_pincode"], order["order_timestamp"])

    narrative = (
        f"Order {order['order_id']} ({order['features']['category']}, ₹{order['features']['order_value']:.0f}, "
        f"placed {order['order_timestamp']}) was scored at {order['risk_score']:.1%} predicted return "
        f"probability by the frozen model, resulting in a **{order['decision']}** decision under the current "
        f"thresholds (approve below {order['thresholds']['approve_flag']:.0%}, block at or above "
        f"{order['thresholds']['flag_block']:.0%}). "
        + _customer_narrative(order, customer_history) + " "
        + _pincode_narrative(pincode_history) + " "
        + f"The strongest risk-increasing factor identified by SHAP is: "
        f"{shap_explanation['risk_increasing_factors'][0] if shap_explanation['risk_increasing_factors'] else 'none material'}. "
        + f"The strongest risk-decreasing factor is: "
        f"{shap_explanation['risk_decreasing_factors'][0] if shap_explanation['risk_decreasing_factors'] else 'none material'}."
    )

    report = {
        "order_id": order["order_id"],
        "risk_score": order["risk_score"],
        "decision": order["decision"],  # <- copied verbatim from the engine, never computed here
        "_engine_decision_raw": order["decision"],  # duplicated on purpose for the integrity assertion below
        "expected_cost_by_action": order["expected_cost_by_action"],
        "shap_reasons": {
            "risk_increasing_factors": shap_explanation["risk_increasing_factors"],
            "risk_decreasing_factors": shap_explanation["risk_decreasing_factors"],
        },
        "customer_evidence": customer_history,
        "pincode_evidence": pincode_history,
        "narrative": narrative,
        "agent_constraints": [
            "This agent cannot override the deterministic policy engine's decision.",
            "This agent cannot invent evidence beyond what tools.py returns.",
        ],
    }
    assert_no_override(report)
    del report["_engine_decision_raw"]
    return report


if __name__ == "__main__":
    import json
    print(json.dumps(investigate("val", 8), indent=2, default=str))