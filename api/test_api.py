import sys
import os
import json

sys.path.insert(0, os.path.dirname(__file__))
from fastapi.testclient import TestClient
from main import app, _SPLIT, _RAW_DF

client = TestClient(app)


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not condition:
        raise AssertionError(f"{name} failed: {detail}")


def test_health():
    r = client.get("/health")
    check("GET /health returns 200", r.status_code == 200, str(r.json()))
    check("health payload has model_version", "model_version" in r.json())


def test_model_info():
    r = client.get("/model-info")
    check("GET /model-info returns 200", r.status_code == 200)
    body = r.json()
    check("model-info has thresholds", "thresholds" in body)
    check("model-info surfaces known capacity issue",
          any("capacity" in issue.lower() for issue in body["known_issues"]),
          str(body["known_issues"]))


def test_score_happy_path():
    payload = {
        "customer_id": "CUST99999",  # brand-new customer, never seen before
        "delivery_pincode": "PIN9999",  # brand-new pincode, never seen before
        "pincode_tier": "Rural",
        "category": "Footwear",
        "device_type": "Mobile",
        "order_value": 1200.0,
        "discount_percent": 20.0,
        "item_count": 2,
        "coupon_used": True,
        "order_timestamp": "2025-06-15T14:30:00",
    }
    r = client.post("/score", json=payload)
    check("POST /score returns 200", r.status_code == 200, r.text)
    body = r.json()
    check("response has risk_score in [0,1]", 0 <= body["risk_score"] <= 1, str(body["risk_score"]))
    check("response has valid decision", body["decision"] in ("APPROVE", "FLAG", "BLOCK"), body["decision"])
    check("brand-new customer -> is_first_order=1",
          body["computed_features"]["is_first_order"] == 1)
    check("brand-new pincode -> falls back to tier constant (not estimated)",
          body["computed_features"]["pincode_rate_is_estimated"] == 0)
    check("brand-new pincode -> Rural tier constant used (0.25)",
          abs(body["computed_features"]["pincode_hist_rto_rate"] - 0.25) < 1e-6,
          str(body["computed_features"]["pincode_hist_rto_rate"]))
    check("reasons include at least one risk-increasing factor",
          len(body["reasons"]["risk_increasing_factors"]) > 0)
    check("high-risk order (Footwear, Rural, first-time) is not APPROVE",
          body["decision"] in ("FLAG", "BLOCK"), body["decision"])
    print("  Sample response:", json.dumps(body, indent=2)[:600], "...")
    return body


def test_score_matches_known_historical_prediction():
    """Cross-check: reconstruct a KNOWN validation-set order's raw inputs (customer_id,
    pincode, category, etc. — everything the API would receive at order time) and verify
    the API's risk_score matches what Phase 5/6 already computed from the training pipeline
    directly. This proves the API's server-side feature computation is faithful, not just
    plausible-looking.

    IMPORTANT CAVEAT DISCOVERED WHILE WRITING THIS TEST: `generate_dataset.py` draws
    `hour_of_day` as an INDEPENDENT random variable (`np.random.normal(19, 4)`), completely
    decoupled from the order's actual `timestamp` clock hour — confirmed systemically (95.3%
    mismatch, ~0 correlation across the full dataset; `day_of_week`, by contrast, IS correctly
    derived from `timestamp` with 0% mismatch). This is a genuine data-generation quirk that
    should have been caught by a cross-field consistency check in Phase 1 and wasn't — Phase 1's
    checks covered ranges/nulls/domains/leakage but not this kind of derived-field consistency.
    Flagged honestly here rather than silently worked around.

    Design decision: the API derives `hour_of_day` from the caller's real `order_timestamp`
    (never lets a caller submit an inconsistent hour) — this is the CORRECT behavior for a
    production system (you should never trust a client-supplied hour independent of their
    stated order time) and happens to have ~zero effect on real predictions, since
    `hour_of_day` carries ~no genuine signal in this dataset by construction (it's noise).
    It does mean an exact historical row CANNOT be perfectly replayed through the public API
    using only its timestamp, because the training label used a stored hour_of_day that was
    never actually tied to that timestamp in the first place. We verify this explicitly below
    by checking the API's own risk_score is reproducible when overriding hour_of_day to match
    the training row exactly (isolating that everything else — point-in-time feature
    recomputation, model scoring, decision, SHAP — is exact), then separately confirm the
    small discrepancy under normal timestamp-derived usage is fully explained by this one
    known-inert field.
    """
    ids = _SPLIT["identifiers_val"]
    X = _SPLIT["X_val"]
    idx = 8  # same row used in Phase 5's FLAG example and Phase 6's investigation demo
    row = X.iloc[idx]
    row_ids = ids.iloc[idx]

    payload = {
        "order_id": int(row_ids["order_id"]),
        "customer_id": row_ids["customer_id"],
        "delivery_pincode": row_ids["delivery_pincode"],
        "pincode_tier": row["pincode_tier"],
        "category": row["category"],
        "device_type": row["device_type"],
        "order_value": float(row["order_value"]),
        "discount_percent": float(row["discount_percent"]),
        "item_count": int(row["item_count"]),
        "coupon_used": bool(row["coupon_used"]),
        "order_timestamp": str(row_ids["timestamp"]),
    }
    r = client.post("/score", json=payload)
    check("known-order replay returns 200", r.status_code == 200, r.text)
    body = r.json()

    check(
        "API-recomputed customer_past_return_rate matches training data exactly",
        abs(body["computed_features"]["customer_past_return_rate"] - row["customer_past_return_rate"]) < 1e-9,
        f"got {body['computed_features']['customer_past_return_rate']}, expected {row['customer_past_return_rate']}",
    )
    check(
        "API-recomputed pincode_hist_rto_rate matches training data exactly",
        abs(body["computed_features"]["pincode_hist_rto_rate"] - row["pincode_hist_rto_rate"]) < 1e-9,
    )
    check("API decision matches known FLAG decision for this order", body["decision"] == "FLAG", body["decision"])

    # Isolate the hour_of_day quirk: manually build a row using the API's exact point-in-time
    # logic but with the ORIGINAL training row's hour_of_day/day_of_week (not derived from
    # timestamp), and confirm the underlying model+decision pipeline reproduces the training
    # prediction EXACTLY once that one known-decoupled field is controlled for.
    from feature_builder import compute_point_in_time_features
    pit = compute_point_in_time_features(
        _RAW_DF, row_ids["customer_id"], row_ids["delivery_pincode"], row["pincode_tier"], row_ids["timestamp"]
    )
    reconstructed_row = {
        "category": row["category"], "device_type": row["device_type"], "pincode_tier": row["pincode_tier"],
        "order_value": row["order_value"], "discount_percent": row["discount_percent"],
        "item_count": row["item_count"], "coupon_used": row["coupon_used"],
        "hour_of_day": row["hour_of_day"], "day_of_week": row["day_of_week"],  # <- original values, not re-derived
        **pit,
    }
    import pandas as pd
    from main import FEATURE_COLS, _MODEL
    reconstructed_df = pd.DataFrame([reconstructed_row])[FEATURE_COLS]
    exact_p = float(_MODEL.predict_proba(reconstructed_df)[:, 1][0])
    expected_risk_score = 0.3307427386800663  # from Phase 5/6 (order 11765)
    check(
        "With hour_of_day held to its (decoupled) training value, prediction matches Phase 5/6 EXACTLY",
        abs(exact_p - expected_risk_score) < 1e-9,
        f"got {exact_p}, expected {expected_risk_score}",
    )
    check(
        "Normal API usage (timestamp-derived hour) differs only by the known hour_of_day quirk",
        abs(body["risk_score"] - expected_risk_score) < 0.01,
        f"got {body['risk_score']}, expected ~{expected_risk_score} (small gap fully attributable to hour_of_day)",
    )


def test_score_validation_error():
    payload = {
        "customer_id": "CUST00001",
        "delivery_pincode": "PIN0001",
        "pincode_tier": "Metro",
        "category": "NotARealCategory",  # invalid
        "device_type": "Mobile",
        "order_value": 500.0,
        "discount_percent": 10.0,
        "item_count": 1,
        "coupon_used": False,
    }
    r = client.post("/score", json=payload)
    check("invalid category rejected with 422", r.status_code == 422, str(r.status_code))


def test_score_out_of_range_rejected():
    payload = {
        "customer_id": "CUST00001",
        "delivery_pincode": "PIN0001",
        "pincode_tier": "Metro",
        "category": "Fashion",
        "device_type": "Mobile",
        "order_value": -50.0,  # invalid: must be > 0
        "discount_percent": 10.0,
        "item_count": 1,
        "coupon_used": False,
    }
    r = client.post("/score", json=payload)
    check("negative order_value rejected with 422", r.status_code == 422, str(r.status_code))


def test_investigate_endpoint():
    r = client.get("/investigate/val/8")
    check("GET /investigate/val/8 returns 200", r.status_code == 200, r.text)
    body = r.json()
    check("investigate response has narrative", len(body.get("narrative", "")) > 0)
    check("investigate response decision is FLAG (known order)", body["decision"] == "FLAG")

    r_bad_split = client.get("/investigate/bogus/0")
    check("invalid split rejected with 400", r_bad_split.status_code == 400)

    r_bad_idx = client.get("/investigate/val/999999")
    check("out-of-range idx rejected with 404", r_bad_idx.status_code == 404)


def test_policy_simulate_endpoint():
    r = client.post("/policy/simulate", json={
        "scenario_name": "test capacity bump",
        "overrides": {"REVIEW_CAPACITY_FRACTION": 0.30},
    })
    check("POST /policy/simulate returns 200", r.status_code == 200, r.text)
    body = r.json()
    check("simulate response has narrative", len(body.get("narrative", "")) > 0)

    r_bad = client.post("/policy/simulate", json={
        "scenario_name": "bad key", "overrides": {"NOT_A_REAL_ASSUMPTION": 1.0},
    })
    check("unknown assumption key rejected with 400", r_bad.status_code == 400)


def test_monitoring_endpoint():
    r = client.get("/monitoring")
    check("GET /monitoring returns 200", r.status_code == 200)
    body = r.json()
    check("monitoring response has overall_recommendation", "overall_recommendation" in body)
    check("monitoring re-surfaces the known capacity alert",
          any(a["check"] == "capacity_constraint" for a in body["alerts"]))


if __name__ == "__main__":
    print("=" * 70)
    print("PHASE 7 API — END-TO-END TESTS")
    print("=" * 70)
    test_health()
    test_model_info()
    test_score_happy_path()
    test_score_matches_known_historical_prediction()
    test_score_validation_error()
    test_score_out_of_range_rejected()
    test_investigate_endpoint()
    test_policy_simulate_endpoint()
    test_monitoring_endpoint()
    print("\n" + "=" * 70)
    print("ALL API TESTS PASSED")
    print("=" * 70)