import os
import sys
import json
import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Add repository root so package-qualified imports resolve
sys.path.insert(0, REPO_ROOT)

# Add directories containing standalone modules
for directory in [
    "api",
    "src",
    "phase3_policy_engine",
    "phase5_explainability",
    "agents",
    "audit",
]:
    sys.path.insert(0, os.path.join(REPO_ROOT, directory))

from schemas import ScoreRequest, ScoreResponse, ScenarioRequest
from feature_builder import build_feature_row
from data_prep import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from policy_engine import decide_single
from shap_explainer import explain_batch
from reason_generator import build_explanation
import risk_investigation_agent as ria
import policy_analyst_agent as paa
import monitoring_agent as ma

sys.path.insert(0, os.path.join(REPO_ROOT, "audit"))
import audit_db

FEATURE_COLS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

app = FastAPI(
    title="COD Return-Risk Manager API",
    description="Predicts RTO probability for COD orders and returns a cost-aware "
                "APPROVE/FLAG/BLOCK decision from the frozen deterministic policy engine.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Load frozen artifacts ONCE at startup — this IS the model_freeze.json
# contract: nothing below this line ever retrains or re-tunes anything.
# ---------------------------------------------------------------------------
_MODEL = joblib.load(os.path.join(REPO_ROOT, "models", "final_model.joblib"))
_POLICY_CONFIG = json.load(open(os.path.join(REPO_ROOT, "models", "policy_config.json")))
_MODEL_CARD = json.load(open(os.path.join(REPO_ROOT, "models", "model_card.json")))
_MODEL_FREEZE = json.load(open(os.path.join(REPO_ROOT, "models", "model_freeze.json")))
_RAW_DF = pd.read_csv(
    os.path.join(REPO_ROOT, "data", "cod_return_risk_dataset.csv"),
    parse_dates=["timestamp", "finalized_date"],
)

from data_prep import load_and_split  # noqa: E402
_SPLIT = load_and_split()
_BACKGROUND = _SPLIT["X_train"].sample(n=200, random_state=42)

_T1 = _POLICY_CONFIG["thresholds"]["t_approve_flag"]
_T2 = _POLICY_CONFIG["thresholds"]["t_flag_block"]
_MODEL_VERSION = f"{_MODEL_CARD['model_family']} frozen_at={_MODEL_FREEZE['frozen_at']}"
_POLICY_VERSION = f"thresholds=({_T1},{_T2}) created_at={_POLICY_CONFIG['created_at']}"


@app.get("/health")
def health():
    return {"status": "ok", "model_version": _MODEL_VERSION, "policy_version": _POLICY_VERSION}


@app.get("/model-info")
def model_info():
    return {
        "model_version": _MODEL_VERSION,
        "policy_version": _POLICY_VERSION,
        "thresholds": _POLICY_CONFIG["thresholds"],
        "walk_forward_stability": _MODEL_FREEZE["walk_forward_stability"],
        "known_issues": _MODEL_FREEZE.get("known_issues", []),
        "feature_manifest": "data/feature_manifest.json",
    }


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    try:
        row, resolved_ts = build_feature_row(req, _RAW_DF)
        row_df = pd.DataFrame([row])[FEATURE_COLS]
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Feature construction failed: missing {e}")

    p = float(_MODEL.predict_proba(row_df)[:, 1][0])
    decision_info = decide_single(p, req.order_value, _T1, _T2)

    shap_df, base_value, check = explain_batch(_MODEL, _BACKGROUND, row_df)
    explanation = build_explanation(
        order_id=req.order_id, decision=decision_info["decision"], risk_score=p,
        shap_row=shap_df.iloc[0], raw_row=row_df.iloc[0],
        thresholds={"t_approve_flag": _T1, "t_flag_block": _T2},
    )

    computed_features = {
        "is_first_order": row["is_first_order"],
        "customer_matured_orders_count": row["customer_matured_orders_count"],
        "customer_past_return_rate": (
            None if pd.isna(row["customer_past_return_rate"]) else row["customer_past_return_rate"]
        ),
        "pincode_matured_orders_count": row["pincode_matured_orders_count"],
        "pincode_hist_rto_rate": row["pincode_hist_rto_rate"],
        "pincode_rate_is_estimated": row["pincode_rate_is_estimated"],
        "hour_of_day": row["hour_of_day"],
        "day_of_week": row["day_of_week"],
    }

    reasons_payload = {
        "risk_increasing_factors": explanation["risk_increasing_factors"],
        "risk_decreasing_factors": explanation["risk_decreasing_factors"],
    }

    # Phase 8: log this decision to the tamper-evident audit ledger — every /score call,
    # not a sample. This is what makes the decision traceable after the fact.
    audit_db.log_score_decision(
        order_id=req.order_id,
        model_version=_MODEL_VERSION,
        policy_version=_POLICY_VERSION,
        risk_score=round(p, 4),
        thresholds={"approve_flag": _T1, "flag_block": _T2},
        decision=decision_info["decision"],
        expected_cost=decision_info["expected_cost"],
        reasons=reasons_payload,
        input_features=req.model_dump(mode="json"),
    )

    return ScoreResponse(
        order_id=req.order_id,
        risk_score=round(p, 4),
        decision=decision_info["decision"],
        thresholds={"approve_flag": _T1, "flag_block": _T2},
        expected_cost=decision_info["expected_cost"],
        reasons=reasons_payload,
        computed_features=computed_features,
        model_version=_MODEL_VERSION,
        policy_version=_POLICY_VERSION,
    )

@app.get("/investigate/{split}/{idx}")
def investigate(split: str, idx: int):
    """Demo/backtest endpoint: investigates an EXISTING historical order by split+position
    (train/val/test are the only known references in this sandbox — a production deployment
    would key this by real order_id via the audit log)."""
    if split not in ("train", "val", "test"):
        raise HTTPException(status_code=400, detail="split must be one of train/val/test")
    n = len(_SPLIT[f"X_{split}"])
    if not (0 <= idx < n):
        raise HTTPException(status_code=404, detail=f"idx out of range for split '{split}' (0..{n - 1})")
    result = ria.investigate(split, idx)
    audit_db.log_agent_invocation(
        agent_name="RiskInvestigationAgent", reference=f"{split}/{idx}",
        output_summary={"order_id": result["order_id"], "decision": result["decision"],
                         "risk_score": result["risk_score"]},
        order_id=result["order_id"], model_version=_MODEL_VERSION, policy_version=_POLICY_VERSION,
    )
    return result


@app.post("/policy/simulate")
def simulate_policy(req: ScenarioRequest):
    valid_keys = {"FIXED_LOGISTICS_COST_RTO", "DAMAGE_RATE", "MARGIN_RATE", "BLOCK_RECOVERY_RATE",
                  "REVIEW_COST", "REVIEW_EFFECTIVENESS", "REVIEW_CAPACITY_FRACTION"}
    bad_keys = set(req.overrides) - valid_keys
    if bad_keys:
        raise HTTPException(status_code=400, detail=f"Unknown cost assumption keys: {bad_keys}")
    result = paa.analyze_scenario(req.scenario_name, req.overrides)
    audit_db.log_agent_invocation(
        agent_name="PolicyAnalystAgent", reference=req.scenario_name,
        output_summary={"overrides": req.overrides, "cost_pct_change": result["cost_pct_change"]},
        model_version=_MODEL_VERSION, policy_version=_POLICY_VERSION,
    )
    return result


@app.get("/monitoring")
def monitoring():
    result = ma.run_checks()
    audit_db.log_agent_invocation(
        agent_name="MonitoringAgent", reference="scheduled_check",
        output_summary={"overall_recommendation": result["overall_recommendation"],
                         "n_high": result["n_high_severity"], "n_medium": result["n_medium_severity"]},
        model_version=_MODEL_VERSION, policy_version=_POLICY_VERSION,
    )
    return result


@app.get("/audit/recent")
def audit_recent(n: int = 20):
    return audit_db.get_recent(n)


@app.get("/audit/order/{order_id}")
def audit_by_order(order_id: int):
    records = audit_db.get_by_order_id(order_id)
    if not records:
        raise HTTPException(status_code=404, detail=f"No audit records found for order_id {order_id}")
    return records


@app.get("/audit/verify")
def audit_verify():
    return audit_db.verify_integrity()