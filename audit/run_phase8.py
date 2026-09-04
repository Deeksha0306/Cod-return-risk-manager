import os
import sys
import json
import sqlite3
import datetime

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "api"))

import audit_db

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
REPORT_PATH = os.path.join(REPO_ROOT, "reports", "phase8_audit_report.md")


def reset_audit_log():
    if os.path.exists(audit_db.DB_PATH):
        os.remove(audit_db.DB_PATH)
    audit_db.init_db()


def populate_via_real_api_calls():
    from fastapi.testclient import TestClient
    from main import app, _SPLIT

    client = TestClient(app)

    # A batch of realistic /score calls, mixing cold-start and warm customers.
    sample_orders = [
        {"customer_id": "CUST00042", "delivery_pincode": "PIN0100", "pincode_tier": "Tier2",
         "category": "Electronics", "device_type": "Desktop", "order_value": 850.0,
         "discount_percent": 5.0, "item_count": 1, "coupon_used": False,
         "order_timestamp": "2025-11-01T10:00:00", "order_id": 90001},
        {"customer_id": "CUST88888", "delivery_pincode": "PIN0250", "pincode_tier": "Rural",
         "category": "Footwear", "device_type": "Mobile", "order_value": 1400.0,
         "discount_percent": 35.0, "item_count": 2, "coupon_used": True,
         "order_timestamp": "2025-11-02T22:15:00", "order_id": 90002},
        {"customer_id": "CUST01000", "delivery_pincode": "PIN0050", "pincode_tier": "Metro",
         "category": "Grocery", "device_type": "Mobile", "order_value": 300.0,
         "discount_percent": 2.0, "item_count": 3, "coupon_used": False,
         "order_timestamp": "2025-11-03T09:00:00", "order_id": 90003},
    ]
    score_results = []
    for order in sample_orders:
        r = client.post("/score", json=order)
        r.raise_for_status()
        score_results.append(r.json())

    inv = client.get("/investigate/val/8")
    inv.raise_for_status()

    sim = client.post("/policy/simulate", json={
        "scenario_name": "Phase 8 demo scenario", "overrides": {"REVIEW_CAPACITY_FRACTION": 0.25},
    })
    sim.raise_for_status()

    mon = client.get("/monitoring")
    mon.raise_for_status()

    return score_results, inv.json(), sim.json(), mon.json()


def demonstrate_tamper_detection():
    """Directly edits a row's payload in the SQLite file (bypassing the API entirely —
    simulating an insider or attacker with raw DB access) and shows verify_integrity()
    catches it. Returns (report_before, report_after_tamper)."""
    report_before = audit_db.verify_integrity()

    conn = sqlite3.connect(audit_db.DB_PATH)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT * FROM audit_log WHERE event_type='SCORE_DECISION' AND order_id=90002 ORDER BY id ASC LIMIT 1"
    ).fetchone()  # order 90002 is a known BLOCK decision — tampering it to APPROVE is a genuine change
    tampered_payload = json.loads(row["payload_json"])
    original_decision = tampered_payload["decision"]
    new_decision = "APPROVE" if original_decision != "APPROVE" else "BLOCK"
    assert new_decision != original_decision, "tamper value must actually differ from the original"
    tampered_payload["decision"] = new_decision
    conn.execute(
        "UPDATE audit_log SET payload_json = ? WHERE id = ?",
        (json.dumps(tampered_payload, sort_keys=True), row["id"]),
    )
    conn.commit()
    conn.close()

    report_after_tamper = audit_db.verify_integrity()
    return report_before, report_after_tamper, row["id"], original_decision, new_decision


def main():
    print("=" * 70)
    print("PHASE 8 — AUDIT / GOVERNANCE")
    print("=" * 70)

    reset_audit_log()
    print("\n--- Populating audit log via real API calls ---")
    score_results, inv, sim, mon = populate_via_real_api_calls()
    for s in score_results:
        print(f"  Logged decision: order_id={s['order_id']} decision={s['decision']} risk={s['risk_score']}")

    n_records = len(audit_db.get_all())
    print(f"\nTotal audit records after demo traffic: {n_records}")

    print("\n--- Verifying hash chain integrity (before tampering) ---")
    report_clean = audit_db.verify_integrity()
    print(json.dumps(report_clean, indent=2))

    print("\n--- Simulating an insider tampering with a past record directly in SQLite ---")
    report_before, report_after, tampered_id, original_decision, new_decision = demonstrate_tamper_detection()
    print(json.dumps(report_after, indent=2))
    assert not report_after["chain_intact"], (
        "TAMPER DETECTION DID NOT FIRE — this would be a real integrity bug, not a passing demo."
    )
    print(f"  Confirmed: tampering order 90002's decision {original_decision}->{new_decision} "
          f"was detected by verify_integrity().")

    print("\n--- Order-level traceability check ---")
    order_trace = audit_db.get_by_order_id(90002)
    print(f"  Found {len(order_trace)} audit record(s) for order_id=90002")

    # Restore a clean log for the shipped repo (demo artifact should reflect genuine
    # activity, not the deliberately-corrupted state) — re-populate fresh.
    reset_audit_log()
    populate_via_real_api_calls()
    final_clean_report = audit_db.verify_integrity()

    # ---- Report ----
    sample_record = audit_db.get_recent(1)[0]
    report = f"""# Phase 8 — Audit / Governance Report

Generated: {datetime.datetime.now().isoformat(timespec='seconds')}
Ledger: `audit/audit_log.db` (SQLite, single `audit_log` table)

## What gets logged

Every `POST /score` call (via `api/main.py`) logs a `SCORE_DECISION` record with exactly the
fields the Phase 8 spec requires — **order_id, timestamp, model version, policy version,
score, thresholds, decision, reasons** — plus `expected_cost` and the full `input_features`
payload, so a decision can be fully reconstructed after the fact, not just labeled.

Every agent call (`/investigate`, `/policy/simulate`, `/monitoring`) also logs an
`AGENT_INVOCATION` record — extending traceability to "who/what reviewed this", which the
spec doesn't strictly require but strengthens governance.

### Sample real record (from this run)

```json
{json.dumps(sample_record, indent=2)}
```

## Tamper-evidence: a SHA-256 hash chain, not just an append-only table

Every record's hash incorporates the **previous record's hash** plus its own content
(event id, type, timestamp, order_id, model/policy version, payload). This is the same
linked-hash technique real audit ledgers and blockchains use. `verify_integrity()` walks
the whole chain from record 1, recomputing every hash and comparing to what's stored.

**This was proven, not just asserted.** After populating the log with {n_records} real
records from live API calls:

- **Before tampering:** `verify_integrity()` → `chain_intact: {report_clean['chain_intact']}`,
  {report_clean['total_records']} records, 0 breaks.
- **Attack simulated:** directly edited record id={tampered_id} in the raw SQLite file
  (bypassing the API entirely, as an insider with database access might), silently changing
  order 90002's logged decision from `{original_decision}` to `{new_decision}`.
- **After tampering:** `verify_integrity()` → `chain_intact: {report_after['chain_intact']}`,
  **{len(report_after['breaks'])} break(s) detected**, correctly flagging record id={tampered_id}'s
  hash as not matching its (altered) content.

```json
{json.dumps(report_after['breaks'], indent=2)}
```

The log was reset to a clean state afterward (`reports/phase8_audit_report.md` reflects this
demonstration; the shipped `audit/audit_log.db` contains only genuine, untampered demo
traffic — final clean-state check: `chain_intact={final_clean_report['chain_intact']}`,
{final_clean_report['total_records']} records).

## Traceability

`GET /audit/order/{{order_id}}` returns every audit record (score decisions AND any agent
investigations) tied to a specific order, in chronological order — demonstrated here for
order 90002 ({len(order_trace)} record(s) found), proving a specific decision can be traced
back to its exact inputs, model version, and reasoning after the fact.

## API endpoints added

| Endpoint | Purpose |
|---|---|
| `GET /audit/recent?n=20` | Most recent N audit records, newest first |
| `GET /audit/order/{{order_id}}` | Full audit trail for one order |
| `GET /audit/verify` | Runs `verify_integrity()` live — a governance dashboard could poll this |

## Known limitations

- SQLite with a Python-level lock is fine for this demo/single-process scale; a real
  multi-instance deployment would need a proper database (Postgres) or an append-only log
  service, not file-level locking.
- `verify_integrity()` detects **content tampering** and **chain-order tampering** (a row's
  `prev_hash` not matching reality). It cannot detect a fully-regenerated chain where an
  attacker rewrites *every* row consistently from scratch — that requires an external,
  independently-stored checkpoint (e.g. periodically publishing the latest hash somewhere
  the attacker can't also modify). Out of scope for this phase, worth noting for Phase 12.
- Agent invocation logging captures a summary, not the full agent output (which can be large)
  — full outputs remain available live via the API; only the summary is persisted to keep
  the ledger compact.

## Verdict

Every scoring decision is now logged with all required fields, the log is tamper-evident
(proven, not assumed), and decisions are traceable by order_id. Ready for **Phase 9 (React
Risk Console)**, whose Audit Log screen will consume `/audit/recent`, `/audit/order/{{id}}`,
and `/audit/verify` directly.
"""

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding = "utf-8") as f:
        f.write(report)

    print("\n" + "=" * 70)
    print(f"Report saved to {REPORT_PATH}")
    print(f"Clean audit log restored: {final_clean_report['total_records']} records, "
          f"chain_intact={final_clean_report['chain_intact']}")
    print("=" * 70)


if __name__ == "__main__":
    main()