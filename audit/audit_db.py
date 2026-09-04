import os
import sqlite3
import json
import hashlib
import uuid
import datetime
import threading
from contextlib import closing

DB_PATH = os.path.join(os.path.dirname(__file__), "audit_log.db")
_lock = threading.Lock()  # SQLite + naive concurrent access from a demo API process


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _lock, closing(_connect()) as conn:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    order_id INTEGER,
                    model_version TEXT,
                    policy_version TEXT,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_order_id ON audit_log(order_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_event_type ON audit_log(event_type)")


def _get_last_hash(conn):
    row = conn.execute("SELECT record_hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
    return row["record_hash"] if row else "GENESIS"


def _compute_hash(prev_hash, event_id, event_type, timestamp, order_id, model_version, policy_version, payload_json):
    canonical = json.dumps({
        "prev_hash": prev_hash, "event_id": event_id, "event_type": event_type,
        "timestamp": timestamp, "order_id": order_id, "model_version": model_version,
        "policy_version": policy_version, "payload_json": payload_json,
    }, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _insert(event_type, order_id, model_version, policy_version, payload):
    init_db()
    event_id = str(uuid.uuid4())
    timestamp = datetime.datetime.now().isoformat(timespec="seconds")
    payload_json = json.dumps(payload, default=str, sort_keys=True)

    with _lock, closing(_connect()) as conn:
        with conn:
            prev_hash = _get_last_hash(conn)
            record_hash = _compute_hash(
                prev_hash, event_id, event_type, timestamp, order_id, model_version, policy_version, payload_json
            )
            conn.execute(
                "INSERT INTO audit_log (event_id, event_type, timestamp, order_id, model_version, "
                "policy_version, payload_json, prev_hash, record_hash) VALUES (?,?,?,?,?,?,?,?,?)",
                (event_id, event_type, timestamp, order_id, model_version, policy_version,
                 payload_json, prev_hash, record_hash),
            )
    return event_id


def log_score_decision(order_id, model_version, policy_version, risk_score, thresholds,
                        decision, expected_cost, reasons, input_features):
    """Required fields per Phase 8 spec: order_id, timestamp (auto), model/policy version,
    score, thresholds, decision, reasons — all captured. input_features/expected_cost
    included too, for full reproducibility of the decision, not just its label."""
    payload = {
        "risk_score": risk_score, "thresholds": thresholds, "decision": decision,
        "expected_cost": expected_cost, "reasons": reasons, "input_features": input_features,
    }
    return _insert("SCORE_DECISION", order_id, model_version, policy_version, payload)


def log_agent_invocation(agent_name, reference, output_summary, order_id=None,
                          model_version=None, policy_version=None):
    payload = {"agent_name": agent_name, "reference": reference, "output_summary": output_summary}
    return _insert("AGENT_INVOCATION", order_id, model_version, policy_version, payload)


def get_recent(n=20):
    init_db()
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (n,)).fetchall()
    return [dict(r) for r in rows]


def get_by_order_id(order_id):
    init_db()
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT * FROM audit_log WHERE order_id = ? ORDER BY id ASC", (order_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_all():
    init_db()
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT * FROM audit_log ORDER BY id ASC").fetchall()
    return [dict(r) for r in rows]


def verify_integrity():
    """
    Walks the entire chain from the beginning, recomputing each record's
    hash from its stored fields and the PREVIOUS record's hash, and
    compares to what's stored. Returns a report — does not raise, so
    callers (e.g. a monitoring dashboard) can display findings rather
    than crash.
    """
    rows = get_all()
    expected_prev = "GENESIS"
    breaks = []
    for row in rows:
        recomputed = _compute_hash(
            expected_prev, row["event_id"], row["event_type"], row["timestamp"],
            row["order_id"], row["model_version"], row["policy_version"], row["payload_json"],
        )
        if row["prev_hash"] != expected_prev:
            breaks.append({"id": row["id"], "issue": "prev_hash does not match previous record's actual hash",
                            "expected_prev_hash": expected_prev, "stored_prev_hash": row["prev_hash"]})
        if recomputed != row["record_hash"]:
            breaks.append({"id": row["id"], "issue": "record_hash does not match recomputed hash "
                                                       "(row content was likely altered after logging)",
                            "expected_hash": recomputed, "stored_hash": row["record_hash"]})
        expected_prev = row["record_hash"]

    return {
        "total_records": len(rows),
        "chain_intact": len(breaks) == 0,
        "breaks": breaks,
    }


if __name__ == "__main__":
    init_db()
    print(f"Audit DB initialized at {DB_PATH}")
    print(json.dumps(verify_integrity(), indent=2))