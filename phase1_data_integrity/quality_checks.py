import pandas as pd
import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
FULL_PATH = os.path.join(DATA_DIR, "cod_return_risk_dataset.csv")
MODELING_PATH = os.path.join(DATA_DIR, "cod_return_risk_modeling.csv")

EXPECTED_COLUMNS = [
    'order_id', 'timestamp', 'customer_id', 'payment_mode', 'order_value',
    'discount_percent', 'category', 'item_count', 'coupon_used', 'device_type',
    'hour_of_day', 'day_of_week', 'delivery_pincode', 'pincode_tier',
    'is_first_order', 'customer_matured_orders_count', 'customer_past_return_rate',
    'pincode_matured_orders_count', 'pincode_hist_rto_rate', 'pincode_rate_is_estimated',
    'customer_name_length', 'order_id_parity', 'app_version', 'finalized_date',
    'outcome_known', 'returned'
]

RANGE_CHECKS = {
    'order_value': (0, None),
    'discount_percent': (0, 70),
    'item_count': (1, 5),
    'coupon_used': (0, 1),
    'hour_of_day': (0, 23),
    'day_of_week': (0, 6),
    'is_first_order': (0, 1),
    'customer_matured_orders_count': (0, None),
    'customer_past_return_rate': (0, 1),
    'pincode_matured_orders_count': (0, None),
    'pincode_hist_rto_rate': (0, 1),
    'pincode_rate_is_estimated': (0, 1),
    'order_id_parity': (0, 1),
    'outcome_known': (0, 1),
    'returned': (0, 1),
}

# Columns that are legitimately allowed to be null and WHY.
ALLOWED_NULL_COLUMNS = {
    'customer_past_return_rate': 'NaN expected for is_first_order==1 (genuinely unknown at order time)',
}


def run(verbose=True):
    results = []

    def log(check, status, detail):
        results.append({"check": check, "status": status, "detail": detail})
        if verbose:
            print(f"[{status}] {check}: {detail}")

    # ---- Load ----
    try:
        df = pd.read_csv(FULL_PATH, parse_dates=['timestamp', 'finalized_date'])
        mdf = pd.read_csv(MODELING_PATH, parse_dates=['timestamp', 'finalized_date'])
        log("file_load", "PASS", f"Loaded {len(df)} full rows, {len(mdf)} modeling rows")
    except Exception as e:
        log("file_load", "FAIL", str(e))
        return results

    # ---- Schema ----
    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    extra_cols = set(df.columns) - set(EXPECTED_COLUMNS)
    if missing_cols or extra_cols:
        log("schema_match", "FAIL", f"missing={missing_cols}, extra={extra_cols}")
    else:
        log("schema_match", "PASS", "All 26 expected columns present, no extras")

    # ---- Duplicates ----
    dup_ids = df['order_id'].duplicated().sum()
    log("duplicate_order_ids", "PASS" if dup_ids == 0 else "FAIL", f"{dup_ids} duplicate order_id values")

    dup_rows = df.duplicated().sum()
    log("duplicate_full_rows", "PASS" if dup_rows == 0 else "WARN", f"{dup_rows} fully-duplicated rows")

    # ---- Nulls ----
    null_counts = df.isnull().sum()
    unexpected_nulls = {}
    for col, n in null_counts.items():
        if n > 0 and col not in ALLOWED_NULL_COLUMNS:
            unexpected_nulls[col] = int(n)
    if unexpected_nulls:
        log("unexpected_nulls", "FAIL", f"{unexpected_nulls}")
    else:
        log("unexpected_nulls", "PASS", "No nulls outside allowed columns")

    # customer_past_return_rate should be null IFF is_first_order == 1
    mismatch = ((df['customer_past_return_rate'].isnull()) != (df['is_first_order'] == 1)).sum()
    log(
        "null_matches_first_order_flag",
        "PASS" if mismatch == 0 else "FAIL",
        f"{mismatch} rows where null-ness of customer_past_return_rate disagrees with is_first_order",
    )

    # ---- Range checks ----
    range_violations = {}
    for col, (lo, hi) in RANGE_CHECKS.items():
        series = df[col].dropna()
        bad = 0
        if lo is not None:
            bad += (series < lo).sum()
        if hi is not None:
            bad += (series > hi).sum()
        if bad > 0:
            range_violations[col] = int(bad)
    if range_violations:
        log("range_checks", "FAIL", f"{range_violations}")
    else:
        log("range_checks", "PASS", f"All {len(RANGE_CHECKS)} numeric columns within expected ranges")

    # ---- Categorical domain checks ----
    cat_domains = {
        'category': {'Fashion', 'Footwear', 'Electronics', 'Beauty', 'Home', 'Grocery', 'Accessories'},
        'pincode_tier': {'Metro', 'Tier2', 'Tier3', 'Rural'},
        'device_type': {'Mobile', 'Desktop'},
        'payment_mode': {'COD'},
        'app_version': {'v3.1', 'v3.2', 'v3.3'},
    }
    domain_violations = {}
    for col, allowed in cat_domains.items():
        actual = set(df[col].dropna().unique())
        extra = actual - allowed
        if extra:
            domain_violations[col] = extra
    if domain_violations:
        log("categorical_domains", "FAIL", f"{domain_violations}")
    else:
        log("categorical_domains", "PASS", "All categorical columns within expected value sets")

    # ---- pincode -> tier must be deterministic (1:1 mapping) ----
    tier_per_pin = df.groupby('delivery_pincode')['pincode_tier'].nunique()
    inconsistent_pins = (tier_per_pin > 1).sum()
    log(
        "pincode_tier_deterministic",
        "PASS" if inconsistent_pins == 0 else "FAIL",
        f"{inconsistent_pins} pincodes map to more than one tier",
    )

    # ---- temporal ordering: finalized_date must be strictly after timestamp, within window ----
    lag_days = (df['finalized_date'] - df['timestamp']).dt.total_seconds() / 86400
    bad_lag = ((lag_days <= 0) | (lag_days > 22)).sum()  # small tolerance over 21 for time-of-day rounding
    log(
        "finalized_after_timestamp_within_window",
        "PASS" if bad_lag == 0 else "FAIL",
        f"{bad_lag} rows with finalized_date not in (0, 22] days after timestamp "
        f"(min={lag_days.min():.2f}, max={lag_days.max():.2f})",
    )

    # ---- outcome_known must be separable from finalized_date by a single global cutoff ----
    known_max = df.loc[df['outcome_known'] == 1, 'finalized_date'].max()
    unknown_min = df.loc[df['outcome_known'] == 0, 'finalized_date'].min()
    log(
        "outcome_known_single_cutoff",
        "PASS" if pd.isna(unknown_min) or known_max <= unknown_min else "FAIL",
        f"max(finalized_date | outcome_known=1)={known_max} , "
        f"min(finalized_date | outcome_known=0)={unknown_min}",
    )

    # ---- modeling.csv must be an exact subset: outcome_known==1 rows of the full file ----
    expected_modeling = df[df['outcome_known'] == 1].sort_values('order_id').reset_index(drop=True)
    actual_modeling = mdf.sort_values('order_id').reset_index(drop=True)
    same_ids = list(expected_modeling['order_id']) == list(actual_modeling['order_id'])
    log(
        "modeling_csv_is_exact_matured_subset",
        "PASS" if same_ids and len(expected_modeling) == len(actual_modeling) else "FAIL",
        f"expected {len(expected_modeling)} matured rows, modeling.csv has {len(actual_modeling)}, "
        f"order_id sets match={same_ids}",
    )

    # ---- class balance ----
    rate = mdf['returned'].mean()
    log("class_balance", "PASS" if 0.02 < rate < 0.6 else "WARN", f"Overall RTO rate in modeling set = {rate:.3f}")

    # ---- right-censoring near end of window (selection-bias flag, not a leakage bug) ----
    cutoff_recent = df['timestamp'].max() - pd.Timedelta(days=21)
    recent_orders = df[df['timestamp'] > cutoff_recent]
    recent_matured_rate = recent_orders['outcome_known'].mean() if len(recent_orders) else np.nan
    log(
        "right_censoring_near_data_asof",
        "WARN",
        f"Orders placed in the final 21 days ({len(recent_orders)} orders) have only "
        f"{recent_matured_rate:.1%} maturity rate vs {df['outcome_known'].mean():.1%} overall — "
        f"the modeling set under-represents recent, slow-to-finalize orders. This is expected "
        f"survivorship/censoring behavior of a matured-only dataset, not a leakage bug, but it "
        f"means the modeling set is not a perfectly random sample of all orders ever placed.",
    )

    return results


if __name__ == "__main__":
    run()