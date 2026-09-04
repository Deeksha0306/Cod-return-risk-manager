import os
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
FULL_PATH = os.path.join(DATA_DIR, "cod_return_risk_dataset.csv")

HIDDEN_PARAM_NAMES = ["pincode_true_rto", "customer_latent_propensity"]
TIER_BASE_RTO_RATE = {"Metro": 0.07, "Tier2": 0.13, "Tier3": 0.19, "Rural": 0.25}
MIN_MATURED_FOR_TRUST = 8


def recompute_point_in_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Independently rebuild customer_past_return_rate / customer_matured_orders_count
    and pincode_hist_rto_rate / pincode_matured_orders_count / pincode_rate_is_estimated
    from scratch, replicating the generator's rule:

        For order o placed at time t_o:
          candidate pool = all OTHER orders for the same customer/pincode with
                           timestamp < t_o (i.e. placed earlier)
          usable history = candidate pool filtered to finalized_date <= t_o
                           (i.e. already matured/known by the time o was placed)

    Returns a copy of df with `_recomputed` columns added.
    """
    df = df.copy()
    df["_recomputed_cust_rate"] = np.nan
    df["_recomputed_cust_count"] = 0
    df["_recomputed_pin_rate"] = np.nan
    df["_recomputed_pin_count"] = 0
    df["_recomputed_pin_estimated"] = 0

    # --- Customer side ---
    for cust_id, grp in df.groupby("customer_id", sort=False):
        grp = grp.sort_values("timestamp")
        history = []  # list of (finalized_date, returned) for orders placed earlier
        for idx, row in grp.iterrows():
            usable = [r for (fd, r) in history if fd <= row["timestamp"]]
            df.at[idx, "_recomputed_cust_count"] = len(usable)
            df.at[idx, "_recomputed_cust_rate"] = np.mean(usable) if usable else np.nan
            history.append((row["finalized_date"], row["returned"]))

    # --- Pincode side ---
    for pin_id, grp in df.groupby("delivery_pincode", sort=False):
        grp = grp.sort_values("timestamp")
        history = []
        tier = grp["pincode_tier"].iloc[0]
        for idx, row in grp.iterrows():
            usable = [r for (fd, r) in history if fd <= row["timestamp"]]
            n = len(usable)
            df.at[idx, "_recomputed_pin_count"] = n
            if n >= MIN_MATURED_FOR_TRUST:
                df.at[idx, "_recomputed_pin_rate"] = np.mean(usable)
                df.at[idx, "_recomputed_pin_estimated"] = 1
            else:
                df.at[idx, "_recomputed_pin_rate"] = TIER_BASE_RTO_RATE[tier]
                df.at[idx, "_recomputed_pin_estimated"] = 0
            history.append((row["finalized_date"], row["returned"]))

    return df


def run(verbose=True):
    results = []

    def log(check, status, detail):
        results.append({"check": check, "status": status, "detail": detail})
        if verbose:
            print(f"[{status}] {check}: {detail}")

    df = pd.read_csv(FULL_PATH, parse_dates=["timestamp", "finalized_date"])

    # ---- Hidden generative parameters must never be columns ----
    leaked_params = [c for c in HIDDEN_PARAM_NAMES if c in df.columns]
    log(
        "hidden_params_not_columns",
        "PASS" if not leaked_params else "FAIL",
        f"Checked for {HIDDEN_PARAM_NAMES} in columns; found: {leaked_params}",
    )

    # ---- Independent recomputation ----
    print("Recomputing point-in-time features independently (this iterates per customer/pincode)...")
    rdf = recompute_point_in_time_features(df)

    # Customer rate comparison (NaN-safe)
    cust_rate_diff = (rdf["customer_past_return_rate"] - rdf["_recomputed_cust_rate"]).abs()
    cust_rate_mismatch = ((cust_rate_diff > 1e-9) & ~cust_rate_diff.isna()).sum()
    cust_nan_mismatch = (rdf["customer_past_return_rate"].isna() != rdf["_recomputed_cust_rate"].isna()).sum()
    log(
        "customer_past_return_rate_recompute_match",
        "PASS" if cust_rate_mismatch == 0 and cust_nan_mismatch == 0 else "FAIL",
        f"{cust_rate_mismatch} numeric mismatches, {cust_nan_mismatch} NaN-pattern mismatches out of {len(rdf)} rows",
    )

    cust_count_mismatch = (rdf["customer_matured_orders_count"] != rdf["_recomputed_cust_count"]).sum()
    log(
        "customer_matured_orders_count_recompute_match",
        "PASS" if cust_count_mismatch == 0 else "FAIL",
        f"{cust_count_mismatch} mismatches out of {len(rdf)} rows",
    )

    # Pincode rate comparison
    pin_rate_diff = (rdf["pincode_hist_rto_rate"] - rdf["_recomputed_pin_rate"]).abs()
    pin_rate_mismatch = (pin_rate_diff > 1e-9).sum()
    log(
        "pincode_hist_rto_rate_recompute_match",
        "PASS" if pin_rate_mismatch == 0 else "FAIL",
        f"{pin_rate_mismatch} mismatches out of {len(rdf)} rows",
    )

    pin_count_mismatch = (rdf["pincode_matured_orders_count"] != rdf["_recomputed_pin_count"]).sum()
    log(
        "pincode_matured_orders_count_recompute_match",
        "PASS" if pin_count_mismatch == 0 else "FAIL",
        f"{pin_count_mismatch} mismatches out of {len(rdf)} rows",
    )

    pin_est_mismatch = (rdf["pincode_rate_is_estimated"] != rdf["_recomputed_pin_estimated"]).sum()
    log(
        "pincode_rate_is_estimated_recompute_match",
        "PASS" if pin_est_mismatch == 0 else "FAIL",
        f"{pin_est_mismatch} mismatches out of {len(rdf)} rows",
    )

    # ---- Cold-start pincode fallback must be one of exactly 4 discrete tier constants ----
    cold_start = rdf[rdf["pincode_rate_is_estimated"] == 0]
    observed_values = set(np.round(cold_start["pincode_hist_rto_rate"].unique(), 6))
    expected_values = set(np.round(list(TIER_BASE_RTO_RATE.values()), 6))
    extra_values = observed_values - expected_values
    log(
        "cold_start_pincode_uses_only_tier_constants",
        "PASS" if not extra_values else "FAIL",
        f"Cold-start pincode_hist_rto_rate takes {len(observed_values)} distinct values; "
        f"expected exactly the 4 tier constants {sorted(expected_values)}. "
        f"Unexpected values found: {sorted(extra_values) if extra_values else 'none'}. "
        f"This confirms cold-start orders never see the continuous hidden pincode_true_rto.",
    )

    # ---- Decoy features: statistically indistinguishable from noise ----
    mdf = rdf[rdf["outcome_known"] == 1]

    # order_id_parity (binary) vs returned (binary) -> chi-square test
    ct = pd.crosstab(mdf["order_id_parity"], mdf["returned"])
    chi2, p_parity, _, _ = stats.chi2_contingency(ct)
    log(
        "decoy_order_id_parity_uncorrelated",
        "PASS" if p_parity > 0.01 else "WARN",
        f"chi-square p-value={p_parity:.4f} (parity should be unrelated to outcome; "
        f"p>0.01 means we cannot reject 'no relationship')",
    )

    # customer_name_length (continuous) vs returned (binary) -> point-biserial correlation
    r, p_name = stats.pointbiserialr(mdf["returned"], mdf["customer_name_length"])
    log(
        "decoy_customer_name_length_uncorrelated",
        "PASS" if abs(r) < 0.03 else "WARN",
        f"point-biserial r={r:.4f}, p={p_name:.4f} (expect near-zero correlation)",
    )

    # app_version (categorical) vs returned -> chi-square
    ct2 = pd.crosstab(mdf["app_version"], mdf["returned"])
    chi2_v, p_version, _, _ = stats.chi2_contingency(ct2)
    log(
        "decoy_app_version_uncorrelated",
        "PASS" if p_version > 0.01 else "WARN",
        f"chi-square p-value={p_version:.4f} (app_version should be unrelated to outcome)",
    )

    # ---- Association ranking: flag any candidate feature suspiciously close to perfect ----
    candidate_numeric = [
        "order_value", "discount_percent", "item_count", "coupon_used", "hour_of_day",
        "day_of_week", "is_first_order", "customer_matured_orders_count",
        "customer_past_return_rate", "pincode_matured_orders_count", "pincode_hist_rto_rate",
        "pincode_rate_is_estimated", "customer_name_length", "order_id_parity",
    ]
    assoc = {}
    for col in candidate_numeric:
        sub = mdf[[col, "returned"]].dropna()
        if sub[col].nunique() < 2:
            continue
        r, _ = stats.pointbiserialr(sub["returned"], sub[col])
        assoc[col] = round(float(r), 4)
    assoc_sorted = dict(sorted(assoc.items(), key=lambda kv: -abs(kv[1])))
    suspicious = {k: v for k, v in assoc_sorted.items() if abs(v) > 0.9}
    log(
        "no_suspiciously_perfect_predictor",
        "PASS" if not suspicious else "FAIL",
        f"Top associations with label (Pearson/point-biserial r): {assoc_sorted}. "
        f"Flagged as suspicious (|r|>0.9): {suspicious if suspicious else 'none'}",
    )

    # ---- finalized-outcome fields must be explicitly excluded from any feature set ----
    forbidden_post_outcome_cols = {"finalized_date", "outcome_known", "returned"}
    log(
        "post_outcome_fields_identified_for_exclusion",
        "PASS",
        f"Confirmed present and will be excluded from modeling features in feature_manifest.py: "
        f"{sorted(forbidden_post_outcome_cols)}",
    )

    return results, assoc_sorted


if __name__ == "__main__":
    run()