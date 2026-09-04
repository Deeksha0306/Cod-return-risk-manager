import json
import os

MANIFEST = {
    "target": "returned",

    "modeling_features": {
        "order_time_raw": [
            # Known the instant the order is placed, no history needed.
            "order_value", "discount_percent", "category", "item_count",
            "coupon_used", "device_type", "hour_of_day", "day_of_week",
            "pincode_tier",
        ],
        "point_in_time_engineered": [
            # Computed strictly from history matured BEFORE this order's own
            # timestamp. Verified via independent recomputation in
            # leakage_audit.py (exact match, 0 mismatches).
            "is_first_order",
            "customer_matured_orders_count",
            "customer_past_return_rate",   # NaN for first-time customers — impute with
                                            # a TRAIN-SET-ONLY global/category prior in Phase 2,
                                            # never with test/val statistics.
            "pincode_matured_orders_count",
            "pincode_hist_rto_rate",       # cold-start rows use a fixed tier constant,
                                            # not the hidden true pincode rate — confirmed
                                            # in leakage_audit.py.
            "pincode_rate_is_estimated",
        ],
    },

    "excluded_identifiers": {
        "order_id": "unique key, no predictive meaning, would only enable memorization",
        "customer_id": "high-cardinality ID; its signal is already summarized by "
                        "customer_matured_orders_count / customer_past_return_rate",
        "delivery_pincode": "high-cardinality ID; its signal is already summarized by "
                             "pincode_tier / pincode_hist_rto_rate",
        "timestamp": "raw timestamp is an identifier for ordering/splitting, not a feature; "
                     "derived hour_of_day/day_of_week are used instead",
        "payment_mode": "constant ('COD') for every row in this dataset — zero information",
    },

    "excluded_decoys": {
        "customer_name_length": "synthetic decoy; confirmed uncorrelated with label "
                                 "(point-biserial r=0.002, p=0.78) in leakage_audit.py",
        "order_id_parity": "synthetic decoy; confirmed uncorrelated with label "
                            "(chi-square p=0.95) in leakage_audit.py",
        "app_version": "synthetic decoy; confirmed uncorrelated with label "
                        "(chi-square p=0.10) in leakage_audit.py",
    },

    "excluded_post_outcome_fields": {
        "finalized_date": "only exists once the outcome is known — unavailable at decision time",
        "outcome_known": "derived from finalized_date vs as-of date — post-outcome bookkeeping field",
        "returned": "the target itself",
    },

    "excluded_hidden_generative_parameters": {
        "pincode_true_rto": "hidden ground-truth generator parameter, never materialized as a column",
        "customer_latent_propensity": "hidden ground-truth generator parameter, never materialized as a column",
    },

    "notes": [
        "This manifest defines the ONLY columns Phase 2+ may use as model inputs: "
        "the union of order_time_raw and point_in_time_engineered.",
        "customer_past_return_rate contains NaNs by design (first-time customers). "
        "The imputation value (e.g. a global or category-level prior) must be fit on "
        "the TRAINING split only and re-used unchanged on validation/test — computing "
        "it from the full dataset would leak future/test information into the prior.",
        "category is nominal categorical — one-hot / target-free encoding required; "
        "do NOT replace it with a raw empirical category return rate computed over the "
        "full dataset, as that would reintroduce a form of the original category-prior "
        "leakage bug (fit any such encoding on train only, if used at all).",
        "pincode_tier is the only geography feature retained directly as a raw category; "
        "the continuous pincode signal enters only via pincode_hist_rto_rate, which is "
        "already point-in-time safe.",
    ],
}


def run(verbose=True):
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "feature_manifest.json")
    with open(out_path, "w") as f:
        json.dump(MANIFEST, f, indent=2)

    n_features = len(MANIFEST["modeling_features"]["order_time_raw"]) + \
        len(MANIFEST["modeling_features"]["point_in_time_engineered"])

    if verbose:
        print(f"Feature manifest written to {out_path}")
        print(f"Approved modeling features: {n_features}")
        for group, feats in MANIFEST["modeling_features"].items():
            print(f"  {group}: {feats}")
        print(f"Excluded: {len(MANIFEST['excluded_identifiers'])} identifiers, "
              f"{len(MANIFEST['excluded_decoys'])} decoys, "
              f"{len(MANIFEST['excluded_post_outcome_fields'])} post-outcome fields, "
              f"{len(MANIFEST['excluded_hidden_generative_parameters'])} hidden generative params")

    return MANIFEST


if __name__ == "__main__":
    run()