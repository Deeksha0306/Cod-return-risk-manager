import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import defaultdict

np.random.seed(42)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
N_CUSTOMERS = 3500
N_ORDERS = 20000
N_PINCODES = 400
START_DATE = datetime(2024, 6, 1)
END_DATE = datetime(2025, 12, 31)          # ~19 months of order history
RETURN_WINDOW_MAX_DAYS = 21                # max days for an RTO/return decision to finalize
DATA_ASOF = END_DATE                       # "today" from the model's point of view
MIN_MATURED_FOR_TRUST = 8                  # min matured history points before trusting an empirical rate

CATEGORIES = ['Fashion', 'Footwear', 'Electronics', 'Beauty', 'Home', 'Grocery', 'Accessories']
CATEGORY_PROBS = [0.22, 0.13, 0.20, 0.12, 0.13, 0.10, 0.10]
CATEGORY_BASE_RETURN_RATE = {
    'Fashion': 0.24, 'Footwear': 0.27, 'Electronics': 0.06, 'Beauty': 0.09,
    'Home': 0.11, 'Grocery': 0.02, 'Accessories': 0.07
}

PINCODE_TIERS = ['Metro', 'Tier2', 'Tier3', 'Rural']
TIER_PROBS = [0.30, 0.30, 0.25, 0.15]
TIER_BASE_RTO_RATE = {'Metro': 0.07, 'Tier2': 0.13, 'Tier3': 0.19, 'Rural': 0.25}

# ---------------------------------------------------------------------------
# Static "world" setup — these are HIDDEN generative parameters, used only
# to decide the true label. The model never sees pincode_true_rto or
# customer_latent_propensity directly; it only ever sees empirically
# estimated, maturation-respecting historical rates computed below.
# ---------------------------------------------------------------------------
pincodes = [f"PIN{i:04d}" for i in range(N_PINCODES)]
pincode_tier_map = {p: np.random.choice(PINCODE_TIERS, p=TIER_PROBS) for p in pincodes}
pincode_true_rto = {
    p: float(np.clip(np.random.normal(TIER_BASE_RTO_RATE[pincode_tier_map[p]], 0.05), 0.01, 0.65))
    for p in pincodes
}

customer_ids = [f"CUST{i:05d}" for i in range(N_CUSTOMERS)]
customer_home_pincode = {c: np.random.choice(pincodes) for c in customer_ids}
customer_latent_propensity = {c: float(np.random.beta(2, 8)) for c in customer_ids}

# ---------------------------------------------------------------------------
# Generate order timestamps, sorted (orders are PLACED in this order)
# ---------------------------------------------------------------------------
total_seconds = int((END_DATE - START_DATE).total_seconds())
timestamps = sorted(
    START_DATE + timedelta(seconds=int(np.random.randint(0, total_seconds)))
    for _ in range(N_ORDERS)
)

# Running histories: list of dicts per customer / pincode, each entry
# {"finalized_date": ..., "returned": ...} — only ADDED once we generate
# that order's outcome further down (orders are processed in placement order,
# so an order's own history entry is appended only after we've already used
# EARLIER customers'/pincodes' entries to compute ITS features).
customer_history = defaultdict(list)   # customer_id -> list of {finalized_date, returned}
pincode_history = defaultdict(list)    # pincode -> list of {finalized_date, returned}

records = []

for order_id, ts in enumerate(timestamps, start=1):
    customer = np.random.choice(customer_ids)
    category = np.random.choice(CATEGORIES, p=CATEGORY_PROBS)
    pincode = customer_home_pincode[customer] if np.random.rand() < 0.85 else np.random.choice(pincodes)
    pincode_tier = pincode_tier_map[pincode]

    order_value = round(float(np.random.lognormal(mean=6.5, sigma=0.6)), 2)
    discount_percent = round(float(np.clip(np.random.exponential(scale=10), 0, 70)), 1)
    item_count = int(np.random.choice([1, 2, 3, 4, 5], p=[0.50, 0.25, 0.13, 0.08, 0.04]))
    coupon_used = int(discount_percent > 5)
    device_type = np.random.choice(['Mobile', 'Desktop'], p=[0.8, 0.2])
    hour_of_day = int(np.clip(np.random.normal(19, 4), 0, 23))
    day_of_week = ts.weekday()
    payment_mode = 'COD'  # SCOPE: this dataset is COD-only, per review feedback point 1

    # ---- Point-in-time, maturation-aware CUSTOMER history ----
    past_cust = [e for e in customer_history[customer] if e["finalized_date"] <= ts]
    is_first_order = int(len(past_cust) == 0)
    customer_matured_orders_count = len(past_cust)
    if past_cust:
        customer_past_return_rate = float(np.mean([e["returned"] for e in past_cust]))
    else:
        customer_past_return_rate = np.nan  # genuinely unknown — filled later with a prior, not zero

    # ---- Point-in-time, maturation-aware PINCODE history (fixes v1 leakage) ----
    past_pin = [e for e in pincode_history[pincode] if e["finalized_date"] <= ts]
    pincode_matured_orders_count = len(past_pin)
    if pincode_matured_orders_count >= MIN_MATURED_FOR_TRUST:
        pincode_hist_rto_rate = float(np.mean([e["returned"] for e in past_pin]))
        pincode_rate_is_estimated = 1
    else:
        # Cold-start pincode: fall back to a TIER-LEVEL CONSTANT
        # (TIER_BASE_RTO_RATE), not this pincode's hidden true rate. This
        # models the assumption "the business knows industry/tier-average
        # RTO rates" — a fixed, publicly-knowable prior — as distinct from
        # knowing this specific pincode's actual (hidden) risk level. This
        # is NOT the same as reading pincode_true_rto directly, which was
        # the leakage bug in the original version of this generator.
        pincode_hist_rto_rate = TIER_BASE_RTO_RATE[pincode_tier]
        pincode_rate_is_estimated = 0

    # ---- GROUND TRUTH generation (hidden parameters drive the real outcome) ----
    base = CATEGORY_BASE_RETURN_RATE[category]
    logit = np.log(base / (1 - base)) - 0.30
    logit += 0.55                                                    # COD baseline lift (dataset is COD-only)
    logit += 1.3 * (customer_latent_propensity[customer] - 0.25)
    logit += 0.012 * discount_percent
    logit += 0.12 * (item_count - 1)
    logit += 2.2 * (pincode_true_rto[pincode] - 0.15)                 # TRUE geography effect drives the label
    if is_first_order:
        logit += 0.20
    if not np.isnan(customer_past_return_rate):
        logit += 1.5 * (customer_past_return_rate - base)
    logit += np.random.normal(0, 0.35)

    prob_return = 1 / (1 + np.exp(-logit))
    returned = int(np.random.rand() < prob_return)

    # ---- Return/RTO decision lag + maturity ----
    decision_lag_days = int(np.random.randint(1, RETURN_WINDOW_MAX_DAYS + 1))
    finalized_date = ts + timedelta(days=decision_lag_days)
    outcome_known = int(finalized_date <= DATA_ASOF)

    # ---- Decoys ----
    customer_name_length = int(np.random.randint(5, 20))
    order_id_parity = order_id % 2
    app_version = np.random.choice(['v3.1', 'v3.2', 'v3.3'])

    records.append({
        'order_id': order_id,
        'timestamp': ts,
        'customer_id': customer,
        'payment_mode': payment_mode,
        'order_value': order_value,
        'discount_percent': discount_percent,
        'category': category,
        'item_count': item_count,
        'coupon_used': coupon_used,
        'device_type': device_type,
        'hour_of_day': hour_of_day,
        'day_of_week': day_of_week,
        'delivery_pincode': pincode,
        'pincode_tier': pincode_tier,
        'is_first_order': is_first_order,
        'customer_matured_orders_count': customer_matured_orders_count,
        'customer_past_return_rate': customer_past_return_rate,
        'pincode_matured_orders_count': pincode_matured_orders_count,
        'pincode_hist_rto_rate': pincode_hist_rto_rate,
        'pincode_rate_is_estimated': pincode_rate_is_estimated,
        'customer_name_length': customer_name_length,
        'order_id_parity': order_id_parity,
        'app_version': app_version,
        'finalized_date': finalized_date,
        'outcome_known': outcome_known,
        'returned': returned,
    })

    # NOW append this order's own outcome to the running histories, so it
    # can be used by LATER orders (once matured) — this is what makes the
    # whole scheme point-in-time correct.
    customer_history[customer].append({"finalized_date": finalized_date, "returned": returned})
    pincode_history[pincode].append({"finalized_date": finalized_date, "returned": returned})

df = pd.DataFrame(records)
df.to_csv("cod_return_risk_dataset.csv", index=False)

modeling_df = df[df["outcome_known"] == 1].copy()
modeling_df.to_csv("cod_return_risk_modeling.csv", index=False)

# ---------------------------------------------------------------------------
# Sanity report
# ---------------------------------------------------------------------------
print(f"Total orders generated: {len(df)}")
print(f"Outcome known (matured) by as-of date {DATA_ASOF.date()}: {df['outcome_known'].sum()} "
      f"({df['outcome_known'].mean():.1%})")
print(f"Excluded as unmatured/pending: {(~df['outcome_known'].astype(bool)).sum()}")
print()
print(f"Modeling dataset size: {len(modeling_df)}")
print(f"Overall return rate (modeling set): {modeling_df['returned'].mean():.3f}")
print()
print("Return rate by category (modeling set):")
print(modeling_df.groupby('category')['returned'].mean().sort_values(ascending=False))
print()
print("Return rate by pincode tier (modeling set):")
print(modeling_df.groupby('pincode_tier')['returned'].mean())
print()
print(f"Cold-start customers (is_first_order=1): {modeling_df['is_first_order'].mean():.1%}")
print(f"Cold-start pincodes (rate_is_estimated=0, i.e. used tier prior): "
      f"{(1 - modeling_df['pincode_rate_is_estimated']).mean():.1%}")
print()
print("Decoy feature check (should be ~flat):")
print(modeling_df.groupby('order_id_parity')['returned'].mean())
print(f"customer_name_length correlation with label: "
      f"{modeling_df['customer_name_length'].corr(modeling_df['returned']):.4f}")