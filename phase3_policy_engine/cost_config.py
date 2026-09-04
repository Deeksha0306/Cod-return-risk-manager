# ---- RTO (return-to-origin) cost when an APPROVED order actually returns ----
# Forward shipping + reverse logistics + re-inspection/handling. Mostly
# fixed per parcel, largely independent of order value.
FIXED_LOGISTICS_COST_RTO = 120.0

# Damage / restocking loss as a fraction of order value (packaging wear,
# minor damage, occasional unsellable returns).
DAMAGE_RATE = 0.03

# ---- Cost of BLOCKING an order that would NOT have returned (lost good sale) ----
# Assumed gross margin rate on order value.
MARGIN_RATE = 0.18
# Fraction of blocked "good" customers who still convert via an alternative
# payment method (e.g. prepaid) when COD is refused, so the sale isn't a
# total loss. The remaining (1 - BLOCK_RECOVERY_RATE) fraction of margin is
# genuinely lost.
BLOCK_RECOVERY_RATE = 0.35

# ---- Cost of FLAGGING an order for manual review ----
# Flat operational cost per flagged order (verification call / SMS /
# manual check), independent of order value.
REVIEW_COST = 18.0
# Fraction of genuinely-RTO flagged orders that review successfully
# deters or converts to a safer payment mode, avoiding the RTO cost.
REVIEW_EFFECTIVENESS = 0.55

# ---- Operational capacity constraint ----
# Review team can manually handle at most this fraction of order volume.
# This is a HARD constraint on the threshold search — no combination of
# thresholds that would flag more than this fraction is ever considered,
# regardless of what pure cost-minimization would otherwise prefer. This
# directly prevents the earlier-observed failure mode (~88% flagged) where
# review was implicitly modeled as free.
REVIEW_CAPACITY_FRACTION = 0.20


def rto_cost(order_value):
    """Cost incurred when an approved (or ineffectively-reviewed) order returns."""
    return FIXED_LOGISTICS_COST_RTO + DAMAGE_RATE * order_value


def block_good_cost(order_value):
    """Cost incurred when a genuinely-good order is blocked (lost margin, net of partial recovery)."""
    return MARGIN_RATE * order_value * (1 - BLOCK_RECOVERY_RATE)


def review_cost(order_value=None):
    """Flat manual-review cost. Kept as a function (ignoring order_value) for interface symmetry."""
    return REVIEW_COST


def as_dict():
    return {
        "FIXED_LOGISTICS_COST_RTO": FIXED_LOGISTICS_COST_RTO,
        "DAMAGE_RATE": DAMAGE_RATE,
        "MARGIN_RATE": MARGIN_RATE,
        "BLOCK_RECOVERY_RATE": BLOCK_RECOVERY_RATE,
        "REVIEW_COST": REVIEW_COST,
        "REVIEW_EFFECTIVENESS": REVIEW_EFFECTIVENESS,
        "REVIEW_CAPACITY_FRACTION": REVIEW_CAPACITY_FRACTION,
    }