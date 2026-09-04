import numpy as np
from scipy import stats


def psi_numeric(reference, current, n_buckets=10, epsilon=1e-4):
    """
    PSI for a continuous feature. Buckets are defined by REFERENCE
    quantiles (standard approach) so the reference distribution is
    exactly uniform across buckets by construction; current is then
    binned into those same edges.
    """
    reference = np.asarray(reference, dtype=float)
    reference = reference[~np.isnan(reference)]
    current = np.asarray(current, dtype=float)
    current = current[~np.isnan(current)]

    quantiles = np.linspace(0, 1, n_buckets + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if len(edges) < 3:
        return {"psi": 0.0, "note": "reference feature has too little variation to bucket meaningfully"}
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_pct = ref_counts / max(len(reference), 1) + epsilon
    cur_pct = cur_counts / max(len(current), 1) + epsilon

    psi_per_bucket = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    return {"psi": float(np.sum(psi_per_bucket)), "n_buckets": len(edges) - 1}


def psi_categorical(reference, current, epsilon=1e-4):
    """PSI for a categorical feature, buckets = observed categories (union of both)."""
    reference = np.asarray(reference)
    current = np.asarray(current)
    categories = sorted(set(reference.tolist()) | set(current.tolist()))

    ref_pct = np.array([(reference == c).mean() for c in categories]) + epsilon
    cur_pct = np.array([(current == c).mean() for c in categories]) + epsilon

    psi_per_bucket = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    return {"psi": float(np.sum(psi_per_bucket)), "categories": categories}


def ks_test_numeric(reference, current):
    reference = np.asarray(reference, dtype=float)
    reference = reference[~np.isnan(reference)]
    current = np.asarray(current, dtype=float)
    current = current[~np.isnan(current)]
    stat, p_value = stats.ks_2samp(reference, current)
    return {"ks_statistic": float(stat), "p_value": float(p_value)}


def psi_severity(psi_value):
    if psi_value < 0.1:
        return "NONE"
    elif psi_value < 0.25:
        return "MODERATE"
    else:
        return "SIGNIFICANT"


def _self_test():
    """Sanity-check these functions against known cases before anything else trusts them."""
    rng = np.random.default_rng(0)

    # Case 1: identical distributions -> PSI should be near 0, KS p-value should be high.
    ref = rng.normal(0, 1, 5000)
    same = rng.normal(0, 1, 5000)
    psi_same = psi_numeric(ref, same)["psi"]
    ks_same = ks_test_numeric(ref, same)
    assert psi_same < 0.05, f"PSI for identical distributions should be near 0, got {psi_same}"
    assert ks_same["p_value"] > 0.05, f"KS p-value for identical distributions should be high, got {ks_same['p_value']}"

    # Case 2: deliberately, substantially shifted distribution -> PSI should be large, KS p-value tiny.
    shifted = rng.normal(2.5, 1, 5000)
    psi_shifted = psi_numeric(ref, shifted)["psi"]
    ks_shifted = ks_test_numeric(ref, shifted)
    assert psi_shifted > 0.25, f"PSI for a 2.5-sigma shift should be >0.25 (significant), got {psi_shifted}"
    assert ks_shifted["p_value"] < 0.01, f"KS p-value for a large shift should be tiny, got {ks_shifted['p_value']}"

    # Case 3: categorical, identical vs shifted proportions.
    ref_cat = rng.choice(["A", "B", "C"], size=5000, p=[0.5, 0.3, 0.2])
    same_cat = rng.choice(["A", "B", "C"], size=5000, p=[0.5, 0.3, 0.2])
    shifted_cat = rng.choice(["A", "B", "C"], size=5000, p=[0.1, 0.1, 0.8])
    psi_cat_same = psi_categorical(ref_cat, same_cat)["psi"]
    psi_cat_shifted = psi_categorical(ref_cat, shifted_cat)["psi"]
    assert psi_cat_same < 0.05, f"Categorical PSI for near-identical proportions should be near 0, got {psi_cat_same}"
    assert psi_cat_shifted > 0.25, f"Categorical PSI for a large proportion shift should be >0.25, got {psi_cat_shifted}"

    print("All drift_metrics self-tests passed:")
    print(f"  PSI(identical numeric)   = {psi_same:.4f}  (expected ~0)")
    print(f"  PSI(2.5-sigma shift)     = {psi_shifted:.4f}  (expected >0.25)")
    print(f"  KS p-value(identical)    = {ks_same['p_value']:.4f}  (expected >0.05)")
    print(f"  KS p-value(shifted)      = {ks_shifted['p_value']:.2e}  (expected <0.01)")
    print(f"  PSI(identical categorical) = {psi_cat_same:.4f}  (expected ~0)")
    print(f"  PSI(shifted categorical)   = {psi_cat_shifted:.4f}  (expected >0.25)")


if __name__ == "__main__":
    _self_test()