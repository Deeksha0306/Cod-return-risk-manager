import os
import sys
import numpy as np
import pandas as pd
import shap

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
from data_prep import CATEGORICAL_FEATURES, NUMERIC_FEATURES

ORIGINAL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def get_inner_pipeline(calibrated_model):
    """Unwrap CalibratedClassifierCV(FrozenEstimator(Pipeline)) -> Pipeline."""
    return calibrated_model.calibrated_classifiers_[0].estimator.estimator


def build_explainer(calibrated_model, X_background):
    """
    X_background: raw-feature DataFrame (e.g. a sample of X_train) used to
    define the SHAP baseline/expected value. Larger background = more
    stable baseline; we use up to 500 rows for speed without losing
    stability (LinearExplainer's baseline is just a mean, not sampled).
    """
    pipe = get_inner_pipeline(calibrated_model)
    pre = pipe.named_steps["preprocess"]
    clf = pipe.named_steps["clf"]

    Xt_background = pre.transform(X_background)
    if hasattr(Xt_background, "toarray"):
        Xt_background = Xt_background.toarray()

    masker = shap.maskers.Independent(Xt_background, max_samples=len(Xt_background))
    explainer = shap.LinearExplainer(clf, masker)
    transformed_names = list(pre.get_feature_names_out())
    return explainer, pre, transformed_names


def _aggregate_to_original_features(shap_row, transformed_names):
    """
    shap_row: 1D array of SHAP values in transformed (one-hot) space.
    Returns dict {original_feature_name: aggregated_signed_shap_value}.
    Numeric features map 1:1. Categorical dummies (name pattern
    'cat__<feature>_<value>') are summed per original feature — since
    exactly one dummy is nonzero per row per categorical feature, this
    sum equals that one dummy's SHAP value, just re-labeled.
    """
    agg = {f: 0.0 for f in ORIGINAL_FEATURES}
    for name, val in zip(transformed_names, shap_row):
        if name.startswith("num__"):
            feat = name[len("num__"):]
            agg[feat] = float(val)
        elif name.startswith("cat__"):
            rest = name[len("cat__"):]
            # rest looks like "category_Footwear" — original feature is one of CATEGORICAL_FEATURES
            matched = next((f for f in CATEGORICAL_FEATURES if rest.startswith(f + "_")), None)
            if matched is not None:
                agg[matched] += float(val)
    return agg


def explain_batch(calibrated_model, X_background, X_query):
    """
    Returns:
      shap_df: DataFrame, one row per query row, one column per ORIGINAL
               feature, aggregated SHAP values (in logit space).
      base_value: float, explainer's expected logit (same for all rows,
               LinearExplainer with a fixed background).
      reconstruction_check: dict with max abs error between
               (base_value + sum(shap)) and the pipeline's actual raw
               logit, to prove the explanation is faithful, not just
               plausible-looking.
    """
    explainer, pre, transformed_names = build_explainer(calibrated_model, X_background)

    Xt_query = pre.transform(X_query)
    if hasattr(Xt_query, "toarray"):
        Xt_query = Xt_query.toarray()

    shap_values = explainer.shap_values(Xt_query)  # shape (n_rows, n_transformed_features)
    base_value = float(np.atleast_1d(explainer.expected_value)[0])

    rows = [_aggregate_to_original_features(shap_values[i], transformed_names) for i in range(len(X_query))]
    shap_df = pd.DataFrame(rows, index=X_query.index)

    # Faithfulness check: base_value + sum(all transformed shap values) should equal
    # the pipeline's actual raw logit for that row (LinearExplainer is exact for linear models).
    pipe = get_inner_pipeline(calibrated_model)
    clf = pipe.named_steps["clf"]
    actual_logit = Xt_query @ clf.coef_[0] + clf.intercept_[0]
    reconstructed_logit = base_value + shap_values.sum(axis=1)
    max_abs_error = float(np.max(np.abs(actual_logit - reconstructed_logit)))

    return shap_df, base_value, {"max_abs_reconstruction_error": max_abs_error}


if __name__ == "__main__":
    import joblib
    from data_prep import load_and_split

    d = load_and_split()
    model = joblib.load(os.path.join(REPO_ROOT, "models", "final_model.joblib"))
    background = d["X_train"].sample(n=200, random_state=42)
    query = d["X_val"].iloc[:5]

    shap_df, base_value, check = explain_batch(model, background, query)
    print("Base value (expected logit):", base_value)
    print(shap_df)
    print("Reconstruction check:", check)