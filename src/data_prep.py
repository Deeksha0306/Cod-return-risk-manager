import json
import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODELING_PATH = os.path.join(DATA_DIR, "cod_return_risk_modeling.csv")
MANIFEST_PATH = os.path.join(DATA_DIR, "feature_manifest.json")

TRAIN_FRAC = 0.60
VAL_FRAC = 0.20  # remaining 0.20 is test

CATEGORICAL_FEATURES = ["category", "device_type", "pincode_tier"]
# All approved numeric features EXCEPT the categoricals above.
NUMERIC_FEATURES = [
    "order_value", "discount_percent", "item_count", "coupon_used",
    "hour_of_day", "day_of_week", "is_first_order",
    "customer_matured_orders_count", "customer_past_return_rate",
    "pincode_matured_orders_count", "pincode_hist_rto_rate", "pincode_rate_is_estimated",
]
TARGET = "returned"


def load_manifest():
    with open(MANIFEST_PATH) as f:
        return json.load(f)


def load_and_split():
    """Returns dict with X_train/y_train/X_val/y_val/X_test/y_test/split_info."""
    manifest = load_manifest()
    approved = (
        manifest["modeling_features"]["order_time_raw"]
        + manifest["modeling_features"]["point_in_time_engineered"]
    )
    assert set(approved) == set(CATEGORICAL_FEATURES + NUMERIC_FEATURES), (
        "data_prep.py feature lists have drifted from feature_manifest.json — fix before proceeding."
    )

    df = pd.read_csv(MODELING_PATH, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    n = len(df)
    i_train_end = int(n * TRAIN_FRAC)
    i_val_end = int(n * (TRAIN_FRAC + VAL_FRAC))

    train_df = df.iloc[:i_train_end]
    val_df = df.iloc[i_train_end:i_val_end]
    test_df = df.iloc[i_val_end:]

    split_info = {
        "n_total": n,
        "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
        "train_start": str(train_df["timestamp"].min()), "train_end": str(train_df["timestamp"].max()),
        "val_start": str(val_df["timestamp"].min()), "val_end": str(val_df["timestamp"].max()),
        "test_start": str(test_df["timestamp"].min()), "test_end": str(test_df["timestamp"].max()),
        "train_rto_rate": float(train_df[TARGET].mean()),
        "val_rto_rate": float(val_df[TARGET].mean()),
        "test_rto_rate": float(test_df[TARGET].mean()),
    }

    feature_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    X_train, y_train = train_df[feature_cols].copy(), train_df[TARGET].copy()
    X_val, y_val = val_df[feature_cols].copy(), val_df[TARGET].copy()
    X_test, y_test = test_df[feature_cols].copy(), test_df[TARGET].copy()

    # Identifier columns, ADDITIVE — never used as model features (excluded per
    # feature_manifest.json), but needed downstream by agents (Phase 6) and the
    # audit log (Phase 8) to look up real evidence for a given row. Index-aligned
    # with X_*/y_* above.
    id_cols = ["order_id", "customer_id", "delivery_pincode", "timestamp"]
    identifiers_train = train_df[id_cols].copy()
    identifiers_val = val_df[id_cols].copy()
    identifiers_test = test_df[id_cols].copy()

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "split_info": split_info,
        "feature_cols": feature_cols,
        "identifiers_train": identifiers_train,
        "identifiers_val": identifiers_val,
        "identifiers_test": identifiers_test,
    }


def build_preprocessor():
    """
    ColumnTransformer fit exclusively on whatever data .fit() is called with
    (i.e. train only, since we always call pipeline.fit(X_train, y_train)).
    - customer_past_return_rate has NaNs by design (first-time customers):
      mean-imputed using the TRAIN column mean only.
    - Other numeric features have no nulls but SimpleImputer(mean) is applied
      uniformly as a safety net (no-op if no nulls present).
    - Categoricals one-hot encoded; handle_unknown='ignore' as a safety net
      for any category unseen in train (none expected here, all domains are
      fixed and small, but this avoids a hard crash if it ever happens).
    """
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="mean")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])


if __name__ == "__main__":
    d = load_and_split()
    print(json.dumps(d["split_info"], indent=2))