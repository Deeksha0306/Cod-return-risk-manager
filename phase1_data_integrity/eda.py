import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")
MODELING_PATH = os.path.join(DATA_DIR, "cod_return_risk_modeling.csv")


def run(verbose=True):
    os.makedirs(FIG_DIR, exist_ok=True)
    mdf = pd.read_csv(MODELING_PATH, parse_dates=["timestamp", "finalized_date"])
    stats_out = {}

    # ---- 1. Monthly RTO rate + volume over time ----
    mdf["order_month"] = mdf["timestamp"].dt.to_period("M").astype(str)
    monthly = mdf.groupby("order_month").agg(orders=("returned", "size"), rto_rate=("returned", "mean"))
    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax1.bar(monthly.index, monthly["orders"], color="lightgray", label="Order volume")
    ax1.set_ylabel("Orders")
    ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx()
    ax2.plot(monthly.index, monthly["rto_rate"], color="crimson", marker="o", label="RTO rate")
    ax2.set_ylabel("RTO rate")
    plt.title("Order volume & RTO rate by month (matured orders)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "01_monthly_volume_rto_rate.png"), dpi=110)
    plt.close(fig)
    stats_out["monthly_rto_rate_range"] = [round(monthly["rto_rate"].min(), 3), round(monthly["rto_rate"].max(), 3)]

    # ---- 2. RTO rate by category ----
    cat_rate = mdf.groupby("category")["returned"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    cat_rate.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_xlabel("RTO rate")
    ax.set_title("RTO rate by category")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "02_rto_rate_by_category.png"), dpi=110)
    plt.close(fig)
    stats_out["rto_rate_by_category"] = cat_rate.round(4).to_dict()

    # ---- 3. RTO rate by pincode tier ----
    tier_rate = mdf.groupby("pincode_tier")["returned"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    tier_rate.plot(kind="bar", ax=ax, color="darkorange")
    ax.set_ylabel("RTO rate")
    ax.set_title("RTO rate by pincode tier")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "03_rto_rate_by_tier.png"), dpi=110)
    plt.close(fig)
    stats_out["rto_rate_by_tier"] = tier_rate.round(4).to_dict()

    # ---- 4. Cold-start vs warm customers ----
    cold_warm = mdf.groupby("is_first_order")["returned"].agg(["mean", "size"])
    stats_out["rto_rate_first_vs_repeat"] = {
        "first_order": round(float(cold_warm.loc[1, "mean"]), 4),
        "repeat_order": round(float(cold_warm.loc[0, "mean"]), 4),
        "n_first": int(cold_warm.loc[1, "size"]),
        "n_repeat": int(cold_warm.loc[0, "size"]),
    }

    # ---- 5. customer_past_return_rate vs outcome (binned, warm customers only) ----
    warm = mdf[mdf["is_first_order"] == 0].copy()
    warm["cust_rate_bin"] = pd.qcut(warm["customer_past_return_rate"], 5, duplicates="drop")
    bin_rate = warm.groupby("cust_rate_bin", observed=True)["returned"].mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    bin_rate.plot(kind="bar", ax=ax, color="seagreen")
    ax.set_ylabel("Actual RTO rate")
    ax.set_xlabel("customer_past_return_rate (quintile bins)")
    ax.set_title("Does customer history actually predict outcome? (repeat customers)")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "04_customer_history_calibration_check.png"), dpi=110)
    plt.close(fig)
    stats_out["customer_history_monotonic"] = bool(bin_rate.is_monotonic_increasing)

    # ---- 6. Order value & discount distributions ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(mdf["order_value"], bins=50, color="slateblue")
    axes[0].set_title("Order value distribution")
    axes[1].hist(mdf["discount_percent"], bins=50, color="tomato")
    axes[1].set_title("Discount % distribution")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "05_order_value_discount_distributions.png"), dpi=110)
    plt.close(fig)

    # ---- 7. Correlation heatmap of candidate numeric features ----
    numeric_cols = [
        "order_value", "discount_percent", "item_count", "coupon_used", "hour_of_day",
        "day_of_week", "is_first_order", "customer_matured_orders_count",
        "customer_past_return_rate", "pincode_matured_orders_count", "pincode_hist_rto_rate",
        "pincode_rate_is_estimated", "returned",
    ]
    corr = mdf[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(numeric_cols)))
    ax.set_yticks(range(len(numeric_cols)))
    ax.set_xticklabels(numeric_cols, rotation=90)
    ax.set_yticklabels(numeric_cols)
    fig.colorbar(im)
    ax.set_title("Correlation matrix — candidate numeric features")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "06_correlation_matrix.png"), dpi=110)
    plt.close(fig)

    if verbose:
        print("EDA figures written to", FIG_DIR)
        for k, v in stats_out.items():
            print(f"  {k}: {v}")

    return stats_out


if __name__ == "__main__":
    run()