"""
E-commerce customer analytics visualizations.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

sns.set_theme(style="darkgrid")
os.makedirs("visuals", exist_ok=True)

COLORS = {
    "blue": "#1B4F8A",
    "green": "#2ECC71",
    "red": "#E74C3C",
    "orange": "#F39C12",
    "purple": "#9B59B6",
    "teal": "#1ABC9C",
    "gray": "#95A5A6",
}


def save(fig, name):
    path = f"visuals/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_customer_segments(segmented_df):
    """Bar chart — customer count by segment."""
    segments = segmented_df["segment"].value_counts()
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = [COLORS["green"] if s == "Champions" else
              COLORS["blue"] if s == "Loyal Customers" else
              COLORS["orange"] if s == "At Risk" else
              COLORS["red"] if s == "Lost" else
              COLORS["teal"] for s in segments.index]
    bars = ax.bar(segments.index, segments.values, color=colors, alpha=0.85)
    for bar, val in zip(bars, segments.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 2,
                str(val), ha="center", fontsize=10, fontweight="bold")
    ax.set_title("Customer Segments — RFM Analysis",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Segment")
    ax.set_ylabel("Number of Customers")
    plt.xticks(rotation=30, ha="right")
    return save(fig, "01_customer_segments")


def plot_rfm_distribution(rfm_df):
    """Box plots — RFM score distributions."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    metrics = [("recency", "Recency (Days)", COLORS["orange"]),
               ("frequency", "Frequency (Orders)", COLORS["blue"]),
               ("monetary", "Monetary (Revenue $)", COLORS["green"])]
    for ax, (col, label, color) in zip(axes, metrics):
        ax.hist(rfm_df[col], bins=30, color=color, alpha=0.8)
        ax.axvline(rfm_df[col].mean(), color=COLORS["red"],
                   linestyle="--", linewidth=2, label=f"Mean: {rfm_df[col].mean():.1f}")
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.set_xlabel(label)
        ax.set_ylabel("Customers")
        ax.legend(fontsize=9)
    fig.suptitle("RFM Metric Distributions",
                 fontsize=14, fontweight="bold", y=1.02)
    return save(fig, "02_rfm_distribution")


def plot_revenue_by_category(orders_df):
    """Bar chart — revenue by product category."""
    cat_rev = orders_df.groupby("category")["revenue"].sum().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(11, 7))
    bars = ax.barh(cat_rev.index, cat_rev.values,
                   color=COLORS["blue"], alpha=0.85)
    for bar, val in zip(bars, cat_rev.values):
        ax.text(val + 100, bar.get_y() + bar.get_height() / 2,
                f"${val:,.0f}", va="center", fontsize=9, fontweight="bold")
    ax.set_title("Total Revenue by Product Category",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Revenue ($)")
    return save(fig, "03_revenue_by_category")


def plot_monthly_revenue(orders_df):
    """Line chart — monthly revenue trend."""
    orders_df = orders_df.copy()
    orders_df["order_date"] = pd.to_datetime(orders_df["order_date"])
    monthly = orders_df.groupby(
        orders_df["order_date"].dt.to_period("M")
    )["revenue"].sum().reset_index()
    monthly["order_date"] = monthly["order_date"].astype(str)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(range(len(monthly)), monthly["revenue"],
            color=COLORS["blue"], linewidth=2.5, marker="o", markersize=5)
    ax.fill_between(range(len(monthly)), monthly["revenue"],
                    alpha=0.15, color=COLORS["blue"])
    ax.set_title("Monthly Revenue Trend",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue ($)")
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels(monthly["order_date"], rotation=45, ha="right")
    return save(fig, "04_monthly_revenue")


def plot_clv_distribution(clv_df):
    """Pie chart — CLV segment distribution."""
    clv_counts = clv_df["clv_segment"].value_counts()
    colors = [COLORS["green"], COLORS["blue"],
              COLORS["orange"], COLORS["red"]]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.pie(clv_counts.values, labels=clv_counts.index,
           colors=colors[:len(clv_counts)],
           autopct="%1.1f%%", startangle=90,
           wedgeprops={"edgecolor": "white", "linewidth": 2})
    ax.set_title("Customer Lifetime Value Segments",
                 fontsize=14, fontweight="bold", pad=20)
    return save(fig, "05_clv_distribution")


def plot_churn_risk(churn_df):
    """Bar chart — churn risk distribution."""
    risk_counts = churn_df["churn_risk"].value_counts()
    colors = [COLORS["green"] if r == "Low" else
              COLORS["orange"] if r == "Medium" else
              COLORS["red"] for r in risk_counts.index]
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(risk_counts.index, risk_counts.values,
                  color=colors, alpha=0.85)
    for bar, val in zip(bars, risk_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 2,
                str(val), ha="center", fontsize=11, fontweight="bold")
    ax.set_title("Customer Churn Risk Distribution",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Churn Risk Level")
    ax.set_ylabel("Number of Customers")
    return save(fig, "06_churn_risk")


def plot_acquisition_channel(customers_df, orders_df):
    """Bar chart — revenue by acquisition channel."""
    merged = customers_df.merge(orders_df, on="customer_id")
    channel_rev = merged.groupby("acquisition_channel")[
        "revenue"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(channel_rev.index, channel_rev.values,
                  color=COLORS["teal"], alpha=0.85)
    for bar, val in zip(bars, channel_rev.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 100,
                f"${val:,.0f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_title("Revenue by Customer Acquisition Channel",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Total Revenue ($)")
    plt.xticks(rotation=20, ha="right")
    return save(fig, "07_acquisition_channel")


def plot_rfm_heatmap(segmented_df):
    """Heatmap — average monetary value by R and F scores."""
    pivot = segmented_df.pivot_table(
        values="monetary", index="r_score",
        columns="f_score", aggfunc="mean"
    ).round(0)
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="Blues",
                ax=ax, linewidths=0.5)
    ax.set_title("Average Revenue by Recency and Frequency Score",
                 fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Frequency Score")
    ax.set_ylabel("Recency Score")
    return save(fig, "08_rfm_heatmap")
