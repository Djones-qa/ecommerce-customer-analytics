"""
E-commerce analytics engine —
RFM analysis, customer segmentation, CLV, and churn prediction.
"""
import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime


SNAPSHOT_DATE = datetime(2024, 12, 31)


def calculate_rfm(customers_df: pd.DataFrame,
                  orders_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate RFM scores for each customer.
    R = Recency (days since last purchase)
    F = Frequency (number of orders)
    M = Monetary (total revenue)
    """
    orders_df = orders_df.copy()
    orders_df["order_date"] = pd.to_datetime(orders_df["order_date"])

    rfm = orders_df.groupby("customer_id").agg(
        recency=("order_date", lambda x: (SNAPSHOT_DATE - x.max()).days),
        frequency=("order_id", "count"),
        monetary=("revenue", "sum"),
    ).reset_index()

    rfm["monetary"] = rfm["monetary"].round(2)

    # Score 1-5 (5 is best)
    rfm["r_score"] = pd.qcut(rfm["recency"], 5,
                              labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["f_score"] = pd.qcut(rfm["frequency"].rank(method="first"),
                              5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["m_score"] = pd.qcut(rfm["monetary"].rank(method="first"),
                              5, labels=[1, 2, 3, 4, 5]).astype(int)

    rfm["rfm_score"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]
    return rfm


def segment_customers(rfm_df: pd.DataFrame) -> pd.DataFrame:
    """Segment customers based on RFM scores."""
    def get_segment(row):
        r, f, m = row["r_score"], row["f_score"], row["m_score"]
        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"
        elif r >= 3 and f >= 3:
            return "Loyal Customers"
        elif r >= 4 and f <= 2:
            return "New Customers"
        elif r >= 3 and f >= 2 and m >= 3:
            return "Potential Loyalists"
        elif r == 2 and f >= 2:
            return "At Risk"
        elif r <= 2 and f >= 3:
            return "Cannot Lose Them"
        elif r <= 2 and f <= 2 and m <= 2:
            return "Lost"
        else:
            return "Need Attention"

    rfm_df = rfm_df.copy()
    rfm_df["segment"] = rfm_df.apply(get_segment, axis=1)
    return rfm_df


def calculate_clv(customers_df: pd.DataFrame,
                  orders_df: pd.DataFrame,
                  avg_lifespan_years: float = 3.0) -> pd.DataFrame:
    """Calculate Customer Lifetime Value."""
    orders_df = orders_df.copy()
    orders_df["order_date"] = pd.to_datetime(orders_df["order_date"])

    customer_stats = orders_df.groupby("customer_id").agg(
        total_orders=("order_id", "count"),
        total_revenue=("revenue", "sum"),
        avg_order_value=("revenue", "mean"),
        first_order=("order_date", "min"),
        last_order=("order_date", "max"),
    ).reset_index()

    customer_stats["customer_lifespan_days"] = (
        customer_stats["last_order"] - customer_stats["first_order"]
    ).dt.days + 1

    customer_stats["purchase_frequency"] = (
        customer_stats["total_orders"] /
        (customer_stats["customer_lifespan_days"] / 365)
    ).round(2)

    customer_stats["clv"] = (
        customer_stats["avg_order_value"] *
        customer_stats["purchase_frequency"] *
        avg_lifespan_years
    ).round(2)

    customer_stats["clv_segment"] = pd.cut(
        customer_stats["clv"],
        bins=[-1, 100, 500, 1500, float("inf")],
        labels=["Low", "Medium", "High", "Premium"]
    )
    return customer_stats.sort_values("clv", ascending=False)


def predict_churn(customers_df: pd.DataFrame,
                  orders_df: pd.DataFrame) -> pd.DataFrame:
    """
    Predict churn using simple rule-based scoring.
    Churn = no purchase in last 180 days.
    """
    orders_df = orders_df.copy()
    orders_df["order_date"] = pd.to_datetime(orders_df["order_date"])

    last_purchase = orders_df.groupby("customer_id").agg(
        last_order_date=("order_date", "max"),
        total_orders=("order_id", "count"),
        avg_revenue=("revenue", "mean"),
        return_rate=("is_returned", "mean"),
    ).reset_index()

    last_purchase["days_since_purchase"] = (
        SNAPSHOT_DATE - last_purchase["last_order_date"]
    ).dt.days

    last_purchase["is_churned"] = last_purchase["days_since_purchase"] > 180

    last_purchase["churn_risk_score"] = (
        (last_purchase["days_since_purchase"] / 365).clip(0, 1) * 0.5 +
        (1 - (last_purchase["total_orders"] /
              last_purchase["total_orders"].max())) * 0.3 +
        last_purchase["return_rate"] * 0.2
    ).round(3)

    last_purchase["churn_risk"] = pd.cut(
        last_purchase["churn_risk_score"],
        bins=[-0.01, 0.3, 0.6, 1.01],
        labels=["Low", "Medium", "High"]
    )
    return last_purchase.sort_values("churn_risk_score", ascending=False)


def calculate_cohort_retention(orders_df: pd.DataFrame,
                                customers_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate monthly cohort retention rates."""
    orders = orders_df.copy()
    customers = customers_df.copy()

    orders["order_date"] = pd.to_datetime(orders["order_date"])
    customers["signup_date"] = pd.to_datetime(customers["signup_date"])

    orders["order_month"] = orders["order_date"].dt.to_period("M")
    customers["cohort_month"] = customers["signup_date"].dt.to_period("M")

    merged = orders.merge(
        customers[["customer_id", "cohort_month"]], on="customer_id")
    merged["months_since_signup"] = (
        merged["order_month"] - merged["cohort_month"]
    ).apply(lambda x: x.n)

    cohort_data = merged.groupby(
        ["cohort_month", "months_since_signup"]
    )["customer_id"].nunique().reset_index()

    cohort_sizes = cohort_data[cohort_data["months_since_signup"] == 0][
        ["cohort_month", "customer_id"]
    ].rename(columns={"customer_id": "cohort_size"})

    cohort_data = cohort_data.merge(cohort_sizes, on="cohort_month")
    cohort_data["retention_rate"] = (
        cohort_data["customer_id"] / cohort_data["cohort_size"] * 100
    ).round(2)

    return cohort_data[cohort_data["months_since_signup"] <= 12]


def run_sql_queries(db_path: str = "data/ecommerce.db") -> dict:
    """Run business SQL queries."""
    conn = sqlite3.connect(db_path)
    queries = {
        "top_revenue_customers": """
            SELECT c.customer_id, c.country, c.is_premium,
                   COUNT(o.order_id) as total_orders,
                   ROUND(SUM(o.revenue), 2) as total_revenue,
                   ROUND(AVG(o.revenue), 2) as avg_order_value
            FROM customers c
            JOIN orders o ON c.customer_id = o.customer_id
            GROUP BY c.customer_id
            ORDER BY total_revenue DESC
            LIMIT 10
        """,
        "revenue_by_category": """
            SELECT category,
                   COUNT(*) as orders,
                   ROUND(SUM(revenue), 2) as total_revenue,
                   ROUND(AVG(revenue), 2) as avg_revenue,
                   ROUND(AVG(satisfaction_score), 2) as avg_satisfaction
            FROM orders
            GROUP BY category
            ORDER BY total_revenue DESC
        """,
        "revenue_by_channel": """
            SELECT channel,
                   COUNT(*) as orders,
                   ROUND(SUM(revenue), 2) as total_revenue,
                   ROUND(AVG(discount_pct) * 100, 2) as avg_discount_pct
            FROM orders
            GROUP BY channel
            ORDER BY total_revenue DESC
        """,
        "monthly_revenue": """
            SELECT SUBSTR(order_date, 1, 7) as month,
                   COUNT(*) as orders,
                   ROUND(SUM(revenue), 2) as revenue,
                   COUNT(DISTINCT customer_id) as unique_customers
            FROM orders
            GROUP BY month
            ORDER BY month
        """,
        "return_rate_by_category": """
            SELECT category,
                   COUNT(*) as total_orders,
                   SUM(is_returned) as returns,
                   ROUND(100.0 * SUM(is_returned) / COUNT(*), 2)
                   as return_rate_pct
            FROM orders
            GROUP BY category
            ORDER BY return_rate_pct DESC
        """,
        "premium_vs_standard": """
            SELECT c.is_premium,
                   COUNT(DISTINCT c.customer_id) as customers,
                   COUNT(o.order_id) as total_orders,
                   ROUND(AVG(o.revenue), 2) as avg_order_value,
                   ROUND(SUM(o.revenue), 2) as total_revenue
            FROM customers c
            JOIN orders o ON c.customer_id = o.customer_id
            GROUP BY c.is_premium
        """,
    }
    results = {}
    for name, query in queries.items():
        results[name] = pd.read_sql_query(query, conn)
    conn.close()
    return results
