"""
Generates realistic e-commerce customer and transaction data
for RFM analysis, churn prediction, and customer segmentation.
"""
import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import datetime, timedelta
import sqlite3
import os

fake = Faker()
Faker.seed(42)
random.seed(42)
np.random.seed(42)

CATEGORIES = [
    "Electronics", "Clothing", "Books", "Home & Garden",
    "Sports", "Beauty", "Toys", "Food & Beverage",
    "Automotive", "Health"
]

CHANNELS = ["Email", "Social Media", "Organic Search",
            "Paid Search", "Direct", "Referral"]

COUNTRIES = ["US", "UK", "CA", "AU", "DE", "FR"]


def generate_customers(num_customers: int = 1000) -> pd.DataFrame:
    """Generate realistic customer data."""
    records = []
    base_date = datetime(2022, 1, 1)

    for i in range(1, num_customers + 1):
        signup_date = base_date + timedelta(days=random.randint(0, 730))
        age = random.randint(18, 70)
        records.append({
            "customer_id": f"CUST{i:05d}",
            "age": age,
            "gender": random.choice(["M", "F", "Other"]),
            "country": random.choice(COUNTRIES),
            "acquisition_channel": random.choice(CHANNELS),
            "signup_date": signup_date.strftime("%Y-%m-%d"),
            "is_premium": random.random() < 0.25,
            "email_opt_in": random.random() < 0.70,
            "age_group": "Senior" if age >= 55 else
                        "Middle" if age >= 35 else "Young",
        })
    return pd.DataFrame(records)


def generate_orders(customers_df: pd.DataFrame,
                    num_orders: int = 5000) -> pd.DataFrame:
    """Generate realistic order transaction data."""
    records = []
    snapshot_date = datetime(2024, 12, 31)

    for i in range(1, num_orders + 1):
        customer = customers_df.sample(1).iloc[0]
        signup = datetime.strptime(customer["signup_date"], "%Y-%m-%d")
        order_date = signup + timedelta(
            days=random.randint(1, (snapshot_date - signup).days or 1))
        quantity = random.randint(1, 5)
        unit_price = round(random.uniform(5, 500), 2)
        discount = round(random.uniform(0, 0.30), 2)
        revenue = round(quantity * unit_price * (1 - discount), 2)

        records.append({
            "order_id": f"ORD{i:06d}",
            "customer_id": customer["customer_id"],
            "order_date": order_date.strftime("%Y-%m-%d"),
            "category": random.choice(CATEGORIES),
            "quantity": quantity,
            "unit_price": unit_price,
            "discount_pct": discount,
            "revenue": revenue,
            "channel": random.choice(CHANNELS),
            "is_returned": random.random() < 0.08,
            "days_to_deliver": random.randint(1, 14),
            "satisfaction_score": round(random.uniform(1, 5), 1),
        })
    return pd.DataFrame(records)


def generate_products(num_products: int = 200) -> pd.DataFrame:
    """Generate product catalog data."""
    records = []
    for i in range(1, num_products + 1):
        price = round(random.uniform(5, 999), 2)
        records.append({
            "product_id": f"PROD{i:04d}",
            "name": fake.catch_phrase(),
            "category": random.choice(CATEGORIES),
            "price": price,
            "cost": round(price * random.uniform(0.3, 0.7), 2),
            "stock": random.randint(0, 500),
            "rating": round(random.uniform(1, 5), 1),
            "reviews": random.randint(0, 5000),
            "is_active": random.random() < 0.85,
        })
    return pd.DataFrame(records)


def save_to_sqlite(customers_df, orders_df, products_df,
                   db_path="data/ecommerce.db"):
    """Save all datasets to SQLite."""
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(db_path)
    customers_df.to_sql("customers", conn, if_exists="replace", index=False)
    orders_df.to_sql("orders", conn, if_exists="replace", index=False)
    products_df.to_sql("products", conn, if_exists="replace", index=False)
    conn.close()
    return db_path


def save_to_csv(customers_df, orders_df, products_df):
    """Save all datasets to CSV."""
    os.makedirs("data", exist_ok=True)
    customers_df.to_csv("data/customers.csv", index=False)
    orders_df.to_csv("data/orders.csv", index=False)
    products_df.to_csv("data/products.csv", index=False)
    print("CSVs saved!")
