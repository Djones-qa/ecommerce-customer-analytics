"""
Tests for e-commerce data generation.
"""
import pytest
import sys, os
sys.path.insert(0, os.path.abspath("."))
from scripts.data_generator import (
    generate_customers, generate_orders,
    generate_products, save_to_sqlite, save_to_csv
)


@pytest.fixture(scope="module")
def customers():
    return generate_customers(1000)


@pytest.fixture(scope="module")
def orders(customers):
    return generate_orders(customers, 5000)


@pytest.fixture(scope="module")
def products():
    return generate_products(200)


class TestCustomerGeneration:

    def test_correct_customer_count(self, customers):
        assert len(customers) == 1000

    def test_customer_ids_unique(self, customers):
        assert customers["customer_id"].nunique() == 1000

    def test_age_within_valid_range(self, customers):
        assert customers["age"].between(18, 70).all()

    def test_gender_values_valid(self, customers):
        valid = {"M", "F", "Other"}
        assert set(customers["gender"].unique()).issubset(valid)

    def test_no_null_values(self, customers):
        assert customers.isnull().sum().sum() == 0

    def test_is_premium_is_boolean(self, customers):
        assert customers["is_premium"].dtype == bool

    def test_premium_rate_reasonable(self, customers):
        rate = customers["is_premium"].mean()
        assert 0.15 <= rate <= 0.35

    def test_age_group_assigned_correctly(self, customers):
        seniors = customers[customers["age"] >= 55]["age_group"]
        assert (seniors == "Senior").all()


class TestOrderGeneration:

    def test_correct_order_count(self, orders):
        assert len(orders) == 5000

    def test_order_ids_unique(self, orders):
        assert orders["order_id"].nunique() == 5000

    def test_revenue_is_positive(self, orders):
        assert (orders["revenue"] > 0).all()

    def test_discount_within_range(self, orders):
        assert orders["discount_pct"].between(0, 0.30).all()

    def test_satisfaction_within_range(self, orders):
        assert orders["satisfaction_score"].between(1, 5).all()

    def test_return_rate_reasonable(self, orders):
        rate = orders["is_returned"].mean()
        assert 0.03 <= rate <= 0.15

    def test_category_values_valid(self, orders):
        from scripts.data_generator import CATEGORIES
        assert set(orders["category"].unique()).issubset(set(CATEGORIES))

    def test_days_to_deliver_positive(self, orders):
        assert (orders["days_to_deliver"] >= 1).all()


class TestProductGeneration:

    def test_correct_product_count(self, products):
        assert len(products) == 200

    def test_product_ids_unique(self, products):
        assert products["product_id"].nunique() == 200

    def test_price_is_positive(self, products):
        assert (products["price"] > 0).all()

    def test_cost_less_than_price(self, products):
        assert (products["cost"] < products["price"]).all()

    def test_rating_within_range(self, products):
        assert products["rating"].between(1, 5).all()


class TestDataPersistence:

    def test_save_to_csv(self, customers, orders, products):
        save_to_csv(customers, orders, products)
        assert os.path.exists("data/customers.csv")
        assert os.path.exists("data/orders.csv")
        assert os.path.exists("data/products.csv")

    def test_save_to_sqlite(self, customers, orders, products):
        path = save_to_sqlite(customers, orders, products)
        assert os.path.exists(path)
