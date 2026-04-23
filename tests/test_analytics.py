"""
Tests for RFM analysis, segmentation, CLV, and churn prediction.
"""
import pytest
import pandas as pd
import sys, os
sys.path.insert(0, os.path.abspath("."))
from scripts.data_generator import (
    generate_customers, generate_orders,
    generate_products, save_to_sqlite
)
from scripts.analytics import (
    calculate_rfm, segment_customers,
    calculate_clv, predict_churn,
    calculate_cohort_retention, run_sql_queries
)


@pytest.fixture(scope="module")
def customers():
    return generate_customers(1000)


@pytest.fixture(scope="module")
def orders(customers):
    return generate_orders(customers, 5000)


@pytest.fixture(scope="module")
def rfm(customers, orders):
    return calculate_rfm(customers, orders)


@pytest.fixture(scope="module")
def segmented(rfm):
    return segment_customers(rfm)


@pytest.fixture(scope="module")
def db(customers, orders):
    products = generate_products(200)
    save_to_sqlite(customers, orders, products)
    return "data/ecommerce.db"


class TestRFMAnalysis:

    def test_rfm_returns_dataframe(self, rfm):
        assert isinstance(rfm, pd.DataFrame)

    def test_rfm_has_required_columns(self, rfm):
        for col in ["recency", "frequency", "monetary",
                    "r_score", "f_score", "m_score", "rfm_score"]:
            assert col in rfm.columns

    def test_recency_is_positive(self, rfm):
        assert (rfm["recency"] >= 0).all()

    def test_frequency_is_positive(self, rfm):
        assert (rfm["frequency"] >= 1).all()

    def test_monetary_is_positive(self, rfm):
        assert (rfm["monetary"] > 0).all()

    def test_scores_within_range(self, rfm):
        for col in ["r_score", "f_score", "m_score"]:
            assert rfm[col].between(1, 5).all()

    def test_rfm_score_within_range(self, rfm):
        assert rfm["rfm_score"].between(3, 15).all()


class TestCustomerSegmentation:

    def test_segmented_has_segment_column(self, segmented):
        assert "segment" in segmented.columns

    def test_segment_values_valid(self, segmented):
        valid = {"Champions", "Loyal Customers", "New Customers",
                 "Potential Loyalists", "At Risk",
                 "Cannot Lose Them", "Lost", "Need Attention"}
        assert set(segmented["segment"].unique()).issubset(valid)

    def test_all_customers_segmented(self, segmented, rfm):
        assert len(segmented) == len(rfm)

    def test_champions_have_high_scores(self, segmented):
        champions = segmented[segmented["segment"] == "Champions"]
        if len(champions) > 0:
            assert (champions["rfm_score"] >= 9).all()


class TestCLV:

    def test_clv_returns_dataframe(self, customers, orders):
        result = calculate_clv(customers, orders)
        assert isinstance(result, pd.DataFrame)

    def test_clv_is_positive(self, customers, orders):
        result = calculate_clv(customers, orders)
        assert (result["clv"] > 0).all()

    def test_clv_segment_values_valid(self, customers, orders):
        result = calculate_clv(customers, orders)
        valid = {"Low", "Medium", "High", "Premium"}
        actual = set(result["clv_segment"].dropna().astype(str).unique())
        assert actual.issubset(valid)

    def test_sorted_by_clv_descending(self, customers, orders):
        result = calculate_clv(customers, orders)
        clv_values = result["clv"].tolist()
        assert clv_values == sorted(clv_values, reverse=True)


class TestChurnPrediction:

    def test_churn_returns_dataframe(self, customers, orders):
        result = predict_churn(customers, orders)
        assert isinstance(result, pd.DataFrame)

    def test_churn_risk_score_within_range(self, customers, orders):
        result = predict_churn(customers, orders)
        assert result["churn_risk_score"].between(0, 1).all()

    def test_churn_risk_values_valid(self, customers, orders):
        result = predict_churn(customers, orders)
        valid = {"Low", "Medium", "High"}
        actual = set(result["churn_risk"].dropna().astype(str).unique())
        assert actual.issubset(valid)

    def test_churned_customers_have_high_days(self, customers, orders):
        result = predict_churn(customers, orders)
        churned = result[result["is_churned"] == True]
        assert (churned["days_since_purchase"] > 180).all()


class TestSQLQueries:

    def test_all_queries_return_results(self, db):
        results = run_sql_queries(db)
        expected = ["top_revenue_customers", "revenue_by_category",
                    "revenue_by_channel", "monthly_revenue",
                    "return_rate_by_category", "premium_vs_standard"]
        for key in expected:
            assert key in results
            assert len(results[key]) > 0

    def test_top_revenue_returns_10(self, db):
        results = run_sql_queries(db)
        assert len(results["top_revenue_customers"]) == 10

    def test_revenue_by_category_has_all_categories(self, db):
        results = run_sql_queries(db)
        assert len(results["revenue_by_category"]) == 10
