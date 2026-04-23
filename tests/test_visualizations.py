"""
Tests for e-commerce visualizations.
"""
import pytest
import os
import sys
import matplotlib
matplotlib.use("Agg")
sys.path.insert(0, os.path.abspath("."))
from scripts.data_generator import generate_customers, generate_orders, generate_products
from scripts.analytics import calculate_rfm, segment_customers, calculate_clv, predict_churn
from scripts.visualizations import (
    plot_customer_segments, plot_rfm_distribution,
    plot_revenue_by_category, plot_monthly_revenue,
    plot_clv_distribution, plot_churn_risk,
    plot_acquisition_channel, plot_rfm_heatmap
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
def clv(customers, orders):
    return calculate_clv(customers, orders)


@pytest.fixture(scope="module")
def churn(customers, orders):
    return predict_churn(customers, orders)


class TestVisualizations:

    def test_customer_segments_chart_created(self, segmented):
        path = plot_customer_segments(segmented)
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0

    def test_rfm_distribution_chart_created(self, rfm):
        path = plot_rfm_distribution(rfm)
        assert os.path.exists(path)

    def test_revenue_by_category_chart_created(self, orders):
        path = plot_revenue_by_category(orders)
        assert os.path.exists(path)

    def test_monthly_revenue_chart_created(self, orders):
        path = plot_monthly_revenue(orders)
        assert os.path.exists(path)

    def test_clv_distribution_chart_created(self, clv):
        path = plot_clv_distribution(clv)
        assert os.path.exists(path)

    def test_churn_risk_chart_created(self, churn):
        path = plot_churn_risk(churn)
        assert os.path.exists(path)

    def test_acquisition_channel_chart_created(self, customers, orders):
        path = plot_acquisition_channel(customers, orders)
        assert os.path.exists(path)

    def test_rfm_heatmap_created(self, segmented):
        path = plot_rfm_heatmap(segmented)
        assert os.path.exists(path)

    def test_all_charts_are_png(self):
        charts = [f for f in os.listdir("visuals") if f.endswith(".png")]
        assert len(charts) >= 8

    def test_all_charts_non_empty(self):
        for f in os.listdir("visuals"):
            if f.endswith(".png"):
                assert os.path.getsize(f"visuals/{f}") > 0
