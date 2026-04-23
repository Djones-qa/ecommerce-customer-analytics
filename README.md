# E-commerce Customer Analytics

![CI](https://github.com/Djones-qa/ecommerce-customer-analytics/actions/workflows/ecommerce-tests.yml/badge.svg)

Comprehensive e-commerce customer analytics framework using Python, Pandas, Scikit-learn, Matplotlib, and SQLite. Covers RFM analysis, customer segmentation, Customer Lifetime Value calculation, churn prediction, cohort retention analysis, and SQL business queries.

## Why E-commerce Analytics Matters
Understanding customer behavior drives revenue growth:
- RFM analysis identifies your most valuable customers
- Churn prediction saves revenue before customers leave
- CLV guides marketing spend and acquisition strategy
- Cohort analysis reveals retention patterns over time
- Segmentation enables personalized marketing campaigns

## Tech Stack
- Python 3.x
- Pandas — data manipulation and RFM calculation
- NumPy — numerical calculations
- Matplotlib + Seaborn — customer analytics visualizations
- Scikit-learn — churn prediction modeling
- SQLite — SQL business intelligence queries
- Pytest — test execution and fixtures
- GitHub Actions CI

## Project Structure
`
ecommerce-customer-analytics/
├── scripts/
│   ├── data_generator.py    # Customer, order, product data generation
│   ├── analytics.py         # RFM, CLV, churn, cohort analysis
│   └── visualizations.py    # Customer analytics charts
├── tests/
│   ├── test_data_generation.py  # Data quality tests
│   ├── test_analytics.py        # Analytics accuracy tests
│   └── test_visualizations.py   # Chart generation tests
├── data/                    # Generated CSV and SQLite datasets
├── visuals/                 # Generated PNG dashboard charts
├── conftest.py
├── pytest.ini
├── requirements.txt
└── .github/workflows/
    └── ecommerce-tests.yml
`

## Analytics Covered

### RFM Analysis
- Recency — days since last purchase
- Frequency — number of orders placed
- Monetary — total revenue generated
- Scores 1-5 for each dimension
- Composite RFM score 3-15

### Customer Segmentation
- Champions — best customers, buy often, spend most
- Loyal Customers — regular buyers with good scores
- New Customers — recent first-time buyers
- Potential Loyalists — recent buyers with potential
- At Risk — used to buy but havent recently
- Cannot Lose Them — high value but going inactive
- Lost — lowest scores across all dimensions

### Customer Lifetime Value
- Average order value calculation
- Purchase frequency per year
- Projected 3-year CLV
- CLV segments — Low, Medium, High, Premium

### Churn Prediction
- 180-day inactivity threshold
- Churn risk score combining recency, frequency, and returns
- Risk levels — Low, Medium, High

### Cohort Retention
- Monthly cohort grouping by signup date
- Retention rate per cohort per month
- 12-month retention tracking

## SQL Business Queries
- Top 10 revenue customers
- Revenue by product category
- Revenue by acquisition channel
- Monthly revenue trend
- Return rate by category
- Premium vs standard customer comparison

## Charts Generated
1. Customer Segments — RFM bar chart
2. RFM Metric Distributions — histograms
3. Revenue by Product Category
4. Monthly Revenue Trend — line chart
5. CLV Segment Distribution — pie chart
6. Churn Risk Distribution
7. Revenue by Acquisition Channel
8. RFM Score Heatmap — recency vs frequency

## Run Tests
`ash
pip install -r requirements.txt
python -m pytest tests/ -v
`

## Author
Darrius Jones - github.com/Djones-qa