from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def customers_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4, 5],
            "email": [
                "a@example.com",
                "b@example.com",
                "bad-email",
                None,
                "e@example.com",
            ],
            "country": ["US", "UK", "US", "CA", "US"],
        }
    )


@pytest.fixture
def orders_df() -> pd.DataFrame:
    # Deterministic dataset with known, countable quality issues:
    #  - 1 null amount (row idx 5)
    #  - 1 duplicate order_id (order_id=1 appears twice: idx 0 and idx 6)
    #  - 1 out-of-range amount (idx 7, amount=-10)
    #  - 1 orphan customer_id (idx 8, customer_id=999)
    #  - 1 invalid status (idx 9, status='weird')
    return pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5, 6, 1, 7, 8, 9],
            "customer_id": [1, 2, 3, 4, 5, 1, 1, 2, 999, 3],
            "amount": [10.0, 20.0, 30.0, 40.0, 50.0, None, 15.0, -10.0, 25.0, 35.0],
            "status": [
                "pending",
                "shipped",
                "delivered",
                "cancelled",
                "pending",
                "shipped",
                "pending",
                "pending",
                "pending",
                "weird",
            ],
            "order_date": [
                "2024-01-01",
                "2024-01-02",
                "2024-01-03",
                "2024-01-04",
                "2024-01-05",
                "2024-01-06",
                "2024-01-07",
                "2024-01-08",
                "2024-01-09",
                "2024-01-10",
            ],
        }
    )


@pytest.fixture
def orders_rules_path(tmp_path) -> str:
    content = """
rules:
  - column: order_id
    type: not_null
  - column: order_id
    type: unique
  - column: customer_id
    type: referential_integrity
    ref_dataset: customers
    ref_column: customer_id
  - column: amount
    type: not_null
  - column: amount
    type: range
    min: 0
    max: 1000
  - column: status
    type: allowed_values
    values: [pending, shipped, delivered, cancelled]
  - column: order_date
    type: date
    format: "%Y-%m-%d"
"""
    path = tmp_path / "rules.yaml"
    path.write_text(content, encoding="utf-8")
    return str(path)
