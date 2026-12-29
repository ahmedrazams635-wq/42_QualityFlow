"""Generate reproducible synthetic sample datasets for QualityFlow demos/tests.

Produces:
  data/sample_csv/customers.csv
  data/sample_csv/orders.csv
  data/sample_csv/orders_v2.csv   (a later "version" with injected drift)
  data/sample_json/products.json

Deliberately injects data-quality problems (missing values, duplicates,
out-of-range values, bad emails, orphan foreign keys) so the platform has
something real to find.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
CSV_DIR = ROOT / "data" / "sample_csv"
JSON_DIR = ROOT / "data" / "sample_json"

STATUSES = ["pending", "shipped", "delivered", "cancelled"]
CATEGORIES = ["electronics", "home", "books", "sports", "toys"]


def generate_customers(n: int, rng: random.Random, np_rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for i in range(1, n + 1):
        email = f"customer{i}@example.com"
        if rng.random() < 0.03:  # inject malformed emails
            email = f"customer{i}example.com"
        rows.append(
            {
                "customer_id": i,
                "full_name": f"Customer {i}",
                "email": email,
                "signup_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(np_rng.integers(0, 600))),
                "country": rng.choice(["US", "UK", "CA", "DE", "PK", "IN"]),
            }
        )
    df = pd.DataFrame(rows)
    # inject some missing emails
    missing_idx = rng.sample(range(len(df)), k=max(1, n // 50))
    df.loc[missing_idx, "email"] = None
    return df


def generate_orders(n: int, n_customers: int, rng: random.Random, np_rng: np.random.Generator, seed_offset: int = 0) -> pd.DataFrame:
    rows = []
    for i in range(1, n + 1):
        order_id = i + seed_offset
        customer_id = rng.randint(1, n_customers)
        if rng.random() < 0.01:  # orphan foreign key
            customer_id = n_customers + rng.randint(1, 50)
        amount = round(float(np_rng.lognormal(mean=3.5, sigma=0.6)), 2)
        if rng.random() < 0.01:
            amount = round(amount * -1, 2)  # invalid negative amount
        if rng.random() < 0.005:
            amount = amount * 1000  # extreme outlier
        rows.append(
            {
                "order_id": order_id,
                "customer_id": customer_id,
                "amount": amount,
                "status": rng.choice(STATUSES),
                "order_date": pd.Timestamp("2024-06-01") + pd.Timedelta(days=int(np_rng.integers(0, 180))),
            }
        )
    df = pd.DataFrame(rows)
    # duplicate a few order_ids
    dup_count = max(1, n // 100)
    dup_rows = df.sample(n=dup_count, random_state=seed_offset + 1).copy()
    df = pd.concat([df, dup_rows], ignore_index=True)
    # missing amounts
    missing_idx = rng.sample(range(len(df)), k=max(1, n // 80))
    df.loc[missing_idx, "amount"] = None
    # invalid status values
    bad_idx = rng.sample(range(len(df)), k=max(1, n // 150))
    df.loc[bad_idx, "status"] = "unknown_status"
    return df


def generate_products(n: int, rng: random.Random, np_rng: np.random.Generator) -> list[dict]:
    products = []
    for i in range(1, n + 1):
        products.append(
            {
                "product_id": i,
                "name": f"Product {i}",
                "category": rng.choice(CATEGORIES),
                "price": round(float(np_rng.uniform(5, 500)), 2),
                "in_stock": bool(rng.random() > 0.1),
            }
        )
    return products


def main() -> None:
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    JSON_DIR.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    np_rng = np.random.default_rng(SEED)
    customers = generate_customers(500, rng, np_rng)
    customers.to_csv(CSV_DIR / "customers.csv", index=False)

    orders_v1 = generate_orders(2000, len(customers), rng, np_rng, seed_offset=0)
    orders_v1.to_csv(CSV_DIR / "orders.csv", index=False)

    # Version 2: later snapshot with schema + distribution drift for the
    # `compare` / observability demo: a new column, a shifted amount
    # distribution, and a higher missing rate in `status`.
    rng2 = random.Random(SEED + 1)
    np_rng2 = np.random.default_rng(SEED + 1)
    orders_v2 = generate_orders(2000, len(customers), rng2, np_rng2, seed_offset=10000)
    orders_v2["amount"] = (orders_v2["amount"] * 1.35).round(2)  # distribution shift
    orders_v2["discount_code"] = [
        rng2.choice([None, "SAVE10", "SAVE20", "WELCOME"]) for _ in range(len(orders_v2))
    ]  # schema drift: new column
    extra_missing = rng2.sample(range(len(orders_v2)), k=len(orders_v2) // 10)
    orders_v2.loc[extra_missing, "status"] = None  # missing-rate drift
    orders_v2.to_csv(CSV_DIR / "orders_v2.csv", index=False)

    products = generate_products(150, rng, np_rng)
    with open(JSON_DIR / "products.json", "w", encoding="utf-8") as fh:
        json.dump({"records": products}, fh, indent=2)

    print(f"Wrote {len(customers)} customers -> {CSV_DIR / 'customers.csv'}")
    print(f"Wrote {len(orders_v1)} orders (v1) -> {CSV_DIR / 'orders.csv'}")
    print(f"Wrote {len(orders_v2)} orders (v2) -> {CSV_DIR / 'orders_v2.csv'}")
    print(f"Wrote {len(products)} products -> {JSON_DIR / 'products.json'}")


if __name__ == "__main__":
    main()
