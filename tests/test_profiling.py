from __future__ import annotations

import pandas as pd

from qualityflow.profiling import profile_dataset, profile_from_dict


def test_profile_basic_shape(orders_df):
    profile = profile_dataset(orders_df, "orders")
    assert profile.dataset_name == "orders"
    assert profile.row_count == 10
    assert profile.column_count == 5
    assert len(profile.columns) == 5


def test_profile_missing_values_detected(orders_df):
    profile = profile_dataset(orders_df, "orders")
    amount_col = profile.column("amount")
    assert amount_col.missing_count == 1
    assert amount_col.missing_pct == 10.0


def test_profile_duplicate_rows_not_counted_from_order_id_alone(orders_df):
    # Full-row duplicates (all columns identical) -- none expected here.
    profile = profile_dataset(orders_df, "orders")
    assert profile.duplicate_row_count == 0


def test_profile_numeric_stats(orders_df):
    profile = profile_dataset(orders_df, "orders")
    amount_col = profile.column("amount")
    assert amount_col.is_numeric is True
    assert amount_col.numeric_stats["min"] == -10.0
    assert amount_col.numeric_stats["max"] == 50.0


def test_profile_categorical_top_values(orders_df):
    profile = profile_dataset(orders_df, "orders")
    status_col = profile.column("status")
    assert status_col.is_numeric is False
    assert status_col.categorical_top_values is not None
    top_dict = dict(status_col.categorical_top_values)
    assert top_dict["pending"] == 5


def test_outlier_detection_iqr():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 1000]})
    profile = profile_dataset(df, "outliers", outlier_method="iqr")
    assert profile.column("x").outlier_count >= 1


def test_outlier_detection_zscore():
    # A single extreme point in a small sample is bounded by the
    # "masking effect" (max |z| <= (n-1)/sqrt(n)), so use a larger,
    # mostly-tight sample with one far outlier to exceed the threshold.
    values = list(range(1, 51)) + [100000]
    df = pd.DataFrame({"x": values})
    profile = profile_dataset(df, "outliers", outlier_method="zscore")
    assert profile.column("x").outlier_count >= 1


def test_profile_roundtrip_to_dict_and_back(orders_df):
    profile = profile_dataset(orders_df, "orders")
    payload = profile.to_dict()
    restored = profile_from_dict(payload)
    assert restored.dataset_name == profile.dataset_name
    assert restored.row_count == profile.row_count
    assert len(restored.columns) == len(profile.columns)
    assert restored.column("amount").missing_count == profile.column("amount").missing_count


def test_empty_dataframe_does_not_crash():
    df = pd.DataFrame({"a": [], "b": []})
    profile = profile_dataset(df, "empty")
    assert profile.row_count == 0
    assert profile.column("a").missing_pct == 0.0
