from __future__ import annotations

import pytest

from qualityflow.validation import (
    RuleConfigError,
    ValidationRule,
    load_rules,
    validate_dataset,
    validation_report_from_dict,
)


def test_load_rules_from_yaml(orders_rules_path):
    rules = load_rules(orders_rules_path)
    assert len(rules) == 7
    assert rules[0].column == "order_id"
    assert rules[0].type == "not_null"


def test_load_rules_rejects_unsupported_type(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("rules:\n  - column: x\n    type: not_a_real_type\n", encoding="utf-8")
    with pytest.raises(RuleConfigError):
        load_rules(bad)


def test_not_null_rule(orders_df):
    rule = ValidationRule(column="amount", type="not_null")
    report = validate_dataset(orders_df, [rule])
    assert report.results[0].failed_count == 1


def test_unique_rule(orders_df):
    rule = ValidationRule(column="order_id", type="unique")
    report = validate_dataset(orders_df, [rule])
    # order_id=1 appears twice -> 2 failing rows
    assert report.results[0].failed_count == 2


def test_range_rule(orders_df):
    rule = ValidationRule(column="amount", type="range", params={"min": 0, "max": 1000})
    report = validate_dataset(orders_df, [rule])
    assert report.results[0].failed_count == 1  # the -10.0 value


def test_allowed_values_rule(orders_df):
    rule = ValidationRule(
        column="status",
        type="allowed_values",
        params={"values": ["pending", "shipped", "delivered", "cancelled"]},
    )
    report = validate_dataset(orders_df, [rule])
    assert report.results[0].failed_count == 1  # 'weird'


def test_regex_rule(customers_df):
    rule = ValidationRule(
        column="email", type="regex", params={"pattern": r"^[^@\s]+@[^@\s]+\.[^@\s]+$"}
    )
    report = validate_dataset(customers_df, [rule])
    # 'bad-email' fails the pattern, and the null email also fails
    assert report.results[0].failed_count == 2


def test_dtype_rule(orders_df):
    rule = ValidationRule(column="amount", type="dtype", params={"allowed": ["float64"]})
    report = validate_dataset(orders_df, [rule])
    assert report.results[0].failed_count == 0


def test_dtype_rule_requires_allowed_param(orders_df):
    rule = ValidationRule(column="amount", type="dtype", params={})
    with pytest.raises(RuleConfigError):
        validate_dataset(orders_df, [rule])


def test_referential_integrity_rule(orders_df, customers_df):
    rule = ValidationRule(
        column="customer_id",
        type="referential_integrity",
        params={"ref_dataset": "customers", "ref_column": "customer_id"},
    )
    report = validate_dataset(orders_df, [rule], ref_datasets={"customers": customers_df})
    assert report.results[0].failed_count == 1  # customer_id=999


def test_referential_integrity_requires_ref_dataset(orders_df):
    rule = ValidationRule(
        column="customer_id",
        type="referential_integrity",
        params={"ref_column": "customer_id"},
    )
    with pytest.raises(RuleConfigError):
        validate_dataset(orders_df, [rule], ref_datasets={})


def test_date_rule(orders_df):
    rule = ValidationRule(column="order_date", type="date", params={"format": "%Y-%m-%d"})
    report = validate_dataset(orders_df, [rule])
    assert report.results[0].failed_count == 0


def test_date_rule_detects_invalid_dates():
    import pandas as pd

    df = pd.DataFrame({"d": ["2024-01-01", "not-a-date", None]})
    rule = ValidationRule(column="d", type="date", params={"format": "%Y-%m-%d"})
    report = validate_dataset(df, [rule])
    assert report.results[0].failed_count == 1


def test_missing_column_reported_not_crashed(orders_df):
    rule = ValidationRule(column="does_not_exist", type="not_null")
    report = validate_dataset(orders_df, [rule])
    assert "not found" in report.results[0].failure_reason


def test_failed_records_never_silently_discarded(orders_df, customers_df):
    rules = [
        ValidationRule(column="amount", type="not_null"),
        ValidationRule(column="order_id", type="unique"),
    ]
    report = validate_dataset(orders_df, rules, dataset_name="orders")
    # Every failing (rule, row) pair must appear in failed_records.
    total_failures = sum(r.failed_count for r in report.results)
    assert len(report.failed_records) == total_failures
    assert set(report.failed_records.columns) == {
        "_row_index",
        "column",
        "rule_type",
        "rule_label",
        "reason",
        "value",
    }


def test_validation_report_passed_flag(orders_df):
    rules = [ValidationRule(column="order_id", type="not_null")]
    report = validate_dataset(orders_df, rules)
    assert report.passed is True

    rules_failing = [ValidationRule(column="amount", type="not_null")]
    report_failing = validate_dataset(orders_df, rules_failing)
    assert report_failing.passed is False


def test_validation_report_roundtrip(orders_df):
    rules = [
        ValidationRule(column="amount", type="not_null"),
        ValidationRule(column="order_id", type="unique"),
    ]
    report = validate_dataset(orders_df, rules, dataset_name="orders")
    payload = report.to_dict()
    restored = validation_report_from_dict(payload)
    assert restored.dataset_name == "orders"
    assert restored.passed == report.passed
    assert len(restored.results) == len(report.results)
