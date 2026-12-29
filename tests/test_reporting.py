from __future__ import annotations

import json

from qualityflow.drift import compare_dataset_versions
from qualityflow.profiling import profile_dataset
from qualityflow.reporting import generate_html_report, generate_json_report, write_reports
from qualityflow.scoring import compute_quality_score
from qualityflow.validation import ValidationRule, validate_dataset


def test_generate_html_report_contains_key_sections(orders_df):
    profile = profile_dataset(orders_df, "orders")
    score = compute_quality_score(profile)
    html = generate_html_report(profile, score)
    assert "<html" in html
    assert "orders" in html
    assert "Quality Dimension Scores" not in html or "chart" in html  # chart embedded as base64
    assert "base64" in html


def test_generate_html_report_with_validation_and_drift(orders_df, customers_df):
    profile = profile_dataset(orders_df, "orders")
    rule = ValidationRule(column="amount", type="not_null")
    validation = validate_dataset(orders_df, [rule], dataset_name="orders")
    score = compute_quality_score(profile, validation)

    current_df = orders_df.copy()
    current_df["extra"] = 1
    current_profile = profile_dataset(current_df, "orders_v2")
    drift = compare_dataset_versions(orders_df, current_df, profile, current_profile)

    html = generate_html_report(profile, score, validation, drift)
    assert "Validation Results" in html
    assert "Data Observability" in html


def test_generate_json_report_is_serializable(orders_df):
    profile = profile_dataset(orders_df, "orders")
    score = compute_quality_score(profile)
    payload = generate_json_report(profile, score)
    # must not raise
    serialized = json.dumps(payload, default=str)
    assert "orders" in serialized


def test_write_reports_creates_files(tmp_path, orders_df):
    profile = profile_dataset(orders_df, "orders")
    score = compute_quality_score(profile)
    html_path, json_path = write_reports(tmp_path, "orders", profile, score)
    assert html_path.exists()
    assert json_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["profile"]["dataset_name"] == "orders"
