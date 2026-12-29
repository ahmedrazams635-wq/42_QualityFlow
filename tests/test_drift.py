from __future__ import annotations

import numpy as np
import pandas as pd

from qualityflow.drift import (
    compare_dataset_versions,
    detect_schema_drift,
    drift_report_from_dict,
)
from qualityflow.profiling import profile_dataset


def test_schema_drift_detects_added_column():
    baseline = pd.DataFrame({"a": [1, 2, 3]})
    current = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    bp = profile_dataset(baseline, "base")
    cp = profile_dataset(current, "cur")
    changes = detect_schema_drift(bp, cp)
    assert any(c.change_type == "added_column" and c.column == "b" for c in changes)


def test_schema_drift_detects_removed_column():
    baseline = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    current = pd.DataFrame({"a": [1, 2, 3]})
    bp = profile_dataset(baseline, "base")
    cp = profile_dataset(current, "cur")
    changes = detect_schema_drift(bp, cp)
    assert any(c.change_type == "removed_column" and c.column == "b" for c in changes)


def test_schema_drift_detects_dtype_change():
    baseline = pd.DataFrame({"a": [1, 2, 3]})
    current = pd.DataFrame({"a": ["1", "2", "3"]})
    bp = profile_dataset(baseline, "base")
    cp = profile_dataset(current, "cur")
    changes = detect_schema_drift(bp, cp)
    assert any(c.change_type == "dtype_changed" for c in changes)


def test_no_schema_drift_when_identical():
    df = pd.DataFrame({"a": [1, 2, 3]})
    bp = profile_dataset(df, "base")
    cp = profile_dataset(df, "cur")
    assert detect_schema_drift(bp, cp) == []


def test_numeric_distribution_drift_detected():
    rng = np.random.default_rng(0)
    baseline = pd.DataFrame({"x": rng.normal(0, 1, 500)})
    current = pd.DataFrame({"x": rng.normal(5, 1, 500)})  # clearly shifted mean
    bp = profile_dataset(baseline, "base")
    cp = profile_dataset(current, "cur")
    report = compare_dataset_versions(baseline, current, bp, cp)
    x_drift = next(c for c in report.column_drifts if c.column == "x")
    assert x_drift.drifted is True
    assert report.has_data_drift is True


def test_no_distribution_drift_for_identical_samples():
    rng = np.random.default_rng(1)
    baseline = pd.DataFrame({"x": rng.normal(0, 1, 500)})
    current_vals = baseline["x"].copy()
    current = pd.DataFrame({"x": current_vals})
    bp = profile_dataset(baseline, "base")
    cp = profile_dataset(current, "cur")
    report = compare_dataset_versions(baseline, current, bp, cp)
    x_drift = next(c for c in report.column_drifts if c.column == "x")
    assert x_drift.drifted is False


def test_missing_rate_drift_triggers_alert():
    baseline = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
    current = pd.DataFrame({"x": [1, 2, None, None, None, None, None, 8, 9, 10]})
    bp = profile_dataset(baseline, "base")
    cp = profile_dataset(current, "cur")
    report = compare_dataset_versions(baseline, current, bp, cp, missing_pct_threshold=10.0)
    x_drift = next(c for c in report.column_drifts if c.column == "x")
    assert x_drift.drifted is True
    assert "missing-value rate" in x_drift.reason


def test_categorical_distribution_drift():
    baseline = pd.DataFrame({"cat": ["a"] * 90 + ["b"] * 10})
    current = pd.DataFrame({"cat": ["a"] * 10 + ["b"] * 90})
    bp = profile_dataset(baseline, "base")
    cp = profile_dataset(current, "cur")
    report = compare_dataset_versions(baseline, current, bp, cp)
    cat_drift = next(c for c in report.column_drifts if c.column == "cat")
    assert cat_drift.drifted is True


def test_drift_report_roundtrip():
    rng = np.random.default_rng(2)
    baseline = pd.DataFrame({"x": rng.normal(0, 1, 200), "y": [1, 2, 3] * 66 + [1, 2]})
    current = pd.DataFrame({"x": rng.normal(0, 1, 200), "y": [1, 2, 3] * 66 + [1, 2], "z": [1] * 200})
    bp = profile_dataset(baseline, "base")
    cp = profile_dataset(current, "cur")
    report = compare_dataset_versions(baseline, current, bp, cp)
    restored = drift_report_from_dict(report.to_dict())
    assert restored.baseline_name == report.baseline_name
    assert restored.has_schema_drift == report.has_schema_drift
    assert len(restored.column_drifts) == len(report.column_drifts)
