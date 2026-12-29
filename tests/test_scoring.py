from __future__ import annotations

import pandas as pd

from qualityflow.profiling import profile_dataset
from qualityflow.scoring import compute_quality_score, quality_score_from_dict
from qualityflow.validation import ValidationRule, validate_dataset


def test_perfect_dataset_scores_100():
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": ["x", "y", "z", "x", "y"]})
    profile = profile_dataset(df, "perfect")
    score = compute_quality_score(profile)
    assert score.completeness_score == 100.0
    assert score.uniqueness_score == 100.0
    assert score.overall_score == 100.0


def test_missing_values_reduce_completeness():
    df = pd.DataFrame({"a": [1, None, 3, None, 5]})
    profile = profile_dataset(df, "dirty")
    score = compute_quality_score(profile)
    assert score.completeness_score < 100.0
    assert score.overall_score < 100.0


def test_duplicate_rows_reduce_uniqueness():
    df = pd.DataFrame({"a": [1, 1, 2, 3], "b": ["x", "x", "y", "z"]})
    profile = profile_dataset(df, "dupes")
    score = compute_quality_score(profile)
    assert score.uniqueness_score < 100.0


def test_validation_failures_reduce_validity(orders_df):
    profile = profile_dataset(orders_df, "orders")
    rule = ValidationRule(column="amount", type="not_null")
    report = validate_dataset(orders_df, [rule])
    score_with_validation = compute_quality_score(profile, report)
    score_without_validation = compute_quality_score(profile, None)
    assert score_with_validation.validity_score < score_without_validation.validity_score


def test_weights_sum_influences_overall():
    df = pd.DataFrame({"a": [1, None, 3, 4]})
    profile = profile_dataset(df, "weighted")
    heavy_completeness_weights = {
        "completeness": 1.0,
        "uniqueness": 0.0,
        "validity": 0.0,
        "consistency": 0.0,
    }
    score = compute_quality_score(profile, weights=heavy_completeness_weights)
    assert round(score.overall_score, 2) == round(score.completeness_score, 2)


def test_top_issues_identify_worst_column():
    df = pd.DataFrame({"good": [1, 2, 3, 4], "bad": [1, None, None, None]})
    profile = profile_dataset(df, "issues")
    score = compute_quality_score(profile)
    assert any(i.column_or_rule == "bad" for i in score.top_issues)


def test_score_roundtrip_to_dict_and_back():
    df = pd.DataFrame({"a": [1, None, 3]})
    profile = profile_dataset(df, "roundtrip")
    score = compute_quality_score(profile)
    restored = quality_score_from_dict(score.to_dict())
    assert restored.dataset_name == score.dataset_name
    assert round(restored.overall_score, 1) == round(score.overall_score, 1)
