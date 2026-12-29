from __future__ import annotations

from qualityflow.drift import compare_dataset_versions
from qualityflow.persistence import QualityStore
from qualityflow.profiling import profile_dataset
from qualityflow.scoring import compute_quality_score
from qualityflow.validation import ValidationRule, validate_dataset


def test_store_creates_schema(tmp_path):
    db_path = tmp_path / "test.db"
    QualityStore(db_path)
    assert db_path.exists()


def test_record_and_fetch_run(tmp_path, orders_df):
    store = QualityStore(tmp_path / "test.db")
    profile = profile_dataset(orders_df, "orders")
    score = compute_quality_score(profile)
    run_id = store.record_run(dataset_name="orders", run_type="check", profile=profile, score=score)

    run = store.get_run(run_id)
    assert run is not None
    assert run["dataset_name"] == "orders"
    assert run["row_count"] == len(orders_df)
    assert abs(run["overall_score"] - score.overall_score) < 1e-6


def test_list_runs_ordered_desc(tmp_path, orders_df):
    store = QualityStore(tmp_path / "test.db")
    profile = profile_dataset(orders_df, "orders")
    id1 = store.record_run(dataset_name="orders", run_type="profile", profile=profile)
    id2 = store.record_run(dataset_name="orders", run_type="profile", profile=profile)
    runs = store.list_runs(dataset_name="orders")
    assert runs[0].run_id == id2
    assert runs[1].run_id == id1


def test_list_runs_filters_by_dataset(tmp_path, orders_df, customers_df):
    store = QualityStore(tmp_path / "test.db")
    orders_profile = profile_dataset(orders_df, "orders")
    customers_profile = profile_dataset(customers_df, "customers")
    store.record_run(dataset_name="orders", run_type="profile", profile=orders_profile)
    store.record_run(dataset_name="customers", run_type="profile", profile=customers_profile)

    orders_runs = store.list_runs(dataset_name="orders")
    assert len(orders_runs) == 1
    assert orders_runs[0].dataset_name == "orders"


def test_drift_alerts_persisted(tmp_path, orders_df):
    store = QualityStore(tmp_path / "test.db")
    baseline = orders_df.copy()
    current = orders_df.copy()
    current["new_col"] = 1
    bp = profile_dataset(baseline, "base")
    cp = profile_dataset(current, "cur")
    drift_report = compare_dataset_versions(baseline, current, bp, cp)

    run_id = store.record_run(
        dataset_name="orders", run_type="compare", profile=cp, drift_report=drift_report
    )
    alerts = store.get_alerts(dataset_name="orders")
    assert len(alerts) == len(drift_report.alerts)
    assert all(a["run_id"] == run_id for a in alerts)


def test_compare_runs_computes_deltas(tmp_path, orders_df):
    store = QualityStore(tmp_path / "test.db")
    profile_v1 = profile_dataset(orders_df, "orders")
    score_v1 = compute_quality_score(profile_v1)
    run_id_1 = store.record_run(dataset_name="orders", run_type="check", profile=profile_v1, score=score_v1)

    improved_df = orders_df.dropna()
    profile_v2 = profile_dataset(improved_df, "orders")
    score_v2 = compute_quality_score(profile_v2)
    run_id_2 = store.record_run(dataset_name="orders", run_type="check", profile=profile_v2, score=score_v2)

    comparison = store.compare_runs(run_id_1, run_id_2)
    assert "overall_score" in comparison["deltas"]
    assert comparison["deltas"]["overall_score"] == round(
        score_v2.overall_score - score_v1.overall_score, 3
    )


def test_persisted_validation_report_roundtrips_through_json(tmp_path, orders_df):
    store = QualityStore(tmp_path / "test.db")
    rule = ValidationRule(column="amount", type="not_null")
    report = validate_dataset(orders_df, [rule], dataset_name="orders")
    profile = profile_dataset(orders_df, "orders")
    run_id = store.record_run(
        dataset_name="orders", run_type="validate", profile=profile, validation_report=report
    )
    raw = store.get_run(run_id)
    assert raw["validation_passed"] == 0
    assert raw["validation_json"] is not None
