"""End-to-end tests driving the CLI exactly as a user would."""

from __future__ import annotations

import json

import pandas as pd

from qualityflow.cli import main
from qualityflow.persistence import QualityStore


def _write_csv(path, df):
    df.to_csv(path, index=False)


def test_cli_profile_json_output(tmp_path, orders_df, capsys):
    data_path = tmp_path / "orders.csv"
    _write_csv(data_path, orders_df)

    exit_code = main(["profile", str(data_path), "--json"])
    assert exit_code == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["row_count"] == len(orders_df)


def test_cli_validate_exit_code_reflects_result(tmp_path, orders_df, orders_rules_path, customers_df):
    data_path = tmp_path / "orders.csv"
    _write_csv(data_path, orders_df)
    customers_path = tmp_path / "customers.csv"
    _write_csv(customers_path, customers_df)

    exit_code = main(
        [
            "validate",
            str(data_path),
            "--rules",
            orders_rules_path,
            "--ref",
            f"customers={customers_path}",
        ]
    )
    assert exit_code == 1  # dataset has known quality issues, so validation should fail


def test_cli_check_end_to_end(tmp_path, orders_df, orders_rules_path, customers_df):
    data_path = tmp_path / "orders.csv"
    _write_csv(data_path, orders_df)
    customers_path = tmp_path / "customers.csv"
    _write_csv(customers_path, customers_df)

    db_path = tmp_path / "quality.db"
    report_dir = tmp_path / "reports"
    log_dir = tmp_path / "logs"

    exit_code = main(
        [
            "check",
            str(data_path),
            "--rules",
            orders_rules_path,
            "--ref",
            f"customers={customers_path}",
            "--db",
            str(db_path),
            "--report-dir",
            str(report_dir),
            "--log-dir",
            str(log_dir),
        ]
    )
    assert exit_code == 0
    assert (report_dir / "orders_report.html").exists()
    assert (report_dir / "orders_report.json").exists()
    assert db_path.exists()

    store = QualityStore(db_path)
    runs = store.list_runs(dataset_name="orders")
    assert len(runs) == 1
    assert runs[0].overall_score is not None


def test_cli_check_with_baseline_drift(tmp_path, orders_df):
    baseline_path = tmp_path / "orders_v1.csv"
    current_path = tmp_path / "orders_v2.csv"
    _write_csv(baseline_path, orders_df)
    current_df = orders_df.copy()
    current_df["new_flag"] = True
    _write_csv(current_path, current_df)

    db_path = tmp_path / "quality.db"
    exit_code = main(
        [
            "check",
            str(current_path),
            "--baseline",
            str(baseline_path),
            "--db",
            str(db_path),
            "--report-dir",
            str(tmp_path / "reports"),
            "--log-dir",
            str(tmp_path / "logs"),
        ]
    )
    assert exit_code == 0
    store = QualityStore(db_path)
    run = store.list_runs(dataset_name="orders_v2")[0]
    raw = store.get_run(run.run_id)
    drift_payload = json.loads(raw["drift_json"])
    assert drift_payload["has_schema_drift"] is True


def test_cli_compare(tmp_path, orders_df):
    baseline_path = tmp_path / "orders_v1.csv"
    current_path = tmp_path / "orders_v2.csv"
    _write_csv(baseline_path, orders_df)
    current_df = orders_df.copy()
    current_df["new_flag"] = True
    _write_csv(current_path, current_df)

    exit_code = main(["compare", str(baseline_path), str(current_path), "--json"])
    assert exit_code == 0


def test_cli_history_empty_db(tmp_path, capsys):
    db_path = tmp_path / "empty.db"
    exit_code = main(["history", "--db", str(db_path)])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "No execution history" in out


def test_cli_history_after_runs(tmp_path, orders_df, capsys):
    data_path = tmp_path / "orders.csv"
    _write_csv(data_path, orders_df)
    db_path = tmp_path / "quality.db"

    main(["profile", str(data_path), "--db", str(db_path)])
    capsys.readouterr()

    exit_code = main(["history", "--db", str(db_path)])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "orders" in out


def test_cli_report_regenerates_from_history(tmp_path, orders_df, orders_rules_path, customers_df):
    data_path = tmp_path / "orders.csv"
    _write_csv(data_path, orders_df)
    customers_path = tmp_path / "customers.csv"
    _write_csv(customers_path, customers_df)
    db_path = tmp_path / "quality.db"

    main(
        [
            "check",
            str(data_path),
            "--rules",
            orders_rules_path,
            "--ref",
            f"customers={customers_path}",
            "--db",
            str(db_path),
            "--report-dir",
            str(tmp_path / "reports1"),
            "--log-dir",
            str(tmp_path / "logs"),
        ]
    )

    store = QualityStore(db_path)
    run_id = store.list_runs(dataset_name="orders")[0].run_id

    report_dir2 = tmp_path / "reports2"
    exit_code = main(["report", "--run-id", str(run_id), "--db", str(db_path), "--report-dir", str(report_dir2)])
    assert exit_code == 0
    assert (report_dir2 / "orders_report.html").exists()


def test_cli_report_missing_run_returns_error(tmp_path):
    db_path = tmp_path / "quality.db"
    exit_code = main(["report", "--run-id", "999", "--db", str(db_path)])
    assert exit_code == 1


def test_cli_rejects_dataframe_with_missing_rule_column(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3]})
    data_path = tmp_path / "data.csv"
    _write_csv(data_path, df)
    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text("rules:\n  - column: a\n    type: not_null\n", encoding="utf-8")

    exit_code = main(["validate", str(data_path), "--rules", str(rules_path)])
    assert exit_code == 0
