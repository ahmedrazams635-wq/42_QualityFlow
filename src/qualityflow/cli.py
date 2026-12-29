"""Command-line interface for QualityFlow.

Commands:
    profile    Profile a dataset.
    validate   Validate a dataset against configured rules.
    check      Run a complete quality check (profile + validate + score + persist + report).
    compare    Compare two dataset versions for schema/data drift.
    history    View previous execution results.
    report     Regenerate a report for a stored run.
"""

from __future__ import annotations

import argparse
import json
import sys

from qualityflow.drift import compare_dataset_versions, drift_report_from_dict
from qualityflow.io_utils import dataset_name_from_path, load_dataset
from qualityflow.logging_config import configure_logging
from qualityflow.persistence import QualityStore
from qualityflow.profiling import profile_dataset, profile_from_dict, profile_summary_lines
from qualityflow.reporting import write_reports
from qualityflow.scoring import compute_quality_score, quality_score_from_dict
from qualityflow.validation import load_rules, validate_dataset, validation_report_from_dict

DEFAULT_DB = "data_quality.db"


def _parse_ref_datasets(ref_args: list[str] | None) -> dict:
    ref_datasets = {}
    for item in ref_args or []:
        if "=" not in item:
            raise SystemExit(f"--ref must be NAME=PATH, got: {item}")
        name, path = item.split("=", 1)
        ref_datasets[name] = load_dataset(path)
    return ref_datasets


def cmd_profile(args: argparse.Namespace) -> int:
    df = load_dataset(args.dataset)
    name = args.name or dataset_name_from_path(args.dataset)
    profile = profile_dataset(df, name, outlier_method=args.outlier_method)

    if args.json:
        print(json.dumps(profile.to_dict(), indent=2, default=str))
    else:
        print("\n".join(profile_summary_lines(profile)))

    if args.db:
        store = QualityStore(args.db)
        run_id = store.record_run(
            dataset_name=name, run_type="profile", dataset_path=str(args.dataset), profile=profile
        )
        print(f"\nRun recorded (run_id={run_id}) in {args.db}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    df = load_dataset(args.dataset)
    name = args.name or dataset_name_from_path(args.dataset)
    rules = load_rules(args.rules)
    ref_datasets = _parse_ref_datasets(args.ref)

    report = validate_dataset(df, rules, dataset_name=name, ref_datasets=ref_datasets)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, default=str))
    else:
        status = "PASS" if report.passed else "FAIL"
        print(f"Validation [{status}] — {report.passed_rules}/{report.total_rules} rules passed")
        for r in report.results:
            mark = "OK  " if r.passed else "FAIL"
            print(f"  [{mark}] {r.rule.label():<30} {r.failed_count}/{r.total_checked} failed"
                  + (f" — {r.failure_reason}" if r.failure_reason else ""))
        if not report.failed_records.empty:
            print(f"\n{len(report.failed_records)} failed-record entries recorded "
                  f"(not discarded) — see --json output for full detail.")

    if args.db:
        store = QualityStore(args.db)
        run_id = store.record_run(
            dataset_name=name,
            run_type="validate",
            dataset_path=str(args.dataset),
            validation_report=report,
        )
        print(f"\nRun recorded (run_id={run_id}) in {args.db}")

    return 0 if report.passed else 1


def cmd_check(args: argparse.Namespace) -> int:
    logger = configure_logging(args.log_dir)
    df = load_dataset(args.dataset)
    name = args.name or dataset_name_from_path(args.dataset)
    logger.info("Starting complete quality check for dataset '%s'", name)

    profile = profile_dataset(df, name, outlier_method=args.outlier_method)

    validation_report = None
    if args.rules:
        rules = load_rules(args.rules)
        ref_datasets = _parse_ref_datasets(args.ref)
        validation_report = validate_dataset(df, rules, dataset_name=name, ref_datasets=ref_datasets)

    score = compute_quality_score(profile, validation_report)

    drift_report = None
    if args.baseline:
        baseline_df = load_dataset(args.baseline)
        baseline_name = dataset_name_from_path(args.baseline)
        baseline_profile = profile_dataset(baseline_df, baseline_name, outlier_method=args.outlier_method)
        drift_report = compare_dataset_versions(baseline_df, df, baseline_profile, profile)
        for alert in drift_report.alerts:
            logger.warning("DRIFT ALERT: %s", alert)

    store = QualityStore(args.db)
    run_id = store.record_run(
        dataset_name=name,
        run_type="check",
        dataset_path=str(args.dataset),
        profile=profile,
        validation_report=validation_report,
        score=score,
        drift_report=drift_report,
    )

    history_runs = store.list_runs(dataset_name=name, limit=20)
    html_path, json_path = write_reports(
        args.report_dir, name, profile, score, validation_report, drift_report, history_runs
    )

    print(f"Quality check complete for '{name}' (run_id={run_id})")
    print(f"  Overall score: {score.overall_score:.1f}/100")
    print(f"  Completeness={score.completeness_score:.1f} Uniqueness={score.uniqueness_score:.1f} "
          f"Validity={score.validity_score:.1f} Consistency={score.consistency_score:.1f}")
    if validation_report is not None:
        print(f"  Validation: {'PASS' if validation_report.passed else 'FAIL'}")
    if drift_report is not None:
        print(f"  Drift alerts: {len(drift_report.alerts)}")
    print(f"  HTML report: {html_path}")
    print(f"  JSON report: {json_path}")
    logger.info("Quality check finished for '%s' with overall score %.1f", name, score.overall_score)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    baseline_df = load_dataset(args.baseline)
    current_df = load_dataset(args.current)
    baseline_name = args.baseline_name or dataset_name_from_path(args.baseline)
    current_name = args.current_name or dataset_name_from_path(args.current)

    baseline_profile = profile_dataset(baseline_df, baseline_name)
    current_profile = profile_dataset(current_df, current_name)
    drift_report = compare_dataset_versions(baseline_df, current_df, baseline_profile, current_profile)

    if args.json:
        print(json.dumps(drift_report.to_dict(), indent=2, default=str))
    else:
        print(f"Comparing '{baseline_name}' -> '{current_name}'")
        print(f"  Schema drift: {'YES' if drift_report.has_schema_drift else 'no'}")
        for c in drift_report.schema_changes:
            print(f"    - {c.change_type}: {c.detail}")
        print(f"  Data drift: {'YES' if drift_report.has_data_drift else 'no'}")
        for c in drift_report.column_drifts:
            if c.drifted:
                print(f"    - {c.column}: {c.reason}")

    if args.db:
        store = QualityStore(args.db)
        run_id = store.record_run(
            dataset_name=current_name,
            run_type="compare",
            dataset_path=str(args.current),
            profile=current_profile,
            drift_report=drift_report,
        )
        print(f"\nRun recorded (run_id={run_id}) in {args.db}")

    return 0


def cmd_history(args: argparse.Namespace) -> int:
    store = QualityStore(args.db)
    runs = store.list_runs(dataset_name=args.dataset, limit=args.limit)
    if not runs:
        print("No execution history found.")
        return 0

    if args.json:
        print(json.dumps([r.to_dict() for r in runs], indent=2, default=str))
        return 0

    print(f"{'run_id':>6}  {'dataset':<20} {'type':<10} {'started_at':<26} {'score':>7} {'valid':>6}")
    for r in runs:
        score_str = f"{r.overall_score:.1f}" if r.overall_score is not None else "-"
        valid_str = "-" if r.validation_passed is None else ("PASS" if r.validation_passed else "FAIL")
        print(f"{r.run_id:>6}  {r.dataset_name:<20} {r.run_type:<10} {r.started_at:<26} {score_str:>7} {valid_str:>6}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    store = QualityStore(args.db)
    run = store.get_run(args.run_id)
    if not run:
        print(f"Run {args.run_id} not found in {args.db}", file=sys.stderr)
        return 1

    if not run.get("profile_json"):
        print(f"Run {args.run_id} has no profile data to report on.", file=sys.stderr)
        return 1

    profile = profile_from_dict(json.loads(run["profile_json"]))
    validation_report = (
        validation_report_from_dict(json.loads(run["validation_json"]))
        if run.get("validation_json")
        else None
    )
    score = (
        quality_score_from_dict(json.loads(run["score_json"]))
        if run.get("score_json")
        else compute_quality_score(profile, validation_report)
    )
    drift_report = (
        drift_report_from_dict(json.loads(run["drift_json"])) if run.get("drift_json") else None
    )

    history_runs = store.list_runs(dataset_name=run["dataset_name"], limit=20)
    html_path, json_path = write_reports(
        args.report_dir,
        run["dataset_name"],
        profile,
        score,
        validation_report,
        drift_report,
        history_runs,
    )
    print(f"HTML report: {html_path}")
    print(f"JSON report: {json_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qualityflow", description="Data quality & observability platform")
    sub = parser.add_subparsers(dest="command", required=True)

    p_profile = sub.add_parser("profile", help="Profile a dataset")
    p_profile.add_argument("dataset")
    p_profile.add_argument("--name")
    p_profile.add_argument("--outlier-method", choices=["iqr", "zscore"], default="iqr")
    p_profile.add_argument("--json", action="store_true")
    p_profile.add_argument("--db")
    p_profile.set_defaults(func=cmd_profile)

    p_validate = sub.add_parser("validate", help="Validate a dataset")
    p_validate.add_argument("dataset")
    p_validate.add_argument("--rules", required=True)
    p_validate.add_argument("--name")
    p_validate.add_argument("--ref", action="append", help="NAME=PATH reference dataset for referential_integrity rules")
    p_validate.add_argument("--json", action="store_true")
    p_validate.add_argument("--db")
    p_validate.set_defaults(func=cmd_validate)

    p_check = sub.add_parser("check", help="Run a complete quality check")
    p_check.add_argument("dataset")
    p_check.add_argument("--rules")
    p_check.add_argument("--name")
    p_check.add_argument("--ref", action="append")
    p_check.add_argument("--baseline", help="Previous dataset version, for drift detection")
    p_check.add_argument("--outlier-method", choices=["iqr", "zscore"], default="iqr")
    p_check.add_argument("--db", default=DEFAULT_DB)
    p_check.add_argument("--report-dir", default="reports")
    p_check.add_argument("--log-dir", default="logs")
    p_check.set_defaults(func=cmd_check)

    p_compare = sub.add_parser("compare", help="Compare two dataset versions")
    p_compare.add_argument("baseline")
    p_compare.add_argument("current")
    p_compare.add_argument("--baseline-name")
    p_compare.add_argument("--current-name")
    p_compare.add_argument("--json", action="store_true")
    p_compare.add_argument("--db")
    p_compare.set_defaults(func=cmd_compare)

    p_history = sub.add_parser("history", help="View previous execution results")
    p_history.add_argument("--dataset")
    p_history.add_argument("--limit", type=int, default=20)
    p_history.add_argument("--json", action="store_true")
    p_history.add_argument("--db", default=DEFAULT_DB)
    p_history.set_defaults(func=cmd_history)

    p_report = sub.add_parser("report", help="Regenerate a report for a stored run")
    p_report.add_argument("--run-id", type=int, required=True)
    p_report.add_argument("--db", default=DEFAULT_DB)
    p_report.add_argument("--report-dir", default="reports")
    p_report.set_defaults(func=cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
