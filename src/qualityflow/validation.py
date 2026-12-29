"""Configurable rule-based data validation.

Rules are defined in YAML or JSON and support: not_null, unique, dtype,
range, regex, allowed_values, referential_integrity and date/timestamp
validity. Failing records are always recorded with a clear reason --
invalid data is never silently discarded.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

SUPPORTED_RULE_TYPES = {
    "not_null",
    "unique",
    "dtype",
    "range",
    "regex",
    "allowed_values",
    "referential_integrity",
    "date",
}


class RuleConfigError(ValueError):
    """Raised when a rule configuration is invalid."""


@dataclass
class ValidationRule:
    column: str
    type: str
    params: dict[str, Any] = field(default_factory=dict)
    name: str | None = None
    severity: str = "error"

    def label(self) -> str:
        return self.name or f"{self.column}:{self.type}"


@dataclass
class RuleResult:
    rule: ValidationRule
    total_checked: int
    failed_count: int
    failed_indices: list[int]
    failure_reason: str

    @property
    def passed(self) -> bool:
        return self.failed_count == 0

    @property
    def pass_rate(self) -> float:
        if self.total_checked == 0:
            return 100.0
        return (self.total_checked - self.failed_count) / self.total_checked * 100

    def to_dict(self, max_examples: int = 20) -> dict[str, Any]:
        return {
            "column": self.rule.column,
            "type": self.rule.type,
            "label": self.rule.label(),
            "severity": self.rule.severity,
            "total_checked": self.total_checked,
            "failed_count": self.failed_count,
            "pass_rate": round(self.pass_rate, 2),
            "failure_reason": self.failure_reason,
            "example_failed_indices": self.failed_indices[:max_examples],
        }


@dataclass
class ValidationReport:
    dataset_name: str
    row_count: int
    results: list[RuleResult]
    failed_records: pd.DataFrame

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results if r.rule.severity == "error")

    @property
    def total_rules(self) -> int:
        return len(self.results)

    @property
    def passed_rules(self) -> int:
        return sum(1 for r in self.results if r.passed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "row_count": self.row_count,
            "passed": self.passed,
            "total_rules": self.total_rules,
            "passed_rules": self.passed_rules,
            "failed_record_count": int(self.failed_records["_row_index"].nunique())
            if not self.failed_records.empty
            else 0,
            "results": [r.to_dict() for r in self.results],
        }


def load_rules(path: str | Path) -> list[ValidationRule]:
    """Load validation rules from a YAML or JSON configuration file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Rule config not found: {path}")

    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        payload = yaml.safe_load(text)
    elif path.suffix.lower() == ".json":
        payload = json.loads(text)
    else:
        raise RuleConfigError(f"Unsupported rule config format: {path.suffix}")

    raw_rules = payload.get("rules", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw_rules, list):
        raise RuleConfigError("Rule config must contain a top-level list of rules.")

    rules = []
    for i, raw in enumerate(raw_rules):
        if "column" not in raw or "type" not in raw:
            raise RuleConfigError(f"Rule #{i} is missing required 'column' or 'type'.")
        rule_type = raw["type"]
        if rule_type not in SUPPORTED_RULE_TYPES:
            raise RuleConfigError(
                f"Rule #{i} has unsupported type '{rule_type}'. "
                f"Supported: {sorted(SUPPORTED_RULE_TYPES)}"
            )
        params = {
            k: v for k, v in raw.items() if k not in ("column", "type", "name", "severity")
        }
        rules.append(
            ValidationRule(
                column=raw["column"],
                type=rule_type,
                params=params,
                name=raw.get("name"),
                severity=raw.get("severity", "error"),
            )
        )
    return rules


def _check_not_null(df: pd.DataFrame, rule: ValidationRule) -> tuple[list[int], str]:
    mask = df[rule.column].isna()
    return df.index[mask].tolist(), "value is null/missing"


def _check_unique(df: pd.DataFrame, rule: ValidationRule) -> tuple[list[int], str]:
    mask = df[rule.column].duplicated(keep=False) & df[rule.column].notna()
    return df.index[mask].tolist(), "duplicate value in column declared unique"


def _check_dtype(df: pd.DataFrame, rule: ValidationRule) -> tuple[list[int], str]:
    allowed = rule.params.get("allowed") or rule.params.get("allowed_types")
    if not allowed:
        raise RuleConfigError(f"dtype rule for '{rule.column}' requires 'allowed' list")
    actual = str(df[rule.column].dtype)
    if actual in allowed:
        return [], ""
    return df.index.tolist(), f"column dtype '{actual}' not in allowed types {allowed}"


def _check_range(df: pd.DataFrame, rule: ValidationRule) -> tuple[list[int], str]:
    series = pd.to_numeric(df[rule.column], errors="coerce")
    min_v = rule.params.get("min")
    max_v = rule.params.get("max")
    mask = pd.Series(False, index=df.index)
    if min_v is not None:
        mask |= series < min_v
    if max_v is not None:
        mask |= series > max_v
    mask |= series.isna() & df[rule.column].notna()
    return df.index[mask].tolist(), f"value outside allowed range [{min_v}, {max_v}]"


def _check_regex(df: pd.DataFrame, rule: ValidationRule) -> tuple[list[int], str]:
    pattern = rule.params.get("pattern")
    if not pattern:
        raise RuleConfigError(f"regex rule for '{rule.column}' requires 'pattern'")
    compiled = re.compile(pattern)
    column = df[rule.column]
    matches = column.apply(
        lambda v: bool(compiled.match(v)) if isinstance(v, str) else False
    )
    mask = ~matches
    return df.index[mask].tolist(), f"value does not match pattern '{pattern}'"


def _check_allowed_values(df: pd.DataFrame, rule: ValidationRule) -> tuple[list[int], str]:
    values = rule.params.get("values")
    if values is None:
        raise RuleConfigError(f"allowed_values rule for '{rule.column}' requires 'values'")
    mask = ~df[rule.column].isin(values)
    return df.index[mask].tolist(), f"value not in allowed set {values}"


def _check_referential_integrity(
    df: pd.DataFrame, rule: ValidationRule, ref_datasets: dict[str, pd.DataFrame]
) -> tuple[list[int], str]:
    ref_name = rule.params.get("ref_dataset")
    ref_column = rule.params.get("ref_column", rule.column)
    if ref_name is None:
        raise RuleConfigError(
            f"referential_integrity rule for '{rule.column}' requires 'ref_dataset'"
        )
    if ref_name not in ref_datasets:
        raise RuleConfigError(
            f"Referenced dataset '{ref_name}' was not provided for rule on '{rule.column}'"
        )
    ref_values = set(ref_datasets[ref_name][ref_column].dropna().unique())
    mask = ~df[rule.column].isin(ref_values) & df[rule.column].notna()
    return (
        df.index[mask].tolist(),
        f"value not present in {ref_name}.{ref_column}",
    )


def _check_date(df: pd.DataFrame, rule: ValidationRule) -> tuple[list[int], str]:
    fmt = rule.params.get("format")
    parsed = pd.to_datetime(df[rule.column], format=fmt, errors="coerce")
    mask = parsed.isna() & df[rule.column].notna()
    return df.index[mask].tolist(), "value is not a valid date/timestamp"


_CHECKERS = {
    "not_null": _check_not_null,
    "unique": _check_unique,
    "dtype": _check_dtype,
    "range": _check_range,
    "regex": _check_regex,
    "allowed_values": _check_allowed_values,
    "date": _check_date,
}


def validation_report_from_dict(payload: dict[str, Any]) -> ValidationReport:
    """Reconstruct a (lightweight) ValidationReport from a stored JSON payload.

    Used when regenerating a report from persisted history. The original
    per-row ``failed_records`` DataFrame is not stored in full, so this
    returns an empty one; rule-level pass/fail statistics are preserved.
    """
    results = []
    for r in payload.get("results", []):
        rule = ValidationRule(column=r["column"], type=r["type"], name=r.get("label"))
        failed_count = r["failed_count"]
        total = r["total_checked"]
        results.append(
            RuleResult(
                rule=rule,
                total_checked=total,
                failed_count=failed_count,
                failed_indices=r.get("example_failed_indices", []),
                failure_reason=r.get("failure_reason", ""),
            )
        )
    return ValidationReport(
        dataset_name=payload["dataset_name"],
        row_count=payload["row_count"],
        results=results,
        failed_records=pd.DataFrame(
            columns=["_row_index", "column", "rule_type", "rule_label", "reason", "value"]
        ),
    )


def validate_dataset(
    df: pd.DataFrame,
    rules: list[ValidationRule],
    dataset_name: str = "dataset",
    ref_datasets: dict[str, pd.DataFrame] | None = None,
) -> ValidationReport:
    """Run every configured rule against ``df`` and record failures."""
    ref_datasets = ref_datasets or {}
    results: list[RuleResult] = []
    failed_rows: list[dict[str, Any]] = []

    for rule in rules:
        if rule.column not in df.columns:
            results.append(
                RuleResult(
                    rule=rule,
                    total_checked=0,
                    failed_count=0,
                    failed_indices=[],
                    failure_reason=f"column '{rule.column}' not found in dataset",
                )
            )
            continue

        if rule.type == "referential_integrity":
            failed_idx, reason = _check_referential_integrity(df, rule, ref_datasets)
        else:
            checker = _CHECKERS[rule.type]
            failed_idx, reason = checker(df, rule)

        results.append(
            RuleResult(
                rule=rule,
                total_checked=len(df),
                failed_count=len(failed_idx),
                failed_indices=failed_idx,
                failure_reason=reason if failed_idx else "",
            )
        )
        for idx in failed_idx:
            failed_rows.append(
                {
                    "_row_index": idx,
                    "column": rule.column,
                    "rule_type": rule.type,
                    "rule_label": rule.label(),
                    "reason": reason,
                    "value": df.at[idx, rule.column] if rule.column in df.columns else None,
                }
            )

    failed_records = pd.DataFrame(
        failed_rows,
        columns=["_row_index", "column", "rule_type", "rule_label", "reason", "value"],
    )
    return ValidationReport(
        dataset_name=dataset_name,
        row_count=len(df),
        results=results,
        failed_records=failed_records,
    )
