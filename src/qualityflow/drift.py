"""Data observability: schema drift, missing-rate drift and distribution drift."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from scipy import stats

from qualityflow.profiling import DatasetProfile


@dataclass
class SchemaChange:
    change_type: str  # added_column | removed_column | dtype_changed
    column: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"change_type": self.change_type, "column": self.column, "detail": self.detail}


@dataclass
class ColumnDrift:
    column: str
    missing_pct_before: float
    missing_pct_after: float
    missing_pct_delta: float
    distribution_test: str | None
    distribution_statistic: float | None
    distribution_p_value: float | None
    drifted: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "missing_pct_before": round(self.missing_pct_before, 3),
            "missing_pct_after": round(self.missing_pct_after, 3),
            "missing_pct_delta": round(self.missing_pct_delta, 3),
            "distribution_test": self.distribution_test,
            "distribution_statistic": self.distribution_statistic,
            "distribution_p_value": self.distribution_p_value,
            "drifted": self.drifted,
            "reason": self.reason,
        }


@dataclass
class DriftReport:
    baseline_name: str
    current_name: str
    schema_changes: list[SchemaChange] = field(default_factory=list)
    column_drifts: list[ColumnDrift] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)

    @property
    def has_schema_drift(self) -> bool:
        return len(self.schema_changes) > 0

    @property
    def has_data_drift(self) -> bool:
        return any(c.drifted for c in self.column_drifts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_name": self.baseline_name,
            "current_name": self.current_name,
            "has_schema_drift": self.has_schema_drift,
            "has_data_drift": self.has_data_drift,
            "schema_changes": [c.to_dict() for c in self.schema_changes],
            "column_drifts": [c.to_dict() for c in self.column_drifts],
            "alerts": self.alerts,
        }


def drift_report_from_dict(payload: dict[str, Any]) -> DriftReport:
    """Reconstruct a DriftReport from a stored JSON payload."""
    schema_changes = [
        SchemaChange(change_type=c["change_type"], column=c["column"], detail=c["detail"])
        for c in payload.get("schema_changes", [])
    ]
    column_drifts = [
        ColumnDrift(
            column=c["column"],
            missing_pct_before=c["missing_pct_before"],
            missing_pct_after=c["missing_pct_after"],
            missing_pct_delta=c["missing_pct_delta"],
            distribution_test=c["distribution_test"],
            distribution_statistic=c["distribution_statistic"],
            distribution_p_value=c["distribution_p_value"],
            drifted=c["drifted"],
            reason=c["reason"],
        )
        for c in payload.get("column_drifts", [])
    ]
    return DriftReport(
        baseline_name=payload["baseline_name"],
        current_name=payload["current_name"],
        schema_changes=schema_changes,
        column_drifts=column_drifts,
        alerts=payload.get("alerts", []),
    )


def detect_schema_drift(baseline: DatasetProfile, current: DatasetProfile) -> list[SchemaChange]:
    baseline_cols = {c.name: c for c in baseline.columns}
    current_cols = {c.name: c for c in current.columns}

    changes: list[SchemaChange] = []
    for name in current_cols.keys() - baseline_cols.keys():
        changes.append(SchemaChange("added_column", name, f"column '{name}' is new"))
    for name in baseline_cols.keys() - current_cols.keys():
        changes.append(SchemaChange("removed_column", name, f"column '{name}' was removed"))
    for name in baseline_cols.keys() & current_cols.keys():
        old_dtype = baseline_cols[name].dtype
        new_dtype = current_cols[name].dtype
        if old_dtype != new_dtype:
            changes.append(
                SchemaChange(
                    "dtype_changed", name, f"dtype changed from '{old_dtype}' to '{new_dtype}'"
                )
            )
    return changes


def _categorical_drift_test(
    baseline_series: pd.Series, current_series: pd.Series
) -> tuple[str, float | None, float | None]:
    categories = sorted(set(baseline_series.dropna().unique()) | set(current_series.dropna().unique()))
    if not categories:
        return "chi2", None, None
    baseline_counts = baseline_series.value_counts().reindex(categories, fill_value=0) + 1
    current_counts = current_series.value_counts().reindex(categories, fill_value=0) + 1
    baseline_freq = baseline_counts / baseline_counts.sum()
    expected = baseline_freq * current_counts.sum()
    try:
        chi2, p_value = stats.chisquare(f_obs=current_counts.values, f_exp=expected.values)
        return "chi2", float(chi2), float(p_value)
    except (ValueError, ZeroDivisionError):
        return "chi2", None, None


def detect_column_drift(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    baseline_profile: DatasetProfile,
    current_profile: DatasetProfile,
    missing_pct_threshold: float = 10.0,
    p_value_threshold: float = 0.05,
) -> list[ColumnDrift]:
    """Compare per-column missing rates and distributions between two dataset versions."""
    common_columns = [c.name for c in current_profile.columns if baseline_profile.column(c.name)]
    drifts: list[ColumnDrift] = []

    for name in common_columns:
        base_col = baseline_profile.column(name)
        cur_col = current_profile.column(name)
        missing_delta = cur_col.missing_pct - base_col.missing_pct

        test_name: str | None = None
        statistic: float | None = None
        p_value: float | None = None
        reasons = []

        if abs(missing_delta) > missing_pct_threshold:
            reasons.append(
                f"missing-value rate shifted by {missing_delta:+.1f} percentage points"
            )

        if cur_col.is_numeric and base_col.is_numeric and name in baseline_df.columns and name in current_df.columns:
            base_vals = pd.to_numeric(baseline_df[name], errors="coerce").dropna()
            cur_vals = pd.to_numeric(current_df[name], errors="coerce").dropna()
            if len(base_vals) >= 5 and len(cur_vals) >= 5:
                ks_stat, ks_p = stats.ks_2samp(base_vals, cur_vals)
                test_name, statistic, p_value = "ks_2samp", float(ks_stat), float(ks_p)
                if ks_p < p_value_threshold:
                    reasons.append(
                        f"numeric distribution shifted (KS statistic={ks_stat:.3f}, p={ks_p:.4f})"
                    )
        elif not cur_col.is_numeric and not base_col.is_numeric and name in baseline_df.columns and name in current_df.columns:
            test_name, statistic, p_value = _categorical_drift_test(
                baseline_df[name], current_df[name]
            )
            if p_value is not None and p_value < p_value_threshold:
                reasons.append(
                    f"categorical distribution shifted (chi2={statistic:.3f}, p={p_value:.4f})"
                )

        drifted = len(reasons) > 0
        drifts.append(
            ColumnDrift(
                column=name,
                missing_pct_before=base_col.missing_pct,
                missing_pct_after=cur_col.missing_pct,
                missing_pct_delta=missing_delta,
                distribution_test=test_name,
                distribution_statistic=statistic,
                distribution_p_value=p_value,
                drifted=drifted,
                reason="; ".join(reasons) if reasons else "no significant drift detected",
            )
        )
    return drifts


def compare_dataset_versions(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    baseline_profile: DatasetProfile,
    current_profile: DatasetProfile,
    missing_pct_threshold: float = 10.0,
    p_value_threshold: float = 0.05,
) -> DriftReport:
    """Compare two versions of a dataset for schema and statistical drift."""
    schema_changes = detect_schema_drift(baseline_profile, current_profile)
    column_drifts = detect_column_drift(
        baseline_df,
        current_df,
        baseline_profile,
        current_profile,
        missing_pct_threshold=missing_pct_threshold,
        p_value_threshold=p_value_threshold,
    )

    alerts = []
    for change in schema_changes:
        alerts.append(f"[SCHEMA] {change.detail}")
    for drift in column_drifts:
        if drift.drifted:
            alerts.append(f"[DRIFT] {drift.column}: {drift.reason}")

    return DriftReport(
        baseline_name=baseline_profile.dataset_name,
        current_name=current_profile.dataset_name,
        schema_changes=schema_changes,
        column_drifts=column_drifts,
        alerts=alerts,
    )
