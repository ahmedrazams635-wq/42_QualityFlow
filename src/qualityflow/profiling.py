"""Data profiling: columns, types, row counts, distributions and outliers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

NUMERIC_KINDS = "iuf"


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    missing_count: int
    missing_pct: float
    unique_count: int
    unique_pct: float
    is_numeric: bool
    numeric_stats: dict[str, float] | None = None
    categorical_top_values: list[tuple[Any, int]] | None = None
    outlier_count: int | None = None
    outlier_method: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "missing_count": self.missing_count,
            "missing_pct": round(self.missing_pct, 4),
            "unique_count": self.unique_count,
            "unique_pct": round(self.unique_pct, 4),
            "is_numeric": self.is_numeric,
            "numeric_stats": self.numeric_stats,
            "categorical_top_values": self.categorical_top_values,
            "outlier_count": self.outlier_count,
            "outlier_method": self.outlier_method,
        }


@dataclass
class DatasetProfile:
    dataset_name: str
    row_count: int
    column_count: int
    memory_usage_bytes: int
    duplicate_row_count: int
    generated_at: str
    columns: list[ColumnProfile] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "memory_usage_bytes": self.memory_usage_bytes,
            "duplicate_row_count": self.duplicate_row_count,
            "generated_at": self.generated_at,
            "columns": [c.to_dict() for c in self.columns],
        }

    def column(self, name: str) -> ColumnProfile | None:
        for col in self.columns:
            if col.name == name:
                return col
        return None


def _detect_outliers_iqr(series: pd.Series) -> int:
    clean = series.dropna()
    if len(clean) < 4:
        return 0
    q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((clean < lower) | (clean > upper)).sum())


def _detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> int:
    clean = series.dropna()
    if len(clean) < 2 or clean.std(ddof=0) == 0:
        return 0
    z = (clean - clean.mean()) / clean.std(ddof=0)
    return int((z.abs() > threshold).sum())


OUTLIER_METHODS = {
    "iqr": _detect_outliers_iqr,
    "zscore": _detect_outliers_zscore,
}


def profile_column(
    series: pd.Series,
    outlier_method: str = "iqr",
    top_n_categories: int = 10,
) -> ColumnProfile:
    n = len(series)
    missing_count = int(series.isna().sum())
    missing_pct = (missing_count / n * 100) if n else 0.0
    unique_count = int(series.nunique(dropna=True))
    unique_pct = (unique_count / n * 100) if n else 0.0
    is_numeric = series.dtype.kind in NUMERIC_KINDS

    numeric_stats = None
    outlier_count = None
    categorical_top_values = None

    if is_numeric and series.notna().any():
        clean = series.dropna()
        numeric_stats = {
            "min": float(clean.min()),
            "max": float(clean.max()),
            "mean": float(clean.mean()),
            "median": float(clean.median()),
            "std": float(clean.std(ddof=0)) if len(clean) > 1 else 0.0,
            "q1": float(clean.quantile(0.25)),
            "q3": float(clean.quantile(0.75)),
        }
        detector = OUTLIER_METHODS.get(outlier_method, _detect_outliers_iqr)
        outlier_count = detector(series)
    else:
        value_counts = series.value_counts(dropna=True).head(top_n_categories)
        categorical_top_values = [(str(k), int(v)) for k, v in value_counts.items()]

    return ColumnProfile(
        name=series.name,
        dtype=str(series.dtype),
        missing_count=missing_count,
        missing_pct=missing_pct,
        unique_count=unique_count,
        unique_pct=unique_pct,
        is_numeric=is_numeric,
        numeric_stats=numeric_stats,
        categorical_top_values=categorical_top_values,
        outlier_count=outlier_count,
        outlier_method=outlier_method if is_numeric else None,
    )


def profile_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    outlier_method: str = "iqr",
    top_n_categories: int = 10,
) -> DatasetProfile:
    """Produce a full :class:`DatasetProfile` for a dataframe."""
    if outlier_method not in OUTLIER_METHODS:
        raise ValueError(
            f"Unknown outlier_method '{outlier_method}'. Options: {sorted(OUTLIER_METHODS)}"
        )

    columns = [
        profile_column(df[col], outlier_method=outlier_method, top_n_categories=top_n_categories)
        for col in df.columns
    ]

    return DatasetProfile(
        dataset_name=dataset_name,
        row_count=len(df),
        column_count=len(df.columns),
        memory_usage_bytes=int(df.memory_usage(deep=True).sum()),
        duplicate_row_count=int(df.duplicated().sum()),
        generated_at=datetime.now(timezone.utc).isoformat(),
        columns=columns,
    )


def profile_from_dict(payload: dict[str, Any]) -> DatasetProfile:
    columns = []
    for c in payload.get("columns", []):
        top = c.get("categorical_top_values")
        columns.append(
            ColumnProfile(
                name=c["name"],
                dtype=c["dtype"],
                missing_count=c["missing_count"],
                missing_pct=c["missing_pct"],
                unique_count=c["unique_count"],
                unique_pct=c["unique_pct"],
                is_numeric=c["is_numeric"],
                numeric_stats=c.get("numeric_stats"),
                categorical_top_values=[tuple(x) for x in top] if top else None,
                outlier_count=c.get("outlier_count"),
                outlier_method=c.get("outlier_method"),
            )
        )
    return DatasetProfile(
        dataset_name=payload["dataset_name"],
        row_count=payload["row_count"],
        column_count=payload["column_count"],
        memory_usage_bytes=payload["memory_usage_bytes"],
        duplicate_row_count=payload["duplicate_row_count"],
        generated_at=payload["generated_at"],
        columns=columns,
    )


def profile_summary_lines(profile: DatasetProfile) -> list[str]:
    """Human-readable summary lines for CLI output."""
    lines = [
        f"Dataset: {profile.dataset_name}",
        f"Rows: {profile.row_count:,}  Columns: {profile.column_count}  "
        f"Memory: {profile.memory_usage_bytes / 1024:.1f} KB  "
        f"Duplicate rows: {profile.duplicate_row_count}",
        "",
    ]
    for col in profile.columns:
        base = (
            f"  - {col.name} ({col.dtype}): missing={col.missing_pct:.1f}% "
            f"unique={col.unique_count} ({col.unique_pct:.1f}%)"
        )
        if col.is_numeric and col.numeric_stats:
            base += (
                f" min={col.numeric_stats['min']:.2f} max={col.numeric_stats['max']:.2f} "
                f"mean={col.numeric_stats['mean']:.2f} outliers={col.outlier_count}"
            )
        lines.append(base)
    return lines
