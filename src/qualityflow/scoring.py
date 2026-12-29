"""Composite data quality scoring.

Combines profiling and validation results into an overall quality score
plus sub-scores for completeness, uniqueness, validity and consistency,
with a full breakdown of which columns/rules dragged the score down.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from qualityflow.profiling import DatasetProfile
from qualityflow.validation import ValidationReport

DEFAULT_WEIGHTS = {
    "completeness": 0.30,
    "uniqueness": 0.20,
    "validity": 0.35,
    "consistency": 0.15,
}


@dataclass
class ScoreContributor:
    dimension: str
    column_or_rule: str
    impact: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "column_or_rule": self.column_or_rule,
            "impact": round(self.impact, 2),
            "detail": self.detail,
        }


@dataclass
class QualityScore:
    dataset_name: str
    overall_score: float
    completeness_score: float
    uniqueness_score: float
    validity_score: float
    consistency_score: float
    weights: dict[str, float]
    explanation: str
    top_issues: list[ScoreContributor] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "overall_score": round(self.overall_score, 2),
            "completeness_score": round(self.completeness_score, 2),
            "uniqueness_score": round(self.uniqueness_score, 2),
            "validity_score": round(self.validity_score, 2),
            "consistency_score": round(self.consistency_score, 2),
            "weights": self.weights,
            "explanation": self.explanation,
            "top_issues": [i.to_dict() for i in self.top_issues],
        }


def _completeness_score(profile: DatasetProfile) -> tuple[float, list[ScoreContributor]]:
    if not profile.columns:
        return 100.0, []
    issues = []
    per_column = []
    for col in profile.columns:
        score = max(0.0, 100.0 - col.missing_pct)
        per_column.append(score)
        if col.missing_pct > 0:
            issues.append(
                ScoreContributor(
                    "completeness", col.name, col.missing_pct, f"{col.missing_pct:.1f}% missing"
                )
            )
    return sum(per_column) / len(per_column), issues


def _uniqueness_score(profile: DatasetProfile) -> tuple[float, list[ScoreContributor]]:
    issues = []
    dup_pct = (profile.duplicate_row_count / profile.row_count * 100) if profile.row_count else 0.0
    score = max(0.0, 100.0 - dup_pct)
    if dup_pct > 0:
        issues.append(
            ScoreContributor(
                "uniqueness", "<dataset>", dup_pct, f"{profile.duplicate_row_count} duplicate rows"
            )
        )
    return score, issues


def _validity_score(report: ValidationReport | None) -> tuple[float, list[ScoreContributor]]:
    if report is None or not report.results:
        return 100.0, []
    issues = []
    per_rule = []
    for result in report.results:
        per_rule.append(result.pass_rate)
        if result.failed_count > 0:
            impact = 100 - result.pass_rate
            issues.append(
                ScoreContributor(
                    "validity",
                    result.rule.label(),
                    impact,
                    f"{result.failed_count}/{result.total_checked} records failed "
                    f"({result.failure_reason})",
                )
            )
    return (sum(per_rule) / len(per_rule)) if per_rule else 100.0, issues


def _consistency_score(profile: DatasetProfile) -> tuple[float, list[ScoreContributor]]:
    """Penalize columns with heavy statistical outlier concentration as an
    inconsistency signal (values inconsistent with the rest of the column)."""
    issues = []
    numeric_cols = [c for c in profile.columns if c.is_numeric and c.outlier_count is not None]
    if not numeric_cols or profile.row_count == 0:
        return 100.0, []
    per_column = []
    for col in numeric_cols:
        outlier_pct = col.outlier_count / profile.row_count * 100
        score = max(0.0, 100.0 - outlier_pct * 2)
        per_column.append(score)
        if outlier_pct > 0:
            issues.append(
                ScoreContributor(
                    "consistency",
                    col.name,
                    outlier_pct * 2,
                    f"{col.outlier_count} outliers ({outlier_pct:.1f}% of rows)",
                )
            )
    return sum(per_column) / len(per_column), issues


def quality_score_from_dict(payload: dict[str, Any]) -> QualityScore:
    """Reconstruct a QualityScore from a stored JSON payload."""
    issues = [
        ScoreContributor(
            dimension=i["dimension"],
            column_or_rule=i["column_or_rule"],
            impact=i["impact"],
            detail=i["detail"],
        )
        for i in payload.get("top_issues", [])
    ]
    return QualityScore(
        dataset_name=payload["dataset_name"],
        overall_score=payload["overall_score"],
        completeness_score=payload["completeness_score"],
        uniqueness_score=payload["uniqueness_score"],
        validity_score=payload["validity_score"],
        consistency_score=payload["consistency_score"],
        weights=payload["weights"],
        explanation=payload["explanation"],
        top_issues=issues,
    )


def compute_quality_score(
    profile: DatasetProfile,
    validation_report: ValidationReport | None = None,
    weights: dict[str, float] | None = None,
) -> QualityScore:
    """Compute an overall quality score and dimension sub-scores.

    Scoring method: each dimension (completeness, uniqueness, validity,
    consistency) is scored 0-100 independently, then combined into the
    overall score using a weighted average (default weights: completeness
    30%, uniqueness 20%, validity 35%, consistency 15%).
    """
    weights = weights or DEFAULT_WEIGHTS
    completeness, c_issues = _completeness_score(profile)
    uniqueness, u_issues = _uniqueness_score(profile)
    validity, v_issues = _validity_score(validation_report)
    consistency, k_issues = _consistency_score(profile)

    overall = (
        completeness * weights["completeness"]
        + uniqueness * weights["uniqueness"]
        + validity * weights["validity"]
        + consistency * weights["consistency"]
    )

    all_issues = sorted(
        c_issues + u_issues + v_issues + k_issues, key=lambda i: i.impact, reverse=True
    )

    explanation = (
        f"Overall = completeness*{weights['completeness']:.2f} + "
        f"uniqueness*{weights['uniqueness']:.2f} + validity*{weights['validity']:.2f} + "
        f"consistency*{weights['consistency']:.2f} = "
        f"{completeness:.1f}*{weights['completeness']:.2f} + {uniqueness:.1f}*{weights['uniqueness']:.2f} + "
        f"{validity:.1f}*{weights['validity']:.2f} + {consistency:.1f}*{weights['consistency']:.2f} = {overall:.1f}"
    )

    return QualityScore(
        dataset_name=profile.dataset_name,
        overall_score=overall,
        completeness_score=completeness,
        uniqueness_score=uniqueness,
        validity_score=validity,
        consistency_score=consistency,
        weights=weights,
        explanation=explanation,
        top_issues=all_issues[:10],
    )
