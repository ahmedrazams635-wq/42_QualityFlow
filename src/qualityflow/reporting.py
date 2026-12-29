"""HTML and JSON report generation, including summary charts."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qualityflow.drift import DriftReport
from qualityflow.persistence import RunRecord
from qualityflow.profiling import DatasetProfile
from qualityflow.scoring import QualityScore
from qualityflow.validation import ValidationReport

CHART_COLORS = {
    "primary": "#2563eb",
    "good": "#16a34a",
    "warn": "#d97706",
    "bad": "#dc2626",
    "grid": "#e5e7eb",
}


def _fig_to_base64(fig) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _score_color(value: float) -> str:
    if value >= 90:
        return CHART_COLORS["good"]
    if value >= 70:
        return CHART_COLORS["warn"]
    return CHART_COLORS["bad"]


def chart_score_breakdown(score: QualityScore) -> str:
    dims = ["Completeness", "Uniqueness", "Validity", "Consistency"]
    values = [
        score.completeness_score,
        score.uniqueness_score,
        score.validity_score,
        score.consistency_score,
    ]
    colors = [_score_color(v) for v in values]

    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.barh(dims, values, color=colors)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Score")
    ax.set_title("Quality Dimension Scores")
    ax.grid(axis="x", color=CHART_COLORS["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(min(value + 2, 94), bar.get_y() + bar.get_height() / 2, f"{value:.1f}", va="center")
    fig.tight_layout()
    return _fig_to_base64(fig)


def chart_missing_values(profile: DatasetProfile, top_n: int = 15) -> str | None:
    cols = sorted(profile.columns, key=lambda c: c.missing_pct, reverse=True)[:top_n]
    cols = [c for c in cols if c.missing_pct > 0]
    if not cols:
        return None
    names = [c.name for c in cols]
    values = [c.missing_pct for c in cols]

    fig, ax = plt.subplots(figsize=(6.5, max(2.5, 0.35 * len(names))))
    ax.barh(names, values, color=CHART_COLORS["primary"])
    ax.set_xlabel("Missing %")
    ax.set_title("Missing Values by Column")
    ax.invert_yaxis()
    ax.grid(axis="x", color=CHART_COLORS["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return _fig_to_base64(fig)


def chart_validation_pass_rates(report: ValidationReport, top_n: int = 15) -> str | None:
    if not report.results:
        return None
    results = sorted(report.results, key=lambda r: r.pass_rate)[:top_n]
    labels = [r.rule.label() for r in results]
    values = [r.pass_rate for r in results]
    colors = [_score_color(v) for v in values]

    fig, ax = plt.subplots(figsize=(6.5, max(2.5, 0.35 * len(labels))))
    ax.barh(labels, values, color=colors)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Pass rate %")
    ax.set_title("Validation Rule Pass Rates")
    ax.invert_yaxis()
    ax.grid(axis="x", color=CHART_COLORS["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return _fig_to_base64(fig)


def chart_history_trend(runs: list[RunRecord]) -> str | None:
    scored_runs = [r for r in runs if r.overall_score is not None]
    if len(scored_runs) < 2:
        return None
    scored_runs = list(reversed(scored_runs))  # chronological order
    x = list(range(1, len(scored_runs) + 1))
    y = [r.overall_score for r in scored_runs]

    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.plot(x, y, marker="o", color=CHART_COLORS["primary"], linewidth=2)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Run #")
    ax.set_ylabel("Overall score")
    ax.set_title("Quality Score Trend")
    ax.grid(color=CHART_COLORS["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return _fig_to_base64(fig)


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>QualityFlow Report — {dataset_name}</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 0; padding: 0; background: #f8fafc; color: #0f172a; }}
  .container {{ max-width: 980px; margin: 0 auto; padding: 32px 24px 64px; }}
  h1 {{ font-size: 26px; margin-bottom: 4px; }}
  .subtitle {{ color: #64748b; margin-top: 0; margin-bottom: 24px; }}
  .score-banner {{ display: flex; align-items: center; gap: 24px; background: white; border-radius: 12px; padding: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); margin-bottom: 24px; }}
  .score-circle {{ font-size: 40px; font-weight: 700; color: {score_color}; }}
  .score-label {{ color: #475569; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; }}
  .metric-card {{ background: white; border-radius: 10px; padding: 14px 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
  .metric-card .value {{ font-size: 22px; font-weight: 700; }}
  .metric-card .label {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: .04em; }}
  section {{ background: white; border-radius: 12px; padding: 20px 24px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
  section h2 {{ font-size: 18px; margin-top: 0; }}
  img.chart {{ max-width: 100%; height: auto; display: block; margin: 12px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #e2e8f0; }}
  th {{ color: #475569; font-weight: 600; background: #f1f5f9; }}
  .pass {{ color: #16a34a; font-weight: 600; }}
  .fail {{ color: #dc2626; font-weight: 600; }}
  .tag {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .tag.warn {{ background: #fef3c7; color: #92400e; }}
  .tag.ok {{ background: #dcfce7; color: #166534; }}
  footer {{ color: #94a3b8; font-size: 12px; text-align: center; margin-top: 32px; }}
</style>
</head>
<body>
<div class="container">
  <h1>QualityFlow Report</h1>
  <p class="subtitle">{dataset_name} &middot; generated {generated_at}</p>

  <div class="score-banner">
    <div class="score-circle">{overall_score:.1f}</div>
    <div>
      <div class="score-label">Overall Data Quality Score (0-100)</div>
      <div style="font-size:13px;color:#64748b;max-width:560px;">{explanation}</div>
    </div>
  </div>

  <div class="grid">
    <div class="metric-card"><div class="value">{row_count:,}</div><div class="label">Rows</div></div>
    <div class="metric-card"><div class="value">{column_count}</div><div class="label">Columns</div></div>
    <div class="metric-card"><div class="value">{duplicate_rows}</div><div class="label">Duplicate rows</div></div>
    <div class="metric-card"><div class="value">{validation_status}</div><div class="label">Validation</div></div>
  </div>

  <section>
    <h2>Quality Dimensions</h2>
    <img class="chart" src="data:image/png;base64,{score_chart}" alt="Quality dimension scores">
  </section>

  {missing_section}

  {validation_section}

  {drift_section}

  {history_section}

  <section>
    <h2>Top Issues</h2>
    {issues_table}
  </section>

  <footer>Generated by QualityFlow v{version}</footer>
</div>
</body>
</html>
"""


def _issues_table(score: QualityScore) -> str:
    if not score.top_issues:
        return "<p>No notable issues detected.</p>"
    rows = "".join(
        f"<tr><td>{i.dimension}</td><td>{i.column_or_rule}</td><td>{i.impact:.1f}</td><td>{i.detail}</td></tr>"
        for i in score.top_issues
    )
    return (
        "<table><thead><tr><th>Dimension</th><th>Column / Rule</th><th>Impact</th>"
        f"<th>Detail</th></tr></thead><tbody>{rows}</tbody></table>"
    )


def _validation_table(report: ValidationReport) -> str:
    rows = []
    for r in report.results:
        status = '<span class="pass">PASS</span>' if r.passed else '<span class="fail">FAIL</span>'
        rows.append(
            f"<tr><td>{r.rule.label()}</td><td>{status}</td><td>{r.failed_count}/{r.total_checked}</td>"
            f"<td>{r.pass_rate:.1f}%</td><td>{r.failure_reason or '-'}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Rule</th><th>Status</th><th>Failed/Total</th><th>Pass rate</th>"
        f"<th>Reason</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _drift_section_html(drift: DriftReport | None) -> str:
    if drift is None:
        return ""
    if not drift.alerts:
        body = '<p><span class="tag ok">No drift detected</span></p>'
    else:
        items = "".join(f"<li>{a}</li>" for a in drift.alerts)
        body = f'<p><span class="tag warn">{len(drift.alerts)} alert(s)</span></p><ul>{items}</ul>'
    return f"<section><h2>Data Observability (vs. {drift.baseline_name})</h2>{body}</section>"


def _history_section_html(chart_b64: str | None) -> str:
    if chart_b64 is None:
        return ""
    return (
        '<section><h2>Quality Score Trend</h2>'
        f'<img class="chart" src="data:image/png;base64,{chart_b64}" alt="Quality score trend"></section>'
    )


def generate_html_report(
    profile: DatasetProfile,
    score: QualityScore,
    validation_report: ValidationReport | None = None,
    drift_report: DriftReport | None = None,
    history_runs: list[RunRecord] | None = None,
    version: str = "1.0.0",
) -> str:
    """Render a complete, self-contained HTML quality report."""
    score_chart = chart_score_breakdown(score)
    missing_chart = chart_missing_values(profile)
    missing_section = ""
    if missing_chart:
        missing_section = (
            '<section><h2>Missing Values</h2>'
            f'<img class="chart" src="data:image/png;base64,{missing_chart}" alt="Missing values by column"></section>'
        )

    validation_section = ""
    if validation_report is not None:
        val_chart = chart_validation_pass_rates(validation_report)
        chart_html = (
            f'<img class="chart" src="data:image/png;base64,{val_chart}" alt="Validation pass rates">'
            if val_chart
            else ""
        )
        validation_section = (
            f"<section><h2>Validation Results</h2>{chart_html}{_validation_table(validation_report)}</section>"
        )

    history_chart = chart_history_trend(history_runs) if history_runs else None

    html = _HTML_TEMPLATE.format(
        dataset_name=profile.dataset_name,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        overall_score=score.overall_score,
        score_color=_score_color(score.overall_score),
        explanation=score.explanation,
        row_count=profile.row_count,
        column_count=profile.column_count,
        duplicate_rows=profile.duplicate_row_count,
        validation_status=(
            "N/A"
            if validation_report is None
            else ("PASS" if validation_report.passed else "FAIL")
        ),
        score_chart=score_chart,
        missing_section=missing_section,
        validation_section=validation_section,
        drift_section=_drift_section_html(drift_report),
        history_section=_history_section_html(history_chart),
        issues_table=_issues_table(score),
        version=version,
    )
    return html


def generate_json_report(
    profile: DatasetProfile,
    score: QualityScore,
    validation_report: ValidationReport | None = None,
    drift_report: DriftReport | None = None,
) -> dict[str, Any]:
    """Build the JSON-serializable equivalent of the HTML report."""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "profile": profile.to_dict(),
        "score": score.to_dict(),
        "validation": validation_report.to_dict() if validation_report else None,
        "drift": drift_report.to_dict() if drift_report else None,
    }


def write_reports(
    output_dir: str | Path,
    base_name: str,
    profile: DatasetProfile,
    score: QualityScore,
    validation_report: ValidationReport | None = None,
    drift_report: DriftReport | None = None,
    history_runs: list[RunRecord] | None = None,
) -> tuple[Path, Path]:
    """Write both HTML and JSON reports to ``output_dir``; return their paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    html_path = output_dir / f"{base_name}_report.html"
    json_path = output_dir / f"{base_name}_report.json"

    html = generate_html_report(
        profile, score, validation_report, drift_report, history_runs=history_runs
    )
    html_path.write_text(html, encoding="utf-8")

    payload = generate_json_report(profile, score, validation_report, drift_report)
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    return html_path, json_path
