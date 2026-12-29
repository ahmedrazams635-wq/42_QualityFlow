"""SQLite-backed persistence for execution history and quality metrics."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qualityflow.drift import DriftReport
from qualityflow.profiling import DatasetProfile
from qualityflow.scoring import QualityScore
from qualityflow.validation import ValidationReport

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,
    dataset_path TEXT,
    run_type TEXT NOT NULL,
    started_at TEXT NOT NULL,
    row_count INTEGER,
    column_count INTEGER,
    overall_score REAL,
    completeness_score REAL,
    uniqueness_score REAL,
    validity_score REAL,
    consistency_score REAL,
    validation_passed INTEGER,
    profile_json TEXT,
    validation_json TEXT,
    score_json TEXT,
    drift_json TEXT
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    dataset_name TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);

CREATE INDEX IF NOT EXISTS idx_runs_dataset ON runs (dataset_name, started_at);
CREATE INDEX IF NOT EXISTS idx_alerts_run ON alerts (run_id);
"""


@dataclass
class RunRecord:
    run_id: int
    dataset_name: str
    dataset_path: str | None
    run_type: str
    started_at: str
    row_count: int | None
    column_count: int | None
    overall_score: float | None
    completeness_score: float | None
    uniqueness_score: float | None
    validity_score: float | None
    consistency_score: float | None
    validation_passed: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "dataset_name": self.dataset_name,
            "dataset_path": self.dataset_path,
            "run_type": self.run_type,
            "started_at": self.started_at,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "overall_score": self.overall_score,
            "completeness_score": self.completeness_score,
            "uniqueness_score": self.uniqueness_score,
            "validity_score": self.validity_score,
            "consistency_score": self.consistency_score,
            "validation_passed": self.validation_passed,
        }


class QualityStore:
    """Thin wrapper around a SQLite database storing execution history."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def record_run(
        self,
        dataset_name: str,
        run_type: str,
        dataset_path: str | None = None,
        profile: DatasetProfile | None = None,
        validation_report: ValidationReport | None = None,
        score: QualityScore | None = None,
        drift_report: DriftReport | None = None,
    ) -> int:
        """Persist one execution's results and return its run_id."""
        started_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO runs (
                    dataset_name, dataset_path, run_type, started_at,
                    row_count, column_count, overall_score, completeness_score,
                    uniqueness_score, validity_score, consistency_score,
                    validation_passed, profile_json, validation_json, score_json, drift_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_name,
                    dataset_path,
                    run_type,
                    started_at,
                    profile.row_count if profile else None,
                    profile.column_count if profile else None,
                    score.overall_score if score else None,
                    score.completeness_score if score else None,
                    score.uniqueness_score if score else None,
                    score.validity_score if score else None,
                    score.consistency_score if score else None,
                    int(validation_report.passed) if validation_report else None,
                    json.dumps(profile.to_dict()) if profile else None,
                    json.dumps(validation_report.to_dict()) if validation_report else None,
                    json.dumps(score.to_dict()) if score else None,
                    json.dumps(drift_report.to_dict()) if drift_report else None,
                ),
            )
            run_id = cursor.lastrowid

            if drift_report:
                for message in drift_report.alerts:
                    conn.execute(
                        "INSERT INTO alerts (run_id, dataset_name, severity, message, created_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (run_id, dataset_name, "warning", message, started_at),
                    )
        return run_id

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            return dict(row) if row else None

    def list_runs(self, dataset_name: str | None = None, limit: int = 20) -> list[RunRecord]:
        query = (
            "SELECT run_id, dataset_name, dataset_path, run_type, started_at, row_count, "
            "column_count, overall_score, completeness_score, uniqueness_score, "
            "validity_score, consistency_score, validation_passed FROM runs"
        )
        params: tuple[Any, ...] = ()
        if dataset_name:
            query += " WHERE dataset_name = ?"
            params = (dataset_name,)
        query += " ORDER BY started_at DESC LIMIT ?"
        params = params + (limit,)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            RunRecord(
                run_id=r["run_id"],
                dataset_name=r["dataset_name"],
                dataset_path=r["dataset_path"],
                run_type=r["run_type"],
                started_at=r["started_at"],
                row_count=r["row_count"],
                column_count=r["column_count"],
                overall_score=r["overall_score"],
                completeness_score=r["completeness_score"],
                uniqueness_score=r["uniqueness_score"],
                validity_score=r["validity_score"],
                consistency_score=r["consistency_score"],
                validation_passed=bool(r["validation_passed"])
                if r["validation_passed"] is not None
                else None,
            )
            for r in rows
        ]

    def get_alerts(self, dataset_name: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        query = "SELECT * FROM alerts"
        params: tuple[Any, ...] = ()
        if dataset_name:
            query += " WHERE dataset_name = ?"
            params = (dataset_name,)
        query += " ORDER BY created_at DESC LIMIT ?"
        params = params + (limit,)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def compare_runs(self, run_id_a: int, run_id_b: int) -> dict[str, Any]:
        run_a = self.get_run(run_id_a)
        run_b = self.get_run(run_id_b)
        if not run_a or not run_b:
            raise ValueError("One or both run_ids not found in history")
        fields = [
            "row_count",
            "column_count",
            "overall_score",
            "completeness_score",
            "uniqueness_score",
            "validity_score",
            "consistency_score",
        ]
        deltas = {}
        for f in fields:
            a_val, b_val = run_a.get(f), run_b.get(f)
            if a_val is not None and b_val is not None:
                deltas[f] = round(b_val - a_val, 3)
        return {"run_a": run_a, "run_b": run_b, "deltas": deltas}
