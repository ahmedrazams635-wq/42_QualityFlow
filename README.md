# QualityFlow

A reusable **data quality and observability platform**: profile datasets,
validate them against configurable rules, detect schema/statistical drift
between versions, compute a composite quality score, persist execution
history to SQLite, and generate HTML/JSON reports with charts — all
without any external services. Works on CSV and JSON input.

## Features

- **Data profiling** — column types, row counts, memory usage, missing-value
  rates, uniqueness/duplicate counts, numeric distributions, categorical
  frequencies, and configurable outlier detection (IQR or z-score).
- **Data validation** — configurable rules: `not_null`, `unique`, `dtype`,
  `range`, `regex`, `allowed_values`, `referential_integrity`, `date`.
  Rules are defined in YAML or JSON. Failing records are always recorded
  with a clear reason — invalid data is never silently discarded.
- **Data observability** — schema-drift detection (added/removed columns,
  dtype changes), missing-rate drift, and statistical distribution drift
  (Kolmogorov–Smirnov test for numeric columns, chi-square test for
  categorical columns) between two dataset versions, with threshold-based
  alerts.
- **Quality scoring** — an overall 0-100 score plus sub-scores for
  completeness, uniqueness, validity and consistency, with a full
  breakdown of which columns/rules are dragging the score down.
- **Persistence & reporting** — every run is stored in SQLite (profile,
  validation, score, drift and alerts); self-contained HTML reports (with
  embedded charts) and JSON reports can be generated for any run, and runs
  can be compared or trended over time.
- **CLI** — `profile`, `validate`, `check`, `compare`, `history`, `report`.

## Project layout

```
42_QualityFlow/
├── src/qualityflow/        # library + CLI
│   ├── io_utils.py         # CSV/JSON loading
│   ├── profiling.py        # dataset profiling
│   ├── validation.py       # rule-based validation engine
│   ├── drift.py            # schema + statistical drift detection
│   ├── scoring.py          # composite quality scoring
│   ├── persistence.py      # SQLite execution history
│   ├── reporting.py        # HTML/JSON report generation (+ charts)
│   ├── logging_config.py   # structured logging
│   └── cli.py              # command-line interface
├── scripts/generate_sample_data.py   # reproducible synthetic datasets
├── data/sample_csv/, data/sample_json/
├── config/                 # sample YAML/JSON validation rule configs
├── reports/examples/       # pre-generated example HTML/JSON reports + DB
├── tests/                  # pytest suite (69 tests)
├── requirements.txt
└── pyproject.toml
```

## Installation

```bash
pip install -r requirements.txt
pip install -e .          # installs the `qualityflow` console script
```

## Quickstart

Generate the reproducible sample datasets (already included under `data/`,
but regenerable):

```bash
python scripts/generate_sample_data.py
```

Profile a dataset:

```bash
qualityflow profile data/sample_csv/orders.csv
```

Validate a dataset against a rule config:

```bash
qualityflow validate data/sample_csv/orders.csv \
  --rules config/orders_rules.yaml \
  --ref customers=data/sample_csv/customers.csv
```

Run a complete quality check (profile + validate + score + persist +
report), optionally comparing against a previous version for drift:

```bash
qualityflow check data/sample_csv/orders.csv \
  --rules config/orders_rules.yaml \
  --ref customers=data/sample_csv/customers.csv \
  --baseline data/sample_csv/orders_v2.csv \
  --db data_quality.db \
  --report-dir reports
```

This writes `reports/orders_report.html` and `reports/orders_report.json`,
and stores the full result (profile, validation, score, drift, alerts) in
`data_quality.db`.

Compare two dataset versions directly (schema + distribution drift only):

```bash
qualityflow compare data/sample_csv/orders.csv data/sample_csv/orders_v2.csv
```

View execution history:

```bash
qualityflow history --dataset orders --db data_quality.db
```

Regenerate a report for a past run:

```bash
qualityflow report --run-id 1 --db data_quality.db --report-dir reports
```

## Validation rule configuration

Rules are a list of `{column, type, ...params}` objects in YAML or JSON.
See `config/orders_rules.yaml` and `config/customers_rules.json` for
complete examples. Supported rule types:

| Type | Parameters | Checks |
|---|---|---|
| `not_null` | — | value is not missing |
| `unique` | — | no duplicate values in the column |
| `dtype` | `allowed: [...]` | column dtype is in the allowed list |
| `range` | `min`, `max` | numeric value within bounds |
| `regex` | `pattern` | value matches a regex |
| `allowed_values` | `values: [...]` | value is in an allowed set |
| `referential_integrity` | `ref_dataset`, `ref_column` | value exists in another dataset (pass with `--ref name=path`) |
| `date` | `format` (optional) | value parses as a valid date/timestamp |

Every failing `(rule, row)` pair is recorded with its reason in the
validation report's `failed_records` — nothing is silently dropped.

## Quality scoring methodology

The overall score is a weighted average of four 0-100 sub-scores:

```
overall = completeness * 0.30 + uniqueness * 0.20 + validity * 0.35 + consistency * 0.15
```

- **Completeness** — average of `100 - missing_pct` across columns.
- **Uniqueness** — `100 - duplicate_row_pct` at the dataset level.
- **Validity** — average pass rate across configured validation rules
  (100 if no rules were run).
- **Consistency** — penalizes numeric columns with a high concentration of
  statistical outliers.

Weights are configurable via `compute_quality_score(..., weights={...})`.
The top contributors dragging the score down are reported in
`score.top_issues`.

## Testing

```bash
pytest
ruff check .
```

The test suite (69 tests) covers profiling, every validation rule type,
quality scoring, schema drift, statistical data drift, SQLite persistence,
historical run comparison, report generation, and full CLI end-to-end
execution (`profile`, `validate`, `check`, `compare`, `history`, `report`).
Both `pytest` and `ruff check .` pass cleanly in this build environment
(69 passed; 0 lint issues).

## Example reports

Pre-generated example reports (from the included sample datasets) are in
`reports/examples/`: `orders_report.html`, `orders_report.json`,
`customers_report.html`, `customers_report.json`, and the SQLite history
database `data_quality.db` they were recorded in.

## Design notes / limitations

- No external services are required — everything (profiling, validation,
  drift detection, scoring, persistence, reporting) runs locally against
  CSV/JSON files and a local SQLite database.
- Distribution drift uses the Kolmogorov–Smirnov test for numeric columns
  and a chi-square goodness-of-fit test for categorical columns; both
  need a reasonable sample size (the code requires at least 5 non-null
  values per side) to produce a meaningful p-value.
- Outlier detection supports IQR (default) and z-score methods; z-score is
  subject to the well-known "masking effect" in very small samples (a
  single extreme point's own z-score is bounded by `(n-1)/sqrt(n)`), which
  is expected statistical behavior, not a bug.
- Report regeneration from history (`qualityflow report`) reconstructs the
  profile/validation/score/drift objects from the JSON persisted at run
  time; the original per-row `failed_records` detail is not persisted in
  full (only the first N example indices per rule are kept), to keep the
  database compact.
