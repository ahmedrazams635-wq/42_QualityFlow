"""Dataset loading utilities for CSV and JSON files (no external services)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


class UnsupportedFormatError(ValueError):
    """Raised when a dataset file extension is not supported."""


SUPPORTED_EXTENSIONS = {".csv", ".json"}


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a dataset from a CSV or JSON file into a DataFrame.

    JSON files may contain either a list of records (``[{...}, {...}]``)
    or an object with a top-level ``records`` key holding such a list.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".json":
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict) and "records" in payload:
            payload = payload["records"]
        if not isinstance(payload, list):
            raise ValueError(
                f"JSON dataset {path} must be a list of records or an "
                "object with a top-level 'records' list."
            )
        return pd.json_normalize(payload)
    raise UnsupportedFormatError(
        f"Unsupported dataset format '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def dataset_name_from_path(path: str | Path) -> str:
    """Derive a human-friendly dataset name from a file path."""
    return Path(path).stem
