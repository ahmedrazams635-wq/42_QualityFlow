from __future__ import annotations

import json

import pandas as pd
import pytest

from qualityflow.io_utils import UnsupportedFormatError, dataset_name_from_path, load_dataset


def test_load_csv(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"a": [1, 2]}).to_csv(path, index=False)
    df = load_dataset(path)
    assert list(df.columns) == ["a"]
    assert len(df) == 2


def test_load_json_list(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(json.dumps([{"a": 1}, {"a": 2}]), encoding="utf-8")
    df = load_dataset(path)
    assert len(df) == 2


def test_load_json_records_wrapper(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(json.dumps({"records": [{"a": 1}, {"a": 2}]}), encoding="utf-8")
    df = load_dataset(path)
    assert len(df) == 2


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nope.csv")


def test_load_unsupported_format_raises(tmp_path):
    path = tmp_path / "data.txt"
    path.write_text("hello", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        load_dataset(path)


def test_dataset_name_from_path():
    assert dataset_name_from_path("/a/b/orders.csv") == "orders"
