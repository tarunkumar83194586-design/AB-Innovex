"""Tests for utils/loader.py: loading, encodings and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from utils.loader import DataLoadError, dataset_signature, file_exists, get_dataframe, load_csv

HEADER = "Title,Genre,IMDB Rating,IMDB Votes,Release Date\n"


def test_loads_bundled_dataset() -> None:
    df = get_dataframe()
    assert len(df) > 1000
    assert "Title" in df.columns


def test_missing_file_raises_friendly_error(tmp_path: Path) -> None:
    with pytest.raises(DataLoadError, match="not found"):
        load_csv(tmp_path / "missing.csv")


def test_wrong_extension_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "movies.txt"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(DataLoadError, match="Unsupported file type"):
        load_csv(path)


def test_empty_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(DataLoadError, match="empty"):
        load_csv(path)


def test_header_only_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "header.csv"
    path.write_text(HEADER)
    with pytest.raises(DataLoadError, match="no rows"):
        load_csv(path)


def test_binary_garbage_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "garbage.csv"
    path.write_bytes(bytes(range(256)) * 20)
    with pytest.raises(DataLoadError):
        load_csv(path)


def test_latin1_encoding_is_supported(tmp_path: Path) -> None:
    path = tmp_path / "latin.csv"
    path.write_bytes((HEADER + "Amélie,Comedy,8.3,500000,Apr 25 2001\n").encode("latin-1"))
    assert load_csv(path).loc[0, "Title"] == "Amélie"


def test_utf8_bom_is_stripped(tmp_path: Path) -> None:
    path = tmp_path / "bom.csv"
    path.write_bytes(b"\xef\xbb\xbf" + (HEADER + "Heat,Action,8.3,1,Dec 15 1995\n").encode())
    assert "Title" in load_csv(path).columns


def test_file_exists_and_signature(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    assert not file_exists(path)
    assert dataset_signature(path) is None
    path.write_text(HEADER)
    assert file_exists(path)
    signature = dataset_signature(path)
    assert signature is not None
    path.write_text(HEADER + "x,y,1,1,1999\n")
    assert dataset_signature(path) != signature
