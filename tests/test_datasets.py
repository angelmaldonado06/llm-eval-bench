"""Loader tests: load_dataset reads a JSONL file into TestCase objects."""
import json

import pytest

from bench.datasets import load_dataset


def make_line(**overrides) -> str:
    """One valid JSONL line. Pass overrides to change a field."""
    case = {"id": "q1", "question": "What is the notice period?", "doc": "x.pdf", "tags": ["test"]}
    case.update(overrides)
    return json.dumps(case)


def write_file(tmp_path, lines: list[str]) -> str:
    path = tmp_path / "data.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def test_valid_line_loads(tmp_path):
    path = write_file(tmp_path, [make_line()])

    test_cases = load_dataset(path)

    assert len(test_cases) == 1
    assert test_cases[0].id == "q1"
    assert test_cases[0].question == "What is the notice period?"


def test_missing_field_raises(tmp_path):
    case = json.loads(make_line())
    del case["question"]  # a required field
    path = write_file(tmp_path, [json.dumps(case)])

    with pytest.raises(ValueError):
        load_dataset(path)


def test_duplicate_id_raises(tmp_path):
    path = write_file(tmp_path, [make_line(id="q1"), make_line(id="q1", question="Another question?")])

    with pytest.raises(ValueError):
        load_dataset(path)
