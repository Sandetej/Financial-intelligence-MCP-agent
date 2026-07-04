"""Tests for benchmark question authoring and the grading logic (no live LLM/network needed)."""

from __future__ import annotations

from unittest.mock import patch

from benchmark.runner import (
    QUESTIONS_PATH,
    _answer_line,
    _extract_number,
    grade_numeric,
    grade_set,
    load_questions,
)


def test_questions_file_has_40_balanced_entries():
    questions = load_questions(QUESTIONS_PATH)
    assert len(questions) == 40

    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "question ids must be unique"

    by_category: dict[str, int] = {}
    for q in questions:
        by_category[q["category"]] = by_category.get(q["category"], 0) + 1

    assert set(by_category) == {"fraud", "pricing", "analytics"}
    for cat, n in by_category.items():
        assert 10 <= n <= 15, f"{cat} has {n} questions, expected roughly balanced ~13/14"

    for q in questions:
        assert q["answer_type"] in {"numeric", "set", "open"}
        if q["answer_type"] in {"numeric", "set"}:
            assert "ground_truth" in q
        if q["answer_type"] == "open":
            assert "rubric" in q


def test_answer_line_extracts_final_answer_marker():
    text = "Some reasoning here.\nMore detail.\nANSWER: 42.5"
    assert _answer_line(text) == "42.5"


def test_answer_line_falls_back_to_full_text():
    text = "just a plain sentence with no marker"
    assert _answer_line(text) == text


def test_extract_number_handles_currency_and_commas():
    assert _extract_number("ANSWER: $1,234.56") == 1234.56
    assert _extract_number("-3.14") == -3.14
    assert _extract_number("no numbers here") is None


def test_grade_numeric_static_within_tolerance():
    entry = {"id": "X", "ground_truth": 100.0, "tolerance": 0.05}
    out = grade_numeric(entry, "reasoning...\nANSWER: 103")
    assert out["correct"] is True
    assert out["score"] == 1.0


def test_grade_numeric_static_outside_tolerance():
    entry = {"id": "X", "ground_truth": 100.0, "tolerance": 0.05}
    out = grade_numeric(entry, "reasoning...\nANSWER: 200")
    assert out["correct"] is False
    assert out["score"] == 0.0


def test_grade_numeric_tolerance_abs():
    entry = {"id": "X", "ground_truth": 2.0, "tolerance_abs": 3}
    out = grade_numeric(entry, "ANSWER: 4.5")
    assert out["correct"] is True


def test_grade_numeric_dynamic_resolver_is_called():
    entry = {
        "id": "X",
        "ground_truth": {"resolver": "quote_price", "symbol": "AAPL"},
        "tolerance": 0.05,
    }
    with patch.dict("benchmark.runner._RESOLVERS", {"quote_price": lambda symbol, **_: 150.0}):
        out = grade_numeric(entry, "ANSWER: 150.5")
    assert out["expected"] == 150.0
    assert out["correct"] is True


def test_grade_numeric_no_number_in_answer():
    entry = {"id": "X", "ground_truth": 100.0, "tolerance": 0.05}
    out = grade_numeric(entry, "I don't know.")
    assert out["correct"] is False
    assert out["extracted"] is None


def test_grade_set_full_recall():
    entry = {"id": "X", "ground_truth": ["Netflix"]}
    out = grade_set(entry, "The duplicate charge is at Netflix, on 2026-01-20.")
    assert out["correct"] is True
    assert out["score"] == 1.0


def test_grade_set_partial_recall():
    entry = {"id": "X", "ground_truth": ["Austin", "Boston"]}
    out = grade_set(entry, "One of the charges happened in Austin.")
    assert out["correct"] is False
    assert out["score"] == 0.5


def test_grade_set_case_insensitive():
    entry = {"id": "X", "ground_truth": ["Nike"]}
    out = grade_set(entry, "ANSWER: nike, 7126.74")
    assert out["correct"] is True
