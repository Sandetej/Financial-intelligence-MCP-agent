"""Tests for the sandboxed calculator server: correctness and malicious-input blocking."""

from __future__ import annotations

from src.servers.calculator_server import run_python, validate_code


def test_basic_arithmetic():
    out = run_python("2 + 2")
    assert out == {"result": 4, "stdout": "", "error": None}


def test_captures_stdout_and_last_expression():
    out = run_python('print("hi"); result = sum(range(10)); result')
    assert out["error"] is None
    assert out["stdout"] == "hi\n"
    assert out["result"] == 45


def test_numpy_available_and_sanitized_to_plain_float():
    out = run_python("np.array([1, 2, 3]).mean()")
    assert out["error"] is None
    assert out["result"] == 2.0
    assert type(out["result"]) is float


def test_pandas_available():
    out = run_python("pd.Series([1, 2, 3]).sum()")
    assert out["error"] is None
    assert out["result"] == 6


def test_math_and_statistics_preloaded():
    out = run_python("round(statistics.mean([1, 2, 3]) + math.sqrt(4), 2)")
    assert out["error"] is None
    assert out["result"] == 4.0


def test_syntax_error_is_rejected_before_execution():
    out = run_python("def foo(:")
    assert out["result"] is None
    assert "syntax error" in out["error"]


def test_runtime_error_is_captured_not_raised():
    out = run_python("1 / 0")
    assert out["result"] is None
    assert "ZeroDivisionError" in out["error"]


# --- Malicious-input cases: all of these must be rejected before execution. ---


def test_blocks_import_statement():
    is_valid, violations = validate_code('import os\nos.system("echo pwned")')
    assert not is_valid
    assert any("import" in v for v in violations)


def test_blocks_from_import_statement():
    is_valid, violations = validate_code("from os import system")
    assert not is_valid


def test_blocks_dunder_class_escape():
    is_valid, violations = validate_code("().__class__.__bases__[0].__subclasses__()")
    assert not is_valid
    assert any("dunder" in v for v in violations)


def test_blocks_eval():
    is_valid, violations = validate_code('eval("1+1")')
    assert not is_valid
    assert any("eval" in v for v in violations)


def test_blocks_exec():
    is_valid, violations = validate_code('exec("x = 1")')
    assert not is_valid


def test_blocks_open():
    is_valid, violations = validate_code('open("/etc/passwd").read()')
    assert not is_valid
    assert any("open" in v for v in violations)


def test_blocks_getattr_setattr():
    is_valid, _ = validate_code('getattr(object, "__init__")')
    assert not is_valid
    is_valid, _ = validate_code('setattr(object, "x", 1)')
    assert not is_valid


def test_blocks_dunder_import():
    is_valid, violations = validate_code('__import__("os")')
    assert not is_valid
    assert any("__import__" in v for v in violations)


def test_blocks_globals_locals_vars():
    for snippet in ["globals()", "locals()", "vars()"]:
        is_valid, _ = validate_code(snippet)
        assert not is_valid, snippet


def test_run_python_rejects_malicious_code_end_to_end():
    out = run_python('import os; os.system("echo pwned")')
    assert out["result"] is None
    assert "Rejected by security check" in out["error"]


def test_infinite_loop_times_out():
    out = run_python("while True:\n    pass")
    assert out["result"] is None
    assert "timed out" in out["error"]
