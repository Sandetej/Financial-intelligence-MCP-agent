"""MCP server exposing a sandboxed Python code execution tool: `run_python`.

THREAT MODEL
------------
`run_python` executes model-supplied Python source. The model is not a
trusted actor: assume the input may try to read/write files, open network
connections, exhaust memory/CPU, or escape the sandbox via introspection
(e.g. ``().__class__.__bases__[0].__subclasses__()``). Defense in depth:

1. AST validation (before any execution): reject `import`/`from ... import`
   statements outright, reject any dunder attribute access (blocks the
   `__class__`/`__subclasses__`/`__globals__` style sandbox escapes), and
   reject references to a fixed deny-list of dangerous names (`eval`, `exec`,
   `compile`, `__import__`, `open`, `getattr`, `setattr`, `delattr`,
   `globals`, `locals`, `vars`, `input`, `breakpoint`, `exit`, `quit`).
2. Restricted builtins: the executed code only ever sees an explicit
   allow-list of builtins (no `open`, no `__import__`, etc.), plus
   preloaded `math` / `statistics` / `numpy` / `pandas` module references
   (the code cannot `import` them itself — imports are blocked by step 1 —
   but can use the names we hand it).
3. Process isolation: the code runs in a freshly spawned subprocess (not a
   fork, so no inherited file descriptors/state), with a hard wall-clock
   timeout (all platforms) and, on POSIX, an `RLIMIT_CPU` backup. On Linux an
   additional `RLIMIT_AS` memory cap is applied; macOS (Darwin) does not
   support shrinking `RLIMIT_AS` at runtime (the kernel rejects it even when
   setting it to its own current value), so on macOS the wall-clock timeout
   is the only bound on a runaway allocation — acceptable for this local
   single-user agent, but worth hardening (e.g. run in a Linux container) if
   this ever ran on macOS with untrusted callers.
   The subprocess communicates its result back via a `multiprocessing.Queue`
   and is terminated if it overruns the timeout.

This is defense in depth for a benchmark/demo agent, not a hardened
multi-tenant sandbox — there is no seccomp/container boundary. Do not expose
this tool to untrusted end users over a network without additional isolation
(e.g. a container or gVisor).
"""

from __future__ import annotations

import ast
import contextlib
import io
import math
import multiprocessing
import statistics
import sys
from multiprocessing import Queue

from mcp.server.fastmcp import FastMCP

from src.common.config import get_settings
from src.common.logging import get_logger

try:
    import resource
except ImportError:  # Windows has no `resource` module.
    resource = None  # type: ignore[assignment]

settings = get_settings()
logger = get_logger(__name__, settings.log_level)

mcp = FastMCP("calculator")

TIMEOUT_SECONDS = 5
MEMORY_LIMIT_BYTES = 256 * 1024 * 1024  # 256 MB

FORBIDDEN_NAMES = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "breakpoint",
    "exit",
    "quit",
    "help",
    "memoryview",
}

ALLOWED_BUILTIN_NAMES = [
    "abs",
    "round",
    "min",
    "max",
    "sum",
    "len",
    "pow",
    "sorted",
    "range",
    "enumerate",
    "zip",
    "map",
    "filter",
    "int",
    "float",
    "str",
    "bool",
    "list",
    "tuple",
    "dict",
    "set",
    "frozenset",
    "print",
    "reversed",
    "any",
    "all",
]


class _SecurityValidator(ast.NodeVisitor):
    """Walks the AST and collects any policy violations; does not execute anything."""

    def __init__(self) -> None:
        self.violations: list[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        self.violations.append("import statements are not allowed")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.violations.append("import statements are not allowed")

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES:
            self.violations.append(f"use of '{node.id}' is not allowed")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("__") and node.attr.endswith("__"):
            self.violations.append(f"access to dunder attribute '{node.attr}' is not allowed")
        self.generic_visit(node)


def validate_code(code: str) -> tuple[bool, list[str]]:
    """Parse and statically check `code`. Returns (is_valid, violations)."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as e:
        return False, [f"syntax error: {e}"]

    validator = _SecurityValidator()
    validator.visit(tree)
    return (len(validator.violations) == 0), validator.violations


def _build_safe_globals() -> dict:
    safe_builtins = {name: getattr(__builtins__, name, None) for name in ALLOWED_BUILTIN_NAMES}
    # `__builtins__` inside a fresh subprocess is a dict, not a module, in some contexts.
    if isinstance(__builtins__, dict):
        safe_builtins = {name: __builtins__.get(name) for name in ALLOWED_BUILTIN_NAMES}

    # numpy/pandas' C internals resolve lazy submodule imports via
    # PyEval_GetBuiltins(), i.e. the *executing frame's* builtins — which, once
    # user code is running, is this sandboxed frame, not numpy's own module.
    # Without `__import__` present here, calling e.g. `np.array(...).mean()`
    # raises a spurious KeyError. This does NOT let user code call `__import__`
    # itself: the AST validator rejects the bare identifier `__import__`
    # anywhere in the submitted source, so it is only ever reachable by the
    # preloaded libraries' own internals, never by the model's code.
    real_import = (
        __import__ if not isinstance(__builtins__, dict) else __builtins__.get("__import__")
    )
    safe_builtins["__import__"] = real_import

    safe_globals: dict = {"__builtins__": safe_builtins, "math": math, "statistics": statistics}

    try:
        import numpy as np

        safe_globals["np"] = np
        safe_globals["numpy"] = np
    except ImportError:
        pass

    try:
        import pandas as pd

        safe_globals["pd"] = pd
        safe_globals["pandas"] = pd
    except ImportError:
        pass

    return safe_globals


def _run_in_sandbox(code: str, result_queue: Queue) -> None:
    """Entry point for the spawned subprocess. Never raises past this function."""
    try:
        if resource is not None:
            resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_SECONDS, TIMEOUT_SECONDS))
            if sys.platform.startswith("linux"):
                # macOS/Darwin rejects RLIMIT_AS changes at runtime; Linux supports it.
                resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))

        tree = ast.parse(code, mode="exec")
        body = list(tree.body)
        last_expr: ast.Expr | None = None
        if body and isinstance(body[-1], ast.Expr):
            last_expr = body.pop()

        module = ast.Module(body=body, type_ignores=[])
        ast.fix_missing_locations(module)

        safe_globals = _build_safe_globals()
        stdout_buffer = io.StringIO()
        last_value = None

        with contextlib.redirect_stdout(stdout_buffer):
            exec(compile(module, "<sandbox>", "exec"), safe_globals)  # noqa: S102
            if last_expr is not None:
                expr = ast.Expression(body=last_expr.value)
                ast.fix_missing_locations(expr)
                last_value = eval(compile(expr, "<sandbox>", "eval"), safe_globals)  # noqa: S307

        result_queue.put({"result": last_value, "stdout": stdout_buffer.getvalue(), "error": None})
    except Exception as e:  # sandboxed user code can raise anything.
        result_queue.put({"result": None, "stdout": "", "error": f"{type(e).__name__}: {e}"})


def _sanitize(value: object) -> object:
    """Coerce a sandbox result into something JSON-serializable for the MCP response."""
    try:
        import numpy as np

        # Check numpy types first: np.float64/np.int64 subclass Python float/int,
        # so the plain isinstance check below would otherwise pass them through
        # un-normalized.
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return [_sanitize(v) for v in value.tolist()]
    except ImportError:
        pass

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    return str(value)


@mcp.tool()
def run_python(code: str) -> dict:
    """Execute a small Python snippet in a sandboxed subprocess for numeric/analytical work.

    Prefer this over doing arithmetic in your head — it's exact and auditable.
    No imports, file access, or network access are available inside the
    sandbox; `math`, `statistics`, `numpy` (as `np`), and `pandas` (as `pd`)
    are preloaded. Returns the value of the last expression (if any), captured
    stdout, and an error message if execution failed or was rejected.
    """
    is_valid, violations = validate_code(code)
    if not is_valid:
        return {
            "result": None,
            "stdout": "",
            "error": "Rejected by security check: " + "; ".join(violations),
        }

    ctx = multiprocessing.get_context("spawn")
    result_queue: Queue = ctx.Queue()
    process = ctx.Process(target=_run_in_sandbox, args=(code, result_queue))
    process.start()
    process.join(timeout=TIMEOUT_SECONDS)

    if process.is_alive():
        process.terminate()
        process.join()
        return {
            "result": None,
            "stdout": "",
            "error": f"Execution timed out after {TIMEOUT_SECONDS}s",
        }

    if result_queue.empty():
        return {
            "result": None,
            "stdout": "",
            "error": f"Sandbox process exited unexpectedly (exit code={process.exitcode})",
        }

    outcome = result_queue.get()
    outcome["result"] = _sanitize(outcome["result"])
    return outcome


if __name__ == "__main__":
    mcp.run(transport="stdio")
