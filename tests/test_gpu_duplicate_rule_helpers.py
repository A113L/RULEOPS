"""Regression tests for duplicate-family helpers embedded in GPU kernels.

The GPU kernel sources are extracted and the actual C helper functions are
compiled as a tiny host library. This verifies both the resulting bytes and
the status returned to apply_single_command(), which decides whether a rule
changed a word and whether Aether should retain the result.
"""
from __future__ import annotations

import ast
import ctypes
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _literal_assignment(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise AssertionError(f"Could not extract {name} from {path}")


def _ranker_source() -> str:
    path = ROOT / "rule_ranker" / "ranker.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "get_kernel_source"
    )
    namespace = {
        "MAX_WORD_LEN": 256,
        "MAX_OUTPUT_LEN": 512,
        "MAX_RULE_LEN": 255,
        "LOCAL_WORK_SIZE": 256,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["get_kernel_source"](10, 10)


def _c_function(source: str, name: str) -> str:
    marker = f"static int {name}("
    start = source.index(marker)
    opening = source.index("{", start)
    depth = 0
    for index in range(opening, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[start:index + 1]
    raise AssertionError(f"Unterminated C function: {name}")


def _compile_helpers(source: str, output_path: Path, compiler: str) -> ctypes.CDLL:
    helper_names = ("duplicate_front", "duplicate_back", "duplicate_word")
    helpers = "\n\n".join(_c_function(source, name) for name in helper_names)
    wrappers = r"""
int call_duplicate_front(const unsigned char *in, int in_len,
                         unsigned char *out, int *out_len, int *changed, int n) {
    return duplicate_front(in, in_len, out, out_len, changed, n);
}
int call_duplicate_back(const unsigned char *in, int in_len,
                        unsigned char *out, int *out_len, int *changed, int n) {
    return duplicate_back(in, in_len, out, out_len, changed, n);
}
int call_duplicate_word(const unsigned char *in, int in_len,
                        unsigned char *out, int *out_len, int *changed, int n) {
    return duplicate_word(in, in_len, out, out_len, changed, n);
}
"""
    c_source = "#define MAX_OUTPUT_LEN 512\n" + helpers + "\n" + wrappers
    result = subprocess.run(
        [compiler, "-shared", "-fPIC", "-x", "c", "-", "-o", str(output_path)],
        input=c_source,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, f"Could not compile extracted GPU helpers:\n{result.stderr}"
    library = ctypes.CDLL(str(output_path))
    signature = [
        ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,
        ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
    ]
    for name in ("call_duplicate_front", "call_duplicate_back", "call_duplicate_word"):
        function = getattr(library, name)
        function.argtypes = signature
        function.restype = ctypes.c_int
    return library


def _run_helper(function, word: bytes, amount: int):
    input_buffer = (ctypes.c_ubyte * max(1, len(word)))()
    for index, value in enumerate(word):
        input_buffer[index] = value
    output_buffer = (ctypes.c_ubyte * 1024)()
    out_len = ctypes.c_int(-1)
    changed = ctypes.c_int(-1)
    status = function(
        input_buffer, len(word), output_buffer,
        ctypes.byref(out_len), ctypes.byref(changed), amount,
    )
    output = bytes(output_buffer[:max(0, out_len.value)])
    return status, changed.value, output


@pytest.mark.parametrize("source_name", ["Aether", "Rule Ranker", "CELF Recompute"])
def test_gpu_duplicate_helpers_return_real_change_status(source_name, tmp_path):
    compiler = shutil.which("cc") or shutil.which("clang")
    if not compiler:
        pytest.skip("A C compiler is required to exercise the actual GPU helper functions")

    if source_name == "Aether":
        source = _literal_assignment(ROOT / "programs" / "aether.py", "OPENCL_KERNEL_SOURCE")
    elif source_name == "Rule Ranker":
        source = _ranker_source()
    else:
        source = _literal_assignment(
            ROOT / "rule_ranker" / "celf_recompute_gpu.py", "_COMMON_KERNEL_BODY"
        )

    library = _compile_helpers(source, tmp_path / f"{source_name.lower().replace(' ', '_')}.so", compiler)

    # Hashcat pN: append N additional copies of the original word.
    duplicate_word = library.call_duplicate_word
    assert _run_helper(duplicate_word, b"abc", 0) == (0, 0, b"abc")
    assert _run_helper(duplicate_word, b"abc", 1) == (1, 1, b"abcabc")
    assert _run_helper(duplicate_word, b"abc", 2) == (1, 1, b"abcabcabc")
    assert _run_helper(duplicate_word, b"abc", 35) == (1, 1, b"abc" * 36)
    assert _run_helper(duplicate_word, b"", 2) == (0, 0, b"")
    assert _run_helper(duplicate_word, b"x" * 20, 35)[0] == -2

    # The adjacent y/Y helpers share the same return-status contract.
    duplicate_front = library.call_duplicate_front
    assert _run_helper(duplicate_front, b"abc", 0) == (0, 0, b"abc")
    assert _run_helper(duplicate_front, b"abc", 2) == (1, 1, b"ababc")
    assert _run_helper(duplicate_front, b"abc", 9) == (1, 1, b"abcabc")

    duplicate_back = library.call_duplicate_back
    assert _run_helper(duplicate_back, b"abc", 0) == (0, 0, b"abc")
    assert _run_helper(duplicate_back, b"abc", 2) == (1, 1, b"abcbc")
    assert _run_helper(duplicate_back, b"abc", 4) == (0, 0, b"abc")
