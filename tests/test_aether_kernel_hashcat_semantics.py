from __future__ import annotations

import ast
import ctypes
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _aether_opencl_source() -> str:
    path = ROOT / "programs" / "aether.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(
        item for item in tree.body
        if isinstance(item, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "OPENCL_KERNEL_SOURCE"
            for target in item.targets
        )
    )
    return ast.literal_eval(node.value)


@pytest.fixture(scope="module")
def aether_c_interpreter(tmp_path_factory):
    clang = shutil.which("clang")
    if not clang:
        pytest.skip("clang is required to exercise the Aether C interpreter")

    source = _aether_opencl_source().split("__kernel void rule_processor", 1)[0]
    wrapper = r"""
void test_apply_rule(const unsigned char *word, int word_len,
                     const unsigned char *rule, int rule_len,
                     unsigned char *output, int *out_len, int *changed)
{
    apply_hashcat_rule(word, word_len, rule, rule_len, output, out_len, changed);
}
"""
    build_dir = tmp_path_factory.mktemp("aether-kernel-c")
    library_path = build_dir / "libaether_rule_semantics.so"
    proc = subprocess.run(
        [clang, "-shared", "-fPIC", "-O0", "-std=c99", "-x", "c", "-", "-o", str(library_path)],
        input=("typedef unsigned char uchar;\n" + source + wrapper).encode("utf-8"),
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")

    library = ctypes.CDLL(str(library_path))
    function = library.test_apply_rule
    byte_ptr = ctypes.POINTER(ctypes.c_ubyte)
    function.argtypes = [
        byte_ptr, ctypes.c_int, byte_ptr, ctypes.c_int,
        byte_ptr, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    function.restype = None

    def apply(word: bytes, rule: bytes):
        word_buf = (ctypes.c_ubyte * max(1, len(word)))()
        for index, value in enumerate(word):
            word_buf[index] = value
        rule_buf = (ctypes.c_ubyte * len(rule))(*rule)
        output_buf = (ctypes.c_ubyte * 512)()
        output_len = ctypes.c_int()
        changed = ctypes.c_int()
        function(
            word_buf, len(word), rule_buf, len(rule), output_buf,
            ctypes.byref(output_len), ctypes.byref(changed),
        )
        return bytes(output_buf[:output_len.value]), changed.value

    return apply


@pytest.mark.parametrize(
    ("word", "rule", "expected"),
    [
        (b"0x", b"L0", b"`x"),       # L shifts the selected byte left by one bit.
        (b"`x", b"R0", b"0x"),       # R shifts the selected byte right by one bit.
        (b"abcd", b".1", b"accd"),   # .N copies byte N+1 into byte N.
        (b"abcd", b",2", b"abbd"),   # ,N copies byte N-1 into byte N.
        (b"abcd", b".3", b"abcd"),   # No next byte: no-op.
        (b"abcd", b",0", b"abcd"),   # No previous byte: no-op.
        (b"hELLO-wORLD_test CASE", b"E", b"Hello-world_test Case"),
        (b"hELLO-wORLD", b"e-", b"Hello-World"),
        (b"hAELLOwORLD", b"eA", b"HAElloworld"),
    ],
)
def test_aether_opencl_interpreter_matches_hashcat_operator_semantics(
    aether_c_interpreter, word: bytes, rule: bytes, expected: bytes,
) -> None:
    actual, _changed = aether_c_interpreter(word, rule)
    assert actual == expected


def test_aether_opencl_interpreter_reports_noop_for_out_of_range_neighbor_replace(
    aether_c_interpreter,
) -> None:
    assert aether_c_interpreter(b"abcd", b".3") == (b"abcd", 0)
    assert aether_c_interpreter(b"abcd", b",0") == (b"abcd", 0)


def test_all_mirrored_gpu_interpreters_have_corrected_operator_branches() -> None:
    ranker = (ROOT / "rule_ranker" / "ranker.py").read_text(encoding="utf-8")
    celf = (ROOT / "rule_ranker" / "celf_recompute_gpu.py").read_text(encoding="utf-8")
    rulest = (ROOT / "rulest" / "kernel_source.py").read_text(encoding="utf-8")
    stage0 = (ROOT / "rulest" / "stage0_gpu_native.py").read_text(encoding="utf-8")

    assert "out[n] = (unsigned char)(in[n] << 1);" in ranker
    assert "out[n] = (unsigned char)(in[n] >> 1);" in ranker
    assert "out[n] = in[n + 1];" in ranker
    assert "out[n] = in[n - 1];" in ranker

    assert "out[n]=(unsigned char)(in[n]<<1);" in celf
    assert "out[n]=(unsigned char)(in[n]>>1);" in celf
    assert "out[n]=in[n+1];" in celf
    assert "out[n]=in[n-1];" in celf
    assert "case 'e':" in celf

    assert "out[pos] <<= 1;" in rulest
    assert "out[pos] >>= 1;" in rulest
    assert "out[pos] = out[pos + 1];" in rulest
    assert "out[pos] = out[pos - 1];" in rulest
    assert "out[0] -= 32;" in rulest

    assert "if (op=='.' && index+1U<length) word[index]=word[index+1U];" in stage0
    assert "else if (op==',' && index>0U && index<length) word[index]=word[index-1U];" in stage0
    assert "if (length>0U) word[0]=upper_ascii(word[0]);" in stage0
