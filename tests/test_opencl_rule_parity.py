from __future__ import annotations

import os
import shutil
import string
import subprocess
import pytest

from utilities.hashcat_rule_validation import RULEST_GPU_OPERATORS
from rulest.common import _py_apply_single_rule
from rulest.kernel_source import GPU_KERNEL_TEMPLATE


MAX_WORD_STRIDE = 128
MAX_RULE_STRIDE = 128
MAX_OUTPUT_LEN = 512

# Covers one rule for every operator in RULEST_GPU_OPERATORS. Inputs are chosen
# to exercise a non-no-op result wherever possible, including byte arithmetic,
# adjacent-byte replacement, base-36 positions and the Hashcat 8 operators.
RULE_CASES = {
    ":": "AbCd", "l": "AbC", "u": "AbC", "c": "hELLo", "C": "Hello",
    "t": "aB", "S": "abc123!@", "r": "abcd", "d": "abc", "f": "abcd",
    "{": "abcd", "}": "abcd", "[": "abcd", "]": "abcd", "q": "abc",
    "k": "abcd", "K": "abcd", "h": "Az", "H": "Az",
    "E": "hELLO-wORLD_test CASE", "T0": "abcd", "D1": "abcd",
    "L0": "A", "R0": "A", "+0": "A", "-0": "A", ".1": "abcd",
    ",2": "abcd", "'2": "abcd", "p2": "abc", "z2": "abc", "Z2": "abc",
    "y2": "abcd", "Y2": "abcd", "x11": "abcd", "O12": "abcd",
    "*01": "abcd", "$!": "abc", "^!": "abc", "@a": "banana",
    "e-": "hELLO-wORLD", "sax": "banana", "i2X": "abcd", "o1X": "abcd",
    "v1-": "abc", "v2-": "abcd", "v3-": "abcdef", "v2!": "abcde",
    "B1!": "AZ", "31-": "a-b-c",
    "N0sX": "mississippi", "N1eo": "seeds", "N3aX": "banana", "NAaX": "a" * 11,
    'A2"x y"': "hello",
}


def _opencl_source() -> str:
    values = {
        "MAX_WORD_LEN": MAX_WORD_STRIDE,
        "MAX_RULE_LEN": MAX_RULE_STRIDE,
        "MAX_OUTPUT_LEN": MAX_OUTPUT_LEN,
        "MAX_CHAIN_STRING_LEN": 256,
        "MAX_SAFE_RESULTS_PER_BATCH": 8,
        "MAX_CHAIN_DEPTH": 8,
        "BLOOM_HASH_FUNCTIONS": 1,
        "BLOOM_NUM_SHARDS": 1,
        "BLOOM_SHARD_BITS": 256,
        "BLOOM_SHARD_BYTES": 32,
    }
    source = GPU_KERNEL_TEMPLATE.format(**values)
    source += f"""
#define RULEOPS_TEST_WORD_STRIDE {MAX_WORD_STRIDE}
#define RULEOPS_TEST_RULE_STRIDE {MAX_RULE_STRIDE}
__kernel void ruleops_apply_one(
    __global const uchar *words,
    __global const int *word_lengths,
    __global const uchar *rules,
    __global const int *rule_lengths,
    __global uchar *outputs,
    __global int *output_lengths,
    const int test_count)
{{
    const int gid = get_global_id(0);
    if (gid >= test_count) return;
    uchar result[MAX_OUTPUT_LEN];
    uchar private_rule[MAX_RULE_LEN];
    uchar private_word[MAX_WORD_LEN];
    int result_len = 0;
    const int rl = rule_lengths[gid];
    const int wl = word_lengths[gid];
    for (int i = 0; i < rl; i++)
        private_rule[i] = rules[gid * RULEOPS_TEST_RULE_STRIDE + i];
    for (int i = 0; i < wl; i++)
        private_word[i] = words[gid * RULEOPS_TEST_WORD_STRIDE + i];
    apply(private_rule, rl, private_word, wl, result, &result_len);
    if (result_len < 0) result_len = 0;
    if (result_len > MAX_OUTPUT_LEN) result_len = MAX_OUTPUT_LEN;
    output_lengths[gid] = result_len;
    for (int i = 0; i < MAX_OUTPUT_LEN; i++)
        outputs[gid * MAX_OUTPUT_LEN + i] = (i < result_len) ? result[i] : 0;
}}
"""
    return source


def test_gpu_parity_vectors_cover_all_rulest_backend_operators() -> None:
    assert {rule[0] for rule in RULE_CASES} == RULEST_GPU_OPERATORS


def test_opencl_kernel_source_compiles_with_clang_when_available() -> None:
    clang = shutil.which("clang")
    if not clang:
        pytest.skip("clang is not installed; hardware OpenCL job compiles the kernel")
    result = subprocess.run(
        [clang, "-x", "cl", "-cl-std=CL1.2", "-fsyntax-only", "-"],
        input=_opencl_source(),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.opencl
def test_opencl_apply_matches_cpu_for_every_supported_operator() -> None:
    cl = pytest.importorskip("pyopencl")
    np = pytest.importorskip("numpy")

    requested_vendor = os.environ.get("RULEOPS_OPENCL_VENDOR", "").strip().lower()
    aliases = {
        "nvidia": ("nvidia",),
        "amd": ("amd", "advanced micro devices"),
        "intel": ("intel",),
    }
    wanted = aliases.get(requested_vendor, (requested_vendor,)) if requested_vendor else ()

    try:
        platforms = cl.get_platforms()
    except Exception as exc:
        if requested_vendor:
            pytest.fail(f"OpenCL was requested for {requested_vendor}, but no platform is available: {exc}")
        pytest.skip(f"No OpenCL platform is available: {exc}")

    gpu_devices = []
    for platform in platforms:
        try:
            devices = platform.get_devices(device_type=cl.device_type.GPU)
        except Exception:
            continue
        for device in devices:
            identity = " ".join((platform.name, platform.vendor, device.name, device.vendor)).lower()
            if not wanted or any(alias in identity for alias in wanted):
                gpu_devices.append((platform, device))

    if not gpu_devices:
        detail = f"matching {requested_vendor} GPU" if requested_vendor else "OpenCL GPU"
        message = f"No {detail} device was found."
        if requested_vendor:
            pytest.fail(message + " A configured hardware CI runner must fail, not silently skip.")
        pytest.skip(message)

    platform, device = gpu_devices[0]
    context = cl.Context(devices=[device])
    queue = cl.CommandQueue(context)
    try:
        program = cl.Program(context, _opencl_source()).build(options=["-cl-std=CL1.2"])
    except Exception as exc:
        pytest.fail(f"OpenCL kernel failed to build on {platform.name} / {device.name}: {exc}")

    rules = list(RULE_CASES)
    words = [RULE_CASES[rule] for rule in rules]
    expected = []
    for rule, word in zip(rules, words):
        transformed = _py_apply_single_rule(rule, word)
        assert transformed is not None, f"CPU reference does not implement {rule!r}"
        expected.append(transformed.encode("latin-1"))

    count = len(rules)
    packed_words = np.zeros((count, MAX_WORD_STRIDE), dtype=np.uint8)
    packed_rules = np.zeros((count, MAX_RULE_STRIDE), dtype=np.uint8)
    word_lengths = np.zeros(count, dtype=np.int32)
    rule_lengths = np.zeros(count, dtype=np.int32)
    for index, (rule, word) in enumerate(zip(rules, words)):
        rule_bytes = rule.encode("latin-1")
        word_bytes = word.encode("latin-1")
        assert len(rule_bytes) < MAX_RULE_STRIDE
        assert len(word_bytes) < MAX_WORD_STRIDE
        packed_rules[index, :len(rule_bytes)] = np.frombuffer(rule_bytes, dtype=np.uint8)
        packed_words[index, :len(word_bytes)] = np.frombuffer(word_bytes, dtype=np.uint8)
        rule_lengths[index] = len(rule_bytes)
        word_lengths[index] = len(word_bytes)

    output = np.zeros((count, MAX_OUTPUT_LEN), dtype=np.uint8)
    output_lengths = np.zeros(count, dtype=np.int32)
    mf = cl.mem_flags
    buffers = [
        cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=packed_words),
        cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=word_lengths),
        cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=packed_rules),
        cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=rule_lengths),
        cl.Buffer(context, mf.WRITE_ONLY, output.nbytes),
        cl.Buffer(context, mf.WRITE_ONLY, output_lengths.nbytes),
    ]
    program.ruleops_apply_one(
        queue,
        (count,),
        None,
        *buffers,
        np.int32(count),
    )
    cl.enqueue_copy(queue, output, buffers[4])
    cl.enqueue_copy(queue, output_lengths, buffers[5])
    queue.finish()

    for index, rule in enumerate(rules):
        actual = bytes(output[index, :int(output_lengths[index])])
        assert actual == expected[index], (
            f"CPU/OpenCL mismatch for {rule!r} on {device.name}: "
            f"CPU={expected[index]!r}, GPU={actual!r}"
        )
