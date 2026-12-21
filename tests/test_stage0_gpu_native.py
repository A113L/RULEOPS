from pathlib import Path

import numpy as np


def test_gpu_native_kernel_covers_all_stage0_transform_families():
    from rulest.stage0_gpu_native import _STAGE0_NATIVE_KERNEL

    assert "__kernel void stage0_native_generate" in _STAGE0_NATIVE_KERNEL
    assert "scan_boundaries" in _STAGE0_NATIVE_KERNEL
    assert "rlead" in _STAGE0_NATIVE_KERNEL
    assert "leftlead" in _STAGE0_NATIVE_KERNEL
    assert "rightlead" in _STAGE0_NATIVE_KERNEL
    assert "Duplicate and fold modes" in _STAGE0_NATIVE_KERNEL
    assert "One- and two-character insertions" in _STAGE0_NATIVE_KERNEL
    assert "GPU prefilter" not in _STAGE0_NATIVE_KERNEL
    assert "infer_case_variants" in _STAGE0_NATIVE_KERNEL
    assert "MAX_CASE_VARIANTS" in _STAGE0_NATIVE_KERNEL
    # Preserve all reference case candidates (e.g. both `c` and `E` for Abc).
    assert "lower_seen_after_first" in _STAGE0_NATIVE_KERNEL
    assert "upper_seen_after_first" in _STAGE0_NATIVE_KERNEL


def test_gpu_native_record_decoder_reads_compact_variable_records():
    from rulest.stage0_gpu_native import Stage0GPUNative

    # Record layout: target_index/u32, mode/u8, stem_len/u16, chain_len/u16,
    # reserved/u8, then stem and chain bytes.
    raw = bytearray(10)
    raw[0:4] = (1234).to_bytes(4, "little")
    raw[4] = 2
    raw[5:7] = (4).to_bytes(2, "little")
    raw[7:9] = (3).to_bytes(2, "little")
    raw[10:] = b""  # make the declared payload explicit below
    raw.extend(b"basei0!")

    records = list(Stage0GPUNative.iter_records(raw))
    assert len(records) == 1
    target_index, mode, stem, chain = records[0]
    assert target_index == 1234
    assert mode == 2
    assert bytes(stem) == b"base"
    assert bytes(chain) == b"i0!"


def test_gpu_native_opencl_source_passes_clang_when_available(tmp_path):
    import shutil
    import subprocess

    clang = shutil.which("clang")
    if not clang:
        return
    from rulest.stage0_gpu_native import _STAGE0_NATIVE_KERNEL

    source = tmp_path / "stage0_native.cl"
    source.write_text(_STAGE0_NATIVE_KERNEL, encoding="utf-8")
    result = subprocess.run(
        [clang, "-x", "cl", "-cl-std=CL1.2", "-fsyntax-only", str(source)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_gpu_native_auto_backend_still_falls_back_when_pyopencl_is_missing():
    from rulest.token_strip import extract_token_strip_rules

    targets = ["hello!", "HELLO", "not-a-match"]
    base = {"hello"}
    expected = extract_token_strip_rules(
        targets, base, max_depth=2, min_stem_len=4, workers=1, chunk_size=2,
        backend="cpu",
    )
    actual = extract_token_strip_rules(
        targets, base, max_depth=2, min_stem_len=4, workers=1, chunk_size=2,
        backend="auto",
    )
    assert actual == expected


def test_gpu_native_device_read_uses_host_array_size_not_byte_count():
    """Keep the read-buffer call compatible with PyOpenCL 2024.x/older APIs."""
    import ast
    from pathlib import Path

    source_path = Path(__file__).parents[1] / "rulest" / "stage0_gpu_native.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (isinstance(func, ast.Attribute) and func.attr == "enqueue_copy"):
            calls.append(node)
    # The GPU-native output is copied device -> host. PyOpenCL determines the
    # byte count from the exactly-sized NumPy destination; byte_count is not
    # supported by this overload.
    output_reads = [
        call for call in calls
        if len(call.args) >= 3
        and isinstance(call.args[1], ast.Name)
        and call.args[1].id == "output"
        and isinstance(call.args[2], ast.Subscript)
        and isinstance(call.args[2].value, ast.Name)
        and call.args[2].value.id == "pending"
    ]
    assert len(output_reads) == 1
    assert all(keyword.arg != "byte_count" for keyword in output_reads[0].keywords)


def test_gpu_native_kernel_uses_compact_private_word_workspaces():
    from rulest.stage0_gpu_native import _STAGE0_NATIVE_KERNEL

    # Keep common word workspaces small to reduce register/private-memory
    # pressure on GPUs. Longer TARGETs are explicitly routed to CPU fallback.
    assert "#define MAX_WORD_LEN 64" in _STAGE0_NATIVE_KERNEL
    assert "shared_length > MAX_WORD_LEN" in _STAGE0_NATIVE_KERNEL
    assert "shared_fallback = 1U" in _STAGE0_NATIVE_KERNEL
    assert "ulong changed_mask" in _STAGE0_NATIVE_KERNEL
    assert "uchar changed[MAX_WORD_LEN]" not in _STAGE0_NATIVE_KERNEL
    assert "get_local_id(1)" in _STAGE0_NATIVE_KERNEL
    assert "candidate += lanes" in _STAGE0_NATIVE_KERNEL


def test_gpu_native_batch_readbacks_are_queued_nonblocking():
    import ast
    from pathlib import Path

    source_path = Path(__file__).parents[1] / "rulest" / "stage0_gpu_native.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    async_reads = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "enqueue_copy":
            if any(k.arg == "is_blocking" and isinstance(k.value, ast.Constant)
                   and k.value.value is False for k in node.keywords):
                async_reads.append(node)
    # Cursor, overflow, fallback bitmap and compact output can be scheduled
    # without serializing the host on every individual readback.
    assert len(async_reads) >= 4


def test_gpu_native_build_suppresses_only_pyopencl_compiler_warning():
    import ast
    from pathlib import Path

    source_path = Path(__file__).parents[1] / "rulest" / "stage0_gpu_native.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert any(
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "catch_warnings"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "warnings"
        for node in calls
    )
    assert any(
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "simplefilter"
        and len(node.args) >= 1
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "ignore"
        and any(
            keyword.arg == "category"
            and isinstance(keyword.value, ast.Call)
            and isinstance(keyword.value.func, ast.Name)
            and keyword.value.func.id == "getattr"
            for keyword in node.keywords
        )
        for node in calls
    )
    source = source_path.read_text(encoding="utf-8")
    assert 'getattr(cl, "CompilerWarning", UserWarning)' in source
    # The driver may print its own compiler banner (e.g. "1 warning generated.")
    # outside Python's warnings module. -w suppresses compiler warnings while
    # genuine OpenCL build failures continue to raise from Program.build().
    options_start = source.index('options = [', source.index('class Stage0GPUNative'))
    options_end = source.index(']', options_start)
    assert '"-w"' in source[options_start:options_end]


def test_gpu_native_is_the_default_stage0_backend():
    import ast
    import inspect
    from pathlib import Path

    root = Path(__file__).parents[1]
    cli_tree = ast.parse((root / "rulest" / "cli.py").read_text(encoding="utf-8"))
    backend_args = [
        node for node in ast.walk(cli_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "--token-strip-backend"
    ]
    assert len(backend_args) == 1
    default_kw = next(keyword for keyword in backend_args[0].keywords if keyword.arg == "default")
    assert isinstance(default_kw.value, ast.Constant) and default_kw.value.value == "gpu"

    from rulest.extractor import GPUExtractor
    from rulest.token_strip import extract_token_strip_rules
    assert inspect.signature(GPUExtractor.__init__).parameters["token_strip_backend"].default == "gpu"
    assert inspect.signature(extract_token_strip_rules).parameters["backend"].default == "gpu"

    assert (root / "VERSION").read_text(encoding="utf-8").strip() == "2.9.1"
    docs_index = (root / "docs" / "index.html").read_text(encoding="utf-8")
    assert "RULEOPS <small>2.9.1</small>" in docs_index

    app_js = (root / "web" / "app.js").read_text(encoding="utf-8")
    assert "token_strip_backend: 'gpu'" in app_js
    web_index = (root / "web" / "index.html").read_text(encoding="utf-8")
    assert '<option value="gpu" selected>GPU-native (default)</option>' in web_index


def test_stage0_profile_writes_report_path_and_phase_totals(tmp_path):
    import json
    from rulest.stage0_gpu_native import _stage0_profile_summary

    destination = tmp_path / "s0-profile.json"
    report = _stage0_profile_summary(
        [{
            "words": 100,
            "h2d_word_ms": 1.5,
            "h2d_offsets_ms": 0.2,
            "h2d_ms": 1.7,
            "kernel_ms": 4.0,
            "cursor_readback_ms": 0.1,
            "overflow_readback_ms": 0.1,
            "fallback_readback_ms": 0.3,
            "control_readback_ms": 0.3,
            "output_readback_ms": 0.8,
            "cpu_record_consume_ms": 2.0,
            "submit_wall_ms": 2.4,
            "host_prepare_ms": 0.4,
        }],
        target_words=100,
        processed_words=100,
        total_wall_ms=10.0,
        record_count=5,
        fallback_count=0,
        device=None,
        profile_path=str(destination),
    )

    saved = json.loads(destination.read_text(encoding="utf-8"))
    assert saved["schema"] == "ruleops.stage0-profile.v1"
    assert saved["report_path"] == str(destination)
    assert saved["summary"]["effective_words_per_second"] == 10000.0
    assert saved["summary"]["phase_totals_ms"]["cursor_readback_ms"] == 0.1
    assert saved["summary"]["phase_totals_ms"]["output_readback_ms"] == 0.8
    assert report["summary"]["kernel_ms_p50"] == 4.0


def test_stage0_cli_exposes_gpu_local_size_and_detailed_profile_options():
    import ast
    from pathlib import Path

    root = Path(__file__).parents[1]
    tree = ast.parse((root / "rulest" / "cli.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument" and node.args
                and isinstance(node.args[0], ast.Constant)):
            continue
        names.add(node.args[0].value)
    assert "--token-strip-local-size" in names
    assert "--stage0-profile" in names
    assert "--stage0-profile-path" in names
    assert "--topn-workers" in names


def test_gpu_native_record_handler_keeps_unprofiled_path_fast_and_profiled_path_detailed(monkeypatch):
    from rulest import stage0_gpu_native, token_strip

    calls = []

    class FakeDevice:
        local_size = 32

    def fake_run_stage0(target_words, membership, **kwargs):
        calls.append(kwargs)
        kwargs["record_handler"](0, 0, b"base", b":")
        kwargs["progress_handler"](1, 0)

    monkeypatch.setattr(stage0_gpu_native, "run_stage0_gpu_native", fake_run_stage0)

    common = dict(
        max_depth=2, min_stem_len=1, max_prefix_len=0, max_suffix_len=0,
        max_leet_ambiguity=0, gpu_batch_size=32768, workers=0, chunk_size=512,
        max_rules=0, return_set=True, on_rule=None, local_size=32,
    )
    unprofiled = token_strip._extract_token_strip_rules_gpu_native(
        ["base"], object(), FakeDevice(), profile_path=None, **common,
    )
    assert ":" in unprofiled
    assert calls[-1]["host_profile"] is None

    profiled = token_strip._extract_token_strip_rules_gpu_native(
        ["base"], object(), FakeDevice(), profile_path="auto", **common,
    )
    assert ":" in profiled
    stats = calls[-1]["host_profile"]
    assert stats["gpu_records_seen"] == 1
    assert stats["gpu_records_semantically_valid"] == 1
    assert stats["gpu_records_unique_accepted"] == 1
    assert stats["gpu_record_apply_chain_ms"] >= 0.0


def test_gpu_native_verifies_candidates_and_exactly_deduplicates_rule_bytes():
    from rulest.stage0_gpu_native import Stage0GPUNative, _STAGE0_NATIVE_KERNEL

    assert "stage0_chain_matches" in _STAGE0_NATIVE_KERNEL
    assert "if (!stage0_chain_matches(stem, stem_len, chain, chain_len, expected, expected_len))" in _STAGE0_NATIVE_KERNEL
    assert "dedup_arena" in _STAGE0_NATIVE_KERNEL
    assert "dedup_arena[arena_offset + 1U + i] != chain[i]" in _STAGE0_NATIVE_KERNEL
    assert "dedup_hash_hi" not in _STAGE0_NATIVE_KERNEL
    assert "dedup_hash_aux" not in _STAGE0_NATIVE_KERNEL
    assert "stats[8]" in _STAGE0_NATIVE_KERNEL  # detailed hot-path atomics are opt-in
    assert Stage0GPUNative.DEFAULT_DEDUP_ARENA_BYTES == 128 * 1024 * 1024
    assert Stage0GPUNative.MAX_DEDUP_VRAM_BYTES <= 144 * 1024 * 1024
    assert (Stage0GPUNative.DEFAULT_DEDUP_SLOTS * 4
            + Stage0GPUNative.DEFAULT_DEDUP_ARENA_BYTES + 8
            <= Stage0GPUNative.MAX_DEDUP_VRAM_BYTES + 8)


def test_gpu_native_delete_edge_verification_uses_same_trimmed_target_as_cpu():
    from rulest.common import py_apply_chain
    from pathlib import Path

    # The delete-edge modes deliberately search TARGET[1:] / TARGET[:-1],
    # while the emitted chain retains the '[' / ']' operator.
    left_target = "Xexample"
    right_target = "exampleX"
    assert py_apply_chain("[", left_target) == left_target[1:]
    assert py_apply_chain("]", right_target) == right_target[:-1]

    source = (Path(__file__).parents[1] / "rulest" / "token_strip.py").read_text(encoding="utf-8")
    assert "target = target[1:]" in source
    assert "target = target[:-1]" in source


def test_gpu_native_profile_atomics_are_disabled_without_profile_mode():
    from rulest.stage0_gpu_native import Stage0GPUNative, _STAGE0_NATIVE_KERNEL

    assert Stage0GPUNative.DEDUP_STATS_COUNT == 9
    assert "inline void stage0_stat_inc" in _STAGE0_NATIVE_KERNEL
    assert "if (stats[8]) atomic_inc(&stats[index]);" in _STAGE0_NATIVE_KERNEL
    assert "stats_host[8] = 1 if self.profiling else 0" in Path(__file__).parents[1].joinpath(
        "rulest", "stage0_gpu_native.py"
    ).read_text(encoding="utf-8")
