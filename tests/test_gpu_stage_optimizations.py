from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np


def test_chain_count_only_streams_bounded_slices_and_preserves_duplicate_keys():
    from rulest.gpu_engine import GPUEngine

    engine = GPUEngine.__new__(GPUEngine)
    engine.params = {"CHAINS_PER_BATCH": 8, "WORD_SUB_BATCH": 2}
    engine.context = object()
    engine.queue = object()
    engine.kernel_chain_count = object()
    engine._base_words_precomputed = None
    engine.set_base_words = lambda _words: setattr(
        engine, "_base_words_precomputed",
        (np.zeros(3, dtype=np.uint8), np.arange(3, dtype=np.int32), np.ones(3, dtype=np.int32)),
    )
    engine._ensure_base_word_device_buffers = lambda: False
    engine._compute_chain_seqs = lambda chains: ([], [2] * len(chains))
    engine.get_word_batch_data = lambda start, end: {"num_words": end - start}
    calls = []

    def count_kernel(batch, chains, precomputed, _profile=None):
        calls.append((tuple(chains), batch["num_words"], precomputed))
        return {chain: batch["num_words"] for chain in chains}

    engine._run_chain_count_kernel = count_kernel

    result = engine._run_chains_count_only(
        ["one", "two", "three"],
        ["r1 r2", "r1   r2"],
        _silent=True,
    )

    assert result == Counter({"r1 r2": 6})
    assert len(calls) == 2  # two BASE slices, one unique canonical chain
    assert [call[1] for call in calls] == [2, 1]


def test_chain_count_only_uses_resident_sweep_when_available():
    from rulest.gpu_engine import GPUEngine

    engine = GPUEngine.__new__(GPUEngine)
    engine.params = {"CHAINS_PER_BATCH": 2, "WORD_SUB_BATCH": 1}
    engine.context = object()
    engine.queue = object()
    engine.kernel_chain_count = object()
    engine._base_words_precomputed = None
    engine.set_base_words = lambda _words: setattr(
        engine, "_base_words_precomputed",
        (np.zeros(4, dtype=np.uint8), np.arange(4, dtype=np.int32), np.ones(4, dtype=np.int32)),
    )
    engine._ensure_base_word_device_buffers = lambda: True
    engine._compute_chain_seqs = lambda chains: ([], [1] * len(chains))
    sweeps = []

    def resident_sweep(chains, precomputed, _profile=None):
        sweeps.append(tuple(chains))
        return {chain: 4 for chain in chains}

    engine._run_chain_count_sweep = resident_sweep
    engine._run_chain_count_kernel = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("bounded upload path should not run when BASE is resident")
    )

    result = engine._run_chains_count_only(
        ["a", "b", "c", "d"], ["r1", "r2", "r3"], _silent=True,
    )

    assert result == Counter({"r1": 4, "r2": 4, "r3": 4})
    assert sweeps == [("r1", "r2"), ("r3",)]


def test_single_rule_sweep_reuses_resident_base_buffers_and_word_offsets(monkeypatch):
    from rulest.gpu_engine import GPUEngine, HashcatRuleValidator

    monkeypatch.setattr(
        HashcatRuleValidator, "validate_rules_for_gpu",
        staticmethod(lambda rules: list(rules)),
    )

    engine = GPUEngine.__new__(GPUEngine)
    engine.params = {
        "WORDS_PER_BATCH": 2,
        "SINGLE_RULES_PER_BATCH": 256,
        "SINGLE_MAX_WORK_ITEMS": 262_144,
    }
    engine.bloom_buf = None
    engine.program = object()
    engine.queue = object()
    engine.context = object()
    engine._base_words_precomputed = None
    engine._base_word_device_buffers = ("device_words", "device_offsets", "device_lengths")
    engine._base_word_device_cache_key = None
    engine._rules_version = 0
    engine.gpu_rules = []
    engine.rule_index = {}
    engine._consecutive_errors = 0
    engine._MAX_CONSECUTIVE_ERRORS = 3
    engine.upload_bloom_filter = lambda _bloom: None
    engine.compile_kernel = lambda: True
    engine.set_base_words = lambda _words: setattr(
        engine, "_base_words_precomputed",
        (np.zeros(3, dtype=np.uint8), np.arange(3, dtype=np.int32), np.ones(3, dtype=np.int32)),
    )
    engine._ensure_base_word_device_buffers = lambda: True

    launches = []

    def fake_single(batch, _profile=None, _base_buffers=None, _word_start=0):
        launches.append((batch["num_words"], _base_buffers, _word_start))
        return Counter({"l": 1})

    engine._run_single_kernel = fake_single

    result = engine.process_all_words_single_rule(
        ["a", "b", "c"], ["l"], object(), _silent=True,
    )

    assert result == Counter({"l": 2})
    assert launches == [
        (2, ("device_words", "device_offsets", "device_lengths"), 0),
        (1, ("device_words", "device_offsets", "device_lengths"), 2),
    ]


def test_single_rule_kernel_accepts_word_start_and_chain_stages_route_to_count_only():
    root = Path(__file__).resolve().parents[1]
    kernel_source = (root / "rulest" / "kernel_source.py").read_text(encoding="utf-8")
    gpu_engine = (root / "rulest" / "gpu_engine.py").read_text(encoding="utf-8")

    assert "const int word_start, const int nw, const int nr" in kernel_source
    single_kernel = kernel_source[kernel_source.index("__kernel void find_single_rules_gpu("):kernel_source.index("// Dedicated Stage-S A-string path.")]
    assert "int wi = word_start + (int)get_global_id(0);" in single_kernel
    assert "int ri = (int)get_global_id(1);" in single_kernel
    assert "(global_x, global_y), (self.local_work_size, 1)" in gpu_engine
    assert "def _run_chains_count_only(" in gpu_engine
    assert "counter = self._run_chains_count_only(base_words, multi" in gpu_engine
    assert "counter = self._run_chains_count_only(base_words, chains" in gpu_engine


def test_count_only_kernel_has_no_per_hit_text_output_buffer():
    root = Path(__file__).resolve().parents[1]
    source = (root / "rulest" / "kernel_source.py").read_text(encoding="utf-8")
    start = source.index("__kernel void count_rule_chains_gpu(")
    end = source.index("__kernel void build_bloom_filter_gpu(", start)
    count_kernel = source[start:end]

    assert "__global volatile int *counts" in count_kernel
    assert "__local int *partial_hits" not in count_kernel
    assert "atomic_inc(counts + ci)" in count_kernel
    assert "barrier(CLK_LOCAL_MEM_FENCE)" not in count_kernel
    assert "char cb[MAX_CHAIN_STRING_LEN]" not in count_kernel
    assert "foundw" not in count_kernel


def test_remote_gpu_proxy_exposes_count_only_chain_sweep():
    from rulest.gpu_worker import ProcessEngineProxy

    proxy = ProcessEngineProxy.__new__(ProcessEngineProxy)
    calls = []
    expected = Counter({"u c": 7})
    proxy._call = lambda *args, **kwargs: calls.append((args, kwargs)) or expected

    result = proxy._run_chains_count_only(
        ["base"], ["u c"], "  STAGE 2 ", False, _position=1, _label="GPU1",
    )

    assert result == expected
    assert calls == [(
        ("_run_chains_count_only", ["base"], ["u c"], "  STAGE 2 ", False),
        {"_position": 1, "_label": "GPU1"},
    )]


def test_hot_gpu_kernels_use_in_place_buffers_and_2d_indexing():
    root = Path(__file__).resolve().parents[1]
    source = (root / "rulest" / "kernel_source.py").read_text(encoding="utf-8")
    engine = (root / "rulest" / "gpu_engine.py").read_text(encoding="utf-8")

    count_start = source.index("__kernel void count_rule_chains_gpu(")
    count_end = source.index("__kernel void build_bloom_filter_gpu(", count_start)
    count_kernel = source[count_start:count_end]
    assert "get_global_id(0)" in count_kernel
    assert "get_global_id(1)" in count_kernel
    assert "gid / nc" not in count_kernel
    assert "gid % nc" not in count_kernel
    assert "unsigned char cur[MAX_OUTPUT_LEN];" in count_kernel
    assert "apply(rs + ro[ri], rlen, cur, cl_, cur, &nl);" in count_kernel
    assert "rr[MAX_RULE_LEN]" not in count_kernel
    assert "int wi = word_start + (int)get_global_id(0);" in count_kernel
    assert "int ci = (int)get_global_id(1);" in count_kernel
    assert "tmp[MAX_OUTPUT_LEN]" not in count_kernel
    assert "if (stride == 1) break;" not in count_kernel
    chain_count_start = engine.index("def _run_chain_count_sweep(")
    chain_count_end = engine.index("def _run_chain_count_kernel(", chain_count_start)
    chain_count_host = engine[chain_count_start:chain_count_end]
    chain_verify_end = engine.find("\n    def ", chain_count_end + 5)
    if chain_verify_end < 0:
        chain_verify_end = len(engine)
    chain_verify_host = engine[chain_count_end:chain_verify_end]
    assert "cl.LocalMemory" not in chain_count_host
    assert "cl.LocalMemory" not in chain_verify_host

    single_start = source.index("__kernel void find_single_rules_gpu(")
    single_end = source.index("__kernel void find_rule_chains_gpu(", single_start)
    single_kernel = source[single_start:single_end]
    assert "apply(rs + ro[ri], rlen, ow, wl, ow, &ol);" in single_kernel
    assert "rr[MAX_RULE_LEN]" not in single_kernel
    assert "iw[MAX_WORD_LEN]" not in single_kernel

    assert "uchar payload[MAX_RULE_LEN]" not in source
    assert "int apply(__global const unsigned char *rs, int rl," in source
    assert "if (out != in) for (int i = 0; i < il; i++) out[i] = in[i];" in source
    assert "int src = 3, dst = insert_pos;" in source
    assert "global_y = nr" in engine
    assert "word_local = (int)(gid % (size_t)nw);" in source
    assert "global_size = ((total + self.local_work_size - 1)" in engine

    a_start = source.index("__kernel void find_a_string_rules_gpu(")
    a_end = source.index("__kernel void find_rule_chains_gpu(", a_start)
    a_kernel = source[a_start:a_end]
    assert "__local uint *partial_hits" not in a_kernel
    assert "int wi = word_start + (int)get_global_id(0);" in a_kernel
    assert "int ri = (int)get_global_id(1);" in a_kernel
    assert "atomic_inc(hit_counts + ri)" in a_kernel
    assert "atomic_add(hit_counts + ri, partial_hits[0])" not in a_kernel
    assert "uchar output[MAX_OUTPUT_LEN]" not in a_kernel
    assert "bloom_a_string(" in a_kernel
    assert "if (stride == 1) break;" not in a_kernel
    a_runner_start = engine.index("def _run_a_string_kernel(")
    a_runner_end = engine.find("\n    def ", a_runner_start + 5)
    if a_runner_end < 0:
        a_runner_end = len(engine)
    a_runner = engine[a_runner_start:a_runner_end]
    assert "cl.LocalMemory" not in a_runner
    assert "global_x = ((n_words + self.local_work_size - 1)" in engine
    assert "global_y = chain_count" in engine


def test_single_rule_kernel_profiling_counts_current_tile_without_reset(monkeypatch):
    """Profiling must not turn a completed Stage-1 batch into a kernel error."""
    from types import SimpleNamespace

    from rulest import gpu_engine as gpu_engine_module
    from rulest.gpu_engine import GPUEngine
    from rulest.profiling import GpuPhaseProfile

    class FakeBuffer:
        def __init__(self, *_args, **_kwargs):
            self.released = False

        def release(self):
            self.released = True

    class FakeEvent:
        def wait(self):
            return None

    class FakeKernel:
        def set_args(self, *_args):
            return None

    def enqueue_copy(_queue, dest, _src):
        if isinstance(dest, np.ndarray) and dest.size == 2:
            dest[:] = np.array([3, 5], dtype=dest.dtype)
        return FakeEvent()

    fake_cl = SimpleNamespace(
        mem_flags=SimpleNamespace(READ_ONLY=1, READ_WRITE=2, COPY_HOST_PTR=4),
        Buffer=FakeBuffer,
        enqueue_copy=enqueue_copy,
        enqueue_nd_range_kernel=lambda *_args, **_kwargs: FakeEvent(),
    )
    monkeypatch.setattr(gpu_engine_module, "cl", fake_cl)

    engine = GPUEngine.__new__(GPUEngine)
    engine.context = object()
    engine.queue = object()
    engine.bloom_buf = object()
    engine.kernel_single = FakeKernel()
    engine.local_work_size = 128
    engine._rules_version = 0
    engine.gpu_rules = ["r1", "r2"]
    engine._get_rules_buffers = lambda _flags: (object(), object(), object())
    engine._safe_queue_finish = lambda: True
    reset_calls = []
    engine._reset_gpu = lambda exc: reset_calls.append(exc) or True

    profile = GpuPhaseProfile()
    result = engine._run_single_kernel(
        {"num_words": 7, "num_rules": 2},
        _profile=profile,
        _base_buffers=(object(), object(), object()),
        _word_start=11,
    )

    assert result == Counter({"r1": 3, "r2": 5})
    assert profile.calls == 1
    assert profile.items == 14  # 7 BASE words × 2 rules in this tile
    assert reset_calls == []
