import os
import sys
from multiprocessing.shared_memory import SharedMemory

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rulest.token_strip as token_strip
from rulest import worker_state


def test_gpu_filter_kernel_is_opencl_12_syntax_source():
    from rulest.stage0_gpu import _STAGE0_PREFILTER_KERNEL

    assert "__kernel void stage0_prefilter" in _STAGE0_PREFILTER_KERNEL
    assert "atomic_or(&hit_bits" in _STAGE0_PREFILTER_KERNEL
    assert "decoded_candidate_contains" in _STAGE0_PREFILTER_KERNEL
    assert "membership_mode == 1U && c >= 0x80" in _STAGE0_PREFILTER_KERNEL


def test_prefilter_bitmap_skips_negative_targets_without_changing_rules(monkeypatch):
    words = ["hello!", "not-a-match", "HELLO"]
    packed = token_strip.PackedWordBuffer(words)
    flags_shm = SharedMemory(create=True, size=4)
    flags = flags_shm.buf.cast("I")
    # Mark only targets 0 and 2 as possible; target 1 is safely filtered.
    flags[0] = (1 << 0) | (1 << 2)

    token_strip._P0_WORD_BUFFER = packed
    token_strip._P0_WORKER_CONFIG = (2, 4, 3, 4, 4, "utf-8")
    token_strip._P0_PREFILTER_SHM = flags_shm
    token_strip._P0_PREFILTER_FLAGS = flags
    worker_state.p0_worker_base_set = {"hello"}
    monkeypatch.setattr(token_strip._kb, "poll", lambda: False)
    try:
        start, stop, payload = token_strip._process_range_p0((0, 3))
        actual = set(token_strip._iter_offset_rule_payload(payload))
        expected = set(token_strip._process_one_word_p0("hello!", {"hello"}, 2, 4, 3, 4, 4))
        expected.update(token_strip._process_one_word_p0("HELLO", {"hello"}, 2, 4, 3, 4, 4))
        assert (start, stop) == (0, 3)
        assert actual == expected
    finally:
        token_strip._worker_close_p0()
        packed.close()
        flags.release()
        # _worker_close_p0 closes the attached handle; this is the owner handle.
        try:
            flags_shm.close()
        except BufferError:
            pass
        try:
            flags_shm.unlink()
        except FileNotFoundError:
            pass


def test_auto_backend_falls_back_to_cpu_when_opencl_is_unavailable(monkeypatch):
    targets = ["Hello", "hello", "HELLO"]
    base = {"hello"}
    result_cpu = token_strip.extract_token_strip_rules(
        targets, base, max_depth=2, min_stem_len=4, workers=1, chunk_size=2,
        backend="cpu",
    )
    result_auto = token_strip.extract_token_strip_rules(
        targets, base, max_depth=2, min_stem_len=4, workers=1, chunk_size=2,
        backend="auto",
    )
    assert result_auto == result_cpu
