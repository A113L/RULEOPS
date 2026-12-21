from __future__ import annotations

import sys

from rulest import rulestripper
from rulest.rulestripper_gpu import _records_to_rules
from rulest.stage0_gpu_native import _RULESTRIPPER_NATIVE_KERNEL, _STAGE0_NATIVE_KERNEL
from utilities.hashcat_rule_validation import parse_hashcat_rule
from utilities.hashcat_rule_validation import validate_parsed_rule_for_gpu
from rulest.rulestripper import py_apply_chain


def _record(chain: bytes, *, stem: bytes = b"") -> bytes:
    header = bytearray(10)
    header[0:4] = (0).to_bytes(4, "little")
    header[4] = 0
    header[5:7] = len(stem).to_bytes(2, "little")
    header[7:9] = len(chain).to_bytes(2, "little")
    return bytes(header) + stem + chain


def test_gpu_rulestripper_compiles_all_extended_families_into_opencl_kernels():
    assert "__kernel void rulestripper_target_build" in _RULESTRIPPER_NATIVE_KERNEL
    assert "__kernel void rulestripper_forward_generate" in _RULESTRIPPER_NATIVE_KERNEL
    # The bytecode interpreter lives in the shared Stage-0 source; the
    # Rulestripper module adds its forward generator and TARGET index kernels.
    for opcode in ("@", "p", "e", "x", "O", "z", "Z", "q", "k", "K", "*", "+", "-", "L", "R"):
        assert f"op == '{opcode}'" in _STAGE0_NATIVE_KERNEL


def test_gpu_two_insertions_use_the_post_first_insert_position():
    # Removing indices 1 and 3 from "abcde" gives BASE "ace".
    # Restoring index 1 moves the still-missing original index 3 to index 3.
    chain = "i1b i3d"
    parsed = parse_hashcat_rule(chain)
    assert validate_parsed_rule_for_gpu(parsed)
    assert py_apply_chain(chain, "ace") == "abcde"
    # The OpenCL emitter must use b, not b+1, for its second insertion.
    assert "append_token(chain,&clen,'i',(uchar)('0'+b),second_insert,3);" in _STAGE0_NATIVE_KERNEL


def test_gpu_rule_record_decode_round_trips_raw_hashcat_argument_bytes():
    raw_chain = b"i0\xc3"
    decoded = _records_to_rules(_record(raw_chain))
    assert len(decoded) == 1
    assert decoded[0].encode("utf-8", errors="surrogateescape") == raw_chain


def test_rulestripper_cli_dispatches_to_gpu_backend_without_cpu_fallback(tmp_path, monkeypatch):
    base = tmp_path / "base.txt"
    target = tmp_path / "target.txt"
    output = tmp_path / "rules.rule"
    base.write_text("example\n", encoding="utf-8")
    target.write_text("example1\n", encoding="utf-8")
    calls = {}

    def fake_gpu_extract(target_words, base_words, **kwargs):
        calls.update(kwargs)
        assert len(target_words) == 1
        assert len(base_words) == 1
        return ["$1"]

    from rulest import rulestripper_gpu
    monkeypatch.setattr(rulestripper_gpu, "extract_stripper_rules_gpu", fake_gpu_extract)
    monkeypatch.setattr(sys, "argv", [
        "rulestripper", str(base), str(target), "--output", str(output),
        "--gpu-batch", "128", "--no-toggle-seeds",
    ])

    rulestripper.main()

    assert calls["batch_size"] == 128
    assert calls["enable_new_modes"] is True
    content = output.read_text(encoding="utf-8")
    assert "# Backend        : GPU-native OpenCL" in content
    assert "$1" in content


def test_rulestripper_forward_readback_uses_pyopencl_hostbuf_sized_api():
    import numpy as np
    from rulest.rulestripper_gpu import RuleStripperGPU

    class FakeCL:
        def enqueue_copy(self, queue, hostbuf, device_buffer, *, is_blocking):
            assert queue == "queue"
            assert is_blocking is True
            # Mimic the RULEOPS PyOpenCL signature: byte_count is unsupported.
            hostbuf[:] = device_buffer[:hostbuf.size]

    device = RuleStripperGPU.__new__(RuleStripperGPU)
    device.cl = FakeCL()
    device.queue = "queue"
    result = device._read_output_prefix(np.arange(16, dtype=np.uint8), 7)
    assert result.tolist() == list(range(7))


def test_packed_word_buffer_unlinks_both_segments_when_a_view_is_exported():
    from multiprocessing.shared_memory import SharedMemory
    from rulest.token_strip import PackedWordBuffer

    packed = PackedWordBuffer(["alpha", "beta"])
    data_name = packed.data_name
    offsets_name = packed.offsets_name
    exported = packed.data_shm.buf[:]
    try:
        # An outstanding view can make mmap.close() raise BufferError.  That
        # must not stop either shared-memory name from being unlinked.
        packed.close()
        for name in (data_name, offsets_name):
            try:
                probe = SharedMemory(name=name, create=False)
            except FileNotFoundError:
                pass
            else:
                probe.close()
                raise AssertionError(f"shared-memory segment {name} was not unlinked")
    finally:
        exported.release()
        # Retry the underlying mmap close after the outstanding view is gone.
        for shared in (packed.data_shm, packed.offsets_shm):
            try:
                shared.close()
            except Exception:
                pass
