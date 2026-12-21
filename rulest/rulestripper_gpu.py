"""Fully GPU-native standalone Rulestripper backend.

Input wordlists remain in their packed shared-memory UTF-8 arenas.  A compact
byte-FNV BASE membership table is uploaded once; TARGET bytes and their
64-bit offsets are uploaded once and indexed on the OpenCL device.  Candidate
generation, exact target verification and cross-batch rule deduplication are
performed by OpenCL kernels.  The host only schedules bounded batches and
serializes the already verified rule records.
"""
from __future__ import annotations

from array import array
import math
import time
from typing import Iterable

import numpy as np
from tqdm import tqdm

from .stage0_gpu_native import Stage0GPUNative


_FNV_OFFSET = 1469598103934665603
_FNV_PRIME = 1099511628211
_HASH_MASK = (1 << 63) - 1


class PackedByteHashSet:
    """Compact open-addressed FNV-63 table built directly from PackedWordBuffer."""

    __slots__ = ("table", "mask", "capacity", "size", "shared_name")

    def __init__(self, words, *, load_factor: float = 0.70):
        count = len(words)
        load_factor = min(0.85, max(0.50, float(load_factor)))
        capacity = 16
        required = max(1, int(math.ceil(count / load_factor)))
        while capacity < required:
            capacity <<= 1
        self.capacity = capacity
        self.mask = capacity - 1
        self.size = 0
        self.shared_name = None
        self.table = array("Q", [0]) * capacity

        offsets = words._offsets
        data = words.data_shm.buf
        table = self.table
        mask = self.mask
        for index in range(count):
            start = int(offsets[index])
            stop = int(offsets[index + 1])
            if stop <= start:
                continue
            h = _FNV_OFFSET
            for pos in range(start, stop):
                h ^= data[pos]
                h = (h * _FNV_PRIME) & _HASH_MASK
            wanted = h + 1
            slot = h & mask
            while True:
                value = table[slot]
                if value == 0:
                    table[slot] = wanted
                    self.size += 1
                    break
                if value == wanted:
                    break
                slot = (slot + 1) & mask


class RuleStripperGPU(Stage0GPUNative):
    """Standalone Rulestripper device context and persistent target index."""

    MAX_WORD_LEN = 256
    DEFAULT_TARGET_LOAD = 0.65
    DEFAULT_OUTPUT_BYTES = 64 * 1024 * 1024
    MAX_OUTPUT_BYTES = 256 * 1024 * 1024

    def __init__(self, device_spec=None, *, local_size=32):
        super().__init__(
            device_spec,
            profiling=True,
            local_size=local_size,
            max_word_len=self.MAX_WORD_LEN,
            allow_non_ascii=True,
            extended_rulestripper=True,
        )
        self.target_count = 0
        self.target_mask = 0
        self.target_bytes_length = 0
        self.target_index_build_ms = 0.0

    @staticmethod
    def _validate_word_lengths(words, label: str, max_bytes: int = 256) -> None:
        """Check packed row lengths with bounded NumPy slices, not Python objects."""
        count = len(words)
        offsets = np.frombuffer(words._offsets, dtype=np.uint64, count=count + 1)
        # A million uint64 differences require only an 8 MiB temporary array.
        # This is input preflight (not candidate extraction); it avoids the old
        # per-row Python loop and does not expand the wordlist into Python strings.
        chunk_rows = 1 << 20
        for start in range(0, count, chunk_rows):
            stop = min(count, start + chunk_rows)
            lengths = offsets[start + 1:stop + 1] - offsets[start:stop]
            too_long = np.flatnonzero(lengths > int(max_bytes))
            if too_long.size:
                index = start + int(too_long[0])
                length = int(lengths[int(too_long[0])])
                raise ValueError(
                    f"{label} word #{index + 1:,} is {length} bytes; GPU Rulestripper "
                    f"supports at most {max_bytes} bytes per word. No CPU fallback is used."
                )

    def build_target_index(self, target_words) -> None:
        """Upload TARGET's packed arena and build a collision-checked GPU hash map."""
        cl = self.cl
        mf = cl.mem_flags
        count = len(target_words)
        byte_length = int(target_words.byte_length)
        offsets_view = np.frombuffer(
            target_words._offsets, dtype=np.uint64, count=count + 1,
        )
        offset_bytes = int(offsets_view.nbytes)
        if count <= 0:
            raise ValueError("TARGET wordlist is empty")
        if count > 0x7FFFFFFF:
            raise ValueError("TARGET contains too many entries for the GPU index")

        capacity = 16
        required = int(math.ceil(count / self.DEFAULT_TARGET_LOAD))
        while capacity < required:
            capacity <<= 1
        mask = capacity - 1
        hashes_bytes = capacity * 8
        ids_bytes = capacity * 4
        resident_bytes = byte_length + offset_bytes + hashes_bytes + ids_bytes
        if any(size > self.max_alloc for size in (byte_length, offset_bytes, hashes_bytes, ids_bytes)):
            raise MemoryError("TARGET GPU index exceeds the device's maximum single-allocation size")
        # Reserve room for BASE, exact rule deduplication and bounded output buffers.
        if resident_bytes > int(self.global_mem * 0.58):
            raise MemoryError(
                f"TARGET GPU index needs {resident_bytes / 2**30:.2f} GiB; "
                "this exceeds the conservative 58% VRAM reservation."
            )

        self.queue.finish()
        for obj in self._target_buffers.values():
            try:
                obj.release()
            except Exception:
                pass
        self._target_buffers.clear()

        # Use a direct SharedMemory slice and drop every host-side exported
        # view immediately after COPY_HOST_PTR.  Keeping a NumPy/memoryview
        # alive here can prevent SharedMemory.close() after a later GPU error.
        data_view = target_words.data_shm.buf[:byte_length]
        try:
            target_data = cl.Buffer(
                self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=data_view,
            )
        finally:
            data_view.release()
            del data_view
        try:
            target_offsets = cl.Buffer(
                self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=offsets_view,
            )
        finally:
            del offsets_view
        target_hashes = cl.Buffer(self.context, mf.READ_WRITE, size=hashes_bytes)
        target_ids = cl.Buffer(self.context, mf.READ_WRITE, size=ids_bytes)
        zero64 = np.uint64(0)
        zero32 = np.uint32(0)
        cl.enqueue_fill_buffer(self.queue, target_hashes, zero64, 0, hashes_bytes)
        cl.enqueue_fill_buffer(self.queue, target_ids, zero32, 0, ids_bytes)

        kernel = self.target_build_kernel
        kernel.set_args(
            target_data, target_offsets, np.uint32(count), target_hashes,
            target_ids, np.uint32(mask),
        )
        local = max(1, min(128, self.local_size * 4))
        global_size = ((count + local - 1) // local) * local
        started = time.perf_counter()
        event = cl.enqueue_nd_range_kernel(
            self.queue, kernel, (global_size,), (local,),
        )
        event.wait()
        self.target_index_build_ms = (time.perf_counter() - started) * 1000.0

        self._target_buffers.update({
            "bytes": target_data,
            "offsets": target_offsets,
            "hashes": target_hashes,
            "ids": target_ids,
        })
        self.target_count = count
        self.target_mask = mask
        self.target_bytes_length = byte_length

    @staticmethod
    def _slice_word_batch(words, start: int, stop: int):
        data = words.data_shm.buf
        offsets = words._offsets
        byte_start = int(offsets[start])
        byte_stop = int(offsets[stop])
        host_bytes = memoryview(data)[byte_start:byte_stop]
        source_offsets = np.frombuffer(
            offsets, dtype=np.uint64, count=(stop - start) + 1, offset=start * 8,
        )
        local_offsets = np.empty(stop - start + 1, dtype=np.uint32)
        np.subtract(source_offsets, np.uint64(byte_start), out=local_offsets, casting="unsafe")
        if int(local_offsets[-1]) > 0xFFFFFFFF:
            host_bytes.release()
            raise OverflowError("GPU Rulestripper batch exceeds uint32 byte offsets")
        return host_bytes, local_offsets

    def _read_output_prefix(self, output_buf, used: int) -> np.ndarray:
        """Read only the used prefix using PyOpenCL's hostbuf-sized API."""
        used = int(used)
        if used < 0:
            raise ValueError("GPU output byte count cannot be negative")
        output = np.empty(used, dtype=np.uint8)
        if used:
            # PyOpenCL infers the read length from the destination host buffer.
            # The byte_count keyword is not accepted by all deployed versions.
            self.cl.enqueue_copy(self.queue, output, output_buf, is_blocking=True)
        return output

    def generate_forward_batch(
        self, base_words, start: int, stop: int, *, min_stem_len: int,
        max_depth: int, exclude_aggressive_truncation: bool,
        output_capacity: int | None = None,
    ) -> tuple[bytes, dict]:
        """Apply forward rule families to BASE and exact-query the GPU TARGET map."""
        if not self._target_buffers:
            raise RuntimeError("TARGET GPU index has not been built")
        batch_count = int(stop - start)
        if batch_count <= 0:
            return b"", {"words": 0, "used_output_bytes": 0}

        cl = self.cl
        mf = cl.mem_flags
        host_bytes, local_offsets = self._slice_word_batch(base_words, start, stop)
        capacity = int(output_capacity or self.DEFAULT_OUTPUT_BYTES)
        capacity = max(1024 * 1024, min(capacity, self.MAX_OUTPUT_BYTES, self.max_alloc))
        # Each BASE row is one work-item. The bounded output buffer is sized
        # generously; small BASE batches make pathological overflows unlikely.
        scratch_bytes = batch_count * self.MAX_WORD_LEN
        try:
            base_buf, _ = self._ensure_batch_buffer("rs_base_bytes", mf.READ_ONLY, max(1, len(host_bytes)))
            offsets_buf, _ = self._ensure_batch_buffer("rs_base_offsets", mf.READ_ONLY, local_offsets.nbytes)
            scratch_buf, _ = self._ensure_batch_buffer("rs_scratch", mf.READ_WRITE, scratch_bytes)
            cursor_buf, _ = self._ensure_batch_buffer("rs_cursor", mf.READ_WRITE, 4, round_allocation=False)
            overflow_buf, _ = self._ensure_batch_buffer("rs_overflow", mf.READ_WRITE, 4, round_allocation=False)
            output_buf, _ = self._ensure_batch_buffer("rs_output", mf.WRITE_ONLY, capacity, round_allocation=False)
            stats_host = np.zeros(self.DEDUP_STATS_COUNT, dtype=np.uint32)
            stats_host[8] = 1
            stats_buf, _ = self._ensure_batch_buffer("rs_stats", mf.READ_WRITE, stats_host.nbytes, round_allocation=False)

            uploads = [
                cl.enqueue_copy(self.queue, base_buf, host_bytes, is_blocking=False),
                cl.enqueue_copy(self.queue, offsets_buf, local_offsets, is_blocking=False),
                cl.enqueue_copy(self.queue, stats_buf, stats_host, is_blocking=False),
                cl.enqueue_fill_buffer(self.queue, cursor_buf, np.uint32(0), 0, 4),
                cl.enqueue_fill_buffer(self.queue, overflow_buf, np.uint32(0), 0, 4),
            ]
            kernel = self.forward_kernel
            kernel.set_args(
                base_buf, offsets_buf, np.uint32(batch_count), np.uint32(start),
                np.uint32(min_stem_len), np.uint32(max_depth),
                np.uint32(1 if exclude_aggressive_truncation else 0),
                self._target_buffers["hashes"], self._target_buffers["ids"],
                np.uint32(self.target_mask), self._target_buffers["bytes"],
                self._target_buffers["offsets"], scratch_buf, cursor_buf,
                overflow_buf, output_buf, np.uint32(capacity), self._dedup_tags_buf,
                self._dedup_arena_buf, np.uint32(self._dedup_arena_capacity),
                self._dedup_arena_cursor_buf, np.uint32(self._dedup_slots - 1),
                self._dedup_disabled_buf, stats_buf,
            )
            local = max(1, min(128, self.local_size * 4))
            global_size = ((batch_count + local - 1) // local) * local
            kernel_event = cl.enqueue_nd_range_kernel(
                self.queue, kernel, (global_size,), (local,), wait_for=uploads,
            )
            cursor = np.empty(1, dtype=np.uint32)
            overflow = np.empty(1, dtype=np.uint32)
            disabled = np.empty(1, dtype=np.uint32)
            stats_out = np.empty_like(stats_host)
            reads = [
                cl.enqueue_copy(self.queue, cursor, cursor_buf, is_blocking=False, wait_for=[kernel_event]),
                cl.enqueue_copy(self.queue, overflow, overflow_buf, is_blocking=False, wait_for=[kernel_event]),
                cl.enqueue_copy(self.queue, disabled, self._dedup_disabled_buf, is_blocking=False, wait_for=[kernel_event]),
                cl.enqueue_copy(self.queue, stats_out, stats_buf, is_blocking=False, wait_for=[kernel_event]),
            ]
            for event in reads:
                event.wait()
            used = int(cursor[0])
            if bool(overflow[0]) or used > capacity:
                raise BufferError(
                    f"GPU Rulestripper output batch overflowed ({used:,} > {capacity:,} bytes); "
                    "increase GPU batch capacity or reduce the BASE batch size."
                )
            if int(disabled[0]):
                raise RuntimeError(
                    "GPU exact rule deduplication exhausted its bounded VRAM arena; "
                    "aborting rather than falling back to CPU deduplication."
                )
            output = self._read_output_prefix(output_buf, used)
            return output.tobytes(), {
                "words": batch_count,
                "used_output_bytes": used,
                "kernel_ms": self._event_ms(kernel_event),
                "gpu_candidates_seen": int(stats_out[0]),
                "gpu_verified_candidates": int(stats_out[2]),
                "gpu_dedup_duplicates": int(stats_out[3]),
                "gpu_records_emitted": int(stats_out[4]),
            }
        finally:
            try:
                host_bytes.release()
            except Exception:
                pass


def _records_to_rules(payload: bytes) -> list[str]:
    rules: list[str] = []
    for _target_index, _mode, _stem, chain in Stage0GPUNative.iter_records(payload):
        # Rule arguments are byte-oriented. Surrogateescape preserves arbitrary
        # bytes exactly when the output file is written with UTF-8/surrogateescape.
        rules.append(bytes(chain).decode("utf-8", errors="surrogateescape"))
    return rules


def extract_stripper_rules_gpu(
    target_words,
    base_words,
    *,
    max_depth: int = 0,
    min_stem_len: int = 4,
    max_leet_ambiguity: int = 3,
    enable_new_modes: bool = True,
    exclude_aggressive_truncation: bool = True,
    batch_size: int = 1024,
    output_capacity: int = 128 * 1024 * 1024,
    device_spec=None,
    local_size: int = 32,
) -> list[str]:
    """Extract unique Rulestripper chains with GPU generation and verification only."""
    if not 1 <= int(min_stem_len) <= 256:
        raise ValueError("min_stem_len must be between 1 and 256 bytes")
    max_depth = int(max_depth) if int(max_depth) > 0 else 31
    if max_depth > 31:
        raise ValueError("Hashcat rule chains cannot exceed 31 operations")
    batch_size = max(1, int(batch_size))

    RuleStripperGPU._validate_word_lengths(base_words, "BASE")
    RuleStripperGPU._validate_word_lengths(target_words, "TARGET")
    if not len(base_words) or not len(target_words):
        return []

    started = time.perf_counter()
    membership = PackedByteHashSet(base_words)
    device = RuleStripperGPU(device_spec, local_size=local_size)
    rules: list[str] = []
    try:
        device._ensure_base(membership)
        device.build_target_index(target_words)
        device.begin_run()
        print(
            f"[GPU] {device.device.name.strip()} | BASE={len(base_words):,} "
            f"({membership.size:,} unique) | TARGET={len(target_words):,} | "
            f"target-index={device.target_index_build_ms / 1000:.2f}s",
            flush=True,
        )

        # Inverse generation handles boundaries, reverse, edge-delete, duplicate,
        # fold, insert and Hashcat-8 byte transforms directly from TARGET rows.
        target_total = len(target_words)
        for start in tqdm(range(0, target_total, batch_size), desc="Rulestripper GPU inverse", unit="batch"):
            stop = min(target_total, start + batch_size)
            pending = device.submit_batch(
                target_words, membership, start, stop,
                min_stem_len=min_stem_len,
                max_prefix=8, max_suffix=8,
                max_ambiguous=max_leet_ambiguity,
                max_depth=max_depth,
                enable_insert=enable_new_modes,
                enable_extended=enable_new_modes,
                output_capacity=output_capacity,
            )
            payload, fallback, _used, profile = device.collect_batch(pending)
            if fallback.size and bool(np.any(fallback)):
                raise RuntimeError(
                    "GPU Rulestripper inverse pass encountered an unsupported input row; "
                    "CPU fallback is disabled."
                )
            if profile.get("dedup_disabled"):
                raise RuntimeError("GPU exact rule deduplication was disabled; refusing CPU fallback.")
            rules.extend(_records_to_rules(payload))

        if enable_new_modes:
            # Forward generation adds the positional, range, arithmetic, title,
            # purge and repetition families. Exact TARGET verification and global
            # dedup remain on the device across every batch and both directions.
            base_total = len(base_words)
            forward_batch = max(32, min(batch_size, 256))
            for start in tqdm(range(0, base_total, forward_batch), desc="Rulestripper GPU extended", unit="batch"):
                stop = min(base_total, start + forward_batch)
                payload, _profile = device.generate_forward_batch(
                    base_words, start, stop,
                    min_stem_len=min_stem_len,
                    max_depth=max_depth,
                    exclude_aggressive_truncation=exclude_aggressive_truncation,
                    output_capacity=output_capacity,
                )
                rules.extend(_records_to_rules(payload))

        # Exact dedup has already happened on GPU. Sorting is only for stable
        # output ordering and does not build a second Python set.
        rules.sort()
        print(
            f"[GPU] Extracted {len(rules):,} unique GPU-verified chains in "
            f"{time.perf_counter() - started:.2f}s",
            flush=True,
        )
        return rules
    finally:
        device.close()
