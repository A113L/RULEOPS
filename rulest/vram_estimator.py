"""Pre-launch VRAM planning for the RULEST pipeline.

The estimator mirrors the allocation arithmetic used by ``devices.py`` and
``GPUEngine``.  It intentionally distinguishes measured input sizes from
pipeline-dependent candidate-pool estimates: Stage 0/Stage S/Stage 2 results
cannot be known exactly until they have run.
"""
from __future__ import annotations

import math
import os
import threading
from pathlib import Path
from typing import Any

from .common import MAX_WORD_LEN, MAX_OUTPUT_LEN, MAX_CHAIN_STRING_LEN, VRAM_USAGE_FACTOR
from .a_string_family import MAX_STAGE_S_A_STRING_RULES, A_STRING_MAX_PAYLOAD_BYTES, a_string_rule_count

_MIB = 1024 ** 2
_GIB = 1024 ** 3
_LATIN1_STRIP = b" \t\n\r\v\f\x1c\x1d\x1e\x1f\x85\xa0"
_WORD_STATS_CACHE: dict[tuple[str, int, int, int, int, int], dict[str, int]] = {}
_WORD_STATS_LOCK = threading.Lock()
_WORD_STATS_CACHE_LIMIT = 24
_A_STRING_STATS_CACHE: dict[tuple[str, int, int, int, int, int], dict[str, int]] = {}


def scan_wordlist_stats(path: str | os.PathLike) -> dict[str, int]:
    """Count exactly the rows accepted by ``io_utils._normalize_line``.

    The scan is cached by canonical path + device/inode/size/mtime.  Bytes
    stripped here match Python's Latin-1 ``str.strip`` whitespace set, so the
    count and packed byte count agree with SharedWordList's loader.
    """
    resolved = Path(path).resolve(strict=True)
    stat = resolved.stat()
    key = (str(resolved), int(getattr(stat, "st_dev", 0)), int(getattr(stat, "st_ino", 0)),
           int(stat.st_size), int(stat.st_mtime_ns), int(getattr(stat, "st_ctime_ns", 0)))
    with _WORD_STATS_LOCK:
        cached = _WORD_STATS_CACHE.get(key)
        if cached is not None:
            return {**cached, "cache_hit": 1}

    count = 0
    packed_bytes = 0
    max_word_length = 0
    with resolved.open("rb") as stream:
        for raw_line in stream:
            word = raw_line.strip(_LATIN1_STRIP)
            if not word or len(word) > MAX_WORD_LEN:
                continue
            count += 1
            packed_bytes += len(word)
            if len(word) > max_word_length:
                max_word_length = len(word)

    result = {
        "count": count,
        "packed_bytes": packed_bytes,
        "file_bytes": int(stat.st_size),
        "max_word_length": max_word_length,
        "cache_hit": 0,
    }
    after = resolved.stat()
    if (int(after.st_dev), int(after.st_ino), int(after.st_size), int(after.st_mtime_ns), int(after.st_ctime_ns)) != (
        int(stat.st_dev), int(stat.st_ino), int(stat.st_size), int(stat.st_mtime_ns), int(stat.st_ctime_ns)
    ):
        raise RuntimeError(f"Wordlist changed while VRAM estimator was scanning it: {resolved.name}")
    with _WORD_STATS_LOCK:
        if len(_WORD_STATS_CACHE) >= _WORD_STATS_CACHE_LIMIT:
            _WORD_STATS_CACHE.pop(next(iter(_WORD_STATS_CACHE)))
        _WORD_STATS_CACHE[key] = result
    return dict(result)


def scan_a_string_payload_stats(path: str | os.PathLike) -> dict[str, int]:
    """Count user A-string expansions exactly as load_a_string_payload_file does.

    Payload whitespace is data (unlike BASE/TARGET wordlists), UTF-8 byte
    lengths determine positional-rule counts, and duplicate payloads collapse.
    """
    resolved = Path(path).resolve(strict=True)
    stat = resolved.stat()
    key = (str(resolved), int(getattr(stat, "st_dev", 0)), int(getattr(stat, "st_ino", 0)),
           int(stat.st_size), int(stat.st_mtime_ns), int(getattr(stat, "st_ctime_ns", 0)))
    with _WORD_STATS_LOCK:
        cached = _A_STRING_STATS_CACHE.get(key)
        if cached is not None:
            return {**cached, "cache_hit": 1}

    unique_payloads: set[bytes] = set()
    rule_count = 0
    payload_bytes = 0
    try:
        with resolved.open("r", encoding="utf-8-sig", errors="strict", newline="") as stream:
            for line_number, line in enumerate(stream, 1):
                text = line.rstrip("\r\n")
                if not text:
                    continue
                payload = text.encode("utf-8", errors="strict")
                if b"\x00" in payload:
                    raise ValueError(f"A-string payload file line {line_number} contains a NUL byte.")
                if not 1 <= len(payload) <= A_STRING_MAX_PAYLOAD_BYTES:
                    raise ValueError(
                        f"A-string payload file line {line_number} is {len(payload)} UTF-8 bytes; "
                        f"each non-empty line must be 1-{A_STRING_MAX_PAYLOAD_BYTES} bytes."
                    )
                if payload in unique_payloads:
                    continue
                unique_payloads.add(payload)
                payload_bytes += len(payload)
                rule_count += a_string_rule_count(payload)
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"A-string payload file is not valid UTF-8 near byte {exc.start}. Save it as UTF-8 and try again."
        ) from exc

    if not unique_payloads:
        raise ValueError("A-string payload file contains no non-empty payload lines.")
    after = resolved.stat()
    if (int(after.st_dev), int(after.st_ino), int(after.st_size), int(after.st_mtime_ns), int(after.st_ctime_ns)) != (
        int(stat.st_dev), int(stat.st_ino), int(stat.st_size), int(stat.st_mtime_ns), int(stat.st_ctime_ns)
    ):
        raise RuntimeError(f"A-string payload file changed while VRAM estimator was scanning it: {resolved.name}")
    result = {
        "payload_count": len(unique_payloads),
        "rule_count": rule_count,
        "payload_bytes": payload_bytes,
        "file_bytes": int(stat.st_size),
        "cache_hit": 0,
    }
    with _WORD_STATS_LOCK:
        if len(_A_STRING_STATS_CACHE) >= _WORD_STATS_CACHE_LIMIT:
            _A_STRING_STATS_CACHE.pop(next(iter(_A_STRING_STATS_CACHE)))
        _A_STRING_STATS_CACHE[key] = result
    return dict(result)


def _int_value(config: dict, key: str, default: int, minimum: int = 0) -> int:
    try:
        value = int(config.get(key, default))
    except (TypeError, ValueError, OverflowError):
        return default
    return max(minimum, value)


def _float_value(config: dict, key: str, default: float, minimum: float = 0.0,
                 maximum: float | None = None) -> float:
    try:
        value = float(config.get(key, default))
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(value):
        return default
    value = max(minimum, value)
    return min(maximum, value) if maximum is not None else value


def _round_up_power_of_two(value: int) -> int:
    value = max(1, int(value))
    return 1 << (value - 1).bit_length()


def _table_size_for_count(count: int) -> int:
    if count < 1:
        return 2
    return _round_up_power_of_two(max(2, int(math.ceil(count / 0.50))))


def _bloom_bytes(config: dict, usable_bytes: int, no_shard: bool) -> tuple[int, int, int]:
    vram_gib = usable_bytes / _GIB
    override_mb = _int_value(config, "bloom_mb", 0)
    if override_mb > 0:
        bloom_mb = override_mb
    elif vram_gib >= 8.0:
        bloom_mb = 512
    elif vram_gib >= 4.0:
        bloom_mb = 256
    else:
        bloom_mb = 128
    requested_bits = bloom_mb * _MIB * 8
    bloom_bits = _round_up_power_of_two(requested_bits)
    shard_bits = 1 << 32  # 512 MiB per OpenCL shard
    if not no_shard and bloom_bits > shard_bits:
        shard_count = (bloom_bits + shard_bits - 1) // shard_bits
        actual_bytes = shard_count * (shard_bits // 8)
    else:
        shard_count = 1
        actual_bytes = bloom_bits // 8
    return actual_bytes, bloom_mb, shard_count


def _stage2_chain_estimate(base_count: int, max_depth: int, target_hours: float,
                           max_chains: int, depth_overrides: dict[str, Any],
                           compute_units: int) -> tuple[int, dict[int, int]]:
    if max_depth <= 1:
        return 0, {}
    combos_per_second = 40_000_000 if compute_units and compute_units < 20 else 120_000_000
    total_budget = max(0.0, target_hours * 3600.0) * combos_per_second * 0.90
    depths = list(range(2, max_depth + 1))
    budgets: dict[int, int] = {}
    for depth in depths:
        raw = int(total_budget / max(1, len(depths)) / max(1, base_count * depth)) if base_count else 0
        value = max(5_000, raw)
        override = depth_overrides.get(f"depth{depth}_chains")
        if override not in (None, ""):
            try:
                value = max(0, int(override))
            except (TypeError, ValueError):
                pass
        budgets[depth] = value
    total = sum(budgets.values())
    if max_chains > 0 and total > max_chains:
        scale = max_chains / total
        budgets = {depth: int(value * scale) for depth, value in budgets.items()}
    return sum(budgets.values()), budgets


def estimate_device_vram(base: dict[str, int], target: dict[str, int], config: dict,
                         device: dict[str, Any]) -> dict[str, Any]:
    """Estimate one GPU's RULEST peak VRAM use and largest OpenCL allocation."""
    global_bytes = max(0, int(device.get("global_memory_bytes") or 0))
    max_alloc = max(0, int(device.get("max_mem_alloc_bytes") or 0))
    if not global_bytes:
        raise ValueError(f"OpenCL did not report global memory for {device.get('name', 'GPU')}.")
    usable = int(global_bytes * VRAM_USAGE_FACTOR)
    vram_gib = usable / _GIB
    base_count = int(base["count"])
    target_count = int(target["count"])
    base_packed = int(base["packed_bytes"])
    target_packed = int(target["packed_bytes"])

    bloom_bytes, bloom_requested_mb, bloom_shards = _bloom_bytes(
        config, usable, bool(config.get("bloom_no_shard", False))
    )
    stage2_chains, depth_budgets = _stage2_chain_estimate(
        base_count,
        min(31, _int_value(config, "max_depth", 2, 1)),
        _float_value(config, "target_hours", 0.5, 0.000001),
        _int_value(config, "max_chains", 0),
        config,
        int(device.get("compute_units") or 0),
    )

    vram_scale = max(0.25, min(1.0, vram_gib / 8.0))
    word_sub_batch = max(5_000, int(20_000 * vram_scale))
    upload_base_parts = {
        "BASE upload data": max(1, word_sub_batch * MAX_WORD_LEN),
        "BASE upload offsets": max(4, word_sub_batch * 4),
        "BASE upload lengths": max(4, word_sub_batch * 4),
    }
    upload_base_bytes = sum(upload_base_parts.values())
    base_device_parts = {
        "BASE resident data": base_packed,
        "BASE resident offsets": base_count * 4,
        "BASE resident lengths": base_count * 4,
    }
    base_device_bytes = sum(base_device_parts.values())
    base_arrays_fit = max_alloc <= 0 or all(
        size <= max_alloc for size in base_device_parts.values()
    )
    stage_base_resident = (
        base_device_bytes > 0 and base_arrays_fit
        and base_device_bytes <= max(0, int(usable * 0.40) - 256 * _MIB)
    )
    celf_base_resident = (
        base_device_bytes > 0 and base_arrays_fit
        and base_device_bytes <= max(16 * _MIB, int(usable * 0.30))
    )
    stage_base_bytes = base_device_bytes if stage_base_resident else upload_base_bytes
    celf_base_bytes = base_device_bytes if celf_base_resident else upload_base_bytes

    greedy = str(config.get("select_mode", "greedy")).lower() == "greedy"
    table_size = _table_size_for_count(target_count) if greedy and target_count else 0
    bitmap_words = (table_size + 31) // 32 if table_size else 0
    seen_words = (target_count + 31) // 32 if greedy and target_count else 0

    # Match devices.calculate_dynamic_parameters() exactly for the CELF batch.
    if vram_gib >= 7.0:
        desired_batch = 1024
    elif vram_gib >= 3.5:
        desired_batch = 512
    else:
        desired_batch = 256
    desired_batch = max(32, min(desired_batch, 4096))
    bytes_per_seen_row = max(4, seen_words * 4)
    needed_scratch = desired_batch * bytes_per_seen_row
    scratch_budget = max(32 * _MIB, int(usable * 0.25))
    if scratch_budget < needed_scratch:
        desired_batch = max(32, scratch_budget // bytes_per_seen_row)
        scratch_bytes_configured = desired_batch * bytes_per_seen_row
    else:
        scratch_bytes_configured = needed_scratch
    scratch_mb_configured = max(32, (scratch_bytes_configured + _MIB - 1) // _MIB)
    scratch_limit = scratch_mb_configured * _MIB

    # Candidate count is a planning estimate, not a measured post-minimizer
    # count. It reflects the generation budgets and visible seed caps.
    topn_candidates = 0
    if config.get("topn_seeds"):
        topn_limit = _int_value(config, "topn_max_seeds", 150_000)
        # topn_inject_cap limits multi-rule chains, not atomic Top-N rules.
        # generate_seeds() returns at most max_seeds (0 means its practical
        # unbounded budget, which can grow to roughly two million entries).
        topn_candidates = topn_limit if topn_limit > 0 else 2_000_000
    stage_s_candidates = 0
    if (not config.get("no_builtin_seeds", False)
            and not config.get("disable_builtin_a_strings", False)):
        stage_s_candidates = MAX_STAGE_S_A_STRING_RULES
    # A user payload contributes a variable number of insertion atoms. Use a
    # deliberately visible file-size-based reserve; it is not an exact count
    # because Bloom-positive insertion positions depend on the input corpus.
    a_payload_bytes = _int_value(config, "a_string_payload_file_size_bytes", 0)
    if "a_string_payload_rule_count" in config:
        user_a_candidates = _int_value(config, "a_string_payload_rule_count", 0)
    else:
        # API consumers outside the GUI may provide only file size. Keep that
        # visibly approximate fallback; the GUI sends the exact parsed count.
        user_a_candidates = min(200_000, a_payload_bytes // 4) if a_payload_bytes else 0
    stage_s_candidates += user_a_candidates
    a_limit = _int_value(config, "stage_s_a_string_max_rules", 0)
    input_errors: list[str] = []
    if a_limit > 0 and user_a_candidates > a_limit:
        input_errors.append(
            f"The selected A-string payload file expands to {user_a_candidates:,} rules, "
            f"which exceeds the configured Stage S limit of {a_limit:,}. "
            "Increase the limit or reduce the payload file."
        )
    if a_limit > 0:
        stage_s_candidates = min(stage_s_candidates, a_limit)
    token_strip_unbounded = bool(config.get("token_strip")) and _int_value(config, "token_strip_max_rules", 0) == 0
    token_strip_candidates = 0
    if config.get("token_strip"):
        token_cap = _int_value(config, "token_strip_max_rules", 0)
        token_strip_candidates = token_cap if token_cap > 0 else 250_000  # explicit planning reserve only
    builtin_seed_reserve = 25_000 if not config.get("no_builtin_seeds", False) else 0
    seed_file_reserve = 0
    # Stage-S seed files and optional CELF-only seed files are independent
    # inputs. Reserve candidate capacity for both rather than treating the
    # CELF source as an alias of the Stage-S file.
    try:
        seed_file_bytes = max(0, int(config.get("seed_file_size_bytes", 0)))
        if seed_file_bytes:
            seed_file_reserve += min(250_000, max(1, seed_file_bytes // 12))
        if config.get("celf_seed_into_celf"):
            celf_seed_file_bytes = max(0, int(config.get("celf_seed_file_size_bytes", 0)))
            if celf_seed_file_bytes:
                seed_file_reserve += min(
                    _int_value(config, "celf_seed_max_rules", 1_000),
                    max(1, celf_seed_file_bytes // 12),
                )
    except (TypeError, ValueError):
        pass

    candidate_estimate = max(
        1,
        stage2_chains + topn_candidates + stage_s_candidates + token_strip_candidates
        + builtin_seed_reserve + seed_file_reserve,
    )
    # The count after deduplication/minimization is commonly lower. Use 75% of
    # the candidate-source budget for sequence arrays, but retain 100% as a
    # separate upper planning scenario in the UI.
    minimize_enabled = bool(config.get("minimize_rules", True))
    candidate_expected = max(1, int(candidate_estimate * (0.75 if minimize_enabled else 1.0)))
    candidate_upper = candidate_estimate
    max_depth = min(31, _int_value(config, "max_depth", 2, 1))
    candidate_batch_capacity = min(candidate_expected, desired_batch, max(1, scratch_limit // bytes_per_seen_row))
    seen_buffer_bytes = candidate_batch_capacity * bytes_per_seen_row if greedy else 0
    winner_bitmap_bytes = seen_words * 4 if greedy else 0
    hit_slots_bytes = target_count * 4 if greedy else 0
    candidate_seq_bytes = candidate_expected * max_depth * 4 if greedy else 0
    candidate_depth_bytes = candidate_expected * 4 if greedy else 0
    # Rule token tables are unique atoms, not one row per full chain. The
    # heuristic deliberately exposes uncertainty instead of claiming precision.
    atom_count_expected = min(candidate_expected * min(max_depth, 3), 2_000_000) if greedy else 0
    # For the upper case, allow every position in every candidate to contribute
    # a distinct atom. The finite 2M ceiling is a conservative planning bound
    # for the current RULEST atom universe, not a measured count.
    atom_count_upper = min(candidate_upper * max_depth, 2_000_000) if greedy else 0
    # Unique atomic rules use a flat byte payload and int32 offsets/lengths.
    # Expected tokens average 12 bytes; the high scenario uses 32 bytes/token.
    atom_rule_payload_bytes = atom_count_expected * 12
    atom_index_bytes = atom_count_expected * 8
    atom_rule_bytes = atom_rule_payload_bytes
    atom_rule_payload_upper_bytes = atom_count_upper * 32
    atom_index_upper_bytes = atom_count_upper * 8
    candidate_index_bytes = candidate_batch_capacity * 8 if greedy else 0
    candidate_batch_capacity_upper = min(
        candidate_upper, desired_batch, max(1, scratch_limit // bytes_per_seen_row)
    ) if greedy else 0
    seen_buffer_upper_bytes = candidate_batch_capacity_upper * bytes_per_seen_row if greedy else 0

    lazy_bitmap_init = bool(config.get("celf_lazy_bitmap_init", False)) and greedy
    lazy_seen_epoch_bytes = max(4, seen_buffer_bytes) if greedy and lazy_bitmap_init else 0
    lazy_winner_epoch_bytes = max(4, winner_bitmap_bytes) if greedy and lazy_bitmap_init else 0

    target_buffers: dict[str, int] = {
        "TARGET packed bytes": target_packed,
        "TARGET offsets (uint64)": target_count * 8,
        "TARGET lengths (int32)": target_count * 4,
        "FNV hash table (uint64)": table_size * 8,
        "Slot → target ID (int32)": table_size * 4,
        "Target → slot (int32)": target_count * 4,
        "Occupied + active bitmaps": bitmap_words * 4 * 2,
        "CELF clear slots": target_count * 4,
        "CELF hit / winner slots": hit_slots_bytes,
        "CELF winner bitmap": winner_bitmap_bytes,
        "CELF seen scratch": seen_buffer_bytes,
        "CELF seen epoch map" if lazy_bitmap_init else "CELF seen epoch sentinel": lazy_seen_epoch_bytes if lazy_bitmap_init else 4,
        "CELF winner epoch map" if lazy_bitmap_init else "CELF winner epoch sentinel": lazy_winner_epoch_bytes if lazy_bitmap_init else 4,
        "CELF candidate sequences": candidate_seq_bytes,
        "CELF candidate depths": candidate_depth_bytes,
        "Atomic rule token buffers": atom_rule_bytes + atom_index_bytes,
        "CELF batch indices + gains": candidate_index_bytes,
    } if greedy else {}

    # CELF keeps the Bloom filter live while it builds/uses the target index.
    # The BASE can have both the extraction resident set and CELF's own copy;
    # GPUEngine currently owns distinct buffers for these paths.
    celf_components = sum(target_buffers.values()) + bloom_bytes + stage_base_bytes + celf_base_bytes
    if greedy:
        celf_components += 32  # OpenCL scalar/stat buffers and epoch sentinels
    else:
        # There is no CELF phase in frequency-selection mode; extraction is
        # represented independently below, without counting upload buffers twice.
        celf_components = 0

    # Earlier extraction peak: Bloom + BASE + full Stage-2 sequence batch and
    # compact output/count buffers. It is intentionally separate because the
    # TARGET hash index is created later in the run.
    extraction_seq_bytes = stage2_chains * max_depth * 4
    extraction_peak = (
        bloom_bytes + stage_base_bytes + extraction_seq_bytes
        + stage2_chains * 8 + atom_rule_bytes + atom_index_bytes
        + max(1, min(5_000, max(1, stage2_chains))) * MAX_CHAIN_STRING_LEN
    )
    peak_raw = max(celf_components, extraction_peak)
    safety_margin = max(256 * _MIB, int(math.ceil(peak_raw * 0.10)))
    peak_with_margin = peak_raw + safety_margin

    # Conservative upper scenario assumes the full pre-minimizer candidate
    # source reserve survives deduplication. Fixed TARGET-index buffers are
    # identical in both scenarios.
    if greedy:
        upper_target_buffers = dict(target_buffers)
        upper_target_buffers.update({
            "CELF seen scratch": max(4, seen_buffer_upper_bytes),
            "CELF candidate sequences": max(4, candidate_upper * max_depth * 4),
            "CELF candidate depths": max(4, candidate_upper * 4),
            "Atomic rule token buffers": max(4, atom_rule_payload_upper_bytes + atom_index_upper_bytes),
            "CELF batch indices + gains": max(8, candidate_batch_capacity_upper * 8),
        })
        if lazy_bitmap_init:
            upper_target_buffers["CELF seen epoch map"] = max(4, seen_buffer_upper_bytes)
            upper_target_buffers["CELF winner epoch map"] = max(4, winner_bitmap_bytes)
        celf_upper_components = (
            sum(upper_target_buffers.values()) + bloom_bytes + stage_base_bytes + celf_base_bytes + 32
        )
    else:
        celf_upper_components = 0
    extraction_upper_peak = (
        bloom_bytes + stage_base_bytes + extraction_seq_bytes
        + stage2_chains * 8 + atom_rule_payload_upper_bytes + atom_index_upper_bytes
        + max(1, min(5_000, max(1, stage2_chains))) * MAX_CHAIN_STRING_LEN
    )
    upper_peak_raw = max(celf_upper_components, extraction_upper_peak)
    upper_safety_margin = max(256 * _MIB, int(math.ceil(upper_peak_raw * 0.10)))
    upper_peak_with_margin = upper_peak_raw + upper_safety_margin

    # Track every distinct OpenCL buffer independently for the per-allocation
    # check.  The breakdown below is for the phase with the highest estimated
    # total residency, not a sum of mutually exclusive stages.
    fixed_allocations: dict[str, int] = {
        "Bloom filter (largest shard)": min(bloom_bytes, 512 * _MIB) if bloom_shards > 1 else max(1, bloom_bytes),
    }
    if greedy:
        fixed_allocations.update({
            "TARGET packed bytes": max(1, target_packed),
            "TARGET offsets (uint64)": max(1, target_count * 8),
            "TARGET lengths (int32)": max(1, target_count * 4),
            "FNV hash table (uint64)": max(1, table_size * 8),
            "Slot → target ID (int32)": max(1, table_size * 4),
            "Target → slot (int32)": max(1, target_count * 4),
            "Occupied bitmap": max(4, bitmap_words * 4),
            "Active bitmap": max(4, bitmap_words * 4),
            "CELF clear slots": max(4, target_count * 4),
            "CELF hit / winner slots": max(4, target_count * 4),
            "CELF winner bitmap": max(4, seen_words * 4),
        })
        if lazy_bitmap_init:
            if candidate_expected >= desired_batch:
                fixed_allocations["CELF seen epoch map"] = max(4, seen_buffer_bytes)
            fixed_allocations["CELF winner epoch map"] = max(4, winner_bitmap_bytes)
        else:
            fixed_allocations["CELF seen epoch sentinel"] = 4
            fixed_allocations["CELF winner epoch sentinel"] = 4
        if candidate_expected >= desired_batch:
            fixed_allocations["CELF seen scratch (device-derived batch)"] = max(4, seen_buffer_bytes)
            fixed_allocations["CELF candidate indices"] = max(4, candidate_batch_capacity * 4)
            fixed_allocations["CELF candidate gains"] = max(4, candidate_batch_capacity * 4)
        if stage_base_resident:
            fixed_allocations.update({
                "BASE extraction data": max(1, base_packed),
                "BASE extraction offsets": max(4, base_count * 4),
                "BASE extraction lengths": max(4, base_count * 4),
            })
        else:
            fixed_allocations.update({
                "BASE extraction upload data": max(1, word_sub_batch * MAX_WORD_LEN),
                "BASE extraction upload offsets": max(4, word_sub_batch * 4),
                "BASE extraction upload lengths": max(4, word_sub_batch * 4),
            })
        if celf_base_resident:
            fixed_allocations.update({
                "BASE CELF data": max(1, base_packed),
                "BASE CELF offsets": max(4, base_count * 4),
                "BASE CELF lengths": max(4, base_count * 4),
            })
        else:
            fixed_allocations.update({
                "BASE CELF upload data": max(1, word_sub_batch * MAX_WORD_LEN),
                "BASE CELF upload offsets": max(4, word_sub_batch * 4),
                "BASE CELF upload lengths": max(4, word_sub_batch * 4),
            })
    else:
        fixed_allocations.update({
            "BASE extraction upload data" if not stage_base_resident else "BASE extraction data":
                max(1, word_sub_batch * MAX_WORD_LEN) if not stage_base_resident else max(1, base_packed),
            "BASE extraction offsets": max(4, word_sub_batch * 4) if not stage_base_resident else max(4, base_count * 4),
            "BASE extraction lengths": max(4, word_sub_batch * 4) if not stage_base_resident else max(4, base_count * 4),
        })

    # Candidate count, unique atom count and resulting token payload are not
    # known exactly until generation/deduplication has run. They are reported
    # separately and can warn about a possible single-buffer limit, but do not
    # trigger a hard preflight block based on a guess.
    estimated_allocations: dict[str, int] = {
        "CELF candidate sequences": max(4, candidate_upper * max_depth * 4) if greedy else 0,
        "CELF candidate depths": max(4, candidate_upper * 4) if greedy else 0,
        "CELF seen scratch": max(4, seen_buffer_upper_bytes) if greedy and candidate_expected < desired_batch else 0,
        "CELF seen epoch map": max(4, seen_buffer_upper_bytes) if greedy and lazy_bitmap_init and candidate_expected < desired_batch else 0,
        "CELF winner epoch map": 0,
        "CELF candidate indices": max(4, candidate_batch_capacity_upper * 4) if greedy and candidate_expected < desired_batch else 0,
        "CELF candidate gains": max(4, candidate_batch_capacity_upper * 4) if greedy and candidate_expected < desired_batch else 0,
        "Atomic rule payload": max(4, atom_rule_payload_upper_bytes) if greedy else 0,
        "Atomic rule offsets": max(4, atom_count_upper * 4) if greedy else 0,
        "Atomic rule lengths": max(4, atom_count_upper * 4) if greedy else 0,
        "Stage-2 chain sequences": max(4, extraction_seq_bytes),
        "Stage-2 compact outputs": max(4, stage2_chains * 8),
    }
    largest_name, largest_bytes = max(
        {**fixed_allocations, **estimated_allocations}.items(), key=lambda item: item[1]
    )
    fixed_largest_name, fixed_largest_bytes = max(
        fixed_allocations.items(), key=lambda item: item[1]
    )
    positive_estimated_allocations = {
        name: size for name, size in estimated_allocations.items() if size > 0
    }
    largest_estimated_name, largest_estimated_bytes = (
        max(positive_estimated_allocations.items(), key=lambda item: item[1])
        if positive_estimated_allocations else ("—", 0)
    )
    estimated_candidate_allocation_exceeded = bool(
        max_alloc and max(estimated_allocations.values(), default=0) > max_alloc
    )
    hard_limit_exceeded = bool(max_alloc and fixed_largest_bytes > max_alloc)
    over_budget_expected = peak_with_margin > usable
    over_budget_upper = upper_peak_with_margin > usable
    over_budget = over_budget_expected or over_budget_upper

    celf_component_map = {
        **target_buffers,
        "Bloom filter": bloom_bytes,
        "BASE extraction buffers": stage_base_bytes,
        **({"BASE CELF buffers": celf_base_bytes} if greedy else {}),
    }
    extraction_component_map = {
        "Bloom filter": bloom_bytes,
        "BASE extraction buffers": stage_base_bytes,
        "Stage-2 chain sequences": extraction_seq_bytes,
        "Stage-2 candidate/output buffers": stage2_chains * 8
            + max(1, min(5_000, max(1, stage2_chains))) * MAX_CHAIN_STRING_LEN,
        "Atomic rule token buffers": atom_rule_bytes + atom_index_bytes,
    }
    if greedy and celf_components >= extraction_peak:
        peak_phase = "CELF"
        peak_components = celf_component_map
    else:
        peak_phase = "Stage 0 / Stage 1 / Stage S / Stage 2 extraction"
        peak_components = extraction_component_map

    warnings = []
    if token_strip_unbounded:
        warnings.append("Token-Strip has no configured rule cap; candidate-pool memory is a planning reserve and can grow beyond this estimate.")
    if candidate_estimate > candidate_expected:
        factor = "75% planning factor with minimization enabled" if minimize_enabled else "100% planning factor with minimization disabled"
        warnings.append(f"Candidate sequence memory uses a {factor}; actual deduplication and unique atom counts affect the final size.")
    if user_a_candidates and "a_string_payload_rule_count" not in config:
        warnings.append("User A-string payload contribution is estimated from file size; the GUI's selected payload-file scan provides an exact positional-rule count.")
    if hard_limit_exceeded:
        warnings.append(f"Known fixed buffer ({fixed_largest_name}) exceeds CL_DEVICE_MAX_MEM_ALLOC_SIZE.")
    elif estimated_candidate_allocation_exceeded:
        warnings.append("An estimated candidate-pool buffer may exceed CL_DEVICE_MAX_MEM_ALLOC_SIZE; the actual size is only known after generation.")
    if over_budget:
        warnings.append("Estimated peak plus safety margin exceeds the 98% VRAM planning budget.")
    if target_count == 0:
        input_errors.append("TARGET contains no accepted entries; CELF cannot build a target index from an empty wordlist.")
    if base_count == 0:
        input_errors.append("BASE contains no accepted entries; generation has no input words to process.")

    return {
        "device": {
            "index": device.get("index"), "name": device.get("name", "OpenCL GPU"),
            "vendor": device.get("vendor"), "type": device.get("type", "GPU"),
            "global_memory_bytes": global_bytes,
            "max_mem_alloc_bytes": max_alloc,
            "max_mem_alloc_is_fallback": bool(device.get("max_mem_alloc_is_fallback")),
            "compute_units": device.get("compute_units"),
        },
        "base": dict(base), "target": dict(target),
        "usable_vram_bytes": usable,
        "total_vram_bytes": global_bytes,
        "max_mem_alloc_bytes": max_alloc,
        "bloom_bytes": bloom_bytes,
        "bloom_requested_mb": bloom_requested_mb,
        "bloom_shards": bloom_shards,
        "table_size": table_size,
        "stage2_chain_budgets": {str(k): int(v) for k, v in depth_budgets.items()},
        "stage2_chain_estimate": int(stage2_chains),
        "candidate_pool_estimate": int(candidate_expected),
        "candidate_pool_upper_estimate": int(candidate_upper),
        "candidate_pool_expected_before_dedup": int(candidate_estimate),
        "candidate_pool_assumed_retention": (candidate_expected / candidate_estimate) if candidate_estimate else 0.0,
        "candidate_pool_uncertain": bool(
            token_strip_unbounded
            or user_a_candidates
            or (topn_candidates and _int_value(config, "topn_max_seeds", 150_000) == 0)
        ),
        "candidate_source_estimate": int(candidate_estimate),
        "candidate_upper_batch_capacity": int(candidate_batch_capacity_upper if greedy else 0),
        "celf_batch_capacity": int(candidate_batch_capacity if greedy else 0),
        "celf_seen_scratch_bytes": int(seen_buffer_bytes),
        "base_device_bytes": int(base_device_bytes),
        "base_stage_resident": bool(stage_base_resident),
        "base_celf_resident": bool(celf_base_resident),
        "target_index_enabled": bool(greedy),
        "peak_phase": peak_phase,
        "components": peak_components,
        "celf_components": celf_component_map,
        "extraction_components": extraction_component_map,
        "celf_peak_bytes": int(celf_components),
        "extraction_peak_bytes": int(extraction_peak),
        "peak_bytes": int(peak_raw),
        "safety_margin_bytes": int(safety_margin),
        "required_with_margin_bytes": int(peak_with_margin),
        "upper_peak_bytes": int(upper_peak_raw),
        "upper_safety_margin_bytes": int(upper_safety_margin),
        "upper_required_with_margin_bytes": int(upper_peak_with_margin),
        "over_budget_expected": bool(over_budget_expected),
        "over_budget_upper": bool(over_budget_upper),
        "largest_allocation_name": largest_name,
        "largest_allocation_bytes": int(largest_bytes),
        "largest_known_allocation_name": fixed_largest_name,
        "largest_known_allocation_bytes": int(fixed_largest_bytes),
        "largest_estimated_allocation_name": largest_estimated_name,
        "largest_estimated_allocation_bytes": int(largest_estimated_bytes),
        "candidate_allocation_exceeds_max": estimated_candidate_allocation_exceeded,
        "celf_lazy_bitmap_init": bool(lazy_bitmap_init),
        "allocation_breakdown": fixed_allocations,
        "estimated_allocation_breakdown": estimated_allocations,
        "minimize_enabled": minimize_enabled,
        "a_string_payload_rule_count": int(user_a_candidates),
        "stage_s_candidate_estimate": int(stage_s_candidates),
        "topn_candidate_estimate": int(topn_candidates),
        "token_strip_candidate_reserve": int(token_strip_candidates),
        "numeric_seed_candidate_reserve": int(builtin_seed_reserve),
        "input_errors": input_errors,
        "a_string_chain_fraction": _float_value(config, "stage2_a_chain_fraction", 0.15, 0.0, 1.0),
        "a_strings_per_chain": _int_value(config, "stage2_a_chain_max_a_strings", 1, 1),
        "hard_limit_exceeded": hard_limit_exceeded,
        "over_budget": bool(over_budget),
        "warnings": warnings,
        "uncertainty": "BASE/TARGET accepted-entry counts and packed bytes are measured exactly. Bloom, fixed TARGET-index and device batch formulas mirror the engine. Candidate counts, unique atom-token counts, Stage 0/Stage S/Stage 2 transient buffers and driver-private allocations are planning estimates before generation; the upper scenario assumes the full pre-minimizer candidate-source reserve survives.",
    }


def estimate_rulest_vram(base: dict[str, int], target: dict[str, int], config: dict,
                         devices: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimate selected device(s), selecting the worst budget ratio as primary."""
    results = [estimate_device_vram(base, target, config, device) for device in devices]
    if not results:
        raise ValueError("No suitable OpenCL GPU was selected or detected.")
    blocked = [item for item in results if item["hard_limit_exceeded"]]
    if blocked:
        primary = max(
            blocked,
            key=lambda item: item["largest_known_allocation_bytes"] / max(1, item["max_mem_alloc_bytes"]),
        )
    else:
        primary = max(
            results,
            key=lambda item: max(
                item["required_with_margin_bytes"],
                item.get("upper_required_with_margin_bytes", item["required_with_margin_bytes"]),
            ) / max(1, item["usable_vram_bytes"]),
        )
    return {
        "ok": True,
        "primary": primary,
        "devices": results,
        "status": "error" if any(item["hard_limit_exceeded"] or item.get("input_errors") for item in results)
            else "warning" if any(item["over_budget"] or item["warnings"] for item in results)
            else "ready",
    }


def clear_wordlist_stats_cache() -> None:
    with _WORD_STATS_LOCK:
        _WORD_STATS_CACHE.clear()
        _A_STRING_STATS_CACHE.clear()
