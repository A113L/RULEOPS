from __future__ import annotations

from pathlib import Path

from rulest import vram_estimator as estimator

MIB = 1024 ** 2
GIB = 1024 ** 3


def _base_target():
    base = {
        "count": 200_000,
        "packed_bytes": 2_000_000,
        "file_bytes": 2_500_000,
        "max_word_length": 20,
        "cache_hit": 0,
    }
    target = {
        "count": 45_000_000,
        "packed_bytes": 450_000_000,
        "file_bytes": 600_000_000,
        "max_word_length": 20,
        "cache_hit": 0,
    }
    return base, target


def _device(**overrides):
    item = {
        "index": 0,
        "name": "NVIDIA GeForce RTX 3060 Ti",
        "vendor": "NVIDIA",
        "type": "GPU",
        "global_memory_bytes": 8 * GIB,
        "max_mem_alloc_bytes": 2 * GIB,
        "compute_units": 38,
    }
    item.update(overrides)
    return item


def _config(**overrides):
    cfg = {
        "max_depth": 8,
        "target_hours": 0.5,
        "max_chains": 0,
        "select_mode": "greedy",
        "bloom_mb": 0,
        "bloom_no_shard": False,
        "minimize_rules": True,
        "no_builtin_seeds": False,
        "disable_builtin_a_strings": False,
        "topn_seeds": True,
        "topn_max_seeds": 150_000,
        "topn_inject_cap": 100_000,
        "token_strip": True,
        "token_strip_max_rules": 0,
        "stage2_a_chain_fraction": 0.25,
        "stage2_a_chain_max_a_strings": 2,
    }
    cfg.update(overrides)
    return cfg


def test_scan_wordlist_stats_matches_latin1_normalization_and_keeps_duplicates(tmp_path):
    estimator.clear_wordlist_stats_cache()
    wordlist = tmp_path / "sample.txt"
    wordlist.write_bytes(
        b" alpha \n"
        b"beta\r\n"
        b"\n"
        + b"\xa0cat\xa0\n"
        + b"dup\n dup \n"
        + b"x" * 257 + b"\n"
    )

    first = estimator.scan_wordlist_stats(wordlist)
    second = estimator.scan_wordlist_stats(wordlist)

    assert first["count"] == 5
    assert first["packed_bytes"] == 18
    assert first["max_word_length"] == 5
    assert first["cache_hit"] == 0
    assert second["cache_hit"] == 1
    assert second["count"] == first["count"]


def test_3060ti_45m_target_estimate_uses_engine_table_and_batch_formulas():
    base, target = _base_target()
    report = estimator.estimate_device_vram(base, target, _config(), _device())

    assert report["table_size"] == 134_217_728
    assert report["bloom_bytes"] == 256 * MIB
    assert report["usable_vram_bytes"] == int(8 * GIB * 0.98)
    assert report["celf_batch_capacity"] == 374
    assert report["celf_seen_scratch_bytes"] == 374 * (((45_000_000 + 31) // 32) * 4)
    assert report["peak_phase"] == "CELF"
    assert report["required_with_margin_bytes"] > report["peak_bytes"]
    assert report["upper_required_with_margin_bytes"] >= report["required_with_margin_bytes"]
    assert report["hard_limit_exceeded"] is False
    assert report["over_budget"] is False
    assert report["largest_known_allocation_name"] == "CELF seen scratch (device-derived batch)"
    assert report["largest_known_allocation_bytes"] == report["celf_seen_scratch_bytes"]


def test_lazy_bitmap_environment_buffers_are_included_in_vram_and_allocations():
    base, target = _base_target()
    standard = estimator.estimate_device_vram(base, target, _config(), _device())
    lazy = estimator.estimate_device_vram(
        base, target, _config(celf_lazy_bitmap_init=True), _device()
    )

    assert lazy["celf_lazy_bitmap_init"] is True
    assert lazy["allocation_breakdown"]["CELF seen epoch map"] == lazy["celf_seen_scratch_bytes"]
    assert lazy["allocation_breakdown"]["CELF winner epoch map"] == ((45_000_000 + 31) // 32) * 4
    assert lazy["peak_bytes"] > standard["peak_bytes"]
    assert lazy["largest_known_allocation_bytes"] == lazy["celf_seen_scratch_bytes"]


def test_preflight_detects_known_single_buffer_limit():
    base, target = _base_target()
    report = estimator.estimate_device_vram(
        base, target, _config(), _device(max_mem_alloc_bytes=512 * MIB)
    )

    assert report["hard_limit_exceeded"] is True
    assert report["largest_known_allocation_name"] == "CELF seen scratch (device-derived batch)"
    assert any("CL_DEVICE_MAX_MEM_ALLOC_SIZE" in item for item in report["warnings"])


def test_frequency_mode_does_not_count_celf_target_index():
    base, target = _base_target()
    report = estimator.estimate_device_vram(
        base, target, _config(select_mode="frequency"), _device()
    )

    assert report["target_index_enabled"] is False
    assert report["table_size"] == 0
    assert report["peak_phase"].startswith("Stage 0")
    assert "FNV hash table (uint64)" not in report["allocation_breakdown"]


def test_multi_gpu_primary_prefers_any_device_with_known_allocation_failure():
    base, target = _base_target()
    healthy = _device(index=0, name="Large GPU", global_memory_bytes=16 * GIB, max_mem_alloc_bytes=4 * GIB)
    blocked = _device(index=1, name="Small GPU", global_memory_bytes=8 * GIB, max_mem_alloc_bytes=512 * MIB)

    result = estimator.estimate_rulest_vram(base, target, _config(), [healthy, blocked])

    assert result["primary"]["device"]["index"] == 1
    assert result["primary"]["hard_limit_exceeded"] is True
    assert result["status"] == "error"


def test_lazy_bitmap_flag_does_not_add_epoch_buffers_in_frequency_mode():
    base, target = _base_target()
    report = estimator.estimate_device_vram(
        base, target, _config(select_mode="frequency", celf_lazy_bitmap_init=True), _device()
    )

    assert report["celf_lazy_bitmap_init"] is False
    assert not any("epoch map" in name for name in report["allocation_breakdown"])


def test_a_string_payload_stats_match_stage_s_utf8_rules_and_keep_whitespace(tmp_path):
    estimator.clear_wordlist_stats_cache()
    payload_file = tmp_path / "payloads.txt"
    payload_file.write_text("abc\nabc\né\n a \n\n", encoding="utf-8")

    first = estimator.scan_a_string_payload_stats(payload_file)
    second = estimator.scan_a_string_payload_stats(payload_file)

    # abc => 35 positions, é => 36 (two UTF-8 bytes), " a " => 35.
    assert first["payload_count"] == 3
    assert first["rule_count"] == 106
    assert first["payload_bytes"] == 8
    assert first["cache_hit"] == 0
    assert second["cache_hit"] == 1


def test_a_string_payload_stats_reject_invalid_utf8_or_payload_lengths(tmp_path):
    bad_utf8 = tmp_path / "bad-utf8.txt"
    bad_utf8.write_bytes(b"\xff\n")
    try:
        estimator.scan_a_string_payload_stats(bad_utf8)
    except ValueError as exc:
        assert "valid UTF-8" in str(exc)
    else:
        raise AssertionError("Invalid UTF-8 must be rejected")

    empty_payloads = tmp_path / "empty.txt"
    empty_payloads.write_text("\n\n", encoding="utf-8")
    try:
        estimator.scan_a_string_payload_stats(empty_payloads)
    except ValueError as exc:
        assert "no non-empty payload lines" in str(exc)
    else:
        raise AssertionError("An empty A-string payload file must be rejected")

    too_long = tmp_path / "too-long.txt"
    too_long.write_text("x" * 32 + "\n", encoding="utf-8")
    try:
        estimator.scan_a_string_payload_stats(too_long)
    except ValueError as exc:
        assert "1-31 bytes" in str(exc)
    else:
        raise AssertionError("An overlength A-string payload must be rejected")


def test_user_a_string_payload_file_exceeding_stage_s_limit_is_reported():
    base, target = _base_target()
    report = estimator.estimate_device_vram(
        base,
        target,
        _config(
            no_builtin_seeds=True,
            disable_builtin_a_strings=True,
            stage_s_a_string_max_rules=100,
            a_string_payload_rule_count=300,
            max_depth=1,
            target_hours=0.000001,
            topn_seeds=False,
            token_strip=False,
            minimize_rules=False,
        ),
        _device(),
    )

    assert report["a_string_payload_rule_count"] == 300
    # Stage S candidate count is capped by the configured combined budget.
    assert report["stage_s_candidate_estimate"] == 100
    assert report["candidate_source_estimate"] == 100
    assert any("exceeds the configured Stage S limit" in error for error in report["input_errors"])
