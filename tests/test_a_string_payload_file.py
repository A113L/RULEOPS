from pathlib import Path

import pytest

from rulest.a_string_family import (
    A_STRING_MAX_PAYLOAD_BYTES,
    a_string_rule_count,
    count_a_string_rules,
    iter_a_string_rule_batches,
    load_a_string_payload_file,
    limit_a_string_payloads,
)


def test_user_payload_file_loads_literal_utf8_lines_preserves_whitespace_and_deduplicates(tmp_path):
    payload_file = tmp_path / "zxvnb"
    payload_file.write_bytes("\ufeffalpha\nżółw\n  padded  \n\nalpha\n".encode("utf-8"))

    payloads = load_a_string_payload_file(payload_file)

    assert payloads == [b"alpha", "żółw".encode("utf-8"), b"  padded  "]
    assert count_a_string_rules(payloads) == sum(a_string_rule_count(value) for value in payloads)


def test_user_payload_file_expands_to_all_hashcat_positions_plus_append(tmp_path):
    payload_file = tmp_path / "payloads.txt"
    payload_file.write_text("zxvnb\n", encoding="utf-8")

    payloads = load_a_string_payload_file(payload_file)
    rules = [rule for batch in iter_a_string_rule_batches(payloads) for rule in batch]

    assert len(rules) == 33  # 5 bytes: positions 0..31, plus append z
    assert rules[0].startswith("A0")
    assert rules[-1].startswith("Az")


def test_user_payload_file_checks_utf8_byte_length_not_character_count(tmp_path):
    payload_file = tmp_path / "unicode.txt"
    payload_file.write_text("😀" * 8, encoding="utf-8")  # 32 UTF-8 bytes

    with pytest.raises(ValueError, match="32 UTF-8 bytes"):
        load_a_string_payload_file(payload_file)

    payload_file.write_text("😀" * 7, encoding="utf-8")  # 28 UTF-8 bytes
    assert load_a_string_payload_file(payload_file) == [("😀" * 7).encode("utf-8")]
    assert A_STRING_MAX_PAYLOAD_BYTES == 31


def test_user_payload_file_rejects_invalid_utf8_nul_and_empty_input(tmp_path):
    payload_file = tmp_path / "payloads.txt"
    payload_file.write_bytes(b"valid\n\xff\n")
    with pytest.raises(ValueError, match="not valid UTF-8"):
        load_a_string_payload_file(payload_file)

    payload_file.write_bytes(b"valid\x00payload\n")
    with pytest.raises(ValueError, match="NUL byte"):
        load_a_string_payload_file(payload_file)

    payload_file.write_text("\n\r\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no non-empty payload lines"):
        load_a_string_payload_file(payload_file)


def test_runtime_rule_cap_truncates_file_priority_after_loading(tmp_path):
    payload_file = tmp_path / "payloads.txt"
    payload_file.write_text("a\nb\n", encoding="utf-8")

    payloads = load_a_string_payload_file(payload_file)
    assert payloads == [b"a", b"b"]
    assert limit_a_string_payloads(payloads, max_rules=37) == [b"a"]


def test_user_payload_file_enforces_atomic_rule_budget(tmp_path):
    payload_file = tmp_path / "payloads.txt"
    payload_file.write_text("a\nb\n", encoding="utf-8")

    with pytest.raises(ValueError, match="configured 37-rule limit"):
        load_a_string_payload_file(payload_file, max_rules=37)


def test_a_string_payload_input_is_independent_of_builtin_switches_in_pipeline():
    import inspect
    from rulest.extractor import GPUExtractor

    signature = inspect.signature(GPUExtractor)
    assert "a_string_payloads" in signature.parameters
    source = inspect.getsource(GPUExtractor.extract_rules)
    assert "stage_s_has_work = self.builtin_seeds or bool(self.a_string_payloads)" in source
    assert "self.builtin_seeds and self.stage_s_a_string_enabled" in source
    assert "User payload files are an independent Stage-S input" in source


def test_zero_rule_limit_means_unlimited_for_payload_file_and_expansion(tmp_path):
    payload_file = tmp_path / "many-payloads.txt"
    payload_file.write_text("a\nb\nc\n", encoding="utf-8")

    payloads = load_a_string_payload_file(payload_file, max_rules=0)
    assert payloads == [b"a", b"b", b"c"]
    rules = [rule for batch in iter_a_string_rule_batches(payloads, max_rules=0) for rule in batch]
    assert len(rules) == 3 * a_string_rule_count(b"a")


def test_zero_rule_limit_keeps_all_payloads_while_positive_limit_is_shared_cap():
    payloads = [b"a", b"b", b"c"]
    assert limit_a_string_payloads(payloads, max_rules=0) == payloads
    assert limit_a_string_payloads(payloads, max_rules=2 * a_string_rule_count(b"a")) == payloads[:2]
