from __future__ import annotations

from utilities.hashcat_rule_ops import (
    apply_hashcat_string_insert,
    build_hashcat_string_insert_rule,
    extract_hashcat_string_insert_rules,
    parse_hashcat_string_insert,
)
from utilities.hashcat_rule_validation import parse_hashcat_rule
from rulest.rulestripper import _extract_hashcat8_mode
from rulest.token_strip import _process_one_word_p0, extract_token_strip_rules


def _payload_from_rule(rule: str) -> bytes:
    return parse_hashcat_string_insert(rule)[1]


def test_a_string_extraction_is_data_driven_for_arbitrary_payload_and_space():
    rules = extract_hashcat_string_insert_rules("hehello worldllo", {"hello"})
    assert len(rules) == 1
    rule = next(iter(rules))
    assert _payload_from_rule(rule) == b"hello world"
    assert parse_hashcat_rule(rule).valid
    assert bytes(apply_hashcat_string_insert(b"hello", rule)) == b"hehello worldllo"


def test_a_string_extraction_chooses_delimiter_not_present_in_payload():
    target = 'hefoo"barllo'
    rules = extract_hashcat_string_insert_rules(target, {"hello"})
    assert len(rules) == 1
    rule = next(iter(rules))
    assert 'A2!' in rule
    assert _payload_from_rule(rule) == b'foo"bar'
    assert bytes(apply_hashcat_string_insert(b"hello", rule)) == target.encode("utf-8")


def test_a_string_extraction_supports_utf8_payload_and_single_byte_base_stem():
    target = "a맕맕"
    rules = extract_hashcat_string_insert_rules(target, {"a"})
    assert len(rules) == 1
    rule = next(iter(rules))
    assert _payload_from_rule(rule) == "맕맕".encode("utf-8")
    assert bytes(apply_hashcat_string_insert(b"a", rule)) == target.encode("utf-8")


def test_a_string_extraction_uses_z_for_append_after_long_base_word():
    base = "a" * 40
    rules = extract_hashcat_string_insert_rules(base + "xyz", {base})
    assert rules == {build_hashcat_string_insert_rule(None, b"xyz")}


def test_a_string_extraction_obeys_hashcat_31_byte_operation_limit():
    base = "stem"
    valid = extract_hashcat_string_insert_rules(base + "x" * 31, {base})
    invalid = extract_hashcat_string_insert_rules(base + "x" * 32, {base})
    assert len(valid) == 1
    assert _payload_from_rule(next(iter(valid))) == b"x" * 31
    assert not invalid


def test_rulestripper_a_extraction_does_not_apply_token_strip_min_stem_limit():
    target = 'hefoo"barllo'
    rules = _extract_hashcat8_mode(target, {"hello"}, 1, 100)
    assert len(rules) == 1
    assert _payload_from_rule(next(iter(rules))) == b'foo"bar'


def test_rulest_stage0_finds_non_sample_a_strings_even_with_token_strip_disabled():
    rules = extract_token_strip_rules(
        ["hehello worldllo"],
        {"hello"},
        max_depth=1,
        min_stem_len=20,
        workers=1,
        chunk_size=1,
        start_method="fork",
        string_insert_only=True,
    )
    assert len(rules) == 1
    rule = rules[0]
    assert _payload_from_rule(rule) == b"hello world"
    assert bytes(apply_hashcat_string_insert(b"hello", rule)) == b"hehello worldllo"


def test_rulest_token_strip_also_extracts_a_strings_below_its_min_stem_preference():
    rules = _process_one_word_p0(
        "cXYZat", {"cat"}, max_depth=1, min_len=10,
        max_amb=0, max_pre=0, max_suf=0,
    )
    assert len(rules) == 1
    rule = next(iter(rules))
    assert _payload_from_rule(rule) == b"XYZ"
    assert bytes(apply_hashcat_string_insert(b"cat", rule)) == b"cXYZat"


def test_global_gpu_rule_generator_does_not_offer_fixed_a_string_samples():
    from rulest.kernel_source import GPUCompatibleRulesGenerator
    rules = GPUCompatibleRulesGenerator().generate_gpu_compatible_rules()
    assert not any(rule.startswith("A") for rule in rules)


def test_a_string_extraction_uses_the_wordlist_byte_encoding():
    # RULEOPS' legacy wordlist loader stores arbitrary bytes as Latin-1 text.
    base = "café"
    target = "caçfé"
    rules = extract_hashcat_string_insert_rules(
        target, {base}, encoding="latin-1",
    )
    assert len(rules) == 1
    rule = next(iter(rules))
    assert _payload_from_rule(rule) == b"\xe7"
    assert bytes(apply_hashcat_string_insert(base.encode("latin-1"), rule)) == target.encode("latin-1")


def test_a_string_only_stage0_respects_target_word_encoding():
    rules = _process_one_word_p0(
        "caçfé", {"café"}, max_depth=1, min_len=4,
        max_amb=0, max_pre=0, max_suf=0,
        string_insert_only=True, word_encoding="latin-1",
    )
    assert len(rules) == 1
    assert _payload_from_rule(next(iter(rules))) == b"\xe7"


def test_gpu_extractor_runs_a_string_stage_even_when_token_strip_is_off(monkeypatch):
    import rulest.extractor as extractor_module

    calls = []

    def fake_extract(*args, **kwargs):
        calls.append(kwargs)
        return ['A2"\\x78\\x79"']

    polls = iter((False, False, False, True))
    monkeypatch.setattr(extractor_module, "extract_token_strip_rules", fake_extract)
    monkeypatch.setattr(extractor_module._kb, "poll", lambda: next(polls))

    extractor = extractor_module.GPUExtractor(
        base_count=1, target_count=1, max_depth=3, token_strip=False,
    )
    extractor.load_seed_rules = lambda: []
    extractor.extract_rules(["hello"], ["hexyllo"])

    assert len(calls) == 1
    assert calls[0]["string_insert_only"] is True
    assert calls[0]["max_depth"] == 1
    assert calls[0]["min_stem_len"] == 1


def test_a_string_extraction_supports_numeric_position_35():
    base = "a" * 40
    target = "a" * 35 + "X" + "a" * 5
    rules = extract_hashcat_string_insert_rules(target, {base})
    assert len(rules) == 1
    rule = next(iter(rules))
    position, payload = parse_hashcat_string_insert(rule)
    assert position == 35
    assert payload == b"X"


def test_a_string_builder_finds_delimiter_even_when_payload_has_all_punctuation():
    from utilities.hashcat_rule_ops import _A_STRING_PREFERRED_DELIMITERS
    payload = _A_STRING_PREFERRED_DELIMITERS.encode("ascii")
    rule = build_hashcat_string_insert_rule(0, payload)
    assert parse_hashcat_rule(rule).valid
    assert _payload_from_rule(rule) == payload


def test_a_string_only_stage0_works_with_spawn_workers():
    rules = extract_token_strip_rules(
        ["hehello worldllo"],
        {"hello"},
        max_depth=1,
        min_stem_len=50,
        workers=1,
        chunk_size=1,
        start_method="spawn",
        string_insert_only=True,
    )
    assert len(rules) == 1
    assert _payload_from_rule(rules[0]) == b"hello world"
