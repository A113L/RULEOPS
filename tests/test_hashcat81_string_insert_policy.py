from __future__ import annotations


def test_a_string_syntax_and_runtime_support() -> None:
    from utilities.hashcat_rule_validation import parse_hashcat_rule, validate_rule_for_gpu
    from utilities.rule_helper import apply_hashcat_rule

    valid_atoms = (
        'A2"xy"',
        'A2"hello world"',
        r'A2/hello\x20world/',
        'Az"suffix"',
        'A2"맕맕"',
    )
    for atom in valid_atoms:
        parsed = parse_hashcat_rule(atom)
        assert parsed.valid, (atom, parsed.reason)
        assert validate_rule_for_gpu(atom)

    assert not parse_hashcat_rule('A2"unterminated').valid
    assert not parse_hashcat_rule('A2""').valid
    assert apply_hashcat_rule('hello', 'A2"world"')['result'] == 'heworldllo'


def test_stage_s_a_string_family_uses_only_curated_top_strings_and_unicode() -> None:
    from rulest.a_string_family import generate_top_a_string_rules
    from utilities.hashcat_rule_ops import parse_hashcat_string_insert

    # TARGET is deliberately full of unique material; the curated family must
    # not mine those arbitrary words or multi-word substrings.
    targets = (
        ["dragonfruit2024", "company2024", "welcome to the jungle",
         "prefix hello world inserted suffix", "not-a-curated-target-token"] * 50
    )
    rules = generate_top_a_string_rules(targets, max_rules=120_000, rule_fraction=1.0)

    assert len(rules) <= 120_000
    assert len(rules) == len(set(rules))
    assert all(rule.startswith("A") for rule in rules)
    payloads = {parse_hashcat_string_insert(rule)[1] for rule in rules}
    decoded = {payload.decode("utf-8", errors="strict") for payload in payloads}
    assert "dragon" in decoded
    assert "welcome" in decoded
    assert "password" in decoded
    assert any(item.isdigit() and len(item) == 4 for item in decoded)
    assert "0101" in decoded
    assert "😀" in decoded
    assert "❤️" in decoded
    assert "✓" in decoded
    assert "™" in decoded
    assert "dragonfruit2024" not in decoded
    assert "hello world" not in decoded
    assert "not-a-curated-target-token" not in decoded


def test_a_string_curated_inventory_is_bounded_and_utf8_even_for_legacy_codec() -> None:
    from rulest.a_string_family import (
        A_STRING_MAX_PAYLOAD_BYTES, A_STRING_RULES_PER_PAYLOAD,
        CURATED_A_STRING_PAYLOADS, DEFAULT_STAGE_S_A_STRING_MAX_RULES,
        MAX_STAGE_S_A_STRING_RULES,
        select_top_a_string_payloads,
    )

    selected = select_top_a_string_payloads(["a target-only word"], encoding="latin-1")
    assert selected == list(CURATED_A_STRING_PAYLOADS)
    assert all(1 <= len(payload) <= A_STRING_MAX_PAYLOAD_BYTES for payload in selected)
    assert MAX_STAGE_S_A_STRING_RULES == len(selected) * A_STRING_RULES_PER_PAYLOAD
    assert MAX_STAGE_S_A_STRING_RULES >= 120_000
    assert any("😀".encode("utf-8") in payload for payload in selected)
    assert len(selected) >= 3_244
    assert DEFAULT_STAGE_S_A_STRING_MAX_RULES == MAX_STAGE_S_A_STRING_RULES


def test_a_string_inventory_covers_multilingual_unicode_and_composed_emoji() -> None:
    from rulest.a_string_family import (
        A_STRING_RULES_PER_PAYLOAD, CURATED_A_STRING_PAYLOADS,
        DEFAULT_STAGE_S_A_STRING_MAX_RULES, select_top_a_string_payloads,
    )

    payloads = select_top_a_string_payloads(max_rules=DEFAULT_STAGE_S_A_STRING_MAX_RULES)
    decoded = {value.decode("utf-8") for value in payloads}
    assert len(payloads) * A_STRING_RULES_PER_PAYLOAD == 213_675
    for value in (
        "password", "hello world", "welcome home", "2026", "0101",
        "😀", "🫠", "👨‍👩‍👧‍👦", "🏳️‍🌈", "€", "→",
        "Ж", "ش", "अ", "あ", "一", "가", "مرحبا بالعالم",
    ):
        assert value in decoded, value
    assert len(CURATED_A_STRING_PAYLOADS) == len(payloads)


def test_token_strip_does_not_generate_a_string_family() -> None:
    from rulest.token_strip import extract_token_strip_rules

    targets = ['Password'] * 8
    rules = extract_token_strip_rules(
        targets, {'password'}, max_depth=1, min_stem_len=1,
        workers=1, chunk_size=2, start_method='spawn', max_rules=3_700,
    )
    assert len(rules) <= 3_700
    assert rules
    assert not any(rule.startswith('A') for rule in rules)

    unlimited_rules = extract_token_strip_rules(
        targets, {'password'}, max_depth=1, min_stem_len=1,
        workers=1, chunk_size=2, start_method='spawn', max_rules=0,
    )
    assert unlimited_rules
    assert not any(rule.startswith('A') for rule in unlimited_rules)


def test_rulestripper_does_not_exhaustively_reverse_extract_a_strings() -> None:
    from rulest.rulestripper import _extract_hashcat8_mode
    assert not any(rule.startswith('A') for rule in _extract_hashcat8_mode('hehello worldllo', {'hello'}, 1, 1))


def test_rule_builder_remains_available_but_reverse_extractor_is_not() -> None:
    import utilities.hashcat_rule_ops as rule_ops

    assert hasattr(rule_ops, 'build_hashcat_string_insert_rule')
    assert not hasattr(rule_ops, 'extract_hashcat_string_insert_rules')


def test_global_gpu_rule_generator_does_not_duplicate_dynamic_a_family() -> None:
    from rulest.kernel_source import GPUCompatibleRulesGenerator

    generated = GPUCompatibleRulesGenerator().generate_gpu_compatible_rules()
    assert not any(rule.startswith('A') for rule in generated)


def test_stage_s_a_string_family_is_bounded_separately_from_unlimited_token_strip() -> None:
    from pathlib import Path
    from rulest.a_string_family import (
        DEFAULT_STAGE_S_A_STRING_MAX_RULES, MAX_STAGE_S_A_STRING_RULES,
    )
    from rulest.token_strip import DEFAULT_TOKEN_STRIP_MAX_RULES

    root = Path(__file__).resolve().parents[1]
    cli = (root / "rulest" / "cli.py").read_text(encoding="utf-8")
    web = (root / "web" / "index.html").read_text(encoding="utf-8")
    assert DEFAULT_STAGE_S_A_STRING_MAX_RULES == MAX_STAGE_S_A_STRING_RULES
    assert DEFAULT_TOKEN_STRIP_MAX_RULES == 0
    assert "default=DEFAULT_STAGE_S_A_STRING_MAX_RULES" in cli
    assert "--stage-s-a-string-max-rules" in cli
    assert "--disable-stage-s-a-strings" in cli
    assert 'max="213675" step="37" value="213675" id="stage_s_a_string_max_rules"' in web
    assert 'min="0" step="10000" value="0" id="token_strip_max_rules"' in web
    assert "0 = unlimited" in web
    assert 'id="stage_s_a_string_enabled"' in web


def test_a_string_batches_stream_all_positions_without_expanding_full_pool() -> None:
    from rulest.a_string_family import iter_a_string_rule_batches
    from utilities.hashcat_rule_ops import parse_hashcat_string_insert

    payloads = [b"dragon", b"hello world"]
    batches = list(iter_a_string_rule_batches(payloads, max_rules=74, batch_size=37))
    assert [len(batch) for batch in batches] == [37, 37]
    rules = [rule for batch in batches for rule in batch]
    assert len(rules) == 74
    assert len(set(rules)) == 74
    parsed = [parse_hashcat_string_insert(rule) for rule in rules]
    assert {position for position, _payload in parsed[:37]} == set(range(36)) | {None}
    assert all(payload == b"dragon" for _position, payload in parsed[:37])
    assert all(payload == b"hello world" for _position, payload in parsed[37:])


def test_gpu_engine_stage_s_a_family_executes_streamed_batches(monkeypatch) -> None:
    from collections import Counter
    from types import SimpleNamespace
    from rulest.gpu_engine import GPUEngine

    calls = []
    dummy = SimpleNamespace(
        bloom_buf=object(), program=object(), _base_words_precomputed=None,
        set_base_words=lambda words: setattr(dummy, "_base_words_precomputed", (words,)),
    )
    def evaluate(_base, rules, _bloom, **kwargs):
        calls.append(tuple(rules))
        return Counter({rules[0]: 1})
    dummy.process_all_words_single_rule = evaluate
    hits = GPUEngine.process_a_string_family(
        dummy, ["password"], [b"dragon", b"hello"], object(),
        max_rules=74, batch_size=37, _silent=True,
    )
    assert len(calls) == 2
    assert all(len(batch) == 37 for batch in calls)
    assert len(hits) == 2
    assert all(rule.startswith("A") for rule in hits)


def test_stage_s_a_string_family_is_not_inserted_into_stage0_or_stage1() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    extractor = (root / "rulest" / "extractor.py").read_text(encoding="utf-8")
    token_strip = (root / "rulest" / "token_strip.py").read_text(encoding="utf-8")
    stage_s = extractor.index("STAGE S — Seed Extraction")
    stage1 = extractor.index("STAGE 1 — Single Rule Search")
    assert stage_s > stage1
    assert "process_a_string_family" in extractor[stage_s:]
    assert "generate_top_a_string_rules" not in token_strip
