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
        'AR"wednesday"',  # 9 bytes; position 27 ends exactly at byte position 35
        'AW"😀"',          # 4 UTF-8 bytes; position 32 ends exactly at byte position 35
    )
    for atom in valid_atoms:
        parsed = parse_hashcat_rule(atom)
        assert parsed.valid, (atom, parsed.reason)
        assert validate_rule_for_gpu(atom)

    assert not parse_hashcat_rule('A2"unterminated').valid
    assert not parse_hashcat_rule('A2""').valid
    assert not parse_hashcat_rule('AW"wednesday"').valid
    assert not parse_hashcat_rule('AY"asdfgh"').valid
    assert not parse_hashcat_rule('AX"😀"').valid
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
    # This phrase is an explicit curated seed, not a TARGET-derived fragment.
    assert "hello world" in decoded
    assert "not-a-curated-target-token" not in decoded


def test_a_string_curated_inventory_is_bounded_and_utf8_even_for_legacy_codec() -> None:
    from rulest.a_string_family import (
        A_STRING_MAX_PAYLOAD_BYTES, CURATED_A_STRING_PAYLOADS,
        DEFAULT_STAGE_S_A_STRING_MAX_RULES, MAX_STAGE_S_A_STRING_RULES,
        count_a_string_rules, select_top_a_string_payloads,
    )

    selected = select_top_a_string_payloads(["a target-only word"], encoding="latin-1")
    assert selected == list(CURATED_A_STRING_PAYLOADS)
    assert all(1 <= len(payload) <= A_STRING_MAX_PAYLOAD_BYTES for payload in selected)
    assert MAX_STAGE_S_A_STRING_RULES == count_a_string_rules(selected)
    assert MAX_STAGE_S_A_STRING_RULES == 196_810
    assert MAX_STAGE_S_A_STRING_RULES >= 120_000
    assert any("😀".encode("utf-8") in payload for payload in selected)
    assert len(selected) >= 3_244
    assert DEFAULT_STAGE_S_A_STRING_MAX_RULES == 0  # 0 = unlimited


def test_a_string_inventory_covers_multilingual_unicode_and_composed_emoji() -> None:
    from rulest.a_string_family import (
        CURATED_A_STRING_PAYLOADS, DEFAULT_STAGE_S_A_STRING_MAX_RULES,
        count_a_string_rules, select_top_a_string_payloads,
    )

    payloads = select_top_a_string_payloads(max_rules=DEFAULT_STAGE_S_A_STRING_MAX_RULES)
    decoded = {value.decode("utf-8") for value in payloads}
    assert count_a_string_rules(payloads) == 196_810
    for value in (
        "password", "hello world", "welcome home", "2026", "0101",
        "😀", "🫠", "👨‍👩‍👧‍👦", "🏳️‍🌈", "€", "→",
        "Ж", "ش", "अ", "あ", "一", "가", "مرحبا بالعالم",
    ):
        assert value in decoded, value
    assert len(CURATED_A_STRING_PAYLOADS) == len(payloads)


def test_a_string_position_boundary_is_based_on_utf8_bytes() -> None:
    import pytest
    from utilities.hashcat_rule_ops import (
        build_hashcat_string_insert_rule, parse_hashcat_string_insert,
    )
    from utilities.hashcat_rule_validation import parse_hashcat_rule

    # 9-byte ASCII payload: max position is 27 (base-36 'R').
    assert parse_hashcat_string_insert('AR"wednesday"') == (27, b"wednesday")
    assert parse_hashcat_rule('AR"wednesday"').valid
    with pytest.raises(ValueError):
        parse_hashcat_string_insert('AW"wednesday"')
    with pytest.raises(ValueError):
        build_hashcat_string_insert_rule(28, b"wednesday")
    assert build_hashcat_string_insert_rule(27, b"wednesday") == 'AR"wednesday"'

    # Emoji uses four UTF-8 bytes, not one Unicode code point.
    assert parse_hashcat_string_insert('AW"😀"') == (32, "😀".encode("utf-8"))
    assert parse_hashcat_rule('AW"😀"').valid
    with pytest.raises(ValueError):
        parse_hashcat_string_insert('AX"😀"')

    # The same boundary must apply to the exported escaped-byte representation.
    assert not parse_hashcat_rule(r'AW/\x77\x65\x64\x6e\x65\x73\x64\x61\x79/').valid
    assert not parse_hashcat_rule(r'AY/\x61\x73\x64\x66\x67\x68/').valid
    assert not parse_hashcat_rule(r'AZ/\x31\x31\x31\x31\x31\x31/').valid


def test_complete_a_string_family_emits_only_hashcat_valid_rules() -> None:
    from rulest.a_string_family import (
        CURATED_A_STRING_PAYLOADS, MAX_STAGE_S_A_STRING_RULES,
        count_a_string_rules, iter_a_string_rule_batches,
    )
    from utilities.hashcat_rule_validation import parse_hashcat_rule

    emitted = 0
    for batch in iter_a_string_rule_batches(
        CURATED_A_STRING_PAYLOADS, max_rules=MAX_STAGE_S_A_STRING_RULES,
        batch_size=8_192,
    ):
        for rule in batch:
            parsed = parse_hashcat_rule(rule)
            assert parsed.valid, (rule, parsed.reason)
            assert parsed.operation_count <= 31
            emitted += 1
    assert emitted == 196_810 == count_a_string_rules(CURATED_A_STRING_PAYLOADS)


def test_token_strip_does_not_generate_a_string_family() -> None:
    from rulest.token_strip import extract_token_strip_rules

    targets = ['Password'] * 8
    rules = extract_token_strip_rules(
        targets, {'password'}, max_depth=1, min_stem_len=1,
        workers=1, chunk_size=2, start_method='spawn', max_rules=3_700,
        backend="cpu",
    )
    assert len(rules) <= 3_700
    assert rules
    assert not any(rule.startswith('A') for rule in rules)

    unlimited_rules = extract_token_strip_rules(
        targets, {'password'}, max_depth=1, min_stem_len=1,
        workers=1, chunk_size=2, start_method='spawn', max_rules=0,
        backend="cpu",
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


def test_stage_s_a_string_family_is_unlimited_by_default_and_has_optional_cap() -> None:
    from pathlib import Path
    from rulest.a_string_family import (
        DEFAULT_STAGE_S_A_STRING_MAX_RULES, MAX_STAGE_S_A_STRING_RULES,
    )
    from rulest.token_strip import DEFAULT_TOKEN_STRIP_MAX_RULES

    root = Path(__file__).resolve().parents[1]
    cli = (root / "rulest" / "cli.py").read_text(encoding="utf-8")
    web = (root / "web" / "index.html").read_text(encoding="utf-8")
    assert DEFAULT_STAGE_S_A_STRING_MAX_RULES == 0
    assert MAX_STAGE_S_A_STRING_RULES == 196_810  # built-in inventory size, not a global cap
    assert DEFAULT_TOKEN_STRIP_MAX_RULES == 0
    assert "default=DEFAULT_STAGE_S_A_STRING_MAX_RULES" in cli
    assert "0 = unlimited (default)" in cli
    assert "--stage-s-a-string-max-rules" in cli
    assert "--disable-stage-s-a-strings" in cli
    assert 'min="0" step="1" value="0" id="stage_s_a_string_max_rules"' in web
    assert "0 = unlimited (default)" in web
    assert 'min="0" step="10000" value="0" id="token_strip_max_rules"' in web
    assert "0 = unlimited" in web
    assert 'id="disable_builtin_a_strings"' in web


def test_a_string_batches_stream_all_positions_without_expanding_full_pool() -> None:
    from rulest.a_string_family import iter_a_string_rule_batches
    from utilities.hashcat_rule_ops import parse_hashcat_string_insert

    payloads = [b"dragon", b"hello world"]
    batches = list(iter_a_string_rule_batches(payloads, max_rules=59, batch_size=32))
    assert [len(batch) for batch in batches] == [32, 27]
    rules = [rule for batch in batches for rule in batch]
    assert len(rules) == 59
    assert len(set(rules)) == 59
    parsed = [parse_hashcat_string_insert(rule) for rule in rules]
    assert {position for position, _payload in parsed[:32]} == set(range(31)) | {None}
    assert all(payload == b"dragon" for _position, payload in parsed[:32])
    assert {position for position, _payload in parsed[32:]} == set(range(26)) | {None}
    assert all(payload == b"hello world" for _position, payload in parsed[32:])


def test_a_string_rule_batch_packs_repeated_payloads_once() -> None:
    from rulest.a_string_family import pack_a_string_rule_batch, iter_a_string_rule_batches

    rules = next(iter_a_string_rule_batches([b"dragon", b"hello world"], max_rules=59, batch_size=59))
    packed_bytes, offsets, lengths, payload_ids, positions = pack_a_string_rule_batch(rules)

    assert packed_bytes == b"dragonhello world"
    assert offsets == [0, 6]
    assert lengths == [6, 11]
    assert payload_ids == [0] * 32 + [1] * 27
    assert positions == list(range(31)) + [-1] + list(range(26)) + [-1]


def test_gpu_engine_stage_s_a_family_executes_specialized_streamed_batches(monkeypatch) -> None:
    from collections import Counter
    from types import SimpleNamespace
    from rulest.gpu_engine import GPUEngine

    calls = []
    dummy = SimpleNamespace(
        bloom_buf=object(), program=object(), kernel_a_string=object(),
        _base_words_precomputed=None, _base_word_device_buffers=None,
        params={"WORDS_PER_BATCH": 5000, "SINGLE_MAX_WORK_ITEMS": 262144},
        local_work_size=64,
        set_base_words=lambda _words: None,
        _ensure_base_word_device_buffers=lambda: False,
        prepare_words_data=lambda words: {"num_words": len(words)},
    )

    def evaluate(_bd, rules, packed, **kwargs):
        calls.append((tuple(rules), packed))
        return Counter({rules[0]: 1})

    dummy._run_a_string_kernel = evaluate
    hits = GPUEngine.process_a_string_family(
        dummy, ["password"], [b"d", b"h"], object(),
        max_rules=74, batch_size=37, _silent=True,
    )
    assert len(calls) == 2
    assert all(len(batch) == 37 for batch, _packed in calls)
    assert len(hits) == 2
    assert all(rule.startswith("A") for rule in hits)
    assert calls[0][1][0] == b"d"
    assert calls[1][1][0] == b"h"
    assert calls[0][1][3] == [0] * 37
    assert calls[0][1][4] == list(range(36)) + [-1]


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



def test_a_string_builder_prefers_literal_utf8_and_keeps_escape_fallback():
    from utilities.hashcat_rule_ops import (
        build_hashcat_string_insert_rule,
        parse_hashcat_string_insert,
    )
    from utilities.hashcat_rule_validation import (
        parse_hashcat_rule,
        validate_rule_for_gpu,
    )

    cases = (
        (b"password", 'A0"password"'),
        ("hello world".encode("utf-8"), 'A2"hello world"'),
        ("😀".encode("utf-8"), 'A3"😀"'),
    )
    for payload, expected in cases:
        rule = build_hashcat_string_insert_rule(0 if payload == b"password" else (2 if payload.startswith(b"hello") else 3), payload)
        assert rule == expected
        assert parse_hashcat_string_insert(rule)[1] == payload
        parsed = parse_hashcat_rule(rule)
        assert parsed.valid
        assert parsed.operation_count == len(payload)
        assert validate_rule_for_gpu(rule)

    # Backslashes and line-breaking/control bytes remain escaped so a payload
    # cannot accidentally become rule syntax or spill into another line.
    escaped = build_hashcat_string_insert_rule(0, b"back\\slash")
    assert r"\x5c" in escaped
    assert parse_hashcat_string_insert(escaped)[1] == b"back\\slash"
    multiline = build_hashcat_string_insert_rule(0, b"a\nb")
    assert r"\x0a" in multiline
    assert parse_hashcat_string_insert(multiline)[1] == b"a\nb"


def test_hashcat_operation_count_is_utf8_byte_oriented_and_detects_over_budget():
    from utilities.hashcat_rule_validation import hashcat_rule_operation_count, validate_rule_for_gpu

    unicode_rule = 'A0"😀"'
    assert hashcat_rule_operation_count(unicode_rule) == 4
    assert validate_rule_for_gpu(unicode_rule)

    oversized = 'A0"' + ('x' * 31) + '" u'
    assert hashcat_rule_operation_count(oversized) == 32
    assert not validate_rule_for_gpu(oversized)



def test_concentrator_defaults_to_full_255_byte_rule_lines_for_a_strings(tmp_path):
    from programs.concentrator import gpu_validate_rules, process_single_file

    # 31 UTF-8 bytes are exactly Hashcat's operation limit, but the A atom's
    # delimiters and position make its serialized source line longer than 31.
    rule = 'A0"' + ('x' * 31) + '"'
    assert len(rule.encode("utf-8")) > 31
    assert gpu_validate_rules([rule]) == [True]

    path = tmp_path / "long-a.rule"
    path.write_text(rule + "\n", encoding="utf-8")
    _operators, rules, _comments = process_single_file(str(path), 255)
    assert rules[rule] == 1


def test_concentrator_and_control_center_share_the_255_byte_default():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    concentrator = (root / "programs" / "concentrator.py").read_text(encoding="utf-8")
    app = (root / "programs" / "app.py").read_text(encoding="utf-8")
    ui = (root / "web" / "index.html").read_text(encoding="utf-8")
    assert "type=int, default=HASHCAT_MAX_RULE_LINE_BYTES" in concentrator
    assert "'max_length': 255" in concentrator
    assert '_int_option(options, "max_length", 255, 1, 255)' in app
    assert 'id="conc_max_length" type="number" min="1" max="255" value="255"' in ui
