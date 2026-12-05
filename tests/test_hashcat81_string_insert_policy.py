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


def test_stage_s_a_string_family_is_bounded_and_corpus_aware() -> None:
    from rulest.a_string_family import generate_top_a_string_rules
    from utilities.hashcat_rule_ops import parse_hashcat_string_insert

    targets = (
        ['SummerHoliday2025', 'dragonfruit2024', 'welcome to the jungle',
         'prefix hello world inserted suffix beyond thirty one bytes',
         'company2024', 'password123', 'letmein'] * 12
    )
    rules = generate_top_a_string_rules(targets, max_rules=37_000, rule_fraction=1.0)

    assert len(rules) <= 37_000
    assert len(rules) == len(set(rules))
    assert all(rule.startswith('A') for rule in rules)
    payloads = {parse_hashcat_string_insert(rule)[1] for rule in rules[::37]}
    decoded = {payload.decode('utf-8', errors='replace') for payload in payloads}
    # The family is not a year-only list: corpus-derived fragments and common
    # password strings are represented alongside broad numeric variants.
    assert any('dragon' in item.lower() for item in decoded)
    assert any('welcome' in item.lower() for item in decoded)
    assert any('password' in item.lower() for item in decoded)
    assert any(item.isdigit() for item in decoded)
    # Multi-word payloads are sampled across whitespace boundaries, not only
    # as whole short TARGET lines or as isolated word tokens.
    assert any('hello world' in item.lower() for item in decoded)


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


def test_stage_s_a_string_family_is_budgeted_separately_from_token_strip() -> None:
    from pathlib import Path
    from rulest.a_string_family import DEFAULT_STAGE_S_A_STRING_MAX_RULES
    from rulest.token_strip import DEFAULT_TOKEN_STRIP_MAX_RULES

    root = Path(__file__).resolve().parents[1]
    cli = (root / 'rulest' / 'cli.py').read_text(encoding='utf-8')
    web = (root / 'web' / 'index.html').read_text(encoding='utf-8')
    assert DEFAULT_STAGE_S_A_STRING_MAX_RULES == 500_000
    assert DEFAULT_TOKEN_STRIP_MAX_RULES == 2_500_000
    assert "default=500_000" in cli
    assert "--stage-s-a-string-max-rules" in cli
    assert "--disable-stage-s-a-strings" in cli
    assert 'max="2500000" step="10000" value="2500000" id="token_strip_max_rules"' in web
    assert 'max="2500000" step="1" value="500000" id="stage_s_a_string_max_rules"' in web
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
