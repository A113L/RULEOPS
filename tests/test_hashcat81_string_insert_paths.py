from __future__ import annotations

from argparse import Namespace


def test_a_operator_parsing_and_hashcat_delimiter_semantics() -> None:
    from utilities.hashcat_rule_validation import (
        parse_hashcat_rule, tokenize_hashcat_rule, validate_rule_for_gpu,
    )

    escaped_close_chain = r'A2"foo\x22u'
    parsed = parse_hashcat_rule(escaped_close_chain)
    assert parsed.valid, parsed.reason
    assert tokenize_hashcat_rule(escaped_close_chain) == (r'A2"foo\x22', 'u')
    assert validate_rule_for_gpu(escaped_close_chain)

    # A different delimiter allows a literal quote byte inside the payload.
    assert parse_hashcat_rule(r'A2/\x22q/').valid
    assert validate_rule_for_gpu(r'A2/\x22q/')

    # A space may be the delimiter and must survive file-line trimming.
    spaced = 'A2 x '
    assert parse_hashcat_rule(spaced).valid
    assert tokenize_hashcat_rule(spaced) == (spaced,)
    assert validate_rule_for_gpu(spaced)

    # An escaped delimiter at the beginning closes an empty payload, invalid.
    assert not parse_hashcat_rule(r'A2"\x22').valid


def test_a_operator_executes_across_cpu_programs_and_rule_helper() -> None:
    from programs.concentrator import (
        _min_apply_single, _min_apply_chain, HashcatRuleCleaner, _rule_tokens,
    )
    from programs.minimizer import apply_chain as minimizer_apply_chain
    from rulest.common import py_apply_chain as rulest_apply_chain
    from rulest.rulestripper import py_apply_chain as rulestripper_apply_chain
    from utilities.hashcat_rule_format import expand_hashcat_rule
    from utilities.rule_helper import apply_hashcat_rule
    from utilities.hashcat_rule_validation import parse_hashcat_rule

    atom = 'A2"x y"'
    assert parse_hashcat_rule(atom).valid
    assert _rule_tokens('A2 x ') == ['A2 x ']
    assert HashcatRuleCleaner.validate_rule('A2 x ')
    assert expand_hashcat_rule(atom) == atom

    expected = 'hex yllo'
    assert rulest_apply_chain(atom, 'hello') == expected
    assert rulestripper_apply_chain(atom, 'hello') == expected
    assert _min_apply_chain(atom, 'hello') == expected
    assert minimizer_apply_chain(atom, 'hello') == expected
    assert _min_apply_single(atom, 'hello') == expected
    assert apply_hashcat_rule('hello', atom)['result'] == expected

    # UTF-8 literal payloads and escaped bytes remain byte-exact in preview.
    assert apply_hashcat_rule('hello', 'A2"맕맕"')['result'] == 'he맕맕llo'
    assert apply_hashcat_rule('hello', r'A2/hello\x20world/') ['result'] == 'hehello worldllo'


def test_a_operator_is_supported_by_ranker_celf_and_aether_loaders(tmp_path) -> None:
    from rule_ranker.ranker import load_rules
    from rule_ranker.ranker_postprocess import load_candidate_rules
    from rulest.celf_seed_rules import load_celf_seed_rules
    from utilities.aether_validation import validate_rule_file
    from utilities.hashcat_rule_validation import validate_rule_for_gpu

    rules_path = tmp_path / 'a_string.rule'
    rules_path.write_text(
        'A2 x \nA2"맕맕"\nA2"foo\\x22u\nA2"unterminated\nc\n',
        encoding='utf-8',
    )
    valid = ['A2 x ', 'A2"맕맕"', 'A2"foo\\x22u', 'c']
    assert all(validate_rule_for_gpu(rule) for rule in valid)

    ranked = load_rules(str(rules_path))
    assert {item['rule_data'] for item in ranked} == set(valid)

    candidate_rules = load_candidate_rules(Namespace(
        rules_file=str(rules_path), ranking_csv=None, candidates=None,
    ))
    assert set(candidate_rules) == set(valid)

    celf_rules, stats = load_celf_seed_rules([rules_path], max_rules=10)
    assert set(celf_rules) == set(valid)
    assert stats.valid == len(valid)

    from rulest.extractor import GPUExtractor
    from rulest.common import HashcatRuleValidator
    extractor = GPUExtractor.__new__(GPUExtractor)
    extractor.seed_rules_file = str(rules_path)
    extractor.validator = HashcatRuleValidator()
    assert set(extractor.load_seed_rules()) == set(valid)

    report = validate_rule_file(rules_path)
    assert report['summary']['benchmarkable_rules'] == len(valid)
    assert report['summary']['invalid_rules'] == 1
    assert report['summary']['unsupported_rules'] == 0


def test_a_operator_opencl_interpreters_include_real_execution_branches() -> None:
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sources = {
        'Aether': (root / 'programs' / 'aether.py').read_text(encoding='utf-8'),
        'Rule Ranker': (root / 'rule_ranker' / 'ranker.py').read_text(encoding='utf-8'),
        'CELF': (root / 'rule_ranker' / 'celf_recompute_gpu.py').read_text(encoding='utf-8'),
        'RULEST': (root / 'rulest' / 'kernel_source.py').read_text(encoding='utf-8'),
    }
    assert "cmd_char == 'A'" in sources['Aether']
    assert "cmd_char == 'A'" in sources['Rule Ranker']
    assert "cmd_char == 'A'" in sources['CELF']
    assert "cmd == 'A'" in sources['RULEST']


def test_rulestripper_does_not_exhaustively_reverse_extract_a_strings() -> None:
    from rulest.rulestripper import _extract_hashcat8_mode
    assert not any(rule.startswith('A') for rule in _extract_hashcat8_mode('hexyllo', {'hello'}, 1, 3))
    assert not any(rule.startswith('A') for rule in _extract_hashcat8_mode('helloxy', {'hello'}, 1, 3))
