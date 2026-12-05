from __future__ import annotations

from argparse import Namespace


def test_a_operator_parsing_and_hashcat_delimiter_semantics() -> None:
    from utilities.hashcat_rule_validation import parse_hashcat_rule, tokenize_hashcat_rule
    from utilities.hashcat_rule_ops import parse_hashcat_string_insert, apply_hashcat_string_insert

    # An escaped byte equal to the delimiter closes the A operand; it is not
    # inserted into the payload. Any following opcode starts a new atom.
    escaped_close_chain = r'A2"foo\x22u'
    parsed = parse_hashcat_rule(escaped_close_chain)
    assert parsed.valid, parsed.reason
    assert tokenize_hashcat_rule(escaped_close_chain) == (r'A2"foo\x22', 'u')
    assert parse_hashcat_string_insert(r'A2"foo\x22') == (2, b'foo')
    assert bytes(apply_hashcat_string_insert(b'hello', r'A2"foo\x22')) == b'hefoollo'

    # Use a different delimiter when the quote byte itself must be payload.
    assert parse_hashcat_string_insert(r'A2/\x22q/') == (2, b'"q')
    assert bytes(apply_hashcat_string_insert(b'hello', r'A2/\x22q/')) == b'he"qllo'

    # A space may be the delimiter and must survive file-line trimming.
    spaced = 'A2 x '
    assert parse_hashcat_rule(spaced).valid
    assert tokenize_hashcat_rule(spaced) == (spaced,)
    assert parse_hashcat_string_insert(spaced) == (2, b'x')
    assert bytes(apply_hashcat_string_insert(b'hello', spaced)) == b'hexllo'

    # The escaped delimiter at the beginning is an empty payload, which Hashcat
    # rejects rather than treating as a literal inserted quote.
    assert not parse_hashcat_rule(r'A2"\x22').valid


def test_a_operator_works_across_cpu_programs_and_rule_helper() -> None:
    from programs.concentrator import _min_apply_single, _min_apply_chain, HashcatRuleCleaner, _rule_tokens
    from programs.minimizer import apply_chain as minimizer_apply_chain
    from rulest.common import py_apply_chain as rulest_apply_chain
    from rulest.rulestripper import py_apply_chain as rulestripper_apply_chain
    from utilities.hashcat_rule_format import expand_hashcat_rule
    from utilities.rule_helper import apply_hashcat_rule

    atom = 'A2"x y"'
    expected = 'hex yllo'
    assert rulest_apply_chain(atom, 'hello') == expected
    assert rulestripper_apply_chain(atom, 'hello') == expected
    assert _min_apply_chain(atom, 'hello') == expected
    assert minimizer_apply_chain(atom, 'hello') == expected
    assert _min_apply_single(atom, 'hello') == expected
    assert _rule_tokens('A2 x ') == ['A2 x ']
    assert HashcatRuleCleaner.validate_rule('A2 x ')
    assert expand_hashcat_rule(atom) == atom

    unicode_result = apply_hashcat_rule('hello', 'A2"맕맕"')['result']
    assert unicode_result == 'he맕맕llo'
    assert apply_hashcat_rule('hello', r'A2/\x22q/')['result'] == 'he"qllo'


def test_a_operator_is_preserved_by_rule_file_loaders(tmp_path) -> None:
    from rule_ranker.ranker import load_rules
    from rule_ranker.ranker_postprocess import load_candidate_rules
    from rulest.celf_seed_rules import load_celf_seed_rules
    from utilities.aether_validation import validate_rule_file

    rules_path = tmp_path / 'a_string.rule'
    rules_path.write_text('A2 x \nA2"맕맕"\nA2"foo\\x22u\n', encoding='utf-8')

    # Rule Ranker and post-processing preserve UTF-8 bytes and trailing-space
    # delimiters when loading their .rule inputs.
    ranked = load_rules(str(rules_path))
    assert [item['rule_data'] for item in ranked] == ['A2 x ', 'A2"맕맕"', r'A2"foo\x22u']

    candidate_rules = load_candidate_rules(Namespace(
        rules_file=str(rules_path), ranking_csv=None, candidates=None,
    ))
    assert candidate_rules == ['A2 x ', 'A2"맕맕"', r'A2"foo\x22u']

    celf_rules, stats = load_celf_seed_rules([rules_path], max_rules=10)
    assert celf_rules == ['A2 x ', 'A2"맕맕"', r'A2"foo\x22u']
    assert stats.valid == 3

    # RULEST's optional Stage-S seed loader must retain trailing-space
    # delimiters and raw UTF-8 A payloads too.
    from rulest.extractor import GPUExtractor
    from rulest.common import HashcatRuleValidator
    extractor = GPUExtractor.__new__(GPUExtractor)
    extractor.seed_rules_file = str(rules_path)
    extractor.validator = HashcatRuleValidator()
    assert extractor.load_seed_rules() == ['A2 x ', 'A2"맕맕"', r'A2"foo\x22u']

    aether_report = validate_rule_file(rules_path)
    assert aether_report['summary']['benchmarkable_rules'] == 3
    assert aether_report['summary']['invalid_rules'] == 0
    assert aether_report['summary']['unsupported_rules'] == 0


def test_a_operator_is_reported_in_frontend_capability_copy() -> None:
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    html = (root / 'web' / 'index.html').read_text(encoding='utf-8')
    assert 'AN&lt;delimiter&gt;STR&lt;delimiter&gt;' in html
    assert 'NnXY' in html
