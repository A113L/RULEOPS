from __future__ import annotations

from utilities.hashcat_rule_validation import (
    HASHCAT_MAX_RULE_OPERATIONS,
    HASHCAT_MAX_RULE_LINE_BYTES,
    RULEST_GPU_OPERATORS,
    hashcat_rule_line_length_bytes,
    is_valid_hashcat_rule_syntax,
    parse_hashcat_rule,
    validate_rule_for_gpu,
)
from rulest.common import HashcatRuleValidator as RulestrCommonValidator
from rulest.rulestripper import HashcatRuleValidator as RulestripperValidator
from rule_ranker.ranker import HashcatRuleValidator as RankerValidator
from programs.concentrator import is_valid_hashcat_rule


def test_shared_parser_recognizes_every_rulest_backend_operator() -> None:
    examples = {
        ":": "",
        "l": "",
        "u": "",
        "c": "",
        "C": "",
        "t": "",
        "S": "",
        "r": "",
        "d": "",
        "f": "",
        "{": "",
        "}": "",
        "[": "",
        "]": "",
        "q": "",
        "k": "",
        "K": "",
        "h": "",
        "H": "",
        "E": "",
        "T0": "T",
        "D0": "D",
        "L0": "L",
        "R0": "R",
        "+0": "+",
        "-0": "-",
        ".0": ".",
        ",0": ",",
        "'0": "'",
        "p0": "p",
        "z0": "z",
        "Z0": "Z",
        "y0": "y",
        "Y0": "Y",
        "x00": "x",
        "O00": "O",
        "*00": "*",
        "$x": "$",
        "^x": "^",
        "@x": "@",
        "e-": "e",
        "sxy": "s",
        "i0x": "i",
        "o0x": "o",
        "v0x": "v",
        "B0x": "B",
        "30x": "3",
        "N1eo": "N",
        "NAaX": "N",
        'A2"xy"': "A",
    }
    assert {rule[0] for rule in examples} == RULEST_GPU_OPERATORS
    for rule in examples:
        parsed = parse_hashcat_rule(rule)
        assert parsed.valid, (rule, parsed.reason)
        assert not parsed.cli_only, rule
        assert validate_rule_for_gpu(rule), rule
        assert RulestrCommonValidator.validate_rule_for_gpu(rule), rule
        assert RulestripperValidator.validate_rule_for_gpu(rule), rule
        assert RankerValidator.validate_rule_for_gpu(rule), rule
        assert is_valid_hashcat_rule(rule), rule


def test_valid_hashcat8_insert_every_is_not_misclassified_as_reject() -> None:
    for rule in ("v0a", "vA!", "vZ "):
        parsed = parse_hashcat_rule(rule)
        assert parsed.valid and not parsed.cli_only
        assert validate_rule_for_gpu(rule)


def test_lowercase_position_arguments_are_invalid_but_literal_operands_may_be_lowercase() -> None:
    for rule in ("Ta", "iay", "x0a", "Oa0", "*0a", "vax", "Bax", "3a-"):
        assert not parse_hashcat_rule(rule).valid, rule
    for rule in ("v0a", "i0a", "sAa", "$a", "e-"):
        assert parse_hashcat_rule(rule).valid, rule


def test_cli_only_operators_are_valid_syntax_but_invalid_in_rule_files() -> None:
    for rule in ("M", "4", "6", "Q", "<8", ">8", "_8", "!a", "/a", "(a", ")a", "=0a", "%2a", "X123", "~!?d"):
        parsed = parse_hashcat_rule(rule)
        assert parsed.valid, (rule, parsed.reason)
        assert parsed.cli_only, rule
        assert not is_valid_hashcat_rule_syntax(rule)
        assert not validate_rule_for_gpu(rule)


def test_rule_file_class_operators_are_valid_and_gpu_profile_rejects_unimplemented_ops() -> None:
    for rule in ("~s?dX", "~@?d", "~e?d"):
        assert is_valid_hashcat_rule_syntax(rule), rule
        assert parse_hashcat_rule(rule).valid
        assert not validate_rule_for_gpu(rule)  # RULEST does not implement class operators

    assert is_valid_hashcat_rule_syntax("A0/xy/")
    assert parse_hashcat_rule("A0/xy/").valid
    assert validate_rule_for_gpu("A0/xy/")
    assert is_valid_hashcat_rule_syntax("N1eo")
    assert validate_rule_for_gpu("N1eo")


def test_hashcat_expanded_operation_limit_is_31() -> None:
    assert HASHCAT_MAX_RULE_OPERATIONS == 31
    assert parse_hashcat_rule(":" * 31).valid
    over_limit = parse_hashcat_rule(":" * 32)
    assert not over_limit.valid
    assert "31" in over_limit.reason

    # A expands into one operation per byte in its string.
    assert parse_hashcat_rule("A0/" + "x" * 31 + "/").valid
    assert not parse_hashcat_rule("A0/" + "x" * 32 + "/").valid



def test_shared_parser_enforces_255_utf8_source_bytes_by_default() -> None:
    assert HASHCAT_MAX_RULE_LINE_BYTES == 255

    exactly_255_bytes = "l" + (" " * 254)
    assert hashcat_rule_line_length_bytes(exactly_255_bytes) == 255
    assert parse_hashcat_rule(exactly_255_bytes).valid

    over_255_bytes = "l" + (" " * 255)
    assert hashcat_rule_line_length_bytes(over_255_bytes) == 256
    parsed = parse_hashcat_rule(over_255_bytes)
    assert not parsed.valid
    assert "256 UTF-8 bytes" in parsed.reason

    # The byte cap is not a Python-character cap: a two-byte operand plus
    # separators is measured using its UTF-8 representation.
    unicode_exact = "$é" + (" " * 252)
    assert len(unicode_exact) == 254
    assert hashcat_rule_line_length_bytes(unicode_exact) == 255
    assert parse_hashcat_rule(unicode_exact).valid

    # Internal analysis may explicitly bypass only the source-line cap; the
    # standard 31-operation limit remains independent and active.
    assert parse_hashcat_rule(over_255_bytes, max_line_bytes=None).valid
    assert not parse_hashcat_rule(":" * 32, max_line_bytes=None).valid

def test_insert_string_rejects_positions_beyond_z_but_z_append_is_valid() -> None:
    assert parse_hashcat_rule("AZ/x/").valid
    # Z is position 35 and only a one-byte payload can fit there; lowercase z means append.
    assert not parse_hashcat_rule("AZ/xy/").valid
    assert parse_hashcat_rule("Az/xy/").valid
    assert not parse_hashcat_rule("Aa/xy/").valid


def test_literal_space_operand_is_not_discarded_as_a_separator() -> None:
    parsed = parse_hashcat_rule("$ ")
    assert parsed.valid
    assert parsed.operation_count == 1
    assert validate_rule_for_gpu("$ ")


def test_utf8_and_escaped_operands_are_parsed_and_byte_counted() -> None:
    unicode_rule = parse_hashcat_rule("$é")
    assert unicode_rule.valid
    assert unicode_rule.operation_count == 2
    assert unicode_rule.has_non_ascii_or_escape

    escaped_rule = parse_hashcat_rule(r"$\x41")
    assert escaped_rule.valid
    assert escaped_rule.operation_count == 1
    assert escaped_rule.has_non_ascii_or_escape



def test_hashcat_utf8_operands_expand_byte_emitting_operations() -> None:
    # Hashcat counts emitted bytes as separate functions for these commands.
    for rule in ("$é", "^é", "i0é", "o0é", "v0é"):
        parsed = parse_hashcat_rule(rule)
        assert parsed.valid, (rule, parsed.reason)
        assert parsed.operation_count == 2, rule

    # Sixteen two-byte operands fit well below the 255-byte source cap but
    # expand to 32 functions and must be rejected by the 31-operation limit.
    for atom in ("$é", "^é", "i0é", "o0é", "v0é"):
        over_budget = atom * 16
        assert hashcat_rule_line_length_bytes(over_budget) < 255
        parsed = parse_hashcat_rule(over_budget)
        assert not parsed.valid, (atom, parsed.operation_count)
        assert parsed.operation_count == 32

def test_rule_parsers_reject_unknown_and_incomplete_commands() -> None:
    for rule in ("?", "a", "T", "x1", "sA", "$", "~", "A0", "N0a", "v-!"):
        assert not parse_hashcat_rule(rule).valid, rule


def test_concentrator_batch_validation_uses_shared_parser_with_or_without_opencl() -> None:
    from programs.concentrator import gpu_validate_rules

    rules = [":", "v0a", "Ta", "Q", "$x"]
    assert gpu_validate_rules(rules) == [True, True, False, False, True]
    assert gpu_validate_rules(["$x"], max_rule_length=1) == [False]
