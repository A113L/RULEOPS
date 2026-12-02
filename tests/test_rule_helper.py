from __future__ import annotations

import pytest

from utilities.rule_helper import RULE_HELPER_OPERATORS, apply_hashcat_rule
from utilities.hashcat_rule_validation import NTH_REPLACE_OPS, RULEST_GPU_OPERATORS


def test_rule_helper_uses_the_complete_rulest_cpu_operator_profile_plus_n() -> None:
    assert RULE_HELPER_OPERATORS == RULEST_GPU_OPERATORS | NTH_REPLACE_OPS


@pytest.mark.parametrize(
    ("word", "rule", "expected"),
    [
        ("AbCd", "l", "abcd"),
        ("AbCd", "u", "ABCD"),
        ("hELLo", "c", "Hello"),
        ("abcd", "r", "dcba"),
        ("abc", "d", "abcabc"),
        ("abcd", "f", "abcddcba"),
        ("banana", "@a", "bnn"),
        ("abc", "$!", "abc!"),
        ("abc", "^!", "!abc"),
        ("abcd", "x12", "bc"),
        ("password", "c $1 l", "password1"),
        ("banana", "N0aX", "bXnana"),
        ("banana", "N1aX", "banXna"),
        ("banana", "N2aX", "bananX"),
        ("banana", "N3aX", "banana"),
        ("mississippi", "N0sX", "miXsissippi"),
        ("seeds", "N1eo", "seods"),
    ],
)
def test_rule_helper_applies_single_operations_and_chains(word: str, rule: str, expected: str) -> None:
    assert apply_hashcat_rule(word, rule)["result"] == expected


def test_rule_helper_accepts_literal_space_as_an_operator_operand() -> None:
    assert apply_hashcat_rule("abc", "$ ")["result"] == "abc "


def test_rule_helper_rejects_cli_only_and_unimplemented_commands() -> None:
    with pytest.raises(ValueError, match="CLI-only"):
        apply_hashcat_rule("abc", "M")
    with pytest.raises(ValueError, match="not implemented"):
        apply_hashcat_rule("abc", "A0/x/")


def test_rule_helper_rejects_escaped_operands_instead_of_misinterpreting_them() -> None:
    with pytest.raises(ValueError, match="Non-ASCII and"):
        apply_hashcat_rule("abc", r"$\x21")


def test_rule_helper_enforces_output_growth_limit() -> None:
    with pytest.raises(ValueError, match="safety limit"):
        apply_hashcat_rule("a" * 256, "pZ pZ pZ")
