from __future__ import annotations

import pytest

from utilities.hashcat_rule_validation import RULEST_GPU_OPERATORS
from rulest.common import _py_apply_single_rule
from rulest.rulestripper import _py_apply_single_rule as rulestripper_apply
from programs.concentrator import _min_apply_single


# One representative operand and word for every operator implemented by the
# RULEST CPU reference and OpenCL apply() interpreter.
CASES = {
    ":": "AbCd",
    "l": "AbC",
    "u": "AbC",
    "c": "hELLo",
    "C": "Hello",
    "t": "aB",
    "S": "abc123!@",
    "r": "abcd",
    "d": "abc",
    "f": "abcd",
    "{": "abcd",
    "}": "abcd",
    "[": "abcd",
    "]": "abcd",
    "q": "abc",
    "k": "abcd",
    "K": "abcd",
    "h": "Az",
    "H": "Az",
    'A2"xy"': "abcd",
    "E": "hELLO-wORLD_test CASE",
    "T0": "abcd",
    "D1": "abcd",
    "L0": "A",
    "R0": "A",
    "+0": "A",
    "-0": "A",
    ".1": "abcd",
    ",2": "abcd",
    "'2": "abcd",
    "p2": "abc",
    "z2": "abc",
    "Z2": "abc",
    "y2": "abcd",
    "Y2": "abcd",
    "x11": "abcd",
    "O12": "abcd",
    "*01": "abcd",
    "$!": "abc",
    "^!": "abc",
    "@a": "banana",
    "e-": "hELLO-wORLD",
    "sax": "banana",
    "i2X": "abcd",
    "o1X": "abcd",
    "v2-": "abcd",
    "B1!": "AZ",
    "31-": "a-b-c",
    # Hashcat 8.1 NnXY: replace the zero-based nth occurrence only.
    "N0sX": "mississippi",
    "N1eo": "seeds",
    "N3aX": "banana",
    "NAaX": "a" * 11,
    # Base-36 position 26 must use 'Q', not decimal-only decoding.
    "TQ": "a" * 26 + "B" + "c" * 3,
    "LQ": "a" * 26 + "B" + "c" * 3,
    "RQ": "a" * 26 + "B" + "c" * 3,
    "iQX": "a" * 26 + "B" + "c" * 3,
    "oQX": "a" * 26 + "B" + "c" * 3,
    "xQ1": "a" * 26 + "B" + "c" * 3,
    "OQ1": "a" * 26 + "B" + "c" * 3,
    "*Q0": "a" * 26 + "B" + "c" * 3,
    "3Q-": "X" * 27 + "b",
}


def _reference_bytes(rule: str, word: str) -> bytes:
    result = _py_apply_single_rule(rule, word)
    assert result is not None, (rule, word)
    return result.encode("latin-1")


def test_semantic_vectors_cover_every_rulest_operator() -> None:
    assert {rule[0] for rule in CASES} == RULEST_GPU_OPERATORS


def test_cpu_interpreters_are_byte_identical_for_all_supported_operators() -> None:
    for rule, word in CASES.items():
        expected = _reference_bytes(rule, word)
        stripper = rulestripper_apply(rule, word)
        concentrator = _min_apply_single(rule, word)
        assert stripper is not None, rule
        assert concentrator is not None, rule
        assert stripper.encode("utf-8", errors="surrogateescape") == expected, rule
        assert concentrator.encode("latin-1") == expected, rule


@pytest.mark.parametrize(
    ("rule", "word", "expected"),
    [
        (".1", "abcd", b"accd"),
        (",2", "abcd", b"abbd"),
        ("'2", "abcd", b"ab"),
        ("x23", "abcd", b"abcd"),  # full requested range does not fit: no-op
        ("O23", "abcd", b"abcd"),  # full requested range does not fit: no-op
        ("31-", "a-b-c", b"a-b-C"),  # zero-based second separator
        ("N0sX", "mississippi", b"miXsissippi"),
        ("N1eo", "seeds", b"seods"),
        ("N3aX", "banana", b"banana"),  # no fourth occurrence: no-op
        ("NAaX", "a" * 11, b"a" * 10 + b"X"),  # base-36 index A == 10
        ("E", "hELLO-wORLD_test CASE", b"Hello-world_test Case"),
        ("e-", "hELLO-wORLD", b"Hello-World"),
        ("+0", "\xff", b"\x00"),
        ("-0", "\x00", b"\xff"),
        ("L0", "A", b"\x82"),
        ('A2"xy"', "abcd", b"abxycd"),
    ],
)
def test_hashcat_semantic_regressions(rule: str, word: str, expected: bytes) -> None:
    actual = _reference_bytes(rule, word)
    assert actual == expected


def test_rulestripper_reference_preserves_non_utf8_bytes_using_surrogateescape() -> None:
    transformed = rulestripper_apply("L0", "A")
    assert transformed is not None
    assert transformed.encode("utf-8", errors="surrogateescape") == b"\x82"


def test_rule_helper_matches_the_complete_rulest_semantics_matrix() -> None:
    from utilities.rule_helper import apply_hashcat_rule
    from utilities.hashcat_rule_ops import format_rule_result_bytes

    for rule, word in CASES.items():
        expected = _py_apply_single_rule(rule, word)
        assert expected is not None, rule
        # Rule Helper displays valid UTF-8 as Unicode and invalid bytes as
        # explicit escapes; the underlying CPU reference remains a Latin-1
        # byte carrier for exact byte-for-byte semantic comparisons.
        expected_display = format_rule_result_bytes(expected.encode("latin-1"))
        assert apply_hashcat_rule(word, rule)["result"] == expected_display, rule
