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
        apply_hashcat_rule("abc", "~s?dX")


def test_rule_helper_rejects_escaped_operands_instead_of_misinterpreting_them() -> None:
    with pytest.raises(ValueError, match="Non-ASCII and"):
        apply_hashcat_rule("abc", r"$\x21")


def test_rule_helper_enforces_output_growth_limit() -> None:
    with pytest.raises(ValueError, match="safety limit"):
        apply_hashcat_rule("a" * 256, "pZ pZ pZ")


def test_rule_helper_previews_a_string_insert_and_keeps_python_38_safe_imports() -> None:
    """The web preview imports RULEST.common lazily; keep its annotations 3.8-safe."""
    from pathlib import Path
    import rulest.common as common
    from utilities.hashcat_rule_validation import parse_hashcat_rule

    atom = 'A2"hello world"'
    assert parse_hashcat_rule(atom).valid
    assert common.split_rule_chain(atom + ' u') == [atom, 'u']
    assert apply_hashcat_rule("hello", atom)["result"] == "hehello worldllo"

    common_source = Path(common.__file__).read_text(encoding="utf-8")
    assert "from __future__ import annotations" in common_source.splitlines()[:12]


def test_rule_helper_http_preview_endpoint_executes_a_string_insert() -> None:
    from programs.app import Handler

    handler = Handler.__new__(Handler)
    handler._body_read_failed = False
    handler.read_json_body = lambda _maximum: {"word": "hello", "rule": 'A2"hello world"'}
    captured = {}
    handler.send_json = lambda payload, status=200: captured.update(payload=payload, status=status)

    handler.handle_rule_helper_apply()

    assert captured["status"] == 200
    assert captured["payload"]["ok"] is True
    assert captured["payload"]["result"] == "hehello worldllo"


def test_rule_helper_executes_a_string_with_multiple_delimiter_forms() -> None:
    from utilities.hashcat_rule_validation import parse_hashcat_rule

    for atom, expected in (
        ('A2"hello world"', 'hehello worldllo'),
        ('Az/xyz/', 'helloxyz'),
        (r'A2/\x22q/', 'he"qllo'),
    ):
        assert parse_hashcat_rule(atom).valid
        assert apply_hashcat_rule("hello", atom)["result"] == expected


def test_rule_helper_displays_valid_utf8_and_escapes_only_invalid_result_bytes():
    # The interpreter keeps a lossless Latin-1 carrier internally; the UI
    # should show intact emoji and expose a byte corrupted by B as \xNN.
    result = apply_hashcat_rule("password", 'i8} BRM B6^ AM"🐍" @0')["result"]
    assert result == r"passwo\xD0d}🐍"


def test_rule_helper_renders_valid_a_string_emoji_as_unicode():
    assert apply_hashcat_rule("password", 'A0"🐍"')["result"] == "🐍password"


def test_rule_result_display_disambiguates_literal_backslash_and_invalid_bytes():
    from utilities.hashcat_rule_ops import format_rule_result_bytes

    assert format_rule_result_bytes(b"abc\\xD0\xff") == r"abc\\xD0\xFF"
