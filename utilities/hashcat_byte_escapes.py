"""ASCII-safe import/export for Hashcat rule operands encoded as ``\\xNN`` bytes.

Internal RULEST byte rules are Latin-1 strings: each Python code point 0..255
represents exactly one byte.  This module bridges those internal values to the
portable ASCII rule-file spelling without ever decoding UTF-8 sequences into
Unicode characters.

The mode is intentionally for non-ASCII byte escapes (0x80..0xFF). ASCII
operators and operands remain literal. This avoids ambiguity with whitespace,
which is also RULEST's chain separator.
"""
from __future__ import annotations

import re
from typing import List

from utilities.hashcat_rule_validation import RULEST_GPU_OPERATORS, parse_hashcat_rule

_ESCAPE_RE = re.compile(r"\\x([0-9a-fA-F]{2})")


def _check_supported(parsed, *, source: str) -> None:
    if not parsed.valid:
        raise ValueError(parsed.reason or "Invalid Hashcat rule syntax")
    if parsed.cli_only:
        raise ValueError("CLI-only Hashcat operators are not supported in RULEST rule files")
    unsupported = sorted({op for op, _args in parsed.signatures if op not in RULEST_GPU_OPERATORS})
    if unsupported:
        raise ValueError("Unsupported RULEST rule operator(s): " + ", ".join(repr(op) for op in unsupported))


def decode_hashcat_byte_escaped_rule(rule: str) -> str:
    """Convert an ASCII-safe Hashcat rule line into an internal raw-byte rule.

    ``\\xE2`` becomes the single internal byte 0xE2 (not U+00E2 UTF-8 and not
    a decoded Unicode character). Only 0x80..0xFF escapes are accepted; ASCII
    bytes should be written literally in the portable rule file.
    """
    if not isinstance(rule, str):
        raise TypeError("rule must be a string")
    try:
        rule.encode("ascii", "strict")
    except UnicodeEncodeError as exc:
        raise ValueError(
            "UTF-8 byte-escaped rule files must be ASCII-safe: write non-ASCII operands as \\xNN escapes"
        ) from exc

    parsed = parse_hashcat_rule(rule)
    _check_supported(parsed, source=rule)

    for match in _ESCAPE_RE.finditer(rule):
        value = int(match.group(1), 16)
        if value < 0x80:
            raise ValueError(
                "This mode is for non-ASCII UTF-8 bytes (\\x80..\\xFF); write ASCII operands literally"
            )

    decoded = _ESCAPE_RE.sub(lambda match: chr(int(match.group(1), 16)), rule)
    # Verify the internal raw-byte spelling by escaping it back to ASCII and
    # parsing that spelling. This deliberately avoids Python's UTF-8 encoding
    # length for U+0080..U+00FF, which is not the byte width in this mode.
    validate_internal_hashcat_byte_rule(decoded)
    return decoded


def encode_hashcat_byte_escaped_rule(rule: str) -> str:
    """Serialize an internal Latin-1 byte rule to portable ASCII ``\\xNN``."""
    out: List[str] = []
    for char in rule:
        value = ord(char)
        if value > 0xFF:
            raise ValueError(
                "Internal byte rule contains a non-byte Unicode character; expected Latin-1 byte values"
            )
        out.append("\\x{:02x}".format(value) if value >= 0x80 else char)
    return "".join(out)


def validate_internal_hashcat_byte_rule(rule: str) -> bool:
    """Validate an internal raw-byte rule using its canonical escaped spelling."""
    try:
        escaped = encode_hashcat_byte_escaped_rule(rule)
        parsed = parse_hashcat_rule(escaped)
        _check_supported(parsed, source=escaped)
        return True
    except (TypeError, ValueError):
        return False


def format_internal_hashcat_byte_rule(rule: str, output_format: str = "line") -> str:
    """Format an internal byte rule as compact or token-spaced ASCII-safe text."""
    escaped = encode_hashcat_byte_escaped_rule(rule)
    parsed = parse_hashcat_rule(escaped)
    _check_supported(parsed, source=escaped)
    tokens = [command + args for command, args in parsed.signatures]
    if output_format == "line":
        return "".join(tokens)
    if output_format == "expanded":
        return " ".join(tokens)
    raise ValueError("Unsupported Hashcat rule output format: {}".format(output_format))
