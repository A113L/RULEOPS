"""Hashcat 8.0/8.1 byte-level helpers shared by RULEOPS rule interpreters.

The shift-case mapping mirrors Hashcat's ``cshift_lookup`` table from
``src/rp_cpu.c``. All transformations operate on raw bytes, not Unicode
code points, matching Hashcat's rule engine semantics.
"""
from __future__ import annotations

from typing import Iterable, Optional


# XOR masks for printable ASCII characters in Hashcat's US keyboard layout.
_SHIFT_CASE_MASK = {
    33: 16, 34: 5, 35: 16, 36: 16, 37: 16, 38: 17, 39: 5, 40: 17,
    41: 25, 42: 18, 43: 22, 44: 16, 45: 114, 46: 16, 47: 16,
    48: 25, 49: 16, 50: 114, 51: 16, 52: 16, 53: 16, 54: 104,
    55: 17, 56: 18, 57: 17, 58: 1, 59: 1, 60: 16, 61: 22,
    62: 16, 63: 16, 64: 114,
    94: 104, 95: 114, 96: 30, 126: 30,
}


def hashcat_shift_case_byte(value: int) -> int:
    """Apply Hashcat's ``S`` keyboard shift mapping to one byte."""
    value &= 0xFF
    mask = _SHIFT_CASE_MASK.get(value)
    if mask is None:
        if 65 <= value <= 93 or 97 <= value <= 125:
            mask = 32
        else:
            mask = 0
    return value ^ mask


def apply_hashcat8_operator(
    operator: str,
    data: Iterable[int],
    position: Optional[int] = None,
    argument: Optional[int] = None,
) -> list[int]:
    """Apply one of Hashcat 8's new operators to a byte sequence.

    ``h``/``H`` turn each input byte into two ASCII hex digits;
    ``S`` applies the keyboard shift map; ``vNX`` inserts X after every N
    bytes (including the end when the input length is divisible by N);
    ``BNX`` adds byte X modulo 256 at zero-based position N.

    Positions/counts are supplied already decoded from Hashcat base-36.
    """
    source = [int(value) & 0xFF for value in data]
    if operator == "h":
        return list(bytes(source).hex().encode("ascii"))
    if operator == "H":
        return list(bytes(source).hex().upper().encode("ascii"))
    if operator == "S":
        return [hashcat_shift_case_byte(value) for value in source]
    if operator == "v":
        n = int(position or 0)
        if n <= 0:
            return source
        out: list[int] = []
        insert = int(argument or 0) & 0xFF
        for index, value in enumerate(source, 1):
            out.append(value)
            if index % n == 0:
                out.append(insert)
        return out
    if operator == "B":
        n = int(position if position is not None else -1)
        if 0 <= n < len(source):
            source[n] = (source[n] + (int(argument or 0) & 0xFF)) & 0xFF
        return source
    raise ValueError(f"Unsupported Hashcat 8 operator: {operator!r}")


def decode_base36(value: str) -> int:
    """Decode one Hashcat position/count character (0-9, A-Z, a-z)."""
    if len(value) != 1:
        return -1
    char = value
    if "0" <= char <= "9":
        return ord(char) - ord("0")
    if "A" <= char <= "Z":
        return ord(char) - ord("A") + 10
    if "a" <= char <= "z":
        return ord(char) - ord("a") + 10
    return -1

def parse_hashcat_string_insert(atom: str) -> tuple[Optional[int], bytes]:
    """Decode one Hashcat 8.1 ``AN<delimiter>STR<delimiter>`` atom.

    Returns ``(position, payload)``; ``position is None`` denotes ``Az``
    (append). Literal Unicode in STR is encoded as UTF-8 bytes and ``\\xHH``
    escapes contribute one raw byte each. Hashcat decodes escapes before
    checking the delimiter, so an escaped delimiter closes the string too.
    Positions and payload lengths are byte-oriented.
    """
    if not isinstance(atom, str) or len(atom) < 4 or atom[0] != "A":
        raise ValueError("Invalid Hashcat A string-insertion atom.")
    position_code = atom[1]
    if position_code == "z":
        position: Optional[int] = None
    else:
        position = decode_base36(position_code)
        if position < 0:
            raise ValueError("Hashcat A requires a base-36 position or 'z' to append.")

    delimiter = atom[2]
    if not delimiter:
        raise ValueError("Hashcat A requires a string delimiter.")
    delimiter_bytes = delimiter.encode("utf-8", "surrogateescape")
    body = atom[3:]
    output = bytearray()
    index = 0
    closed = False
    while index < len(body):
        if (body.startswith("\\x", index) and index + 4 <= len(body)
                and all(ch in "0123456789abcdefABCDEF" for ch in body[index + 2:index + 4])):
            value = int(body[index + 2:index + 4], 16)
            index += 4
            if len(delimiter_bytes) == 1 and value == delimiter_bytes[0]:
                closed = True
                break
            output.append(value)
            continue
        char = body[index]
        index += 1
        if char == delimiter:
            closed = True
            break
        output.extend(char.encode("utf-8", "surrogateescape"))

    if not closed or index != len(body):
        raise ValueError("Hashcat A string operand has no closing delimiter or contains trailing data.")
    if not output:
        raise ValueError("Hashcat A requires a non-empty string operand.")
    if position is not None and position + len(output) - 1 > 35:
        raise ValueError(
            "Hashcat A position plus UTF-8 payload byte length extends beyond position 35."
        )
    return position, bytes(output)


def apply_hashcat_string_insert(data: Iterable[int], atom: str) -> list[int]:
    """Insert the byte string carried by a Hashcat 8.1 ``A`` atom."""
    source = [int(value) & 0xFF for value in data]
    position, payload = parse_hashcat_string_insert(atom)
    offset = len(source) if position is None else min(position, len(source))
    return source[:offset] + list(payload) + source[offset:]


def format_rule_result_bytes(data: bytes | bytearray | Iterable[int]) -> str:
    """Render raw Hashcat result bytes without corrupting UTF-8 or hiding bytes.

    Valid UTF-8 sequences are shown as Unicode (including emoji). Invalid
    bytes are rendered explicitly as ``\\xNN``. Literal backslashes are
    doubled so displayed escapes cannot be confused with source text.
    This is a display helper only; callers must retain the original bytes for
    comparisons, hashing and Hashcat execution.
    """
    raw = bytes(data)
    decoded = raw.decode("utf-8", errors="surrogateescape")
    output: list[str] = []
    for char in decoded:
        codepoint = ord(char)
        if 0xDC80 <= codepoint <= 0xDCFF:
            output.append(f"\\x{codepoint - 0xDC00:02X}")
        elif char == "\\":
            output.append("\\\\")
        elif not char.isprintable() and char not in "\t ":
            output.extend(f"\\x{value:02X}" for value in char.encode("utf-8"))
        else:
            output.append(char)
    return "".join(output)



# Printable, non-whitespace ASCII delimiters accepted by Hashcat's A-string
# grammar. Backslash is deliberately excluded because it introduces escapes.
_A_STRING_PREFERRED_DELIMITERS = "\"!#$%&'()*+,-./:;<=>?@[]^_`{|}~"
_A_STRING_DELIMITERS = _A_STRING_PREFERRED_DELIMITERS + "".join(
    chr(value) for value in range(33, 127)
    if value != ord("\\") and chr(value) not in _A_STRING_PREFERRED_DELIMITERS
)


def _hashcat_position_code(position: Optional[int]) -> str:
    if position is None:
        return "z"
    value = int(position)
    if not 0 <= value <= 35:
        raise ValueError("Hashcat A position must be 0..35 or None for append.")
    return str(value) if value < 10 else chr(ord("A") + value - 10)


def build_hashcat_string_insert_rule(position: Optional[int], payload: bytes) -> str:
    r"""Build a Hashcat 8.1 A-string atom from raw payload bytes.

    Prefer a literal UTF-8 operand so downstream rule-file readers that do not
    implement Hashcat's ``\xHH`` escape extension can still consume generated
    rules. The A operator is byte-oriented: a Unicode character is serialized
    as its UTF-8 bytes and those bytes count individually toward Hashcat's
    31-operation limit. For control bytes, invalid UTF-8, or backslashes (which
    could introduce an escape), retain the unambiguous ``\xHH`` encoding.
    ``position=None`` emits the special append form ``Az...``.
    """
    payload = bytes(payload)
    if not payload:
        raise ValueError("Hashcat A requires a non-empty payload.")
    if len(payload) > 31:
        raise ValueError("Hashcat A payload is limited to 31 bytes by the rule operation limit.")
    position_code = _hashcat_position_code(position)
    if position is not None and int(position) + len(payload) - 1 > 35:
        raise ValueError(
            "Hashcat A position plus payload byte length must not exceed position 35."
        )
    delimiter = next((char for char in _A_STRING_DELIMITERS if ord(char) not in payload), None)
    if delimiter is None:
        raise ValueError("Could not find a safe delimiter for this Hashcat A payload.")

    try:
        literal = payload.decode("utf-8", "strict")
        safe_literal = (
            "\\" not in literal
            and all(ch not in "\r\n\x00" and (ord(ch) >= 0x20 and ord(ch) != 0x7F) for ch in literal)
        )
    except UnicodeDecodeError:
        literal = ""
        safe_literal = False

    if safe_literal:
        encoded = literal
    else:
        encoded = "".join(f"\\x{value:02x}" for value in payload)
    return f"A{position_code}{delimiter}{encoded}{delimiter}"
