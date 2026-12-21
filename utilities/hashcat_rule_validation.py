"""Shared Hashcat 8 rule parser and backend-compatibility helpers.

The parser models the current upstream Hashcat rule-file grammar. Syntax
validation is intentionally separate from backend support: each backend's
supported operator set is declared explicitly and kept in parity with its
CPU reference and OpenCL interpreter.

Reference: https://github.com/hashcat/hashcat/blob/master/docs/rules.txt
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet

HASHCAT_MAX_RULE_OPERATIONS = 31
RULEOPS_MAX_RULE_LINE_BYTES = 255
# Backwards-compatible alias. The 255-byte source-line default is a RULEOPS
# safety contract, not a byte-length limit specified by Hashcat itself.
HASHCAT_MAX_RULE_LINE_BYTES = RULEOPS_MAX_RULE_LINE_BYTES


def hashcat_rule_line_length_bytes(rule: str) -> int | None:
    """Return the UTF-8 byte length of one source line (without CR/LF).

    ``surrogateescape`` preserves undecodable bytes when a file was opened with
    the matching error handler. ``None`` means the value cannot be encoded as
    a faithful UTF-8/surrogate-escaped source line.
    """
    if not isinstance(rule, str):
        return None
    # ASCII is overwhelmingly common for Hashcat rule files.  Its UTF-8
    # length is exactly its Python string length, so avoid allocating a full
    # temporary encoded copy on this hot validation path.
    if rule.isascii():
        return len(rule)
    try:
        return len(rule.encode("utf-8", errors="surrogateescape"))
    except UnicodeEncodeError:
        return None
BASE36 = frozenset("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CLASS_CODES = frozenset("ludshHab")

# Rule-file transform commands (Hashcat docs/rules.txt).
NO_ARG_OPS = frozenset(":lucCSt rdf{}[]qkKhHE".replace(" ", ""))
ONE_BASE36_OPS = frozenset("TDLR+-. ,'pzyZY".replace(" ", ""))
TWO_BASE36_OPS = frozenset("xO*")
ONE_CHAR_OPS = frozenset("$^@e")
TWO_CHAR_OPS = frozenset("s")
NUM_CHAR_OPS = frozenset("iovB3")
STRING_OPS = frozenset("A")
NTH_REPLACE_OPS = frozenset("N")
CLASS_OPS = frozenset("~")

# Hashcat documents these commands as -j/-k only, not for -r rule files.
CLI_ONLY_NO_ARG = frozenset("M46Q")
CLI_ONLY_ONE_BASE36 = frozenset("<>_")
CLI_ONLY_ONE_CHAR = frozenset("!/()")
CLI_ONLY_NUM_CHAR = frozenset("=%")
CLI_ONLY_THREE_BASE36 = frozenset("X")
CLI_ONLY_OPS = frozenset().union(
    CLI_ONLY_NO_ARG,
    CLI_ONLY_ONE_BASE36,
    CLI_ONLY_ONE_CHAR,
    CLI_ONLY_NUM_CHAR,
    CLI_ONLY_THREE_BASE36,
)

# The operators whose semantics are implemented by RULEST's CPU reference and
# OpenCL apply() kernel.  Do not add a token here until both implementations
# and the parity matrix cover it.
RULEST_GPU_OPERATORS = frozenset(
    NO_ARG_OPS
    | ONE_BASE36_OPS
    | TWO_BASE36_OPS
    | ONE_CHAR_OPS
    | TWO_CHAR_OPS
    | NUM_CHAR_OPS
    | NTH_REPLACE_OPS
    | STRING_OPS
)


@dataclass(frozen=True)
class RuleParse:
    """Result of parsing one compact or whitespace-expanded Hashcat rule."""

    valid: bool
    reason: str = ""
    operation_count: int = 0
    signatures: tuple[tuple[str, str], ...] = ()
    cli_only: bool = False
    has_non_ascii_or_escape: bool = False
    has_unsupported_non_ascii_or_escape: bool = False


def _is_base36(value: str) -> bool:
    return len(value) == 1 and value in BASE36


def _base36_value(value: str) -> int:
    if not _is_base36(value):
        return -1
    return ord(value) - ord("0") if value.isdigit() else ord(value) - ord("A") + 10


def _consume_operand(text: str, pos: int) -> tuple[str, int, int, bool] | None:
    """Consume one literal or Hashcat ``\\xHH`` byte operand.

    Returns (source spelling, next position, encoded byte count, escaped).
    A literal space is an operand when consumed after an argument-taking op.
    """
    if pos >= len(text):
        return None
    if text.startswith("\\x", pos) and pos + 4 <= len(text):
        hex_part = text[pos + 2:pos + 4]
        if all(ch in "0123456789abcdefABCDEF" for ch in hex_part):
            return text[pos:pos + 4], pos + 4, 1, True
    char = text[pos]
    try:
        byte_count = len(char.encode("utf-8", "surrogateescape"))
    except UnicodeEncodeError:
        byte_count = 1
    return char, pos + 1, byte_count, False


def parse_hashcat_rule(
    rule: str,
    *,
    max_operations: int = HASHCAT_MAX_RULE_OPERATIONS,
    max_line_bytes: int | None = HASHCAT_MAX_RULE_LINE_BYTES,
) -> RuleParse:
    """Parse Hashcat rule syntax without assuming a particular backend.

    ``valid`` includes syntactically valid -j/-k-only commands; callers that
    consume ordinary ``-r`` files must also require ``not cli_only``.
    Empty input is represented as valid with zero operations for backwards
    compatibility with RULEST's identity/no-op handling; file validators
    should handle blank lines before calling this function.
    """
    if not isinstance(rule, str):
        return RuleParse(False, "Rule must be a string.")
    if "\n" in rule or "\r" in rule:
        return RuleParse(False, "A rule must contain exactly one line.")
    if max_line_bytes is not None:
        line_bytes = hashcat_rule_line_length_bytes(rule)
        if line_bytes is None:
            return RuleParse(False, "Rule contains characters that cannot be encoded as UTF-8.")
        if line_bytes > int(max_line_bytes):
            return RuleParse(
                False,
                f"Rule source line is {line_bytes} UTF-8 bytes; maximum is {int(max_line_bytes)} bytes.",
            )

    pos = 0
    op_count = 0
    signatures: list[tuple[str, str]] = []
    cli_only_reason = ""
    has_non_ascii_or_escape = False
    has_unsupported_non_ascii_or_escape = False

    def consume_char_arg(index: int) -> tuple[str, int, int] | None:
        nonlocal has_non_ascii_or_escape, has_unsupported_non_ascii_or_escape
        item = _consume_operand(rule, index)
        if item is None:
            return None
        spelling, next_pos, byte_count, escaped = item
        if escaped or any(ord(ch) > 127 for ch in spelling):
            has_non_ascii_or_escape = True
            has_unsupported_non_ascii_or_escape = True
        return spelling, next_pos, byte_count

    while pos < len(rule):
        # Whitespace separates commands except when consumed as an operand.
        if rule[pos].isspace():
            pos += 1
            continue

        op = rule[pos]
        pos += 1
        args = ""

        if op == "~":
            if pos >= len(rule):
                return RuleParse(False, "Incomplete character-class command after '~'.", op_count, tuple(signatures))
            class_op = rule[pos]
            pos += 1
            if class_op in ("s", "@", "e"):
                if pos >= len(rule) or rule[pos] != "?":
                    return RuleParse(False, f"Character-class operator '~{class_op}' must be followed by '?'.", op_count, tuple(signatures))
                pos += 1
                if pos >= len(rule) or rule[pos] not in CLASS_CODES:
                    return RuleParse(False, "Unknown or missing Hashcat character class after '?'.", op_count, tuple(signatures))
                args = rule[pos]
                pos += 1
                if class_op == "s":
                    operand = consume_char_arg(pos)
                    if operand is None:
                        return RuleParse(False, "'~s?C' requires a replacement character.", op_count, tuple(signatures))
                    spelling, pos, _byte_count = operand
                    args += spelling
            elif class_op in ("!", "/", "(", ")"):
                if pos >= len(rule) or rule[pos] != "?":
                    return RuleParse(False, f"Character-class reject '~{class_op}' must be followed by '?'.", op_count, tuple(signatures))
                pos += 1
                if pos >= len(rule) or rule[pos] not in CLASS_CODES:
                    return RuleParse(False, "Unknown or missing Hashcat character class after '?'.", op_count, tuple(signatures))
                args = rule[pos]
                pos += 1
                cli_only_reason = "Character-class reject commands are only available with Hashcat -j/-k, not -r rule files."
            elif class_op in ("=", "%"):
                if pos >= len(rule) or not _is_base36(rule[pos]):
                    return RuleParse(False, f"'~{class_op}' requires a base-36 position/count before '?'.", op_count, tuple(signatures))
                args = rule[pos]
                pos += 1
                if pos >= len(rule) or rule[pos] != "?":
                    return RuleParse(False, f"'~{class_op}' requires '?<class>' after its position/count.", op_count, tuple(signatures))
                pos += 1
                if pos >= len(rule) or rule[pos] not in CLASS_CODES:
                    return RuleParse(False, "Unknown or missing Hashcat character class after '?'.", op_count, tuple(signatures))
                args += rule[pos]
                pos += 1
                cli_only_reason = "Character-class reject commands are only available with Hashcat -j/-k, not -r rule files."
            else:
                return RuleParse(False, f"Unknown Hashcat character-class operator '~{class_op}'.", op_count, tuple(signatures))
            op_count += 1
            signatures.append(("~" + class_op, args))
            continue

        if op in NO_ARG_OPS or op in CLI_ONLY_NO_ARG:
            signatures.append((op, ""))
            op_count += 1
            if op in CLI_ONLY_NO_ARG:
                cli_only_reason = f"Operator '{op}' is only available with Hashcat -j/-k, not -r rule files."
            continue

        if op in ONE_BASE36_OPS or op in CLI_ONLY_ONE_BASE36:
            if pos >= len(rule) or not _is_base36(rule[pos]):
                return RuleParse(False, f"Operator '{op}' requires one base-36 argument (0-9 or A-Z).", op_count, tuple(signatures))
            args = rule[pos]
            pos += 1
            op_count += 1
            signatures.append((op, args))
            if op in CLI_ONLY_ONE_BASE36:
                cli_only_reason = f"Reject operator '{op}' is only available with Hashcat -j/-k, not -r rule files."
            continue

        if op in TWO_BASE36_OPS:
            if pos + 1 >= len(rule) or not _is_base36(rule[pos]) or not _is_base36(rule[pos + 1]):
                return RuleParse(False, f"Operator '{op}' requires two base-36 arguments.", op_count, tuple(signatures))
            args = rule[pos:pos + 2]
            pos += 2
            op_count += 1
            signatures.append((op, args))
            continue

        if op in ONE_CHAR_OPS or op in CLI_ONLY_ONE_CHAR:
            operand = consume_char_arg(pos)
            if operand is None:
                return RuleParse(False, f"Operator '{op}' requires one character argument.", op_count, tuple(signatures))
            args, pos, arg_bytes = operand
            op_count += max(1, arg_bytes) if op in ("$", "^") else 1
            signatures.append((op, args))
            if op in CLI_ONLY_ONE_CHAR:
                cli_only_reason = f"Reject operator '{op}' is only available with Hashcat -j/-k, not -r rule files."
            continue

        if op in TWO_CHAR_OPS:
            first = consume_char_arg(pos)
            if first is None:
                return RuleParse(False, "Operator 's' requires two character arguments.", op_count, tuple(signatures))
            first_arg, pos, _first_bytes = first
            second = consume_char_arg(pos)
            if second is None:
                return RuleParse(False, "Operator 's' requires two character arguments.", op_count, tuple(signatures))
            second_arg, pos, _second_bytes = second
            args = first_arg + second_arg
            op_count += 1
            signatures.append((op, args))
            continue

        if op in NUM_CHAR_OPS or op in CLI_ONLY_NUM_CHAR:
            if pos >= len(rule) or not _is_base36(rule[pos]):
                return RuleParse(False, f"Operator '{op}' requires a base-36 position/count argument first.", op_count, tuple(signatures))
            number = rule[pos]
            pos += 1
            operand = consume_char_arg(pos)
            if operand is None:
                return RuleParse(False, f"Operator '{op}' requires a character argument after its position/count.", op_count, tuple(signatures))
            char_arg, pos, arg_bytes = operand
            args = number + char_arg
            op_count += max(1, arg_bytes) if op in ("i", "o", "v") else 1
            signatures.append((op, args))
            if op in CLI_ONLY_NUM_CHAR:
                cli_only_reason = f"Reject operator '{op}' is only available with Hashcat -j/-k, not -r rule files."
            continue

        if op == "N":
            if pos >= len(rule) or not _is_base36(rule[pos]):
                return RuleParse(False, "Operator 'N' requires a base-36 occurrence index followed by two characters.", op_count, tuple(signatures))
            number = rule[pos]
            pos += 1
            first = consume_char_arg(pos)
            if first is None:
                return RuleParse(False, "Operator 'N' requires a character to match.", op_count, tuple(signatures))
            first_arg, pos, _first_bytes = first
            second = consume_char_arg(pos)
            if second is None:
                return RuleParse(False, "Operator 'N' requires a replacement character.", op_count, tuple(signatures))
            second_arg, pos, _second_bytes = second
            args = number + first_arg + second_arg
            op_count += 1
            signatures.append((op, args))
            continue

        if op == "A":
            args_start = pos
            if pos >= len(rule) or not ( _is_base36(rule[pos]) or rule[pos] == "z" ):
                return RuleParse(False, "Operator 'A' requires a base-36 position (or 'z' to append).", op_count, tuple(signatures))
            number = rule[pos]
            pos += 1
            if pos >= len(rule):
                return RuleParse(False, "Operator 'A' requires a string delimiter.", op_count, tuple(signatures))
            delimiter = rule[pos]
            pos += 1
            pieces: list[str] = []
            byte_count = 0
            closed = False
            while pos < len(rule):
                item = _consume_operand(rule, pos)
                if item is None:
                    break
                spelling, next_pos, width, escaped = item
                if escaped:
                    # Hashcat decodes \xHH before checking the delimiter.  An
                    # escaped delimiter therefore closes the A-string instead
                    # of becoming part of its payload.
                    has_non_ascii_or_escape = True
                    escaped_byte = int(spelling[2:4], 16)
                    delimiter_bytes = delimiter.encode("utf-8", "surrogateescape")
                    pos = next_pos
                    if len(delimiter_bytes) == 1 and escaped_byte == delimiter_bytes[0]:
                        closed = True
                        break
                    pieces.append(spelling)
                    byte_count += 1
                    continue
                if spelling == delimiter:
                    pos = next_pos
                    closed = True
                    break
                if ord(spelling) > 127:
                    # AN"STR" accepts UTF-8 byte strings directly. This legacy
                    # flag is informational; A's backend decoders handle those bytes.
                    has_non_ascii_or_escape = True
                pieces.append(spelling)
                byte_count += width
                pos = next_pos
            if not closed:
                return RuleParse(False, "Operator 'A' has an unterminated string operand.", op_count, tuple(signatures))
            if byte_count == 0:
                return RuleParse(False, "Operator 'A' requires a non-empty string operand.", op_count, tuple(signatures))
            if number != "z" and (_base36_value(number) + byte_count - 1) > 35:
                return RuleParse(
                    False,
                    "Operator 'A' string extends beyond Hashcat's maximum insertion position 35.",
                    op_count + byte_count,
                    tuple(signatures),
                    False,
                    has_non_ascii_or_escape,
                    has_unsupported_non_ascii_or_escape,
                )
            args = rule[args_start:pos]
            op_count += byte_count
            signatures.append((op, args))
            continue

        if op == "X":
            if pos + 2 >= len(rule) or any(not _is_base36(ch) for ch in rule[pos:pos + 3]):
                return RuleParse(False, "Operator 'X' requires three base-36 arguments.", op_count, tuple(signatures))
            args = rule[pos:pos + 3]
            pos += 3
            op_count += 1
            signatures.append((op, args))
            cli_only_reason = "Memory extraction operator 'X' is only available with Hashcat -j/-k, not -r rule files."
            continue

        return RuleParse(False, f"Unknown Hashcat rule operator '{op}'.", op_count, tuple(signatures))

    if op_count > max_operations:
        return RuleParse(
            False,
            f"Rule expands to {op_count} operations; Hashcat allows at most {max_operations}.",
            op_count,
            tuple(signatures),
            bool(cli_only_reason),
            has_non_ascii_or_escape,
            has_unsupported_non_ascii_or_escape,
        )

    return RuleParse(
        True,
        cli_only_reason,
        op_count,
        tuple(signatures),
        bool(cli_only_reason),
        has_non_ascii_or_escape,
        has_unsupported_non_ascii_or_escape,
    )


def tokenize_hashcat_rule(rule: str) -> tuple[str, ...] | None:
    """Return canonical command atoms for a syntactically valid Hashcat rule.

    Unlike ``str.split()``, this preserves whitespace inside ``AN<d>STR<d>``
    string operands and retains escaped byte spellings.
    """
    parsed = parse_hashcat_rule(rule)
    if not parsed.valid:
        return None
    return tuple(operator + args for operator, args in parsed.signatures)


def contains_a_string_operator(rule: str) -> bool:
    """Return True when a rule contains a valid or malformed Hashcat A atom.

    This helper identifies A-string atoms for callers that need to classify
    or deliberately exclude them. RULEST Stage 2 and CELF support Bloom-positive A-string atoms as real GPU
    chain operations.
    """
    if "A" not in rule:
        return False
    parsed = parse_hashcat_rule(rule)
    if any(operator == "A" for operator, _args in parsed.signatures):
        return True
    return not parsed.valid and "Operator 'A'" in parsed.reason


def is_valid_hashcat_rule_syntax(rule: str, *, allow_cli_only: bool = False) -> bool:
    """Return whether the input is valid Hashcat syntax for a rule file by default."""
    parsed = parse_hashcat_rule(rule)
    return parsed.valid and (allow_cli_only or not parsed.cli_only)


def should_exclude_rule(
    rule: str,
    *,
    supported_operators: FrozenSet[str] = RULEST_GPU_OPERATORS,
    allow_cli_only: bool = False,
) -> bool:
    """Return True when a rule is not usable by the requested backend profile."""
    if not rule:
        return False
    parsed = parse_hashcat_rule(rule)
    if not parsed.valid:
        return True
    if parsed.cli_only and not allow_cli_only:
        return True
    if parsed.has_unsupported_non_ascii_or_escape:
        return True
    return any(op not in supported_operators for op, _args in parsed.signatures)


def validate_parsed_rule_for_gpu(
    parsed: RuleParse,
    *,
    supported_operators: FrozenSet[str] = RULEST_GPU_OPERATORS,
    exclude_aggressive_truncation: bool = False,
) -> bool:
    """Validate an already-parsed rule without parsing it a second time."""
    if not parsed.valid or parsed.cli_only or parsed.has_unsupported_non_ascii_or_escape:
        return False
    if exclude_aggressive_truncation and any(
        operator in ("x", "O", "'") for operator, _args in parsed.signatures
    ):
        return False
    return all(operator in supported_operators for operator, _args in parsed.signatures)


def validate_rule_for_gpu(
    rule: str,
    *,
    supported_operators: FrozenSet[str] = RULEST_GPU_OPERATORS,
    allow_empty: bool = True,
) -> bool:
    """Validate syntax, rule-file eligibility and support in a GPU backend."""
    if rule == "":
        return allow_empty
    parsed = parse_hashcat_rule(rule)
    return validate_parsed_rule_for_gpu(parsed, supported_operators=supported_operators)



def hashcat_rule_operation_count(rule: str) -> int | None:
    """Return the byte-oriented Hashcat function count for a syntactic rule.

    This parses with a limit large enough to inspect over-budget chains, then
    leaves the standard 31-operation acceptance decision to
    ``validate_rule_for_gpu``. A-string payloads are counted by UTF-8 bytes,
    matching Hashcat's rule engine rather than Unicode code points.
    """
    if not isinstance(rule, str):
        return None
    encoded_length = len(rule.encode("utf-8", errors="surrogatepass"))
    parsed = parse_hashcat_rule(
        rule,
        max_operations=max(HASHCAT_MAX_RULE_OPERATIONS, encoded_length),
        max_line_bytes=None,
    )
    if not parsed.valid or parsed.cli_only:
        return None
    return int(parsed.operation_count)

def validate_rules_for_gpu(
    rules: list[str],
    *,
    supported_operators: FrozenSet[str] = RULEST_GPU_OPERATORS,
) -> list[str]:
    """Filter a sequence to non-empty, backend-supported Hashcat rules."""
    valid: list[str] = []
    for rule in rules:
        if not isinstance(rule, str):
            continue
        normalized = rule.rstrip("\n\r")
        if normalized and validate_rule_for_gpu(normalized, supported_operators=supported_operators):
            valid.append(normalized)
    return valid
