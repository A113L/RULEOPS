"""CPU-backed Rule Helper for RULEOPS.

The preview delegates operations to RULEST's reference interpreter. It
supports the RULEST CPU/GPU operator set, including Hashcat 8.1 ``AN<d>STR<d>``
string insertion and ``NnXY`` occurrence replacement.
"""
from __future__ import annotations

from utilities.hashcat_rule_validation import (
    HASHCAT_MAX_RULE_OPERATIONS,
    HASHCAT_MAX_RULE_LINE_BYTES,
    NTH_REPLACE_OPS,
    RULEST_GPU_OPERATORS,
    parse_hashcat_rule,
)
from utilities.hashcat_rule_ops import parse_hashcat_string_insert
from rulest.common import _py_apply_single_rule

RULE_HELPER_OPERATORS = frozenset(RULEST_GPU_OPERATORS | NTH_REPLACE_OPS)
MAX_INPUT_BYTES = 256
MAX_OUTPUT_BYTES = 32_768


def _base36(value: str) -> int:
    if len(value) != 1:
        return -1
    if "0" <= value <= "9":
        return ord(value) - ord("0")
    if "A" <= value <= "Z":
        return ord(value) - ord("A") + 10
    return -1


def _predicted_length(operator: str, args: str, current_length: int) -> int:
    """Conservative output-size bound before asking the interpreter to allocate."""
    if operator in {"d", "f", "q", "h", "H"}:
        return current_length * 2
    if operator == "p" and args:
        count = _base36(args[0])
        return current_length * (count + 1) if count > 0 else current_length
    if operator == "i":
        return current_length + 1
    if operator in {"z", "Z"} and args:
        count = _base36(args[0])
        return current_length + max(0, count)
    if operator == "y" and args:
        count = _base36(args[0])
        return current_length + min(current_length, max(0, count))
    if operator == "Y" and args:
        count = _base36(args[0])
        return current_length * 2 if count > 0 and current_length >= count else current_length
    if operator == "v" and len(args) >= 2:
        count = _base36(args[0])
        return current_length + (current_length // count if count > 0 else 0)
    if operator == "A":
        _position, payload = parse_hashcat_string_insert("A" + args)
        return current_length + len(payload)
    return current_length


def apply_hashcat_rule(word: str, rule: str) -> dict:
    """Apply one compact or whitespace-separated RULEOPS-supported rule chain.

    Words are interpreted as byte strings using the same Latin-1 byte mapping
    as RULEST's CPU reference. Hashcat rules with non-ASCII/\\xHH rule
    operands, CLI-only commands, and commands not implemented by RULEST are
    rejected explicitly instead of returning a misleading partial result.
    """
    if not isinstance(word, str) or not isinstance(rule, str):
        raise ValueError("Word and rule must both be text values.")
    try:
        encoded_word = word.encode("latin-1")
    except UnicodeEncodeError as exc:
        raise ValueError(
            "The current RULEOPS byte interpreter accepts Latin-1 input bytes only; "
            "this word contains a character outside that byte range."
        ) from exc
    if len(encoded_word) > MAX_INPUT_BYTES:
        raise ValueError(f"Word Input is limited to {MAX_INPUT_BYTES} bytes.")
    rule_bytes = len(rule.encode("utf-8", errors="surrogateescape"))
    if rule_bytes > HASHCAT_MAX_RULE_LINE_BYTES:
        raise ValueError(
            f"Rule Input is limited to {HASHCAT_MAX_RULE_LINE_BYTES} UTF-8 bytes "
            "per line (Hashcat allows at most 31 operations)."
        )

    parsed = parse_hashcat_rule(rule, max_operations=HASHCAT_MAX_RULE_OPERATIONS)
    if not parsed.valid:
        raise ValueError(parsed.reason or "Invalid Hashcat rule syntax.")
    if parsed.cli_only:
        detail = parsed.reason or "This command is only available with Hashcat -j/-k, not -r rule files."
        raise ValueError(f"CLI-only Hashcat command is not supported here: {detail}")
    if parsed.has_unsupported_non_ascii_or_escape:
        raise ValueError(
            "Non-ASCII and \\xHH operands on commands other than A are not supported "
            "by the RULEST byte interpreter."
        )

    unsupported = sorted({operator for operator, _args in parsed.signatures if operator not in RULE_HELPER_OPERATORS})
    if unsupported:
        names = ", ".join(repr(item) for item in unsupported)
        raise ValueError(f"Valid Hashcat syntax, but not implemented by the RULEOPS Rule Helper: {names}.")

    current = word
    steps = []
    prefer_utf8_display = False

    def display_value(value: str) -> str:
        if prefer_utf8_display:
            try:
                return value.encode("latin-1").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                pass
        return value

    for operator, args in parsed.signatures:
        predicted = _predicted_length(operator, args, len(current))
        if predicted > MAX_OUTPUT_BYTES:
            raise ValueError(
                f"Rule output would exceed the {MAX_OUTPUT_BYTES}-byte preview safety limit; "
                "shorten the word or use a less expansive rule."
            )
        command = operator + args
        if operator == "A":
            _position, inserted = parse_hashcat_string_insert(command)
            if any(byte >= 0x80 for byte in inserted):
                try:
                    inserted.decode("utf-8")
                    prefer_utf8_display = True
                except UnicodeDecodeError:
                    pass
        transformed = _py_apply_single_rule(command, current)
        if transformed is None:
            raise ValueError(f"RULEOPS could not execute command {operator!r} with its supplied arguments.")
        current = transformed
        if len(current) > MAX_OUTPUT_BYTES:
            raise ValueError(f"Rule output exceeds the {MAX_OUTPUT_BYTES}-byte preview safety limit.")
        steps.append({"operator": operator, "arguments": args, "result": display_value(current)})

    return {
        "result": display_value(current),
        "operation_count": parsed.operation_count,
        "steps": steps,
        "operators": sorted({operator for operator, _args in parsed.signatures}),
    }
