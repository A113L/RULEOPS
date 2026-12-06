#!/usr/bin/env python3
"""Hashcat 8 rule-file validation and Aether-kernel compatibility checks.

The validator deliberately separates three questions:
1. Is the line syntactically valid Hashcat 8 rule syntax?
2. Is it legal in a rule file passed with ``-r`` (rather than CLI ``-j/-k``)?
3. Can the current Aether OpenCL interpreter benchmark every operation in the rule chain faithfully?

Only lines passing all three checks are sent to the Aether kernel. Supported
Hashcat -r command chains are executed sequentially; valid commands not yet
implemented by the kernel are reported separately.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable
import json

from .hashcat_rule_validation import parse_hashcat_rule

HASHCAT_MAX_RULE_OPERATIONS = 31
AETHER_MAX_RULE_BYTES = 255  # one byte is reserved for the packed-buffer terminator

# Aether's actual OpenCL support profile.  Syntax is parsed centrally by
# hashcat_rule_validation; these sets only describe this backend's semantics.
AETHER_NO_ARG = frozenset(":lucCSt rdf{}[]qkKhHE".replace(" ", ""))
AETHER_ONE_BASE36 = frozenset("TDLR+-. ,'pzyZY".replace(" ", ""))
AETHER_TWO_BASE36 = frozenset("xO*")
AETHER_ONE_CHAR = frozenset("$^@e")
AETHER_TWO_CHAR = frozenset("s")
AETHER_NUM_CHAR = frozenset("iovB3")
AETHER_NTH_REPLACE = frozenset("N")
AETHER_STRING_INSERT = frozenset("A")


@dataclass
class RuleLineResult:
    line_number: int
    rule: str
    status: str
    reason: str = ""
    operation_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_rule(rule: str) -> tuple[str, str, int, list[tuple[str, str]]]:
    """Return Aether status for a rule parsed by the shared Hashcat parser."""
    parsed = parse_hashcat_rule(rule)
    signatures = list(parsed.signatures)
    if not parsed.valid:
        return "invalid", parsed.reason, parsed.operation_count, signatures
    if parsed.operation_count == 0:
        return "invalid", "Empty rule.", 0, signatures
    if parsed.cli_only:
        return "cli_only", parsed.reason, parsed.operation_count, signatures
    if parsed.has_unsupported_non_ascii_or_escape:
        return (
            "unsupported",
            "Valid Hashcat rule, but Aether's current OpenCL kernel only supports literal ASCII operands (not \\xHH escapes or UTF-8 multi-byte operands).",
            parsed.operation_count,
            signatures,
        )

    for op, args in signatures:
        supported = (
            (op in AETHER_NO_ARG and not args)
            or (op in AETHER_ONE_BASE36 and len(args) == 1)
            or (op in AETHER_TWO_BASE36 and len(args) == 2)
            or (op in AETHER_ONE_CHAR and len(args) == 1)
            or (op in AETHER_TWO_CHAR and len(args) == 2)
            or (op in AETHER_NUM_CHAR and len(args) == 2)
            or (op in AETHER_NTH_REPLACE and len(args) == 3)
            or (op in AETHER_STRING_INSERT and len(args) >= 4)
        )
        if not supported:
            return (
                "unsupported",
                f"Valid Hashcat rule, but operator '{op}' is not implemented by the current Aether OpenCL interpreter.",
                parsed.operation_count,
                signatures,
            )
    return "valid", "", parsed.operation_count, signatures


def validate_rule_lines(lines: Iterable[str]) -> dict[str, Any]:
    """Validate iterable source lines and return benchmark-ready rules + stats."""
    results: list[RuleLineResult] = []
    benchmark_rules: list[dict[str, Any]] = []
    blank = comments = 0

    for line_number, raw_line in enumerate(lines, 1):
        # Drop line terminators only. Do not strip trailing spaces: a literal
        # space may be an operator argument (for example, ``$ ``).
        line = raw_line.rstrip("\r\n")
        if line_number == 1 and line.startswith("\ufeff"):
            # str.removeprefix() was added in Python 3.9; Aether also runs in
            # Python 3.8 environments, so remove the UTF-8 BOM compatibly.
            line = line[1:]
        if not line or line.isspace():
            blank += 1
            continue
        if line.lstrip().startswith("#"):
            comments += 1
            continue

        candidate = line.lstrip()
        status, reason, operations, _signatures = _parse_rule(candidate)
        encoded_length = len(candidate.encode("utf-8", "surrogateescape"))
        if status == "valid" and encoded_length > AETHER_MAX_RULE_BYTES:
            status = "unsupported"
            reason = (
                f"Valid Hashcat rule, but its {encoded_length}-byte source line exceeds "
                f"Aether's {AETHER_MAX_RULE_BYTES}-byte packed rule limit."
            )
        result = RuleLineResult(line_number, candidate, status, reason, operations)
        results.append(result)
        if status == "valid":
            benchmark_rules.append({"line_number": line_number, "rule": candidate, "operation_count": operations})

    counts = {
        "total_lines": 0,
        "active_rules": len(results),
        "benchmarkable_rules": sum(1 for item in results if item.status == "valid"),
        "invalid_rules": sum(1 for item in results if item.status == "invalid"),
        "cli_only_rules": sum(1 for item in results if item.status == "cli_only"),
        "unsupported_rules": sum(1 for item in results if item.status == "unsupported"),
        "comment_lines": comments,
        "blank_lines": blank,
    }
    counts["total_lines"] = counts["active_rules"] + comments + blank
    return {
        "summary": counts,
        "benchmark_rules": benchmark_rules,
        "issues": [item.to_dict() for item in results if item.status != "valid"],
        "results": [item.to_dict() for item in results],
    }


def validate_rule_file(path: str | Path) -> dict[str, Any]:
    """Read and validate a UTF-8 (or byte-preserving) Hashcat rule file."""
    source = Path(path)
    with source.open("r", encoding="utf-8-sig", errors="surrogateescape", newline="") as stream:
        report = validate_rule_lines(stream)
    report["source_name"] = source.name
    return report


def validate_rule_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Validate optimizer report records before writing the optimized rule file.

    Each report record represents exactly one rule. Embedded line breaks and
    non-string rule values are rejected rather than being interpreted as
    multiple commands or merged rules.
    """
    source_records = list(records)
    raw_rules: list[str] = []
    malformed_records: set[int] = set()
    for index, record in enumerate(source_records):
        value = record.get("rule") if isinstance(record, dict) else None
        if not isinstance(value, str) or "\n" in value or "\r" in value:
            malformed_records.add(index)
            raw_rules.append("\x00")
        else:
            raw_rules.append(value)

    report = validate_rule_lines(raw_rules)
    valid_rules: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for index, (record, result) in enumerate(zip(source_records, report["results"])):
        if index in malformed_records:
            status = "invalid"
            reason = "Optimizer report entry must contain exactly one rule line as a string."
            rule_text = repr(record.get("rule") if isinstance(record, dict) else record)
        else:
            status = result["status"]
            reason = result["reason"]
            rule_text = result["rule"]

        if status == "valid":
            accepted = dict(record)
            accepted["rule"] = rule_text
            valid_rules.append(accepted)
        else:
            issues.append({
                "record_number": index + 1,
                "rule": rule_text,
                "status": status,
                "reason": reason,
                "operation_count": result.get("operation_count", 0),
            })

    summary = dict(report["summary"])
    return {"valid_rules": valid_rules, "summary": summary, "issues": issues}


def _display_rule_text(rule: str) -> str:
    """Make arbitrary source bytes printable in UTF-8 validation sidecars."""
    pieces: list[str] = []
    for char in str(rule):
        code = ord(char)
        if 0xDC80 <= code <= 0xDCFF:
            pieces.append(f"\\x{code - 0xDC00:02x}")
        elif 0xD800 <= code <= 0xDFFF:
            pieces.append(f"\\u{code:04x}")
        else:
            pieces.append(char)
    return "".join(pieces)


def write_validation_artifacts(report: dict[str, Any], output_dir: str | Path, base_name: str) -> list[str]:
    """Write a compact JSON report and line-numbered issue lists."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    json_path = target / f"{base_name}_validation_report.json"
    public_report = {
        "source_name": report.get("source_name"),
        "summary": report["summary"],
        "issues": report["issues"],
    }
    json_path.write_text(json.dumps(public_report, ensure_ascii=True, indent=2), encoding="utf-8")
    written.append(str(json_path))

    issue_groups = (
        ("invalid_rules", "invalid", "invalid"),
        ("cli_only_rules", "cli_only", "cli_only"),
        ("unsupported_rules", "unsupported", "unsupported_by_aether"),
    )
    for suffix, status, _ in issue_groups:
        entries = [item for item in report["issues"] if item["status"] == status]
        if not entries:
            continue
        path = target / f"{base_name}_{suffix}.txt"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(f"# Aether validation: {status}; source={report.get('source_name', '')}\n")
            stream.write("# Format: # line N: reason, followed by the exact source rule on the next line\n\n")
            for item in entries:
                reason = str(item.get("reason", "")).replace("\r", " ").replace("\n", " ")
                stream.write(f"# line {item['line_number']}: {reason}\n")
                stream.write(f"{_display_rule_text(item['rule'])}\n")
        written.append(str(path))
    return written
