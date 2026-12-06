"""Load small, curated rule files as additional CELF candidates.

These rules are not preselected. They pass the same GPU compatibility and
chain-depth checks as generated candidates, then CELF evaluates their exact
marginal target coverage alongside the rest of the candidate pool.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .common import (
    HashcatRuleValidator, MAX_CHAIN_STRING_LEN, MAX_HASHCAT_CHAIN, _kb,
    split_rule_chain, count_rule_chain_depth, is_aggressive_truncation_rule,
)


@dataclass
class CelfSeedLoadStats:
    files: int = 0
    lines: int = 0
    valid: int = 0
    invalid: int = 0
    duplicates: int = 0
    already_present: int = 0
    over_depth: int = 0
    aggressive_truncation: int = 0
    capped: bool = False


def format_celf_seed_status_messages(
    seed_paths,
    loaded_rules,
    stats: CelfSeedLoadStats | None,
    *,
    max_rules: int,
    max_depth: int,
    stage_seed_path: str | Path | None = None,
) -> list[str]:
    """Describe whether optional CELF seed injection is disabled or imported."""
    paths = list(seed_paths or ())
    if not paths:
        if stage_seed_path:
            return [
                "[CELF SEED] Disabled (optional) — a custom seed file is configured "
                "for Stage S only; enable CELF seed injection to add it to the CELF pool."
            ]
        return [
            "[CELF SEED] Disabled (optional) — no custom CELF seed file was supplied."
        ]

    names = ", ".join(Path(path).name for path in paths)
    accepted = len(loaded_rules or ())
    if stats is None:
        return [
            f"[CELF SEED] Enabled | files={len(paths)} ({names}) | "
            "validation statistics unavailable."
        ]

    cap_note = " | limit_reached=yes" if stats.capped else " | limit_reached=no"
    aggr_note = (
        f" | aggressive_truncation_excluded={stats.aggressive_truncation:,}"
        if stats.aggressive_truncation else ""
    )
    return [
        f"[CELF SEED] Enabled | files={len(paths)} ({names}) | "
        f"max_rules={int(max_rules):,} | max_depth={int(max_depth)}",
        f"[CELF SEED] File scan complete | accepted={accepted:,} | "
        f"files_read={stats.files:,} | lines_scanned={stats.lines:,} | "
        f"invalid={stats.invalid:,} | duplicates={stats.duplicates:,} | "
        f"over_depth={stats.over_depth:,}{aggr_note}{cap_note}",
    ]


def load_celf_seed_rules(
    paths: Iterable[str | Path],
    *,
    max_rules: int = 1000,
    max_depth: int = MAX_HASHCAT_CHAIN,
    existing_rules: Iterable[str] = (),
    exclude_aggressive_truncation: bool = False,
) -> tuple[list[str], CelfSeedLoadStats]:
    """Read up to ``max_rules`` unique, valid rules from one or more files.

    File order is preserved, so users can put their most trusted rules first.
    ``existing_rules`` prevents a file candidate from duplicating a rule that
    the normal extraction pipeline has already produced.  A value of zero for
    ``max_rules`` disables the import and negative limits are rejected.

    ``exclude_aggressive_truncation``, when True, drops any imported candidate
    whose chain contains x / O / ' (see common.AGGRESSIVE_TRUNCATION_COMMANDS)
    before it is counted toward ``max_rules`` or handed to CELF -- i.e. these
    rules are simply never passed to CELF in the first place. Off by default.
    """
    limit = int(max_rules)
    if limit < 0:
        raise ValueError("CELF seed rule limit must be 0 or greater")
    depth_limit = max(1, min(MAX_HASHCAT_CHAIN, int(max_depth)))
    stats = CelfSeedLoadStats()
    if limit == 0:
        return [], stats

    known = set(existing_rules)
    loaded: list[str] = []
    loaded_set: set[str] = set()

    for raw_path in paths:
        if _kb.poll():
            break
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"CELF seed rules file not found: {path}")
        stats.files += 1
        with path.open("r", encoding="utf-8", errors="surrogateescape", newline=None) as handle:
            for line_number, line in enumerate(handle, 1):
                if line_number % 2048 == 0 and _kb.poll():
                    return loaded, stats
                stats.lines += 1
                rule = line.rstrip("\r\n")
                if not rule or rule.startswith("#"):
                    continue
                if rule == ":":
                    stats.invalid += 1
                    continue
                # Checked before validate_rule_for_gpu(): that validator also
                # honors the global EXCLUDE_AGGRESSIVE_TRUNCATION flag (it's
                # the shared choke point for every stage), so checking here
                # first keeps these rules counted under their own stat
                # instead of folding into "invalid".
                if exclude_aggressive_truncation and is_aggressive_truncation_rule(rule):
                    stats.aggressive_truncation += 1
                    continue
                if not HashcatRuleValidator.validate_rule_for_gpu(rule):
                    stats.invalid += 1
                    continue
                tokens = split_rule_chain(rule)
                if count_rule_chain_depth(rule) > depth_limit:
                    stats.over_depth += 1
                    continue
                encoded_len = (sum(len(token.encode("utf-8", errors="surrogateescape")) for token in tokens)
                               + max(0, len(tokens) - 1))
                if (not tokens or len(tokens) > MAX_HASHCAT_CHAIN
                        or encoded_len > MAX_CHAIN_STRING_LEN - 1):
                    stats.invalid += 1
                    continue
                if rule in known:
                    stats.already_present += 1
                    continue
                if rule in loaded_set:
                    stats.duplicates += 1
                    continue
                loaded.append(rule)
                loaded_set.add(rule)
                stats.valid += 1
                if len(loaded) >= limit:
                    stats.capped = True
                    return loaded, stats

    return loaded, stats
