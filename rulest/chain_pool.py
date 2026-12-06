"""Helpers for building GPU atomic-rule pools and candidate sequences.

Kept separate from the OpenCL engine so pool membership and sequence-index
invariants can be tested without an installed OpenCL runtime.
"""
from __future__ import annotations

from typing import Iterable, Mapping

from utilities.hashcat_rule_validation import contains_a_string_operator

from .common import split_rule_chain


def collect_atomic_rule_tokens(
    chains: Iterable[str], *, include_a_strings: bool = True,
) -> list[str]:
    """Return sorted unique atomic tokens referenced by ``chains``.

    A-string operators are included by default so Stage S Bloom-positive
    candidates can flow through Stage 2, GA, CELF and exact verification.
    Callers can explicitly opt out for a deliberately ordinary-only pool.
    """
    return sorted({
        token
        for chain in chains
        for token in split_rule_chain(chain)
        if include_a_strings or not contains_a_string_operator(token)
    })


def normalize_a_string_terminal(tokens: list) -> list:
    """Reorder a chain so every A-string operation moves after the rest.

    The relative order of the ordinary operations is preserved, and so is
    the relative order of the A-string operations among themselves; only an
    A-string operation's position relative to the ordinary ones changes.
    This lets a chain that interleaves A with ordinary operations (an
    imported seed chain, or a GA individual produced by crossover/mutation)
    be normalized into a Hashcat-valid shape instead of being discarded or
    truncated. Returns a new list; ``tokens`` is left untouched.
    """
    ordinary = [token for token in tokens if not contains_a_string_operator(token)]
    a_strings = [token for token in tokens if contains_a_string_operator(token)]
    if len(ordinary) == len(tokens):
        return list(tokens)
    return ordinary + a_strings


def build_chain_sequence_indices(
    chains: Iterable[str],
    rule_index: Mapping[str, int],
    max_depth: int,
    *,
    strict: bool = True,
) -> tuple[list[int], list[int], int]:
    """Flatten chain token indices in the same layout consumed by OpenCL.

    By default, a missing token is an error instead of silently becoming
    ``-1`` (which makes the GPU interpreter stop before applying the rest of
    that candidate). Callers may opt out only for diagnostic/legacy handling.
    """
    depth_limit = max(1, int(max_depth))
    indices: list[int] = []
    depths: list[int] = []
    truncated = 0
    missing: list[str] = []

    for chain in chains:
        parts = split_rule_chain(chain)
        if len(parts) > depth_limit:
            truncated += 1
            parts = parts[:depth_limit]
        depths.append(len(parts))
        for token in parts:
            index = rule_index.get(token)
            if index is None:
                if strict:
                    missing.append(token)
                indices.append(-1)
            else:
                indices.append(int(index))
        indices.extend([-1] * max(0, depth_limit - len(parts)))

    if strict and missing:
        examples = ", ".join(repr(token) for token in dict.fromkeys(missing[:8]))
        raise ValueError(
            f"GPU candidate sequence contains {len(missing):,} token(s) missing "
            f"from the atomic rule pool; example(s): {examples}"
        )

    return indices, depths, truncated


def merge_bloom_positive_a_string_hits(
    rule_pool: Iterable[str],
    single_rule_hits,
    a_string_hits: Mapping[str, int],
) -> list[str]:
    """Promote only Bloom-positive Stage-S A atoms into later-stage pools.

    The fixed Stage-S inventory contains 196,810 Hashcat-valid positional candidates,
    but Stage 2 / GA should receive only A atoms with at least one
    BASE-output/Bloom-positive result. Their counts are merged into the
    single-rule hit counter so Stage 2 and GA can prioritize these atoms.
    """
    promoted: list[tuple[str, int]] = []
    for rule, count in (a_string_hits or {}).items():
        hits = int(count)
        if hits > 0 and contains_a_string_operator(rule):
            promoted.append((rule, hits))

    if promoted:
        single_rule_hits.update(dict(promoted))

    return list(dict.fromkeys([
        *rule_pool,
        *(rule for rule, _hits in promoted),
    ]))


def rank_ga_hot_rules_without_a_strings(single_rule_hits: Mapping[str, int]) -> list[str]:
    """Return ordinary Bloom-positive atoms for GA's hot-seed subset.

    A-string rules remain in the full Stage-2/GA mutation and crossover pool,
    but are deliberately excluded from generation-zero hot/seed slots. This
    prevents the dedicated Stage-S family from displacing ordinary high-value
    atoms in the GA's initial population.
    """
    return [
        rule for rule, count in sorted(
            (single_rule_hits or {}).items(), key=lambda item: -int(item[1]),
        )
        if int(count) > 0 and not contains_a_string_operator(rule)
    ]
