"""Helpers for building GPU atomic-rule pools and candidate sequences.

Kept separate from the OpenCL engine so pool membership and sequence-index
invariants can be tested without an installed OpenCL runtime.
"""
from __future__ import annotations

from typing import Iterable, Mapping

from utilities.hashcat_rule_validation import contains_a_string_operator

from .common import split_rule_chain
from .token_strip import _OffsetRuleBuffer


def collect_atomic_rule_tokens(
    chains: Iterable[str], *, include_a_strings: bool = True,
) -> list[str]:
    """Return sorted unique atomic tokens referenced by ``chains``.

    A-string operators are included by default so Stage S Bloom-positive
    candidates can flow through Stage 2, CELF and exact verification.
    Callers can explicitly opt out for a deliberately ordinary-only pool.
    """
    # A Python set[str] followed by sorted() kept two full representations of
    # the atomic universe alive at once. Store exact membership as packed bytes
    # and decode only the final sorted list required by the GPU rule pool.
    tokens = _OffsetRuleBuffer()
    for chain in chains:
        for token in split_rule_chain(chain):
            if include_a_strings or not contains_a_string_operator(token):
                tokens.add(token)
    result = sorted(tokens)
    tokens.clear()
    return result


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
    but Stage 2 should receive only A atoms with at least one
    BASE-output/Bloom-positive result. Their counts are merged into the
    single-rule hit counter so Stage 2 can prioritize these atoms.
    """
    # The caller hands us the dedicated Stage-2 pool. Extend it in place so
    # we do not keep a second concatenated list and a temporary dict solely
    # to deduplicate a comparatively small A-string hit subset.
    result = rule_pool if isinstance(rule_pool, list) else list(rule_pool)
    seen = _OffsetRuleBuffer(
        initial_capacity=max(256, int((len(result) + len(a_string_hits or {})) / 0.65))
    )
    for rule in result:
        seen.add(rule)
    for rule, count in (a_string_hits or {}).items():
        hits = int(count)
        if hits > 0 and contains_a_string_operator(rule):
            single_rule_hits[rule] += hits
            if seen.add(rule):
                result.append(rule)
    seen.clear()
    return result


