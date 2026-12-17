"""Compact Stage-S seed manifest for GPU-side Cartesian generation.

The manifest describes deterministic families as Cartesian products of atomic
Hashcat rule tokens.  It deliberately contains integer-ready token choices,
not materialized Python rule strings.  Date and externally supplied seeds are
streamed separately by :func:`iter_stage_s_fixed_sequences`.
"""
from __future__ import annotations

import itertools
import math
from typing import Iterable, Iterator, Sequence

import numpy as np

from .common import (
    HashcatRuleValidator,
    LEET_OPS,
    SPECIAL_CHARS_CORE,
    SPECIAL_CHARS_TOP,
    split_rule_chain,
)


def _valid_tokens(tokens: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        token for token in tokens
        if HashcatRuleValidator.validate_rule_for_gpu(token)
    ))


def build_stage_s_gpu_manifest(max_depth: int, extra_seed_chains: Iterable[str] = ()) -> dict:
    """Build small Cartesian descriptors for the combinatorial Stage-S families.

    This is control-plane preparation only: the potentially large Cartesian
    products are enumerated by the OpenCL kernel, not by Python.
    """
    max_depth = max(1, int(max_depth))
    digits = tuple("0123456789")
    prefix_digits = _valid_tokens(f"^{d}" for d in digits)
    suffix_digits = _valid_tokens(f"${d}" for d in digits)
    digit_ops = _valid_tokens((*prefix_digits, *suffix_digits, "[", "]"))
    transform_ops = _valid_tokens((
        "l", "u", "c", "C", "t", "r", "d", "f", "E", "k", "K",
        "{", "}", "[", "]",
    ))
    special_top = tuple(SPECIAL_CHARS_TOP)
    special_core = tuple(SPECIAL_CHARS_CORE)
    suffix_special = _valid_tokens(f"${ch}" for ch in special_top)
    prefix_special = _valid_tokens(f"^{ch}" for ch in special_top)
    special_ops = _valid_tokens((*suffix_special, *prefix_special))
    chars_n = tuple(digits) + tuple(special_core)
    prefix_chars = _valid_tokens(f"^{ch}" for ch in chars_n)
    suffix_chars = _valid_tokens(f"${ch}" for ch in chars_n)
    inserts = _valid_tokens(
        f"i{pos}{ch}" for pos in range(6) for ch in (tuple(digits) + tuple(special_core))
    )

    descriptors: list[tuple[tuple[str, ...], ...]] = []
    seen_descriptors = set()
    atom_set = set()

    def add_cartesian(slots: Sequence[Iterable[str]]) -> None:
        # Stage S historically evaluates only multi-atom chains (depth >= 2);
        # depth-1 rules are already covered by Stage 1. Keep that boundary so
        # the GPU-native path does not rescan or inflate Stage-S hit counts.
        if not slots or len(slots) < 2 or len(slots) > max_depth:
            return
        normalized = tuple(_valid_tokens(slot) for slot in slots)
        if any(not slot for slot in normalized):
            return
        max_serialized = sum(max(len(token.encode("utf-8")) for token in slot) for slot in normalized) + len(normalized) - 1
        if max_serialized > 255:
            return
        if normalized in seen_descriptors:
            return
        seen_descriptors.add(normalized)
        descriptors.append(normalized)
        for slot in normalized:
            atom_set.update(slot)

    # A/B/C: pure prefix, pure suffix and mixed numeric sequences. One
    # combined descriptor covers the union of all three legacy families,
    # avoiding a second GPU scan for A/B sequences already present in C.
    for depth in range(1, min(4, max_depth) + 1):
        add_cartesian([(*prefix_digits, *suffix_digits)] * depth)

    # D: one transformation followed by numeric/position operations.
    # Square-bracket operators are also in the K transform-pair family, so
    # omit them here to avoid dispatching those same candidates twice.
    for depth in range(2, min(4, max_depth) + 1):
        d_digit_ops = (tuple(token for token in digit_ops if token not in ("[", "]"))
                       if depth == 2 else digit_ops)
        for transform in transform_ops:
            add_cartesian([[transform], *([d_digit_ops] * (depth - 1))])

    # F/G: repeated special-character suffixes and prefixes.
    for depth in range(1, min(3, max_depth) + 1):
        add_cartesian([suffix_special] * depth)
        add_cartesian([prefix_special] * depth)

    # H: transform followed by special-character operations.
    for depth in range(2, min(3, max_depth) + 1):
        for transform in transform_ops:
            add_cartesian([[transform], *([special_ops] * (depth - 1))])

    # I: digit runs terminated by a special character, in both directions.
    for depth in range(2, min(4, max_depth) + 1):
        for special in special_core:
            add_cartesian([suffix_digits] * (depth - 1) + [[f"${special}"]])
            add_cartesian([[f"^{special}"]] + [prefix_digits] * (depth - 1))

    # J: leet transform followed by a digit/special insertion.
    leet_followup = _valid_tokens((
        *suffix_digits, *prefix_digits,
        *(f"${ch}" for ch in special_core),
        *(f"^{ch}" for ch in special_core),
    ))
    if max_depth >= 2:
        for leet_op in _valid_tokens(LEET_OPS):
            add_cartesian([[leet_op], leet_followup])

    # K: two general transformation operators.
    if max_depth >= 2:
        add_cartesian([transform_ops, transform_ops])

    # L: special character plus a numeric run.
    for depth in range(2, min(3, max_depth) + 1):
        for special in special_core:
            add_cartesian([[f"${special}"]] + [suffix_digits] * (depth - 1))
            add_cartesian([prefix_digits] * (depth - 1) + [[f"^{special}"]])

    # M: leet and transform operator pairs, in both orders.
    if max_depth >= 2:
        add_cartesian([_valid_tokens(LEET_OPS), transform_ops])
        add_cartesian([transform_ops, _valid_tokens(LEET_OPS)])
        # J also includes ordered pairs of distinct leet operators. Emit each
        # pair as a one-candidate descriptor so it is generated on-device.
        for first in _valid_tokens(LEET_OPS):
            for second in _valid_tokens(LEET_OPS):
                if first != second:
                    add_cartesian([[first], [second]])

    # N: combined prefix/suffix patterns.
    if max_depth >= 2:
        add_cartesian([prefix_chars, suffix_chars])
    if max_depth >= 3:
        add_cartesian([prefix_chars, prefix_chars, suffix_chars])
        add_cartesian([prefix_chars, suffix_chars, suffix_chars])
    if max_depth >= 4:
        add_cartesian([prefix_digits, prefix_digits, suffix_chars, suffix_chars])
        add_cartesian([prefix_chars, prefix_chars, suffix_digits, suffix_digits])
        add_cartesian([prefix_digits, prefix_digits, prefix_digits, suffix_chars])
        add_cartesian([prefix_chars, suffix_digits, suffix_digits, suffix_digits])

    # O: internal insertions. Preserve the original six transform operators
    # used by this family (not the broader D/H/K transform pool).
    insert_transform_ops = _valid_tokens(("l", "u", "c", "C", "t", "r"))
    # The Cartesian products cover insertion token choice and pairings without
    # constructing full candidate strings.
    if max_depth >= 2:
        add_cartesian([insert_transform_ops, inserts])
        add_cartesian([inserts, insert_transform_ops])
        add_cartesian([inserts, suffix_digits])
        add_cartesian([prefix_digits, inserts])
    if max_depth >= 3:
        for p1 in range(0, 4):
            for p2 in range(p1 + 1, 5):
                first = _valid_tokens(f"i{p1}{d}" for d in digits)
                second = _valid_tokens(f"i{p2}{d}" for d in digits)
                add_cartesian([first, second])

    # P: popular numeric strings and the constrained low-diversity digit
    # family are expanded on the GPU as well. A descriptor per popular string
    # preserves the curated patterns; low-diversity strings of length 3/4 are
    # already covered by the following Cartesian family and are omitted here.
    popular_pats = (
        "00", "11", "22", "33", "44", "55", "66", "77", "88", "99",
        "000", "111", "222", "333", "444", "555", "666", "777", "888", "999",
        "0000", "1111", "2222", "3333", "4444", "5555", "6666", "7777", "8888", "9999",
        "123", "321", "0123", "1234", "4321", "2345", "5432", "6789", "9876",
        "1357", "2468", "1122", "2211", "1212", "2121", "1221", "2112",
        "1337", "7331", "420", "007", "69", "666", "777", "999",
        "2020", "2021", "2022", "2023", "2024", "2025", "2026",
        "2010", "2015", "2019", "2000", "1990", "1999", "1980", "1970", "1960",
    )
    for pattern in popular_pats:
        if 2 <= len(pattern) <= max_depth and not (len(pattern) in (3, 4) and len(set(pattern)) <= 2):
            add_cartesian([[f"${digit}"] for digit in pattern])
            add_cartesian([[f"^{digit}"] for digit in reversed(pattern)])

    # A descriptor per digit pair covers every sequence that uses at most
    # those two digits, without building candidate strings on the host.
    for length in (3, 4):
        if length > max_depth:
            continue
        for i, first_digit in enumerate(digits):
            for second_digit in digits[i:]:
                choices = (f"${first_digit}", f"${second_digit}")
                pre_choices = (f"^{first_digit}", f"^{second_digit}")
                add_cartesian([choices] * length)
                add_cartesian([pre_choices] * length)

    # Date families are built by the separate GPU date manifest. Include all
    # generated and externally supplied atoms so every worker index stays stable.
    fixed_atoms = set((*prefix_digits, *suffix_digits, *transform_ops,
                       *suffix_special, *prefix_special, *special_ops,
                       *leet_followup, *inserts))
    fixed_atoms.update(_valid_tokens(LEET_OPS))
    for special in special_core:
        fixed_atoms.update(_valid_tokens((f"${special}", f"^{special}")))
    for chain in extra_seed_chains or ():
        parts = split_rule_chain(chain)
        if 2 <= len(parts) <= max_depth and HashcatRuleValidator.validate_rule_for_gpu(chain):
            fixed_atoms.update(parts)
    atom_set.update(fixed_atoms)
    atoms = sorted(atom_set)
    atom_index = {atom: i for i, atom in enumerate(atoms)}

    flat_choices: list[int] = []
    slot_offsets: list[int] = []
    slot_counts: list[int] = []
    descriptor_slot_offsets: list[int] = []
    descriptor_depths: list[int] = []
    descriptor_prefix = [0]
    for descriptor in descriptors:
        descriptor_slot_offsets.append(len(slot_offsets))
        descriptor_depths.append(len(descriptor))
        combinations = 1
        for slot in descriptor:
            valid = [atom_index[token] for token in slot if token in atom_index]
            if not valid:
                combinations = 0
                break
            slot_offsets.append(len(flat_choices))
            slot_counts.append(len(valid))
            flat_choices.extend(valid)
            combinations *= len(valid)
        descriptor_prefix.append(descriptor_prefix[-1] + combinations)

    return {
        "atoms": atoms,
        "choice_values": np.asarray(flat_choices, dtype=np.int32),
        "slot_offsets": np.asarray(slot_offsets, dtype=np.int32),
        "slot_counts": np.asarray(slot_counts, dtype=np.int32),
        "descriptor_slot_offsets": np.asarray(descriptor_slot_offsets, dtype=np.int32),
        "descriptor_depths": np.asarray(descriptor_depths, dtype=np.int32),
        "descriptor_prefix": np.asarray(descriptor_prefix, dtype=np.uint64),
        "descriptor_count": len(descriptors),
        "cartesian_count": int(descriptor_prefix[-1]),
        "atom_index": atom_index,
    }



def build_stage_s_date_manifest(max_depth: int, atom_index: dict[str, int]) -> dict:
    """Prepare a compact date-value table and GPU descriptors for Stage-S E/Q.

    Python constructs only the unique date inventory (about 86k short numeric
    values at depth 9). OpenCL expands dates into prefix/suffix chains,
    transforms, bracket patterns and date+special families. No per-candidate
    rule strings are built on the host.
    """
    max_depth = max(1, int(max_depth))
    days = [f"{day:02d}" for day in range(1, 32)]
    months = [f"{month:02d}" for month in range(1, 13)]
    years2 = [f"{year:02d}" for year in range(60, 100)] + [f"{year:02d}" for year in range(0, 31)]
    years4 = [str(year) for year in range(1960, 2031)]

    date4 = set()
    for day in days:
        for month in months:
            date4.add(day + month)
            date4.add(month + day)
    date4.update(years4)

    date6 = set()
    date8 = set()
    if max_depth >= 6:
        for day in days:
            for month in months:
                for year in years2:
                    date6.add(day + month + year)
                    date6.add(month + day + year)
    if max_depth >= 8:
        for day in days:
            for month in months:
                for year in years4:
                    date8.add(day + month + year)
                    date8.add(month + day + year)

    date4_ordered = sorted(date4)
    groups = [date4_ordered, sorted(date6), sorted(date8)]
    # The original Q6/Q7 inventories intentionally sampled every second and
    # every third date4 entry. Keep that bounded sampling, but use stable
    # ordering so multi-process GPU shards see the same candidate ordinals.
    groups.extend((date4_ordered[::2], date4_ordered[::3]))
    group_lengths = (4, 6, 8, 4, 4)
    date_chars: list[int] = []
    group_starts = []
    for values in groups:
        group_starts.append(len(date_chars) // 8)
        for value in values:
            date_chars.extend(int(char) for char in value)
            date_chars.extend([0] * (8 - len(value)))

    transform_ops = ("l", "u", "c", "C", "t", "r", "d", "f", "E", "k", "K", "{", "}", "[", "]")
    q7_transform_ops = ("l", "u", "c", "t")
    special_core = tuple(SPECIAL_CHARS_CORE)

    desc_starts: list[int] = []
    desc_counts: list[int] = []
    desc_lengths: list[int] = []
    desc_modes: list[int] = []
    desc_prefix_counts: list[int] = []
    desc_auxa_offsets: list[int] = []
    desc_auxa_counts: list[int] = []
    desc_auxb_offsets: list[int] = []
    desc_auxb_counts: list[int] = []
    auxa_values: list[int] = []
    auxb_values: list[int] = []
    candidate_prefix = [0]

    def add_descriptor(group_idx: int, mode: int, *, auxa=(), auxb=(), prefix_count=0):
        values = groups[group_idx]
        if not values:
            return
        date_len = group_lengths[group_idx]
        depth = date_len
        if mode in (2, 3):
            depth += 1
        elif mode in (10, 11, 12):
            depth += 2
        elif mode in (4, 5):
            depth += int(prefix_count)
        elif mode in (6, 7, 8, 9):
            depth += 1
        elif mode == 10:
            depth += 2
        a_values = tuple(auxa) or (0,)
        b_values = tuple(auxb) or (0,)
        if depth > max_depth or not a_values or not b_values:
            return
        desc_starts.append(group_starts[group_idx])
        desc_counts.append(len(values))
        desc_lengths.append(date_len)
        desc_modes.append(mode)
        desc_prefix_counts.append(int(prefix_count))
        desc_auxa_offsets.append(len(auxa_values))
        desc_auxa_counts.append(len(a_values))
        auxa_values.extend(int(value) for value in a_values)
        desc_auxb_offsets.append(len(auxb_values))
        desc_auxb_counts.append(len(b_values))
        auxb_values.extend(int(value) for value in b_values)
        candidate_prefix.append(candidate_prefix[-1] + len(values) * len(a_values) * len(b_values))

    # E: base dates, transform+date, and bracket-prefixed dates.
    if max_depth >= 4:
        add_descriptor(0, 0)  # suffix date
        add_descriptor(0, 1)  # prefix date
    if max_depth >= 6:
        add_descriptor(1, 0)
        add_descriptor(1, 1)
    if max_depth >= 8:
        add_descriptor(2, 0)
        add_descriptor(2, 1)

    valid_transforms = [atom_index[op] for op in transform_ops if op in atom_index]
    if max_depth >= 5 and valid_transforms:
        add_descriptor(0, 2, auxa=valid_transforms)
        add_descriptor(0, 3, auxa=valid_transforms)

    if "[" in atom_index and "]" in atom_index:
        for group_idx, bracket_counts in ((0, range(2, 5)), (1, range(1, 3)), (2, range(1, 2))):
            for bracket_count in bracket_counts:
                if group_lengths[group_idx] + bracket_count <= max_depth:
                    add_descriptor(group_idx, 4, auxa=range(1 << bracket_count), prefix_count=bracket_count)
                    add_descriptor(group_idx, 5, auxa=range(1 << bracket_count), prefix_count=bracket_count)

    # Q: date + special, special + date + special, and transform + date + special.
    if max_depth >= 5:
        for mode, token_prefix in ((6, "$"), (7, "^"), (8, "^"), (9, "$")):
            values = [atom_index[f"{token_prefix}{char}"] for char in special_core
                      if f"{token_prefix}{char}" in atom_index]
            add_descriptor(0, mode, auxa=values)
    if max_depth >= 6:
        prefix_specials = [atom_index[f"^{char}"] for char in special_core if f"^{char}" in atom_index][:5]
        suffix_specials = [atom_index[f"${char}"] for char in special_core if f"${char}" in atom_index][:5]
        add_descriptor(3, 10, auxa=prefix_specials, auxb=suffix_specials)
    if max_depth >= 7:
        q7_transforms = [atom_index[op] for op in q7_transform_ops if op in atom_index]
        suffix_specials = [atom_index[f"${char}"] for char in special_core if f"${char}" in atom_index]
        prefix_specials = [atom_index[f"^{char}"] for char in special_core if f"^{char}" in atom_index]
        add_descriptor(4, 11, auxa=q7_transforms, auxb=suffix_specials)
        add_descriptor(4, 12, auxa=q7_transforms, auxb=prefix_specials)

    return {
        "date_chars": np.asarray(date_chars, dtype=np.uint8),
        "descriptor_starts": np.asarray(desc_starts, dtype=np.int32),
        "descriptor_counts": np.asarray(desc_counts, dtype=np.int32),
        "descriptor_lengths": np.asarray(desc_lengths, dtype=np.int32),
        "descriptor_modes": np.asarray(desc_modes, dtype=np.int32),
        "descriptor_prefix_counts": np.asarray(desc_prefix_counts, dtype=np.int32),
        "descriptor_auxa_offsets": np.asarray(desc_auxa_offsets, dtype=np.int32),
        "descriptor_auxa_counts": np.asarray(desc_auxa_counts, dtype=np.int32),
        "descriptor_auxb_offsets": np.asarray(desc_auxb_offsets, dtype=np.int32),
        "descriptor_auxb_counts": np.asarray(desc_auxb_counts, dtype=np.int32),
        "auxa_values": np.asarray(auxa_values, dtype=np.int32),
        "auxb_values": np.asarray(auxb_values, dtype=np.int32),
        "descriptor_prefix": np.asarray(candidate_prefix, dtype=np.uint64),
        "digit_prefix_ids": np.asarray([atom_index[f"^{digit}"] for digit in "0123456789"], dtype=np.int32),
        "digit_suffix_ids": np.asarray([atom_index[f"${digit}"] for digit in "0123456789"], dtype=np.int32),
        "bracket_ids": np.asarray([atom_index.get("[", -1), atom_index.get("]", -1)], dtype=np.int32),
        "descriptor_count": len(desc_starts),
        "candidate_count": int(candidate_prefix[-1]),
        "date_count": len(date_chars) // 8,
    }


def count_stage_s_fixed_sequences(
    max_depth: int,
    atom_index: dict[str, int],
    extra_seed_chains: Iterable[str] = (),
) -> int:
    """Count valid externally supplied Stage-S rows without materializing them.

    This mirrors the filters in :func:`iter_stage_s_fixed_sequences` exactly,
    allowing the caller to provide tqdm with a real total while keeping the
    actual sequence stream bounded.
    """
    max_depth = max(1, int(max_depth))
    count = 0
    for chain in extra_seed_chains or ():
        if not isinstance(chain, str):
            continue
        tokens = split_rule_chain(chain)
        if len(tokens) < 2 or len(tokens) > max_depth:
            continue
        normalized_chain = " ".join(tokens)
        if not HashcatRuleValidator.validate_rule_for_gpu(normalized_chain):
            continue
        if len(normalized_chain.encode("utf-8", errors="surrogateescape")) > 255:
            continue
        if any(token not in atom_index for token in tokens):
            continue
        count += 1
    return count

def iter_stage_s_fixed_sequences(
    max_depth: int,
    atom_index: dict[str, int],
    extra_seed_chains: Iterable[str] = (),
    *,
    batch_size: int = 2_000,
    shard_index: int = 0,
    shard_count: int = 1,
) -> Iterator[np.ndarray]:
    """Yield externally supplied Stage-S seed chains as compact int32 rows.

    All deterministic built-in A–Q families, including dates, leet pairs and
    popular/low-diversity numeric patterns, are generated by OpenCL.
    """
    max_depth = max(1, int(max_depth))
    batch_size = max(1, int(batch_size))
    batch: list[list[int]] = []
    shard_count = max(1, int(shard_count))
    shard_index = int(shard_index) % shard_count
    fixed_ordinal = 0

    def emit(tokens: Sequence[str]):
        nonlocal fixed_ordinal
        # Legacy run_seed_extraction_pass filtered SBD to depth >= 2. Stage 1
        # already covers single-token rules; do not reintroduce them here.
        if len(tokens) < 2 or len(tokens) > max_depth:
            return None
        chain = " ".join(tokens)
        if not HashcatRuleValidator.validate_rule_for_gpu(chain):
            return None
        try:
            row = [atom_index[token] for token in tokens]
        except KeyError:
            return None
        if len(chain.encode("utf-8", errors="surrogateescape")) > 255:
            return None
        ordinal = fixed_ordinal
        fixed_ordinal += 1
        if ordinal % shard_count != shard_index:
            return None
        batch.append(row)
        if len(batch) >= batch_size:
            out = np.full((len(batch), max_depth), -1, dtype=np.int32)
            for i, row_values in enumerate(batch):
                out[i, :len(row_values)] = row_values
            batch.clear()
            return out
        return None

    def flush_pending():
        if not batch:
            return None
        out = np.full((len(batch), max_depth), -1, dtype=np.int32)
        for i, row_values in enumerate(batch):
            out[i, :len(row_values)] = row_values
        batch.clear()
        return out

    # External seeds (Stage-0, Top-N, seed files and user custom seeds).
    for chain in extra_seed_chains or ():
        if not isinstance(chain, str):
            continue
        full = emit(split_rule_chain(chain))
        if full is not None:
            yield full

    final = flush_pending()
    if final is not None:
        yield final

