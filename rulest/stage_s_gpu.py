"""Compact Stage-S seed manifest for GPU-side Cartesian generation.

The manifest describes deterministic families as Cartesian products of atomic
Hashcat rule tokens.  It deliberately contains integer-ready token choices,
not materialized Python rule strings.  Date and externally supplied seeds are
streamed separately by :func:`iter_stage_s_fixed_sequences`.
"""
from __future__ import annotations

import itertools
import math
from array import array
from typing import Iterable, Iterator, Sequence

import numpy as np

from .common import (
    HashcatRuleValidator,
    LEET_OPS,
    SPECIAL_CHARS_CORE,
    SPECIAL_CHARS_TOP,
    split_rule_chain,
)
from . import state
from utilities.hashcat_rule_validation import parse_hashcat_rule, validate_parsed_rule_for_gpu


def _valid_tokens(tokens: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        token for token in tokens
        if HashcatRuleValidator.validate_rule_for_gpu(token)
    ))



class StageSFixedSequencePlan:
    """Compact, prevalidated external-seed stream for Stage S.

    The plan stores only int32 atom IDs and uint32 row offsets.  It avoids
    re-splitting, re-validating and re-counting hundreds of thousands of seed
    strings in the manifest, progress-count and GPU-stream phases.
    """

    __slots__ = ("values", "offsets", "max_depth")

    def __init__(self, values: array, offsets: array, max_depth: int):
        if values.typecode != "i" or offsets.typecode != "I":
            raise TypeError("Stage-S sequence plan requires int32 values and uint32 offsets")
        self.values = values
        self.offsets = offsets
        self.max_depth = max(1, int(max_depth))

    @property
    def count(self) -> int:
        return max(0, len(self.offsets) - 1)

    def iter_batches(
        self, *, batch_size: int = 2_000, shard_index: int = 0, shard_count: int = 1,
    ) -> Iterator[np.ndarray]:
        """Yield bounded int32 matrices without intermediate Python row lists."""
        batch_size = max(1, int(batch_size))
        shard_count = max(1, int(shard_count))
        shard_index = int(shard_index) % shard_count
        out = np.full((batch_size, self.max_depth), -1, dtype=np.int32)
        rows = 0
        for ordinal in range(self.count):
            start = int(self.offsets[ordinal])
            stop = int(self.offsets[ordinal + 1])
            if ordinal % shard_count != shard_index:
                continue
            width = stop - start
            if width <= 0 or width > self.max_depth:
                continue
            out[rows, :width] = np.frombuffer(
                self.values, dtype=np.int32, count=width, offset=start * 4,
            )
            rows += 1
            if rows >= batch_size:
                yield out
                out = np.full((batch_size, self.max_depth), -1, dtype=np.int32)
                rows = 0
        if rows:
            yield out[:rows]


def _build_fixed_sequence_plan_from_indices(
    max_depth: int, atom_index: dict[str, int], chains: Sequence[str], valid_indices: Sequence[int],
) -> StageSFixedSequencePlan:
    values = array("i")
    offsets = array("I", [0])
    for index in valid_indices:
        tokens = split_rule_chain(chains[int(index)])
        # The source chain was validated during manifest construction. This
        # second lightweight split only translates the already accepted row
        # into its stable compact atom-ID representation.
        if len(tokens) < 2 or len(tokens) > max_depth:
            continue
        try:
            values.extend(int(atom_index[token]) for token in tokens)
        except KeyError:
            # Defensive guard: manifest atom inventory must cover every token.
            del values[offsets[-1]:]
            continue
        if len(values) > 0xFFFFFFFF:
            raise OverflowError("Stage-S external sequence plan exceeds uint32 offset capacity")
        offsets.append(len(values))
    return StageSFixedSequencePlan(values, offsets, max_depth)

def build_stage_s_gpu_manifest(max_depth: int, extra_seed_chains: Iterable[str] = ()) -> dict:
    """Build small Cartesian descriptors for the combinatorial Stage-S families.

    This is control-plane preparation only: the potentially large Cartesian
    products are enumerated by the OpenCL kernel, not by Python.
    """
    max_depth = max(1, int(max_depth))
    if extra_seed_chains is None:
        extra_seed_chains = ()
    elif iter(extra_seed_chains) is extra_seed_chains:
        extra_seed_chains = tuple(extra_seed_chains)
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
    atom_set.update(fixed_atoms)

    # Parse external chains once. Store only compact provisional atom IDs and
    # row offsets; after the stable sorted atom map is complete, remap those IDs
    # in place. This avoids a second parse pass and never materializes a list
    # of Python token lists for hundreds of thousands of source chains.
    provisional_atoms: list[str] = []
    provisional_atom_index: dict[str, int] = {}
    fixed_sequence_values = array("i")
    fixed_sequence_offsets = array("I", [0])
    for chain in extra_seed_chains or ():
        if not isinstance(chain, str):
            continue
        parsed = parse_hashcat_rule(chain)
        if not validate_parsed_rule_for_gpu(
            parsed, exclude_aggressive_truncation=bool(state.EXCLUDE_AGGRESSIVE_TRUNCATION),
        ):
            continue
        token_count = len(parsed.signatures)
        if token_count < 2 or token_count > max_depth:
            continue
        # Parser signatures preserve the A-string delimiter payload, including
        # embedded spaces, and are already the canonical atom representation.
        parts = [operator + args for operator, args in parsed.signatures]
        if len(" ".join(parts).encode("utf-8", errors="surrogateescape")) > 255:
            continue
        fixed_atoms.update(parts)
        for token in parts:
            token_id = provisional_atom_index.get(token)
            if token_id is None:
                token_id = len(provisional_atoms)
                provisional_atom_index[token] = token_id
                provisional_atoms.append(token)
            fixed_sequence_values.append(token_id)
        if len(fixed_sequence_values) > 0x7FFFFFFF:
            raise OverflowError("Stage-S external sequence plan exceeds int32 atom-index capacity")
        fixed_sequence_offsets.append(len(fixed_sequence_values))

    atom_set.update(fixed_atoms)
    atoms = sorted(atom_set)
    atom_index = {atom: i for i, atom in enumerate(atoms)}
    for position, provisional_id in enumerate(fixed_sequence_values):
        fixed_sequence_values[position] = atom_index[provisional_atoms[int(provisional_id)]]
    fixed_sequence_plan = StageSFixedSequencePlan(
        fixed_sequence_values, fixed_sequence_offsets, max_depth,
    )
    # Release the temporary string map before constructing date descriptors.
    provisional_atom_index.clear()
    provisional_atoms.clear()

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
        "fixed_sequence_plan": fixed_sequence_plan,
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


def _build_fixed_sequence_plan(
    max_depth: int, atom_index: dict[str, int], extra_seed_chains: Iterable[str] = (),
) -> StageSFixedSequencePlan:
    """Build a compact plan for callers that do not already own a manifest."""
    max_depth = max(1, int(max_depth))
    if extra_seed_chains is None:
        extra_seed_chains = ()
    elif iter(extra_seed_chains) is extra_seed_chains:
        extra_seed_chains = tuple(extra_seed_chains)
    values = array("i")
    offsets = array("I", [0])
    for chain in extra_seed_chains:
        if not isinstance(chain, str):
            continue
        parsed = parse_hashcat_rule(chain)
        if not validate_parsed_rule_for_gpu(
            parsed, exclude_aggressive_truncation=bool(state.EXCLUDE_AGGRESSIVE_TRUNCATION),
        ):
            continue
        if len(parsed.signatures) < 2 or len(parsed.signatures) > max_depth:
            continue
        tokens = [operator + args for operator, args in parsed.signatures]
        normalized = " ".join(tokens)
        if len(normalized.encode("utf-8", errors="surrogateescape")) > 255:
            continue
        try:
            row = [int(atom_index[token]) for token in tokens]
        except KeyError:
            continue
        values.extend(row)
        if len(values) > 0xFFFFFFFF:
            raise OverflowError("Stage-S external sequence plan exceeds uint32 offset capacity")
        offsets.append(len(values))
    return StageSFixedSequencePlan(values, offsets, max_depth)


def count_stage_s_fixed_sequences(
    max_depth: int,
    atom_index: dict[str, int],
    extra_seed_chains: Iterable[str] = (),
) -> int:
    """Return the number of accepted rows, reusing a prevalidated plan when given."""
    if isinstance(extra_seed_chains, StageSFixedSequencePlan):
        return extra_seed_chains.count
    return _build_fixed_sequence_plan(max_depth, atom_index, extra_seed_chains).count


def iter_stage_s_fixed_sequences(
    max_depth: int,
    atom_index: dict[str, int],
    extra_seed_chains: Iterable[str] = (),
    *,
    batch_size: int = 2_000,
    shard_index: int = 0,
    shard_count: int = 1,
) -> Iterator[np.ndarray]:
    """Yield accepted external seeds as compact int32 rows.

    A :class:`StageSFixedSequencePlan` is streamed without reparsing or
    revalidating source chain strings. Passing an ordinary iterable remains
    supported for compatibility with existing direct callers.
    """
    if isinstance(extra_seed_chains, StageSFixedSequencePlan):
        plan = extra_seed_chains
    else:
        plan = _build_fixed_sequence_plan(max_depth, atom_index, extra_seed_chains)
    yield from plan.iter_batches(
        batch_size=batch_size, shard_index=shard_index, shard_count=shard_count,
    )
