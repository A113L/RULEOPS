"""Spawn-safe shared-memory workers for CPU-side rule-pool validation.

The parent packs its existing rule references once into a compact shared UTF-8
arena. Workers receive only integer ranges, decode one row at a time, and return
compact source indices plus byte metadata; no worker receives a pickled list of
rule strings.
"""
from __future__ import annotations

import math
import multiprocessing as mp
from array import array
from multiprocessing.util import Finalize
from typing import Iterable, Sequence

from utilities.hashcat_rule_validation import (
    parse_hashcat_rule,
    validate_parsed_rule_for_gpu,
)

from .token_strip import PackedWordBuffer, resolve_token_strip_workers

_WORKER_RULES = None
_WORKER_FINALIZER = None


class _ConcatSequence:
    """Repeatable read-only view over two existing rule sequences."""

    __slots__ = ("first", "second", "first_count")

    def __init__(self, first: Sequence[str], second: Sequence[str]):
        self.first = first or ()
        self.second = second or ()
        self.first_count = len(self.first)

    def __len__(self):
        return self.first_count + len(self.second)

    def __iter__(self):
        yield from self.first
        yield from self.second

    def __getitem__(self, index):
        index = int(index)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return self.first[index] if index < self.first_count else self.second[index - self.first_count]


def _close_worker_rules():
    global _WORKER_RULES
    rules = _WORKER_RULES
    _WORKER_RULES = None
    if rules is not None:
        try:
            rules.close()
        except Exception:
            pass


def _init_validation_worker(descriptor, exclude_aggressive_truncation: bool):
    global _WORKER_RULES, _WORKER_FINALIZER
    # Each spawn worker attaches to the one parent-created immutable packed
    # arena; workers receive integer ranges, never copied Python strings.
    if descriptor is not None:
        _WORKER_RULES = PackedWordBuffer.attach(*descriptor)
        _WORKER_FINALIZER = Finalize(None, _close_worker_rules, exitpriority=20)
    elif _WORKER_RULES is None:
        raise RuntimeError("Validation worker did not attach its read-only shared source view")


def _validate_range(task):
    start, stop, exclude_aggressive_truncation = task
    if _WORKER_RULES is None:
        raise RuntimeError("Stage-2 validation worker shared buffer is not initialized")

    accepted_indices = array("I")
    costs = bytearray()
    a_flags = bytearray()
    for index in range(start, stop):
        rule = _WORKER_RULES[index]
        parsed = parse_hashcat_rule(rule)
        if not validate_parsed_rule_for_gpu(
            parsed, exclude_aggressive_truncation=exclude_aggressive_truncation,
        ):
            continue
        operation_count = int(parsed.operation_count)
        if operation_count < 1 or operation_count > 31:
            continue
        accepted_indices.append(index)
        costs.append(operation_count)
        a_flags.append(1 if any(operator == "A" for operator, _args in parsed.signatures) else 0)
    return start, accepted_indices, bytes(costs), bytes(a_flags)


def _iter_ranges(count: int, chunk_size: int):
    for start in range(0, count, chunk_size):
        yield start, min(count, start + chunk_size)


def validate_stage2_candidates(
    atomic_rules: Sequence[str],
    seed_chains: Sequence[str],
    *,
    exclude_aggressive_truncation: bool = True,
    workers: int = 0,
    parallel_threshold: int = 24_000,
):
    """Return compact accepted source indices, operation costs and A flags.

    Combined source indices below ``len(atomic_rules)`` address atomic rules;
    subsequent indices address ``seed_chains``. A single shared arena and one
    shared-memory pool validate both collections in a single pass.
    """
    combined = _ConcatSequence(atomic_rules, seed_chains)
    total = len(combined)
    accepted_indices = array("I")
    costs = bytearray()
    a_flags = bytearray()
    if total <= 0:
        return accepted_indices, costs, a_flags

    def _consume_range(start: int, stop: int, reader):
        for index in range(start, stop):
            parsed = parse_hashcat_rule(reader[index])
            if not validate_parsed_rule_for_gpu(
                parsed, exclude_aggressive_truncation=exclude_aggressive_truncation,
            ):
                continue
            operation_count = int(parsed.operation_count)
            if operation_count < 1 or operation_count > 31:
                continue
            accepted_indices.append(index)
            costs.append(operation_count)
            a_flags.append(1 if any(op == "A" for op, _args in parsed.signatures) else 0)

    if total < max(1, int(parallel_threshold)):
        _consume_range(0, total, combined)
        return accepted_indices, costs, a_flags

    packed = None
    pool = None
    try:
        available = resolve_token_strip_workers(workers)
        # Use spawn-safe shared memory on every platform. Forking after an
        # OpenCL context has been initialized can deadlock driver threads; one
        # compact UTF-8 arena is safer than inheriting a live GPU runtime. Every
        # worker attaches to that single arena and receives integer ranges only.
        worker_count = min(available, 32, max(1, int(math.ceil(total / 8192))))
        chunk_size = max(2048, min(8192, int(math.ceil(total / max(1, worker_count * 4)))))
        packed = PackedWordBuffer(combined)
        context = mp.get_context("spawn")
        initializer_args = (packed.descriptor(), bool(exclude_aggressive_truncation))
        pool = context.Pool(
            processes=worker_count,
            initializer=_init_validation_worker,
            initargs=initializer_args,
        )
        tasks = ((start, stop, bool(exclude_aggressive_truncation))
                 for start, stop in _iter_ranges(total, chunk_size))
        # imap preserves source order, allowing us to compact results directly
        # into the final arrays without holding a second collection of chunks.
        for _start, chunk_indices, chunk_costs, chunk_a_flags in pool.imap(
            _validate_range, tasks, chunksize=1,
        ):
            accepted_indices.extend(chunk_indices)
            costs.extend(chunk_costs)
            a_flags.extend(chunk_a_flags)
        pool.close()
        pool.join()
        pool = None
    except BaseException:
        if pool is not None:
            pool.terminate()
            pool.join()
        raise
    finally:
        if packed is not None:
            packed.close()

    return accepted_indices, costs, a_flags
