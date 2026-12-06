"""In-memory, offset-indexed functional rule minimization.

The minimizer stores one fixed-size signature record per input rule.  Each
record contains a 128-bit probe signature and an offset into the original
rule collection; it never stores a second Python tuple/string for a candidate.
Only records whose signatures collide are compacted to the front of the same
NumPy buffer and refined with later probe batches.
"""
import os
import sys
import time
import shutil
import hashlib
import multiprocessing as mp
import atexit
from collections import Counter

import numpy as np
from tqdm import tqdm

from .progress import ActivityHeartbeat

from utilities.hashcat_rule_validation import parse_hashcat_rule

from .common import (
    log_section, log_info, log_warn, bold, cyan, green, red, dim, _fmt_speed,
    STANDARD_PROGRESS_BAR_FORMAT,
    safe_worker_count, _py_apply_single_rule, _kb, split_rule_chain,
)

# Diverse probes run first. Remaining probes retain their original order.
_PRIORITY_PROBES = (
    "abcdefghijklmnopqrstuvwxyz",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "!@#$%^&*()-_=+[]{}|;:,.<>?/~",
    "averylongpassword1234567890abcdefghi",
    "qwertyuiopasdfgh",
    "a b",
    "Password",
    "p@ssw0rd",
    "correcthorsebattery",
    "averylongpassword1234567890abcdef",
    "superman123",
    "test1234",
)

MINIMIZE_PROBE_BATCH_SIZE = 8
MINIMIZE_BATCH_SIZE = 25_000
# Rules per worker task. Tasks are integer slot ranges, never rule strings.
MINIMIZE_TASK_SIZE = 256
MINIMIZE_MAX_WORKERS = 12
_MINIMIZE_UNSUPPORTED_PREFIX = "__UNSUPPORTED__::"
_UNSUPPORTED_KIND = 1
_SUPPORTED_KIND = 0

# One row per rule: kind, 128-bit signature, stable source offset, parsed
# chain depth, and hit count. Depth/hits travel with the record during in-place
# collision compaction, avoiding a second Python parse/dictionary pass over the
# unresolved tail when final representatives are selected.
def _record_dtype(rule_count):
    index_dtype = "<u4" if rule_count <= 0xFFFFFFFF else "<u8"
    return np.dtype([
        ("kind", "u1"), ("sig", "V16"), ("idx", index_dtype),
        ("depth", "<u2"), ("hits", "<u8"),
    ])


_minimize_worker_probe_words = []
# Rule text lives in ONE contiguous bytearray plus a uint64 offset table.  Workers
# inherit it through fork (copy-on-write) and decode a rule only when processing
# it.  Unlike a list of str objects, a bytearray has no per-rule refcounts, so
# reading it never dirties pages and never duplicates the rule corpus per worker.
_minimize_rule_blob = bytearray()
_minimize_rule_offsets = np.zeros(1, dtype=np.uint64)


def _build_rule_blob(rules):
    """Pack rules into (blob, offsets) with offsets[i]:offsets[i+1] == rule i."""
    blob = bytearray()
    offsets = np.empty(len(rules) + 1, dtype=np.uint64)
    offsets[0] = 0
    position = 0
    for index, rule in enumerate(rules):
        encoded = rule.encode("utf-8", errors="surrogatepass")
        blob += encoded
        position += len(encoded)
        offsets[index + 1] = position
    return blob, offsets


def _rule_at(index):
    lo = int(_minimize_rule_offsets[index])
    hi = int(_minimize_rule_offsets[index + 1])
    return _minimize_rule_blob[lo:hi].decode("utf-8", errors="surrogatepass")


def _minimize_worker_init(probe_words, rule_blob=None, rule_offsets=None):
    global _minimize_worker_probe_words, _minimize_rule_blob, _minimize_rule_offsets
    _minimize_worker_probe_words = probe_words
    if rule_blob is not None:
        _minimize_rule_blob = rule_blob
        _minimize_rule_offsets = rule_offsets
    _kb.start(terminal=False, quiet=True)
    atexit.register(_kb.stop)


def _apply_compiled_chain(parts, word):
    """Apply a pre-split rule chain, matching common.py's py_apply_chain."""
    current = word
    for operation in parts:
        current = _py_apply_single_rule(operation, current)
        if current is None:
            return None
    return current


def _unsupported_rule_signature(rule):
    # Kind is stored separately in the record, so this hash only distinguishes
    # exact rule strings within the unsupported-rule class. Hash collisions are
    # checked against the original text during final collision resolution.
    return hashlib.blake2b(
        rule.encode("utf-8", errors="surrogatepass"), digest_size=16
    ).digest()


def _probe_chunk_signature_raw(rule, probe_words, start, stop, *, include_depth=False):
    """Return (16-byte digest, kind) without hex/string allocations."""
    digest = hashlib.blake2b(digest_size=16)
    # The minimizer historically analyzes long composite chains as a generic
    # transformation sequence.  Keep that behavior here while still rejecting
    # malformed syntax and -j/-k-only commands; the 31-operation Hashcat file
    # limit is enforced by rule-file/backend validators, not this analysis API.
    parse_limit = max(31, len(rule.encode("utf-8", errors="surrogatepass")))
    parsed = parse_hashcat_rule(rule, max_operations=parse_limit)
    if not parsed.valid or parsed.cli_only:
        result = (_unsupported_rule_signature(rule), _UNSUPPORTED_KIND)
        return result + (0,) if include_depth else result
    parts = [operator + args for operator, args in parsed.signatures]
    for word in probe_words[start:stop]:
        output = _apply_compiled_chain(parts, word)
        if output is None:
            result = (_unsupported_rule_signature(rule), _UNSUPPORTED_KIND)
            return result + (len(parts),) if include_depth else result
        encoded = output.encode("utf-8", errors="replace")
        digest.update(len(encoded).to_bytes(4, "little"))
        digest.update(encoded)
    result = (digest.digest(), _SUPPORTED_KIND)
    return result + (len(parts),) if include_depth else result


def _probe_chunk_signature(rule, probe_words, start, stop):
    """Backward-compatible textual signature used by the public hash helper."""
    signature, kind = _probe_chunk_signature_raw(rule, probe_words, start, stop)
    if kind == _UNSUPPORTED_KIND:
        return _MINIMIZE_UNSUPPORTED_PREFIX + rule
    return signature.hex()


def _extend_signature_raw(previous, previous_kind, chunk_signature, chunk_kind):
    if previous_kind == _UNSUPPORTED_KIND or chunk_kind == _UNSUPPORTED_KIND:
        if chunk_kind == _UNSUPPORTED_KIND:
            return chunk_signature, _UNSUPPORTED_KIND
        return previous, previous_kind
    digest = hashlib.blake2b(digest_size=16)
    digest.update(previous)
    digest.update(chunk_signature)
    return digest.digest(), _SUPPORTED_KIND


def _extend_signature(previous, chunk_signature):
    """Backward-compatible textual signature extension."""
    if previous.startswith(_MINIMIZE_UNSUPPORTED_PREFIX):
        return previous
    if chunk_signature.startswith(_MINIMIZE_UNSUPPORTED_PREFIX):
        return chunk_signature
    digest = hashlib.blake2b(digest_size=16)
    digest.update(bytes.fromhex(previous))
    digest.update(bytes.fromhex(chunk_signature))
    return digest.hexdigest()


def compute_rule_signature_hash(rule, probe_words):
    """Return the historical deterministic textual signature (GA cache API)."""
    return _probe_chunk_signature(rule, probe_words, 0, len(probe_words))


def _ordered_probe_words(probe_words):
    """Move diverse probes forward while preserving every supplied probe."""
    remaining = list(probe_words)
    ordered = []
    for preferred in _PRIORITY_PROBES:
        try:
            index = remaining.index(preferred)
        except ValueError:
            continue
        ordered.append(remaining.pop(index))
    ordered.extend(remaining)
    return ordered


def _chunk_ranges(n_probes):
    if n_probes <= 0:
        return [(0, 0)]
    return [
        (start, min(n_probes, start + MINIMIZE_PROBE_BATCH_SIZE))
        for start in range(0, n_probes, MINIMIZE_PROBE_BATCH_SIZE)
    ]


def _minimize_worker_initial(task):
    """Batch task (lo, hi, start, stop): rules lo..hi-1 by offset, first pass.

    Returns (lo, sigs, kinds, depths) as packed bytes, or (lo, None, None, None)
    when the user interrupted.  No rule strings cross the process boundary.
    """
    lo, hi, start, stop = task
    if _kb.poll():
        return lo, None, None, None
    n = hi - lo
    sigs = bytearray(16 * n)
    kinds = bytearray(n)
    depths = np.empty(n, dtype="<u2")
    for k in range(n):
        signature, kind, depth = _probe_chunk_signature_raw(
            _rule_at(lo + k), _minimize_worker_probe_words, start, stop,
            include_depth=True,
        )
        sigs[16 * k:16 * k + 16] = signature
        kinds[k] = kind
        depths[k] = depth
    return lo, bytes(sigs), bytes(kinds), depths.tobytes()


def _minimize_worker_refine(task):
    """Batch task (lo, hi, start, stop, (idx_u8, prev_sigs, prev_kinds)).

    The payload holds only fixed-width integers/digests for the slot range.
    """
    lo, hi, start, stop, (idx_bytes, prev_sigs, prev_kinds) = task
    if _kb.poll():
        return lo, None, None
    n = hi - lo
    indices = np.frombuffer(idx_bytes, dtype="<u8")
    sigs = bytearray(16 * n)
    kinds = bytearray(n)
    for k in range(n):
        previous = prev_sigs[16 * k:16 * k + 16]
        previous_kind = prev_kinds[k]
        if previous_kind == _UNSUPPORTED_KIND:
            # An unsupported record stays unsupported with the same digest.
            signature, kind = previous, previous_kind
        else:
            chunk_signature, chunk_kind = _probe_chunk_signature_raw(
                _rule_at(int(indices[k])), _minimize_worker_probe_words, start, stop
            )
            signature, kind = _extend_signature_raw(
                previous, previous_kind, chunk_signature, chunk_kind
            )
        sigs[16 * k:16 * k + 16] = signature
        kinds[k] = kind
    return lo, bytes(sigs), bytes(kinds)


def _worker_configuration(n_total):
    n_workers = safe_worker_count(min(MINIMIZE_MAX_WORKERS, mp.cpu_count(), max(1, n_total // 200 + 1)))
    return n_workers, n_total >= 500 and n_workers > 1


def _release_rule_blob():
    global _minimize_rule_blob, _minimize_rule_offsets
    _minimize_rule_blob = bytearray()
    _minimize_rule_offsets = np.zeros(1, dtype=np.uint64)


def _make_pool(n_workers, use_mp, probe_words, rule_blob=None, rule_offsets=None):
    global _minimize_worker_probe_words, _minimize_rule_blob, _minimize_rule_offsets
    _minimize_worker_probe_words = probe_words
    if rule_blob is not None:
        # Set in the parent too: serves the in-process path and, under fork,
        # is what the children inherit (initargs are not pickled under fork).
        _minimize_rule_blob = rule_blob
        _minimize_rule_offsets = rule_offsets
    if not use_mp:
        return None
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    return ctx.Pool(
        processes=n_workers,
        initializer=_minimize_worker_init,
        initargs=(probe_words, rule_blob, rule_offsets),
    )


def _imap(pool, function, tasks, chunksize=1):
    if pool is None:
        return map(function, tasks)
    return pool.imap_unordered(function, tasks, chunksize=chunksize)


def _pool_finish(pool, early_exit):
    if pool is None:
        return
    try:
        if early_exit:
            pool.terminate()
        else:
            pool.close()
    finally:
        pool.join()


def _progress_tick(pbar, pending, done, start_time, hits_total, force=False):
    now = time.time()
    if pending >= 2048 or force or now - _progress_tick.last_update >= 0.75:
        if pending:
            pbar.update(pending)
        elapsed = max(0.001, now - start_time)
        speed = _fmt_speed(done / elapsed, "rules")
        pbar.set_postfix({
            "rules": cyan(f"{done:,}"),
            "hits": cyan(f"{hits_total:,}"),
            "spd": green(speed),
        }, refresh=False)
        _progress_tick.last_update = now
        return 0
    return pending


_progress_tick.last_update = 0.0


def _sort_signature_records(active):
    """Sort records by signature group only, not by the unused source index.

    The source-index tie-break was not part of the minimizer's semantics: the
    final winner is selected by hit count, chain depth, then rule text. Sorting
    on the two grouping keys with lexsort avoids comparing/copying the index as
    a third key and is materially faster for million-row structured arrays.
    """
    if len(active) <= 1:
        return
    order = np.lexsort((active["sig"], active["kind"]))
    active[:] = active[order]


def _classify_and_compact(records, active_count, keep_mask):
    """Mark unique offsets and compact only collisions in-place."""
    if active_count <= 0:
        return 0
    active = records[:active_count]
    _sort_signature_records(active)
    if active_count == 1:
        keep_mask[int(active["idx"][0])] = True
        return 0

    same = (active["kind"][1:] == active["kind"][:-1]) & (
        active["sig"][1:] == active["sig"][:-1]
    )
    if not np.any(same):
        # Common large-ruleset path: no index arrays or collision mask needed.
        keep_mask[active["idx"]] = True
        return 0

    collision_mask = np.zeros(active_count, dtype=np.bool_)
    collision_mask[:-1] |= same
    collision_mask[1:] |= same
    collision_count = int(np.count_nonzero(collision_mask))
    if collision_count * 2 < active_count:
        # Few collisions: mark all as kept, then clear only collision offsets.
        keep_mask[active["idx"]] = True
        collision_offsets = active["idx"][collision_mask]
        keep_mask[collision_offsets] = False
    else:
        # Collision-heavy pass: materialize only the (smaller) singleton offsets.
        single_offsets = active["idx"][~collision_mask]
        keep_mask[single_offsets] = True
    if collision_count:
        # np.compress supports an output view into the input buffer, allowing
        # collision compaction without allocating a second candidate array.
        np.compress(collision_mask, active, axis=0, out=active[:collision_count])
    return collision_count


def _resolve_final_collisions(records, active_count, rules, rule_counter, keep_mask):
    """Vectorized final winner selection; return False if q interrupts a scan.

    `_classify_and_compact` leaves the active prefix sorted by (kind, sig), so
    this phase does not sort a second time. Supported groups are ranked in one
    NumPy lexsort by group, descending hit count, ascending chain depth, and
    ascending rule text. Unsupported rules are retained individually: source
    rules originate from a Counter and therefore have unique exact strings;
    their digest is only a collision index and must never merge distinct text.
    """
    if active_count <= 0:
        return True
    if _kb.poll():
        return False

    active = records[:active_count]
    kinds = active["kind"]
    boundaries = np.empty(active_count, dtype=np.bool_)
    boundaries[0] = True
    if active_count > 1:
        boundaries[1:] = (kinds[1:] != kinds[:-1]) | (active["sig"][1:] != active["sig"][:-1])
    group_ids = np.cumsum(boundaries, dtype=np.int32) - 1

    unsupported_slots = np.flatnonzero(kinds == _UNSUPPORTED_KIND)
    if unsupported_slots.size:
        keep_mask[active["idx"][unsupported_slots]] = True

    supported_slots = np.flatnonzero(kinds == _SUPPORTED_KIND)
    if not supported_slots.size:
        return not _kb.poll()
    if _kb.poll():
        return False

    indices = active["idx"][supported_slots].astype(np.intp, copy=False)
    size = int(indices.size)
    # The initial signature worker already parsed every rule. Reuse its depth
    # and the hit count captured alongside progress instead of reparsing nearly
    # half a million unresolved rules here.
    counts = active["hits"][supported_slots].astype(np.int64, copy=False)
    depths = active["depth"][supported_slots].astype(np.int16, copy=False)
    # Compatibility for tests or downstream callers that construct a raw
    # record array instead of going through _minimize_offsets(). Production
    # records always carry positive Counter counts and parsed depths.
    if size and not np.any(counts):
        counts = np.fromiter(
            (int(rule_counter[rules[int(source_index)]]) for source_index in indices),
            dtype=np.int64, count=size,
        )
        depths = np.fromiter(
            (len(split_rule_chain(rules[int(source_index)])) for source_index in indices),
            dtype=np.int16, count=size,
        )
    if _kb.poll():
        return False

    # Winner per signature group: highest hit count, then shallowest chain, then
    # lexically smallest rule text.  Rule strings are unique (Counter keys), so
    # the text is only needed to break exact (count, depth) ties.  Rank on the
    # two integer keys with NumPy and consult Python strings for tied groups
    # only, instead of sorting every unresolved rule by its text.
    supported_groups = group_ids[supported_slots]
    order = np.lexsort((depths, -counts, supported_groups))
    sorted_groups = supported_groups[order]
    sorted_counts = counts[order]
    sorted_depths = depths[order]
    first = np.empty(size, dtype=np.bool_)
    first[0] = True
    if size > 1:
        first[1:] = sorted_groups[1:] != sorted_groups[:-1]
    first_position = np.maximum.accumulate(np.where(first, np.arange(size), 0))
    tied = (sorted_counts == sorted_counts[first_position]) & (
        sorted_depths == sorted_depths[first_position]
    )
    tied_positions = np.flatnonzero(tied)
    tied_groups = sorted_groups[tied_positions]
    run_start = np.empty(tied_positions.size, dtype=np.bool_)
    run_start[0] = True
    if tied_positions.size > 1:
        run_start[1:] = tied_groups[1:] != tied_groups[:-1]
    run_starts = np.flatnonzero(run_start)
    run_ends = np.append(run_starts[1:], tied_positions.size)

    singles = run_starts[(run_ends - run_starts) == 1]
    if singles.size:
        slots = supported_slots[order[tied_positions[singles]]]
        keep_mask[active["idx"][slots]] = True
    for run in np.flatnonzero((run_ends - run_starts) > 1):
        if _kb.poll():
            return False
        members = tied_positions[run_starts[run]:run_ends[run]]
        slots = supported_slots[order[members]]
        source_indices = active["idx"][slots]
        winner = min(range(len(source_indices)),
                     key=lambda k: rules[int(source_indices[k])])
        keep_mask[source_indices[winner]] = True
    return not _kb.poll()


def minimize_by_signature(rule_counter, probe_words):
    if not rule_counter:
        return Counter()
    log_section("POST-PROCESSING — Signature-Based Functional Minimization")
    n = len(rule_counter)
    probes = _ordered_probe_words(probe_words)
    chunks = _chunk_ranges(len(probes))
    layout = "+".join(str(stop - start) for start, stop in chunks)
    log_info(f"[MINIMIZE] Candidates  : {bold(str(n))}")
    log_info(f"[MINIMIZE] Probe words : {bold(str(len(probes)))}")
    log_info(f"[MINIMIZE] Progressive : {bold(layout)} probes/pass")
    log_info("[MINIMIZE] Indexing    : in-memory offsets (no temporary database)")
    return _minimize_offsets(rule_counter, probes, chunks)


def _minimize_offsets(rule_counter, probe_words, chunks=None):
    """Progressively minimize using a compact offset-indexed NumPy buffer."""
    n_total = len(rule_counter)
    chunks = chunks or _chunk_ranges(len(probe_words))
    n_workers, use_mp = _worker_configuration(n_total)
    log_info(f"[MINIMIZE] Workers     : {bold(str(n_workers if use_mp else 1))}")

    total_started = time.perf_counter()
    line_mode = not getattr(sys.stdout, "isatty", lambda: False)()
    phase_times = {
        "setup": 0.0,
        "pool_startup": 0.0,
        "initial_signatures": 0.0,
        "refinement_signatures": 0.0,
        "sort_compact": 0.0,
        "final_resolution": 0.0,
        "survivor_build": 0.0,
        "pool_cleanup": 0.0,
    }
    setup_started = time.perf_counter()
    with ActivityHeartbeat(
        f"[MINIMIZE] Preparing {n_total:,} indexed candidates", interval=1.0, line_mode=line_mode
    ) as activity:
        # One list of references gives each original rule a stable integer
        # offset; avoid allocating N (rule,count) tuples from Counter.items().
        rules = list(rule_counter)
        records = np.empty(n_total, dtype=_record_dtype(n_total))
        records["idx"] = np.arange(n_total, dtype=records.dtype["idx"])
        records["hits"] = np.fromiter(
            (int(rule_counter[rule]) for rule in rules), dtype=np.uint64, count=n_total
        )
        keep_mask = np.zeros(n_total, dtype=np.bool_)
        rule_blob, rule_offsets = _build_rule_blob(rules)
        activity.set_desc(f"[MINIMIZE] Candidate index ready | rules={n_total:,}", force=True)
    phase_times["setup"] = time.perf_counter() - setup_started
    if _kb.poll():
        return _log_minimize_result(rule_counter, n_total, n_total)

    pool_started = time.perf_counter()
    with ActivityHeartbeat(
        f"[MINIMIZE] Starting {n_workers if use_mp else 1} signature worker(s)",
        interval=1.0, line_mode=line_mode,
    ):
        pool = _make_pool(n_workers, use_mp, probe_words, rule_blob, rule_offsets)
    phase_times["pool_startup"] = time.perf_counter() - pool_started
    batch_size = max(1, int(MINIMIZE_BATCH_SIZE))
    early_exit = False
    started = time.time()
    try:
        start, stop = chunks[0]
        done = pending_ui = hits_total = 0
        _progress_tick.last_update = time.time()
        signature_started = time.perf_counter()
        with tqdm(total=n_total, desc=green(f"  Minimize probes {start + 1}-{stop}"),
                  unit="rule", ncols=shutil.get_terminal_size((80, 24)).columns,
                  bar_format=STANDARD_PROGRESS_BAR_FORMAT) as pbar:
            for offset in range(0, n_total, batch_size):
                stop_at = min(n_total, offset + batch_size)
                tasks = (
                    (lo, min(stop_at, lo + MINIMIZE_TASK_SIZE), start, stop)
                    for lo in range(offset, stop_at, MINIMIZE_TASK_SIZE)
                )
                for lo, sigs, kinds, depths in _imap(pool, _minimize_worker_initial, tasks):
                    if sigs is None or _kb.poll():
                        early_exit = True
                        log_warn("[MIN] Early exit — returning the original rule set without partial deduplication")
                        break
                    n = len(kinds)
                    hi = lo + n
                    records["sig"][lo:hi] = np.frombuffer(sigs, dtype="V16")
                    records["kind"][lo:hi] = np.frombuffer(kinds, dtype=np.uint8)
                    records["depth"][lo:hi] = np.frombuffer(depths, dtype="<u2")
                    hits_total += int(records["hits"][lo:hi].sum(dtype=np.uint64))
                    done += n
                    pending_ui += n
                    pending_ui = _progress_tick(
                        pbar, pending_ui, done, started, hits_total, force=False
                    )
                if early_exit:
                    break
            _progress_tick(pbar, pending_ui, done, started, hits_total, force=True)
        phase_times["initial_signatures"] = time.perf_counter() - signature_started

        if early_exit:
            return _log_minimize_result(rule_counter, n_total, n_total)

        compact_started = time.perf_counter()
        with ActivityHeartbeat(
            f"[MINIMIZE] Sorting and compacting {n_total:,} signature records",
            interval=1.0, line_mode=line_mode,
        ):
            active_count = _classify_and_compact(records, n_total, keep_mask)
        phase_times["sort_compact"] += time.perf_counter() - compact_started
        if _kb.poll():
            log_warn("[MIN] Early exit after probe compaction — returning the original rule set")
            return _log_minimize_result(rule_counter, n_total, n_total)
        if active_count == 0:
            log_info("[MINIMIZE] All candidates are unique on the first probe batch; remaining probes skipped")
            return rule_counter

        for pass_number, (start, stop) in enumerate(chunks[1:], start=2):
            if active_count == 0:
                break
            pass_started = time.time()
            signature_started = time.perf_counter()
            done = pending_ui = hits_total = 0
            _progress_tick.last_update = pass_started
            log_info(
                f"[MINIMIZE] Probe pass {pass_number}/{len(chunks)} "
                f"({start + 1}-{stop}/{len(probe_words)}): "
                f"{active_count:,} unresolved candidates"
            )
            with tqdm(total=active_count,
                      desc=green(f"  Refine probes {start + 1}-{stop}"),
                      unit="rule", ncols=shutil.get_terminal_size((80, 24)).columns,
                      bar_format=STANDARD_PROGRESS_BAR_FORMAT) as pbar:
                for offset in range(0, active_count, batch_size):
                    stop_at = min(active_count, offset + batch_size)

                    def refine_tasks():
                        for lo in range(offset, stop_at, MINIMIZE_TASK_SIZE):
                            hi = min(stop_at, lo + MINIMIZE_TASK_SIZE)
                            yield (
                                lo, hi, start, stop,
                                (
                                    records["idx"][lo:hi].astype("<u8").tobytes(),
                                    records["sig"][lo:hi].tobytes(),
                                    records["kind"][lo:hi].tobytes(),
                                ),
                            )

                    for lo, sigs, kinds in _imap(
                            pool, _minimize_worker_refine, refine_tasks()):
                        if sigs is None or _kb.poll():
                            early_exit = True
                            log_warn("[MIN] Early exit — returning the original rule set without partial deduplication")
                            break
                        n = len(kinds)
                        hi = lo + n
                        records["sig"][lo:hi] = np.frombuffer(sigs, dtype="V16")
                        records["kind"][lo:hi] = np.frombuffer(kinds, dtype=np.uint8)
                        hits_total += int(records["hits"][lo:hi].sum(dtype=np.uint64))
                        done += n
                        pending_ui += n
                        pending_ui = _progress_tick(
                            pbar, pending_ui, done, pass_started, hits_total, force=False
                        )
                    if early_exit:
                        break
                _progress_tick(pbar, pending_ui, done, pass_started, hits_total, force=True)
            phase_times["refinement_signatures"] += time.perf_counter() - signature_started

            if early_exit:
                return _log_minimize_result(rule_counter, n_total, n_total)
            compact_started = time.perf_counter()
            with ActivityHeartbeat(
                f"[MINIMIZE] Sorting and compacting {active_count:,} unresolved records",
                interval=1.0, line_mode=line_mode,
            ):
                active_count = _classify_and_compact(records, active_count, keep_mask)
            phase_times["sort_compact"] += time.perf_counter() - compact_started
            if _kb.poll():
                log_warn("[MIN] Early exit after probe compaction — returning the original rule set")
                return _log_minimize_result(rule_counter, n_total, n_total)
            log_info(
                f"[MINIMIZE] Probe pass {pass_number}: "
                f"{n_total - active_count:,} finalized, {active_count:,} unresolved"
            )

        resolution_started = time.perf_counter()
        if active_count > 0:
            with ActivityHeartbeat(
                f"[MINIMIZE] Resolving final {active_count:,} signature-collision candidates",
                interval=1.0, line_mode=line_mode,
            ):
                resolved = _resolve_final_collisions(records, active_count, rules, rule_counter, keep_mask)
        else:
            resolved = True
        phase_times["final_resolution"] = time.perf_counter() - resolution_started
        if not resolved:
            log_warn("[MIN] Early exit during final collision resolution — returning the original rule set")
            return _log_minimize_result(rule_counter, n_total, n_total)
        if _kb.poll():
            log_warn("[MIN] Early exit after final collision resolution — returning the original rule set")
            return _log_minimize_result(rule_counter, n_total, n_total)

        kept_count = int(np.count_nonzero(keep_mask))
        if kept_count == n_total:
            return rule_counter

        survivor_started = time.perf_counter()
        survivors = Counter()
        with ActivityHeartbeat(
            f"[MINIMIZE] Rebuilding {kept_count:,} surviving rule records",
            interval=1.0, line_mode=line_mode,
        ):
            for index, rule in enumerate(rules):
                if index % 16384 == 0 and _kb.poll():
                    log_warn("[MIN] Early exit while building survivors — returning the original rule set")
                    return _log_minimize_result(rule_counter, n_total, n_total)
                if keep_mask[index]:
                    survivors[rule] = rule_counter[rule]
        phase_times["survivor_build"] = time.perf_counter() - survivor_started
        return _log_minimize_result(survivors, n_total, n_total)
    finally:
        cleanup_started = time.perf_counter()
        with ActivityHeartbeat(
            "[MINIMIZE] Shutting down signature workers", interval=1.0, line_mode=line_mode
        ):
            _pool_finish(pool, early_exit)
        phase_times["pool_cleanup"] = time.perf_counter() - cleanup_started
        _release_rule_blob()
        total_elapsed = time.perf_counter() - total_started
        log_info(
            "[MINIMIZE] Phase timings: "
            f"setup={phase_times['setup']:.2f}s, "
            f"pool-startup={phase_times['pool_startup']:.2f}s, "
            f"initial-signatures={phase_times['initial_signatures']:.2f}s, "
            f"refinement-signatures={phase_times['refinement_signatures']:.2f}s, "
            f"sort/compact={phase_times['sort_compact']:.2f}s, "
            f"final-resolution={phase_times['final_resolution']:.2f}s, "
            f"survivor-build={phase_times['survivor_build']:.2f}s, "
            f"pool-cleanup={phase_times['pool_cleanup']:.2f}s, "
            f"total={total_elapsed:.2f}s"
        )


def _log_minimize_result(survivors, n_total, processed):
    removed = max(0, processed - len(survivors))
    log_info(f"[MINIMIZE] {green('Done')}")
    log_info(f"           Rules processed   : {bold(str(processed)):>12s}")
    log_info(f"           Rules kept        : {bold(green(str(len(survivors)))):>12s}")
    log_info(f"           Rules removed     : {bold(red(str(removed))):>12s}  ({removed/max(1,processed):.1%})")
    if processed < n_total:
        log_warn(f"[MINIMIZE] Partial result: {n_total - processed:,} candidates were not processed")
    return survivors
