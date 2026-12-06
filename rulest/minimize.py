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
from multiprocessing import shared_memory
from multiprocessing.util import Finalize
import codecs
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

# common._py_apply_single_rule has a 500k-entry process-local LRU cache for
# interactive workloads.  A minimizer worker can evaluate millions of
# one-off (operation, probe-output) pairs, so populating that cache pins large
# numbers of Python strings in every worker.  Bypass it in this stage only.
_MINIMIZER_CACHED_RULE_APPLIER = _py_apply_single_rule
_MINIMIZER_UNCACHED_RULE_APPLIER = getattr(
    _MINIMIZER_CACHED_RULE_APPLIER, "__wrapped__", _MINIMIZER_CACHED_RULE_APPLIER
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
# The corpus is stored once as UTF-8 bytes plus a uint64 offset table.  On
# multiprocessing runs both live in one SharedMemory segment: spawn workers
# receive only its name and dimensions, never a pickled copy of the corpus.
_minimize_rule_blob = memoryview(b"")
_minimize_rule_offsets = np.zeros(1, dtype=np.uint64)
_minimize_rule_blob_shm = None
_minimize_worker_shm_finalizer = None


def _bind_rule_blob(shm, rule_count, blob_size):
    """Bind zero-copy views of the shared offsets table and UTF-8 rule blob."""
    global _minimize_rule_blob, _minimize_rule_offsets, _minimize_rule_blob_shm
    offsets_size = (int(rule_count) + 1) * np.dtype(np.uint64).itemsize
    _minimize_rule_blob_shm = shm
    _minimize_rule_offsets = np.ndarray(
        (int(rule_count) + 1,), dtype=np.uint64, buffer=shm.buf, offset=0
    )
    _minimize_rule_blob = shm.buf[offsets_size:offsets_size + int(blob_size)]


def _build_rule_blob(rules, *, shared=False):
    """Pack rule bytes and offsets; optionally place them in shared memory.

    The non-multiprocessing path uses a local bytearray.  For worker pools,
    SharedMemory avoids serializing/copying the full blob and offset table into
    every spawned process.  ASCII rules are sized without a temporary encode.
    """
    global _minimize_rule_blob, _minimize_rule_offsets, _minimize_rule_blob_shm
    rule_count = len(rules)
    offsets_size = (rule_count + 1) * np.dtype(np.uint64).itemsize
    blob_size = 0
    for rule in rules:
        blob_size += len(rule) if rule.isascii() else len(
            rule.encode("utf-8", errors="surrogatepass")
        )

    if shared:
        shm = shared_memory.SharedMemory(
            create=True, size=max(1, offsets_size + blob_size)
        )
        offsets = None
        blob = None
        try:
            _bind_rule_blob(shm, rule_count, blob_size)
            offsets = _minimize_rule_offsets
            blob = _minimize_rule_blob
            offsets[0] = 0
            position = 0
            for index, rule in enumerate(rules):
                encoded = rule.encode("utf-8", errors="surrogatepass")
                end = position + len(encoded)
                blob[position:end] = encoded
                position = end
                offsets[index + 1] = position
            return shm, rule_count, blob_size
        except Exception:
            # Drop both global and local exported views before closing SharedMemory.
            _minimize_rule_blob = memoryview(b"")
            _minimize_rule_offsets = np.zeros(1, dtype=np.uint64)
            _minimize_rule_blob_shm = None
            blob = None
            offsets = None
            try:
                shm.close()
            finally:
                shm.unlink()
            raise

    blob = bytearray()
    offsets = np.empty(rule_count + 1, dtype=np.uint64)
    offsets[0] = 0
    position = 0
    for index, rule in enumerate(rules):
        encoded = rule.encode("utf-8", errors="surrogatepass")
        blob.extend(encoded)
        position += len(encoded)
        offsets[index + 1] = position
    _minimize_rule_blob = memoryview(blob)
    _minimize_rule_offsets = offsets
    _minimize_rule_blob_shm = None
    return None


def _rule_at(index):
    """Decode one indexed rule without first materializing a bytes slice."""
    lo = int(_minimize_rule_offsets[index])
    hi = int(_minimize_rule_offsets[index + 1])
    return codecs.decode(
        _minimize_rule_blob[lo:hi], "utf-8", "surrogatepass"
    )


def _close_worker_rule_blob():
    """Release the worker's shared-memory views before its process exits."""
    global _minimize_rule_blob, _minimize_rule_offsets, _minimize_rule_blob_shm
    shm = _minimize_rule_blob_shm
    _minimize_rule_blob = memoryview(b"")
    _minimize_rule_offsets = np.zeros(1, dtype=np.uint64)
    _minimize_rule_blob_shm = None
    if shm is not None:
        shm.close()


def _minimize_worker_init(probe_words, rule_blob_name=None, rule_count=0, blob_size=0):
    global _minimize_worker_probe_words, _minimize_worker_shm_finalizer
    _minimize_worker_probe_words = probe_words
    if rule_blob_name is not None:
        worker_shm = shared_memory.SharedMemory(name=rule_blob_name)
        _bind_rule_blob(worker_shm, rule_count, blob_size)
        # multiprocessing workers do not consistently run ordinary atexit
        # callbacks, but their registered Finalize callbacks run on shutdown.
        _minimize_worker_shm_finalizer = Finalize(
            None, _close_worker_rule_blob, exitpriority=10
        )
    _kb.start(terminal=False, quiet=True)
    atexit.register(_kb.stop)


def _apply_compiled_chain(parts, word, *, use_cache=False):
    """Apply a pre-split chain; the bulk minimization path bypasses common.py's LRU."""
    # Keep monkeypatchability for tests and downstream instrumentation, while
    # using the original uncached implementation in the bulk stage. Callers of
    # the standalone signature helper can explicitly opt into the shared cache.
    apply_single = _py_apply_single_rule
    if not use_cache and apply_single is _MINIMIZER_CACHED_RULE_APPLIER:
        apply_single = _MINIMIZER_UNCACHED_RULE_APPLIER
    current = word
    for operation in parts:
        current = apply_single(operation, current)
        if current is None:
            return None
    return current


def _clear_minimizer_apply_cache():
    """Release any cache accumulated by earlier pipeline stages before fork."""
    cache_clear = getattr(_MINIMIZER_CACHED_RULE_APPLIER, "cache_clear", None)
    if cache_clear is not None:
        cache_clear()


def _unsupported_rule_signature(rule):
    # Kind is stored separately in the record, so this hash only distinguishes
    # exact rule strings within the unsupported-rule class. Hash collisions are
    # checked against the original text during final collision resolution.
    return hashlib.blake2b(
        rule.encode("utf-8", errors="surrogatepass"), digest_size=16
    ).digest()


def _probe_chunk_signature_raw(
    rule, probe_words, start, stop, *, include_depth=False, use_cache=False
):
    """Return (16-byte digest, kind) without hex/string allocations."""
    digest = hashlib.blake2b(digest_size=16)
    # The minimizer historically analyzes long composite chains as a generic
    # transformation sequence.  Keep that behavior here while still rejecting
    # malformed syntax and -j/-k-only commands; the 31-operation Hashcat file
    # limit is enforced by rule-file/backend validators, not this analysis API.
    # UTF-8 expansion can be up to four bytes per Python code point; keep
    # the internal parser ceiling above the possible A-string byte-operation
    # count without encoding/copying the complete rule.
    parse_limit = max(31, len(rule) * 4)
    # This is an internal semantic-analysis API, not a rule-file ingestion
    # boundary.  Composite candidate chains may exceed the 255-byte source
    # line cap while being compared; production import/export paths still
    # enforce 255 bytes and 31 operations before emitting Hashcat -r files.
    parsed = parse_hashcat_rule(
        rule, max_operations=parse_limit, max_line_bytes=None
    )
    if not parsed.valid or parsed.cli_only:
        result = (_unsupported_rule_signature(rule), _UNSUPPORTED_KIND)
        return result + (0,) if include_depth else result
    parts = [operator + args for operator, args in parsed.signatures]
    for word in probe_words[start:stop]:
        output = _apply_compiled_chain(parts, word, use_cache=use_cache)
        if output is None:
            result = (_unsupported_rule_signature(rule), _UNSUPPORTED_KIND)
            return result + (len(parts),) if include_depth else result
        encoded = output.encode("utf-8", errors="replace")
        digest.update(len(encoded).to_bytes(4, "little"))
        digest.update(encoded)
    result = (digest.digest(), _SUPPORTED_KIND)
    return result + (len(parts),) if include_depth else result


def _probe_chunk_signature(rule, probe_words, start, stop, *, use_cache=False):
    """Backward-compatible textual signature used by the public hash helper."""
    signature, kind = _probe_chunk_signature_raw(
        rule, probe_words, start, stop, use_cache=use_cache
    )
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
    """Return a deterministic textual signature for a rule over probe words."""
    return _probe_chunk_signature(
        rule, probe_words, 0, len(probe_words), use_cache=True
    )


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
    lo, hi, start, stop, (idx_bytes, idx_dtype, prev_sigs, prev_kinds) = task
    if _kb.poll():
        return lo, None, None
    n = hi - lo
    indices = np.frombuffer(idx_bytes, dtype=idx_dtype)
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
    """Drop local views and unlink the parent-owned shared corpus segment."""
    global _minimize_rule_blob, _minimize_rule_offsets, _minimize_rule_blob_shm
    shm = _minimize_rule_blob_shm
    _minimize_rule_blob = memoryview(b"")
    _minimize_rule_offsets = np.zeros(1, dtype=np.uint64)
    _minimize_rule_blob_shm = None
    if shm is not None:
        try:
            shm.close()
        finally:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass


def _make_pool(n_workers, use_mp, probe_words, rule_blob_info=None):
    global _minimize_worker_probe_words
    _minimize_worker_probe_words = probe_words
    if not use_mp:
        return None
    if rule_blob_info is None:
        raise RuntimeError("Multiprocessing minimizer requires a shared rule blob")
    shm, rule_count, blob_size = rule_blob_info
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    return ctx.Pool(
        processes=n_workers,
        initializer=_minimize_worker_init,
        initargs=(probe_words, shm.name, rule_count, blob_size),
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
    """Sort in place so records with equal signature keys become contiguous."""
    if len(active) <= 1:
        return
    # ndarray.sort rearranges the record buffer in-place.  lexsort followed by
    # active[order] needed an intp index array plus a second full record array,
    # which created a large transient RAM peak on million-rule inputs.
    active.sort(order=("kind", "sig"), kind="quicksort")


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
    """Choose one representative per supported signature group with bounded RAM.

    The active prefix is already sorted by (kind, signature).  The previous
    vectorized implementation expanded several N-sized arrays (group IDs,
    filtered slots, lexsort order, sorted key copies and tie masks) at once.
    Here we materialize only group boundaries and small per-group tie arrays.
    Selection semantics remain: highest hit count, then shallowest chain, then
    lexically smallest rule.  Distinct unsupported rules are all retained.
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
        boundaries[1:] = (kinds[1:] != kinds[:-1]) | (
            active["sig"][1:] != active["sig"][:-1]
        )
    group_starts = np.flatnonzero(boundaries)
    n_groups = int(group_starts.size)

    for group_number, start_value in enumerate(group_starts):
        if (group_number & 0x3FF) == 0 and _kb.poll():
            return False
        start = int(start_value)
        stop = int(group_starts[group_number + 1]) if group_number + 1 < n_groups else active_count
        group = active[start:stop]
        kind = int(group["kind"][0])

        if kind == _UNSUPPORTED_KIND:
            # Rule counters cannot contain duplicate keys.  Equal unsupported
            # digests are only a collision index, never a reason to merge text.
            keep_mask[group["idx"]] = True
            continue

        if stop - start == 1:
            keep_mask[int(group["idx"][0])] = True
            continue

        counts = group["hits"]
        max_hits = int(counts.max())
        if max_hits == 0:
            # Compatibility for callers/tests that construct raw records
            # without the production hit/depth fields populated.
            best_index = None
            best_key = None
            for local in range(stop - start):
                source_index = int(group["idx"][local])
                rule = rules[source_index]
                key = (
                    int(rule_counter[rule]),
                    -len(split_rule_chain(rule)),
                    rule,
                )
                if best_key is None or key[0] > best_key[0] or (
                    key[0] == best_key[0] and (
                        key[1] > best_key[1] or (
                            key[1] == best_key[1] and key[2] < best_key[2]
                        )
                    )
                ):
                    best_key = key
                    best_index = source_index
            if best_index is not None:
                keep_mask[best_index] = True
            continue

        # First narrow by the highest hit count, then by the shortest depth.
        # These temporary arrays are bounded by one signature group, rather
        # than by the entire unresolved candidate set.
        max_hit_slots = np.flatnonzero(counts == max_hits)
        min_depth = int(group["depth"][max_hit_slots].min())
        winner_source = -1
        winner_rule = None
        for local_value in max_hit_slots:
            local = int(local_value)
            if int(group["depth"][local]) != min_depth:
                continue
            source_index = int(group["idx"][local])
            candidate_rule = rules[source_index]
            if winner_rule is None or candidate_rule < winner_rule:
                winner_source = source_index
                winner_rule = candidate_rule
        if winner_source >= 0:
            keep_mask[winner_source] = True

    return not _kb.poll()


def minimize_by_signature(rule_counter, probe_words):
    if not rule_counter:
        return Counter()
    _clear_minimizer_apply_cache()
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
        rule_blob_info = _build_rule_blob(rules, shared=use_mp)
        activity.set_desc(f"[MINIMIZE] Candidate index ready | rules={n_total:,}", force=True)
    phase_times["setup"] = time.perf_counter() - setup_started
    if _kb.poll():
        _release_rule_blob()
        return _log_minimize_result(rule_counter, n_total, n_total)

    pool_started = time.perf_counter()
    pool = None
    try:
        with ActivityHeartbeat(
            f"[MINIMIZE] Starting {n_workers if use_mp else 1} signature worker(s)",
            interval=1.0, line_mode=line_mode,
        ):
            pool = _make_pool(n_workers, use_mp, probe_words, rule_blob_info)
    except Exception:
        # Pool startup can fail under memory pressure; do not leak the shared
        # corpus segment when worker processes cannot be created.
        _release_rule_blob()
        raise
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
                                    records["idx"][lo:hi].tobytes(),
                                    records.dtype["idx"].str,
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
