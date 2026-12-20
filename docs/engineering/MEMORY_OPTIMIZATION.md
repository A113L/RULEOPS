# RULEST wordlist RAM and Stage-0 multiprocessing

> [← Documentation index](../README.md)


**Scope:** `rulest.io_utils.load_wordlist()`, Stage 0 and RULEST GPU preparation.
This does not describe the separate Rule Ranker wordlist reader.

The RULEST wordlist path is RAM-resident. It does **not** use temporary
wordlist files, `mmap`, or disk-backed random access.

## Loading model

`rulest.io_utils.load_wordlist()` builds a `SharedWordList`:

- every valid normalized entry is stored in a named
  `multiprocessing.shared_memory` byte segment, preserving input order and
  repeated entries;
- a `uint64` offset segment provides O(1) access to each entry;
- invalid / empty lines are filtered during normalization, but duplicate
  entries are **not** removed;
- the original file is read in two sequential passes (one pass to size the
  offset and optional membership structures, one pass to populate shared RAM);
  phases after loading do not read the wordlist file again.

The loader reports the reserved shared-memory sizes for data, offsets, and
(optional) membership index. The data segment is reserved to the source file
size; the offset table is reserved to the number of valid source lines, so
files with many duplicate rows can have some unused offset capacity.

## Stage 0

For exact base-word membership, the normal shared-wordlist path reuses its
compact shared ``FlatHashSet64`` index. Workers attach to the same shared-memory
table, avoiding Python ``set[str]`` expansion and per-worker serialization.
Callers that deliberately provide a native ``set`` or ``frozenset`` can still
have that object reused directly. The compact table computes its fingerprint
in Python, so it trades some lookup throughput for a substantially smaller and
more predictable memory footprint.

Stage-0 automatic worker selection starts with all CPUs actually available
to the process: the OS affinity mask, further limited by a cgroup CPU quota
when one is configured. It does not use the host-wide
``multiprocessing.cpu_count()`` when a container or job scheduler has granted
fewer CPUs. Automatic worker count is then bounded by the currently available
RAM estimate at 512 MiB per worker; this is a dynamic memory budget, not a
fixed eight-worker ceiling. A larger-memory host can therefore use more than
eight workers, up to its available CPU count. Explicit
``--token-strip-workers N`` remains an override.

Each target word now yields candidate rules lazily. Workers do not build
per-word or per-range Python ``set[str]`` objects: they deduplicate directly
into a compact byte arena with a uint64 offset index. The aggregate in-flight
word budget is bounded, the chunk size is reduced as worker count grows, and
the parent keeps at most one range submitted per worker with a bounded
``apply_async`` window. This prevents completed packed payloads from
accumulating behind a slow parent consumer. Capped runs retain ordered
processing for deterministic prefixes.

The parent stores both Stage-0 single-rule and multi-rule membership in compact
UTF-8 byte arenas with ``uint64`` hash/offset indexes rather than Python
``set[str]`` tables. Top-N checks query these indexes directly. After source
merging, transient deduplication indexes and source pools are cleared as soon
as their last consumer has finished; rules required by the GPU stages remain
in the collections those stages actually consume. Collision handling checks
stored bytes, so deduplication is exact. The implementation remains RAM-only
and does not use SQLite, temporary files, or disk spill.
On Windows, the shared-memory descriptor path avoids pickling the full
wordlist into each spawned worker.

The TARGET list is not packed a second time for Stage 0: workers attach to the
loader's existing shared byte and offset segments. Pool tasks contain only
`(start, stop)` word-index pairs. The optional base membership index is
released after Stage 0 completes, before later GPU stages need the RAM.

The compact membership table stores 63-bit FNV fingerprints (the project's
existing exact-in-practice hash-index representation); as with any finite
fingerprint table, a hash collision is theoretically possible. Caller-provided
native sets use Python's normal exact string equality checks. When a Bloom
filter is explicitly selected instead, false positives can add CPU work, but
rule-chain verification still checks actual transformations.

## Stage 0 GPU-native backend

`--token-strip-backend gpu` selects the native OpenCL Stage-0 generator and is the default in RULEST CLI and Control Center. Use `--token-strip-backend auto` for CPU fallback if GPU initialization or kernel compilation is unavailable, or `--token-strip-backend cpu` to force the CPU reference path.
Unlike the earlier candidate-prefilter prototype, the native path emits full
candidate `(stem, rule-chain)` records from the device for letter/leet,
digit-boundary, reverse, edge-delete, duplicate/fold and one-/two-character
insert families. Python multiprocessing workers are not started on this path.
The CPU validates only emitted positive records with the existing Hashcat
interpreter, then streams them into the caller's final deduplication buckets.

The GPU path reuses the BASE `FlatHashSet64` index and copies it to VRAM once.
TARGET bytes remain in the loader's shared RAM segment; only one bounded batch
of bytes and rebased `uint32` offsets is uploaded at a time. A fixed-size
output allocation is used per batch. If it overflows, the same range is retried
with smaller batches; a pathological single TARGET that still overflows the
maximum buffer is sent to the reference CPU generator so no result is dropped.
Non-ASCII and over-64-byte TARGET entries are likewise sent individually to
the CPU reference path because Python's Unicode case semantics are broader
than the current ASCII OpenCL kernel. The per-rule Python apply cache is
cleared after each batch to prevent it retaining Stage-0-only validation data.

`--token-strip-backend auto` attempts native GPU initialization and falls back
to the CPU backend if initialization or kernel compilation is unavailable. A
runtime failure after GPU processing starts is surfaced rather than silently
restarting and duplicating caller callbacks. `gpu` is strict and reports such
initialization failures directly. GPU-native currently requires the exact
compact BASE index; when a Stage-0 Bloom setting is supplied, the run builds or
reuses an exact index for this backend instead of accepting Bloom false
positives as membership hits.

The output is still validated on the CPU and the GPU backend has not been
benchmarked against a physical device in the development environment. The
OpenCL 1.2 source is syntax-checked, but hardware parity, throughput and peak
VRAM/RAM must be measured on the target machine before treating performance
or memory improvements as established. The CPU backend remains the reference
implementation and fallback for unsupported inputs.

## GPU host buffers

`GPUEngine._flatten()` now uses a view over shared word bytes when the source
is a `SharedWordList` or a contiguous lazy slice. It allocates only the GPU
`int32` offsets and lengths arrays. For ordinary Python sequences, it fills
one exact-sized bytearray instead of creating a list of encoded words and a
second joined copy.

The OpenCL word-offset ABI remains `int32`, so a single flattened word byte
buffer is limited to less than 2 GiB, consistent with the existing GPU path.

## Rule minimizer storage

The integrated `rulest/minimize.py` path keeps the rule corpus in a single UTF-8
byte buffer plus a `uint64` offset table. In multiprocessing mode, both are
placed in one shared-memory segment; workers attach to it and receive integer
index ranges instead of pickled rule strings. `_rule_at()` slices the corpus
through `memoryview`, so it does not first allocate a temporary `bytes` slice.
The interpreter API still consumes Python `str`, so each rule is decoded when
it is evaluated; this is a bounded per-evaluation object, not a retained copy
of the entire rule corpus.

Candidate metadata is held in fixed-width NumPy records (kind, 128-bit
signature, source index, parsed depth and hit count). Signature records are
sorted and compacted in place, and subsequent probe batches revisit only
unresolved collisions. The integrated bulk path bypasses the shared per-process
LRU rule-application cache to avoid retaining one-off probe-output strings in
every worker. The standalone `programs/minimizer.py` also uses compact in-memory
records and source indices; its worker count is controlled separately by its
CLI option.

## Historical reservations from the pre-acceleration 2026-12-02 RULEST run

The supplied `engine.log` records the loader's shared-memory reservations for
one 79,866-word BASE and one 14,344,155-word TARGET:

| Input | Data segment | Offset segment | Reported total |
|---|---:|---:|---:|
| BASE | 0.6 MiB | 0.6 MiB | 1.3 MiB |
| TARGET | 133.4 MiB | 109.4 MiB | 242.9 MiB |
| Combined loader reservation | — | — | about 244.2 MiB |

These are loader-reported shared-memory reservations, not total process RSS,
peak RSS, Python heap size or total machine memory use. The log does not report
per-worker RSS. The same run used eight integrated minimizer workers and logged in-memory
offset indexing. The 244.2 MiB figure is only the combined BASE/TARGET loader
reservation; it does not quantify the minimizer's rule buffer, signature
records, private worker allocations or transient arrays. Do not infer that the
minimizer's complete RAM cost was only 244.2 MiB.

The log separately prints Bloom filter sizes of 128 MiB and 256 MiB at
different initialization points. They are separate diagnostics and are not
known from this log to be simultaneous allocations in host RAM. It also prints
CELF workspace sizing estimates (`seen-scratch=438MB` and `876MB`) against
different reported VRAM estimates. These are GPU workspace sizing diagnostics
and must not be added to the shared-host-memory totals.

The latest 2026-12-05 `engine(1).log` profile reports a 65.04-second
minimization interval for 1,612,586 candidates, 50 probes and 12 workers. It
explicitly identifies in-memory offset indexing and no temporary database.
The same run reports 2.3 MiB of BASE loader reservation and 242.9 MiB of TARGET
loader reservation (about 245.2 MiB combined), plus a CELF target hash-map
preparation path that uses a zero-copy host view over shared TARGET bytes and
reports no Python string materialization. It separately logs a 54.7 MiB target
lengths array and a 54.7 MiB target-slot map. These measurements describe
specific structures, not total process memory.

`--profile` records wall time and OpenCL event buckets; it does not sample RSS
or Python allocations. The 2026-12-02 and 2026-12-05 runs used different
candidate counts and worker counts (8 versus 12), so their loader reservations
and minimizer times do not establish peak-memory reduction. Neither log reports
parent RSS, aggregate worker RSS or a process-tree high-water mark.

A proper RAM comparison therefore needs an independent process-tree/worker
memory measurement on the target server, using the same BASE/TARGET files,
worker count and command-line options before and after a change. Record at
least peak parent RSS and peak worker RSS (or aggregate process-tree RSS), and
state which metric was measured. Shared-memory segment sizes alone are not a
substitute for that measurement.
