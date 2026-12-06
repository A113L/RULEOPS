# Performance diagnostics and progress reporting

> [← Documentation index](../README.md)


This page records implementation details that are useful when interpreting
progress output and profiling reports. Measurements are tied to the exact run,
inputs and device stated below; they are not universal speed guarantees.

## RULEST runtime profiling: enablement and interpretation

RULEST has a dedicated execution profiler. Enable it with `--profile` on
`programs/cli/run_rulest.py` (or set `RULEST_PROFILE=1` / `RULEST_CELF_PROFILE=1`
for a caller that cannot pass CLI flags). The CLI switch enables both:

- the unified `[PROFILE] Per-stage wall-clock breakdown`, which reports tracked
  stage wall time, percentage of total runtime, throughput where a count and
  unit are available, repeated-call counts, and an `Untracked / overhead` row;
- detailed OpenCL event accounting, attached to GPU-stage rows when available:
  host allocation, host enqueue, GPU kernel time, H2D, D2H, synchronization
  wait, call count and average kernel time per call.

The tracked wall-clock stages include Stage 0, Bloom build, Stage 1, Stage S,
Stage 2, Stage 3, integrated minimization and CELF selection. The GPU event
profile is collected by instrumented GPU paths; a skipped stage or a path that
does not expose event data may have no GPU breakdown even though its wall time
is still tracked.

A profiling capture can be made from the repository root with the same BASE,
TARGET and tuning arguments as the normal run:

```bash
set -o pipefail
python programs/cli/run_rulest.py BASE.txt TARGET.txt --profile \
  --output reports/rulest-profile.rule 2>&1 | tee reports/rulest-profile.log
```

Add the remaining production options to that command unchanged when reproducing
a measured workload. `--topn-profile PATH` is different: it supplies an
aggregate PCFG composition report to Top-N seed generation and does **not**
enable execution profiling. Do not confuse the two options.

GPU event totals require an OpenCL queue created with profiling enabled and
available event timestamps. Synchronization wait is host wall time spent
waiting for queued work and can overlap GPU kernel execution; do not add it to
kernel time as if the buckets were disjoint. H2D/D2H represent transfer-event
time, not all host-side preparation. The RULEST profiler does not sample
process RSS, per-worker memory, Python allocation counts or OS page cache.
Use an external process-tree memory sampler for those questions. Separately,
the integrated minimizer emits a `[MINIMIZE] Phase timings:` line in current
source builds; that line reports its internal CPU phases regardless of the
global RULEST `--profile` table.

The supplied `engine.log` run dated 2026-12-02 is a detailed progress log, not
a complete `--profile` capture: its recorded command includes `--topn-profile`
but not `--profile`, and it contains no `[PROFILE] Per-stage wall-clock`
table. It supports timestamp-derived stage durations and progress-reporter
throughput only. The run is documented separately below and must not be used
to infer GPU-event breakdowns or peak RAM.

## RULEST GPU chain counting and BASE residency

RULEST's Stage-S numeric seed pass and Stage 2 now use the OpenCL
`count_rule_chains_gpu` kernel when available. It keeps one integer counter per
candidate chain on the device instead of emitting a chain-text record and BASE
word index for every Bloom-positive hit. This avoids per-hit result-buffer
writes, device-to-host copies and Python decoding. It also avoids the legacy
record buffer's per-batch result cap when accumulating per-chain hit totals.
The chain transformation and Bloom membership checks remain the same; the
count-only kernel intentionally returns aggregate hit counts, not hit
identities. Work-items are laid out with adjacent BASE words along dimension X
and candidate chains along dimension Y. This gives each local work-group a
contiguous BASE-word tile for one chain, including when a chain batch is smaller
than the local work size. The count-only kernel increments the per-chain
counter only when a candidate is Bloom-positive. It deliberately avoids a
local-memory reduction: sparse positive results do not justify repeated
work-group barriers for every BASE tile. The expensive per-hit text/word-index
records are still eliminated.

The Stage-S A-string kernel uses the same word-contiguous layout but retains
per-hit atomics: for a sparse Bloom-positive rate, the extra barriers needed
for a local reduction can cost more than the atomics they save. Its Bloom helper
hashes the virtual concatenation of BASE prefix, raw UTF-8 payload and BASE
suffix directly, avoiding a private 512-byte transformed-word buffer.
Rule-chain kernels also pass atom pointers directly
from the packed global rule buffer into `apply()`, avoiding a per-work-item
private copy of every atom. These are execution-layout changes: they do not
change rule order, A-string byte positions, Bloom seeds or the returned
per-rule/per-chain counts.

The engine can keep the flattened BASE byte, offset and length arrays resident
on the GPU across Stage 1 single-rule batches, Stage-S A-string batches, Stage-S
numeric chains, Stage 2 and final GA verification. Residency is attempted only
when every allocation fits the device's maximum allocation and the combined
BASE arrays fit a conservative fraction of the estimated VRAM budget. When
that check fails or an allocation is rejected, the existing bounded word-slice
upload path remains in use. Progress output reports `base=VRAM` or
`base=stream` so the active path is visible.

For meaningful performance comparisons, run the same BASE/TARGET inputs and
settings before and after the change with `--profile`. Compare per-stage wall
time, the Stage-1/Stage-S/Stage-2 combination rates, GPU event timings and
transfer/synchronization overhead. A GPU is required to establish the actual
gain; source-level changes and CPU-only regression tests do not establish a
specific speedup for a particular device.

## Stage-3 GA bitmap evaluation and memory budget

GA fitness requires the identity of each BASE word hit (not only a hit count),
so Stage 3 evaluates each chain into a packed bitmap with one bit per BASE word.
The OpenCL bitmap kernel writes those bits directly and avoids the legacy
per-hit chain-text/index stream, its result cap, and Python-side record
decoding. The default grouped kernel writes every packed bitmap word directly: each
work-group stores one local hit flag per BASE word and one lane packs each 32
flags into a unique `uint`. It therefore needs neither per-hit global atomics
nor a separate output-buffer fill. The legacy atomic kernel remains available
for A/B comparisons and is cleared with an on-device fill. Host rows that are
not completed (for example after cancellation) are materialized as zero
bitmaps only at the return boundary.

The default result-buffer budget is 256 MiB. RULEST caps this by the device's
maximum single allocation and 10% of estimated free VRAM. Lower or raise the
configured ceiling with `RULEST_GA_BITMAP_OUTPUT_MB`; the value controls
transient device output memory, not the total BASE size. The resident BASE scan
dispatches 131,072 words per kernel tile by default; change
`RULEST_GA_WORD_DISPATCH_BATCH` to benchmark another tile size. The bounded
upload fallback remains active when BASE cannot be kept resident or one full
per-chain bitmap cannot fit the output budget.

The default bitmap writer uses work-group-local flags: each lane evaluates one
BASE word, and one writer packs each 32-lane group into a unique 32-bit bitmap
word. This removes per-hit global `atomic_or()` operations and lets the kernel
write every output word directly, so the bitmap memset is skipped. The default
work-group size is 128; tune it with `RULEST_GA_BITMAP_WORK_GROUP_SIZE` using
multiples of 32. Set `RULEST_GA_BITMAP_KERNEL=atomic` to force the original
atomic-plus-fill path for an A/B comparison. Resident word tiles are aligned to
the selected group span so the padded tail of one tile cannot overlap the next
tile's bitmap range. The grouped path preserves exact per-word hit identity;
performance should be compared on the target GPU with `--profile` rather than
assumed from source-level changes.

Stage-S A-string atoms are excluded from all generation-zero GA population
construction, including random fill and hot-seed composition. Bloom-positive
A atoms remain in the full GA mutation/evolution pool and may enter later
generations through mutation/crossover. This avoids dedicating initial
population slots to the Stage-S family while retaining its later search
coverage.

## Separate Concentrator processing path

Concentrator has its own large-ruleset functional-deduplication implementation.
It is separate from both the integrated RULEST pipeline minimizer and the
standalone Rule Minimizer CLI. Its implementation and progress reporting are
documented in [Concentrator deduplication](CONCENTRATOR_DEDUPLICATION.md).
Do not apply its storage or progress behavior to the Rule Minimizer timings
reported on this page.

## RTX 3060 Ti profile report — 2026-12-06

The following measurements are from one user-supplied `--profile` run on an
NVIDIA GeForce RTX 3060 Ti (38 compute units, approximately 4.2 GiB reported
available VRAM). The inputs were 79,866 BASE words and 12,914,187 TARGET words;
the run used 256 MiB Bloom storage, 196,810 Hashcat-valid A-string rules,
Stage-2 depths 2–8, and a GA population of 800 over 400 generations. These are
observed run values, not a controlled multi-run benchmark.

| Stage / pass | Observed throughput | Prior user baseline | Ratio |
|---|---:|---:|---:|
| Stage 1 single-rule sweep | 3.405 G combinations/s | 0.900 G/s | 3.78× |
| Stage S numeric seed pass (terminal rate) | 1.4 G combinations/s | 0.500 G/s | 2.80× |
| Stage 2 rule-chain search | 1.3 G combinations/s | 0.250 G/s | 5.20× |
| Stage 3 GA evolution (generation progress rate) | 33.3 M combinations/s | 20.0 M/s | 1.67× |

The geometric mean of the Stage-S and Stage-2 ratios is **3.82×**, which is
reasonably described as roughly fourfold for those two GPU search passes. Across
Stage S, Stage 2 and GA together, the geometric mean is **2.89×**; the GA result
must not be reported as fourfold. Stage 1 is a separate single-rule pass and
its 3.78× ratio is shown independently. The Stage-S A-string subpass scanned
15,718,427,460 BASE×rule combinations in about four seconds (approximately
3.9 G combinations/s) and promoted 23,450 unique Bloom-positive A-string atoms.

### Wall-clock profile

| Phase | Wall time | Share of 36:41 total |
|---|---:|---:|
| CELF greedy selection | 8:40 | 23.7% |
| Functional minimization | 8:21 | 22.8% |
| Stage 3 GA | 5:37 | 15.3% |
| Stage 2 chain search | 5:20 | 14.6% |
| Stage 0 Token-Strip | 3:33 | 9.7% |
| Stage S seed extraction | 2:48 | 7.7% |
| Bloom build | 0:10 | 0.5% |
| Stage 1 single-rule search | under one second | under 0.1% |
| Untracked / overhead | 2:08 | 5.8% |

Stage 2's 5:20 wall time is not a GPU-kernel stall. Its visible chain-search
progress bar ran for about 2:29, while the full Stage-2 profiler interval was
5:20; roughly 2:51 was therefore spent before/around the visible GPU sweep in
candidate preparation, validation, seed import, weighted pool construction,
rule indexing and orchestration. The GPU profile recorded 100.711 seconds of
OpenCL kernel time over 2,357 calls, 1.189 seconds of host enqueue and
negligible H2D/D2H payload transfer. The 99.906-second synchronization-wait
figure overlaps device execution and must not be added to kernel time. The
kernel itself is not what explains the pause at the Stage-2 heading.

At the point where the log entered Stage 2, the depth budget requested
1,920,951 generated chain candidates across d2–d8. The 535,157
`seed_chains_total` value is a separate set of explicit imported seed chains,
not an additional part of the depth budget. The older log's fields
`STAGE0=400,701`, `Top-N=89,288`, `custom=55,613` and
`S0-in-seed-pool=410,211` were overlapping provenance counts; they must not be
summed as if they were disjoint. Version 2.8.0 reports exclusive provenance
buckets (Top-N > custom > Stage-0 > other), plus the unique seed-chain total.
It also reports Bloom-positive A-string atoms separately from A-containing
chain seeds. In this run Stage S promoted 23,450 A-string atoms; 319,203 of
the Bloom-positive Stage-2 chain rules contained A-string operations.
Stage-S A-string atoms remain eligible as Stage-2 chain atoms and later GA
mutation/crossover inputs, but are deliberately excluded from GA
generation-zero individuals.

Version 2.8.0 prepares the Stage-2 atom byte-cost classes and cumulative
weighted-pick tables once per run rather than re-parsing and re-summing them
for every sampled token. The same weighted selection and aggregate 31-byte
Hashcat-operation budget are preserved. Activity heartbeats now cover atomic
pool validation, seed import, bucket preparation, per-depth chain generation
and GPU rule/index preparation, making this formerly quiet preparation work
visible before the Stage-2 scan bar begins.

### Minimization and GA analysis

The measured minimization run processed 1,482,984 candidates, retained
1,173,409 and removed 309,575 (20.9%). It evaluated 50 probes progressively:
the first eight-probe signature pass consumed about 4:06; the six refinement
passes together consumed about 1:19. The remaining roughly 2:56 of the 8:21
wall time was not separately attributed in the uploaded run. The profile
therefore confirms that minimization is a major cost (22.8% of the full run),
but does not identify a single dominant sub-phase within the unassigned time.

Version 2.8.0 now records setup, worker startup, initial and refinement
signature evaluation, sort/compact, final collision resolution, survivor
rebuild and worker cleanup separately. Heartbeats cover setup, pool startup,
compaction, final resolution, survivor rebuild and shutdown so a long quiet
phase no longer looks like a dead process. The offset record carries parsed
chain depth and hit count through compaction; final resolution no longer
re-parses every unresolved rule or re-looks up its count. The integrated
minimizer can use up to 12 workers, still clamped to detected CPU capacity.
These changes need a new hardware run to quantify their speedup; the 8:21
figure above is the pre-change baseline, not a 2.8.0 post-change measurement.

The GA ran 400 generations at population 800 and a 25% BASE-word sample
(about 19,966 of 79,866 words per generation). It completed in 5:37 at about
1.2 generations/s and reported 33.3 M combinations/s on the progress metric.
That is 1.67× the stated 20 M/s prior baseline, not a fourfold increase. Its
GPU profile recorded 7.271 seconds of kernel time, 1.737 seconds of D2H and
11.292 seconds of synchronization wait across 825 calls. The sync figure
partly overlaps device work. The small device-kernel share relative to the
337-second wall time identifies CPU-side bitmap/fitness processing and
breeding as the primary optimization targets rather than the GA kernel alone.

Version 2.8.0 replaces dense population-vocabulary matrix multiplication for
fitness sharing with exact sparse inverted postings, precomputes byte-cost
prefix tables for GA random-chain sampling, and emits wall timings for
population evaluation, decode/registry, marginal fitness, fitness sharing and
breeding when profiling is enabled. These optimizations preserve the existing
Jaccard sharing and fitness calculation; their post-change speedup has not yet
been measured on the RTX 3060 Ti.

The post-profile code changes have not been benchmarked on the user's physical
RTX 3060 Ti yet. The numbers above describe the uploaded profile, not a claim
that version 2.8.0 has already improved those measurements further. Neither the
profile summary nor the 2026-12-02 `engine.log` provides parent-process or
worker-process peak RSS; neither can be used as a measured maximum-RAM figure.

## Additional RULEST engine run — 2026-12-02 (`engine.log`)

This section records the separate end-to-end run supplied in `engine.log`.
The timestamps in that log are **2026-12-02 08:24:06–08:36:50**. The wrapper
reports **764.1 s (12:44.1)** from process start to exit, while RULEST's own
completion line reports **741.7 s (12:21.7)**. The 22.4 s difference is not
attributed to a specific phase in the log and should not be assigned to any
stage without a more detailed profile.

This is an observed production run, not a controlled benchmark. Its dataset,
seed configuration and run date differ from the 2026-12-06 RTX 3060 Ti profile
above; the numbers below must not be used to calculate a before/after speedup
against that report.

### Workload and memory reported by the run

| Item | Logged value |
|---|---:|
| GPU | NVIDIA GeForce RTX 3060 Ti; 38 compute units; approximately 4.2 GiB reported VRAM |
| BASE | 79,866 words |
| TARGET | 14,344,155 words |
| BASE shared-memory reservation | 1.3 MiB (data 0.6 MiB + offsets 0.6 MiB) |
| TARGET shared-memory reservation | 242.9 MiB (data 133.4 MiB + offsets 109.4 MiB) |
| Bloom configuration messages | 128 MiB: 5.203% fill, 0.000733% FPR; later 256 MiB: 2.636% fill, 0.000048% FPR |

The shared-memory figures are the input buffers explicitly reported by the
loader. They are **not** process RSS, peak resident memory or a measurement of
the minimizer's private allocations. The log contains no peak-RAM or per-worker
RSS measurement, so it cannot establish the run's maximum host-memory use.
The two Bloom messages are separate initialization reports; do not add them
together as if they were one measured allocation. The log also prints CELF GPU
workspace sizing diagnostics (`batch=256`, `seen-scratch=438MB` at a reported
VRAM estimate of about 2.0 GiB, and later `batch=512`, `seen-scratch=876MB` at
about 4.2 GiB). These are workspace sizing messages, not a measurement of
process RSS or proof that the full scratch values were simultaneously resident.

The run enabled Stage 1, Stage S and Stage 2 (depths 2–8), while Stage 0 and
Stage 3 were disabled. Top-N complementary seed generation was enabled and
selection mode was `frequency`, not CELF/greedy. The `--target-hours 0.5`
setting is not a 30-minute cap on the complete job: the startup summary
explicitly marks Stage S as excluded from the search time budget, and the
overall process also includes minimization and output generation.

The visible numeric Stage-S progress bar itself ran for about 3:59; the full
Stage-S section also includes approximately 15 seconds of seed injection and
preparation. Similarly, the Stage-2 progress bar ran about 5:25, while its
section spans approximately 5:28 from heading to completion. The table records
the timed progress bars, not a profiler-attributed stage-wall-clock split.

### Stage timings and throughput

| Phase | Observed duration / rate | Logged result |
|---|---:|---|
| Top-N seed generation | about 34–36 s | Analysed 12,720,136 target passwords; generated 120,051 candidates; kept 100,017 new seeds (17 atomic + 100,000 chains) |
| Stage 1 single-rule sweep | under 1 s in the visible progress output; 1.3 G combinations/s reported | 79,866 BASE words × 12,904 atomic rules; 3,534 unique rules passed the Bloom filter |
| Stage S numeric seed pass | about 3:59; terminal progress rate 487.8 M combinations/s | 1,465,374 chains across eight depth levels (d2–d9); 627,226 unique seed chains passed the Bloom filter |
| Stage 2 rule-chain search | about 5:25; terminal progress rate 174.2 M combinations/s | Depths d2–d8; final progress line reports 432,007 rules and 27,000,000 hits |
| Functional minimization | about 1:21 | 1,029,737 candidates; 50 probes in seven progressive passes; 8 workers; in-memory offset-indexed rule corpus |
| Final rule write + eight budget files | about 23 s | 792,940-rule output plus budgets 64, 250, 5,000, 25,000, 50,000, 150,000, 250,000 and 500,000 |

The stage rates above are the rates printed by each progress reporter, not an
independent benchmark of total end-to-end throughput. Stage 1's displayed
throughput is especially short-lived because the sweep completed within the
same timestamp second in the log.

### Minimizer result from this run

The minimizer reported:

| Metric | Value |
|---|---:|
| Candidates | 1,029,737 |
| Probe words | 50 |
| Progressive pass layout | 8 + 8 + 8 + 8 + 8 + 8 + 2 probes |
| Workers | 8 |
| Indexing | In-memory offset-indexed rule corpus |
| Rules kept | 792,940 |
| Rules removed | 236,797 (23.0%) |
| Wall time from minimizer start to `[MINIMIZE] Done` | about 81 s |

This log is direct evidence that this run used the in-memory offset-indexing
path and completed the minimizer in roughly 1 minute 21 seconds. It does not
show how much of that time was spent in each internal minimizer sub-phase, nor
does it report a peak-RAM value. The command line also lacks RULEST's `--profile` flag, so there is no unified
`[PROFILE]` stage table or OpenCL event breakdown for this run. The current
integrated minimizer source additionally emits a `[MINIMIZE] Phase timings:`
line for setup, pool startup, initial/refinement signatures, sort/compact,
final resolution, survivor rebuild and pool cleanup independently of the
global `--profile` switch. That line is absent from this `engine.log` too, so
this file cannot attribute the 81-second minimizer interval to those sub-phases;
the log appears to come from a build that predates that sub-phase report or to
have omitted it. No per-subphase timings can be reconstructed from the visible
progress bars alone; the separate Concentrator implementation is documented
outside the Rule Minimizer section.

There is a one-rule accounting discrepancy in the log: the minimizer's own
summary reports **236,797 removed** (which equals 1,029,737 − 792,940), while
the final top-level summary reports **236,796 removed**. The kept count and
minimizer-local arithmetic agree; downstream metrics should use the candidate
and kept counts or reconcile this counter discrepancy before treating the
removed count as authoritative.

The run ended with exit code 0. Since the earlier 2026-12-06 profile uses a
different workload and reports a different minimizer candidate count, these
81 seconds should be retained as a separate run observation, not presented as
a measured speedup over the 8:21 profile figure.

## Reading performance numbers

- A progress percentage describes the stage whose total is known; it is not
  necessarily the percentage of the complete multi-stage job.
- GPU event time is device execution time. Host enqueue and synchronization
  measurements can overlap with device work and should not be added as if all
  categories were independent.
- Compare runs only when input files, parameters, device, driver and runtime are
  equivalent. The CELF-specific measurement caveats live in
  [`CELF_RANKER.md`](CELF_RANKER.md) and [`RULEST_CELF.md`](RULEST_CELF.md).
