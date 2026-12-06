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

## Current post-acceleration RULEST profile — 2026-12-05 (`engine(1).log`)

This is the current reference run for performance diagnostics. It is the
user-supplied execution-profile log dated **2026-12-05 22:31:59–23:02:18** and
was launched with `--profile`. It supersedes the older pre-acceleration
observations as the current performance reference. Do not copy the older
`engine.log` timings into current benchmark tables.

### Workload and configuration

| Item | Observed value |
|---|---:|
| GPU | NVIDIA GeForce RTX 3060 Ti; 38 compute units; approximately 4.2 GB reported VRAM |
| BASE | 79,866 words |
| TARGET | 14,344,373 words |
| External seed file | 50,000 lines scanned; 49,813 accepted; 1 invalid; 186 over depth |
| Top-N source | 12,720,136 target passwords analysed; up to 150,000 seeds configured |
| Token-Strip | enabled; 12 workers; exact Python-set membership using the POSIX fork/COW path |
| Stage S | enabled; families A–Q plus A-string insertion; curated A-string candidate cap 196,810 |
| Stage 1 | enabled; single-rule GPU sweep |
| Stage 2 | enabled; chain search at depths 2–8 |
| Stage 3 | enabled; GA population 800, 400 generations, 15% elite |
| Selection | greedy CELF over the real TARGET; unbounded saturation budget; `cost_alpha=0` |
| Minimization | enabled; 50 probes; progressive groups of `8+8+8+8+8+8+2`; 12 workers |
| Output | expanded rules; eight budget cuts from 64 through 250,000 rules |

`--topn-profile reports/pcfg.rockyou.json` and
`--select-cost-profile reports/pcfg.rockyou.json` provide corpus-composition
metadata. They are distinct from `--profile`, which enables execution timing.
The run marks Stage 0 and Stage S as excluded from the `--target-hours 0.5`
search budget; their wall time is nevertheless part of the end-to-end runtime.

### End-to-end wall-clock profile

The unified profiler reports **30:00 (1,800.8 s)** of engine wall time. The
outer WEB wrapper reports **1,819.1 s (30:19.1)** to process exit; that includes
about 18.3 s outside the engine's tracked total. The following table is the
profiler's own stage breakdown. Rounded display times and shares are preserved
from the log; exact durations are included where the stage also emitted them.

| Stage / phase | Wall time | Share | Logged throughput / note |
|---|---:|---:|---|
| Selection (CELF greedy) | 12:07 (727.82 s) | 40.4% | 1,775.5 candidates/s |
| Stage 3 — Genetic Algorithm | 5:43 (343.69 s) | 19.1% | 1.2 generations/s; 400 generations |
| Stage 0 — Token-Strip | 3:41 (221.17 s) | 12.3% | 64,857.9 target words/s |
| Stage S — Seed Extraction | 3:07 (187.29 s) | 10.4% | 11,917.2 rules/chains/s |
| Stage 2 — Rule Chain Search | 2:07 (127.15 s) | 7.1% | 3,757.3 chains/s |
| Minimization (dedup) | 1:05 (65.04 s) | 3.6% | 24,792.6 rules/s |
| Bloom filter build | 0:04 (4.62 s) | 0.3% | 3,105,953 words/s |
| Stage 1 — Single Rule Search | under 1 s (0.31 s) | 0.0% | 3.328 G combinations/s |
| Untracked / overhead | 2:03 | 6.9% | Not attributed to a named stage |
| **Total** | **30:00 (1,800.8 s)** | **100.0%** | |

The priority order is now clear: CELF selection is the largest cost by a wide
margin, followed by GA, Stage 0 and Stage S. The integrated minimizer is 3.6%
of this run, so further minimizer-only speedups have a limited effect on total
runtime unless the workload or the user's RAM constraints differ materially.

### Search stages and output

- **Stage 0:** scanned 14,344,373 TARGET words against 79,866 BASE words with
  12 workers. It extracted 605,988 rules. The log identifies exact Python-set
  membership and the POSIX fork/COW fast path.
- **Top-N:** analysed 12,720,136 target passwords and retained 83,191 new seeds
  from 120,051 generated candidates (36,641 Stage-0 duplicates and 219 other
  duplicates skipped).
- **Stage 1:** scanned 1,042,091,568 BASE×atomic-rule combinations in 0.31 s;
  6,789 unique rules passed the Bloom filter.
- **Stage S A-string pass:** selected 5,775 payloads and evaluated the curated
  196,810 valid positional rules over 15,718,427,460 combinations in about
  four seconds. 27,817 unique A-string rules passed the Bloom filter.
- **Stage S numeric/pattern pass:** generated 2,034,975 chains across eight
  depth levels (d2–d9). The complete Stage-S wall interval was 187.29 s.
- **Stage 2:** searched rule chains at depths d2–d8; the complete stage took
  127.15 s.
- **Stage 3:** ran 400 generations with population 800 and 15% elite. It
  completed in 343.69 s and reported 48,343 unique chains passing Bloom, with
  47,857 net new rules in the stage summary.
- **Post-minimization output:** the minimizer retained 1,291,098 rules. Greedy
  CELF selected 589,193 rules and recovered exactly 7,544,296 of 14,344,373
  TARGET words (**52.59%**). The A-string selection line reports 3,990 rules
  selected from 136,709 Hashcat-valid Bloom-positive A-containing candidates.

The output budget sweep reported recovery of 5.85% at 64 rules, 11.07% at 250,
28.52% at 5,000, 33.42% at 10,000, 39.64% at 25,000, 43.81% at 50,000,
48.65% at 150,000 and 50.21% at 250,000.

### CELF selection — dominant current bottleneck

The CELF stage took **727.82 s (12:07.82)**, 40.4% of total engine wall time.
Its prepared candidate pool contained 1,292,286 entries and the greedy pass
selected 589,193 rules. The log exposes several useful, non-additive views of
this stage:

| CELF profile field | Observed value |
|---|---:|
| Target hash-table host build / arrays | 11.550 s |
| Target hash-table GPU allocation + upload | 1.500 s |
| Candidate-pool sequential / host preparation | 29.648 s |
| Candidate-pool GPU allocation + upload | 0.733 s |
| CPU-profile wall | 550.297 s |
| └ heap build | 18.012 s |
| └ heap push/pop | 13.006 s (2,077,581 pushes / 3,257,243 pops) |
| └ score callback wall | 351.260 s |
| └ winner commit | 36.958 s |
| └ controller / progress / other | 131.062 s |
| OpenCL score-profile wall | 385.918 s |
| └ host allocation | 1.919 s |
| └ host enqueue | 108.601 s |
| └ GPU kernel time | 252.032 s |
| └ H2D / fills / readback | 0.729 s / 12.978 s / 0.920 s |
| └ synchronization wait | 256.416 s |
| Winner bitmap fetches | 589,193 calls; 28.8 MiB; 71.783 s |
| GPU winner compaction | 589,193 calls; 28.8 MiB; 72.137 s |
| Snapshot activity | 674,725 snapshots; 1,153,768.8 MiB cumulative; 16.867 s |
| Seen-bitmap clears | 670,830 calls; 3,063,702.8 MiB cumulative; 9.225 s GPU time |
| Total OpenCL kernel launches | 1,935,304 (756,918 score, 589,193 compaction, 589,193 clear) |

The CPU-profile wall, OpenCL-profile wall and stage wall are separate
instrumentation views with overlapping work; **do not sum them**. In the GPU
profile, synchronization wait overlaps queued GPU execution and is not an
additional disjoint cost on top of kernel time. Snapshot and bitmap byte counts
are cumulative activity across many operations, not simultaneously resident
RAM or a peak-memory measurement.

The CELF path builds its TARGET hash table from the shared-memory wordlist via
`source=shared-memory offsets (zero-copy host view)`. The log reports
125,572,921 target bytes, a 54.7 MiB lengths array and a 54.7 MiB target-slot
map, with no Python string materialization and 0.15 s of preparation time.
The GPU base word list is resident once (1.2 MiB) and reused during CELF
rescoring. These details are stronger evidence about the active data path than
a general assumption that every TARGET word is decoded into a Python string.

**Optimization implication:** CELF is the first target for further end-to-end
work. The largest visible areas are score-callback work, kernel execution and
synchronization, winner bitmap fetch/compaction, and the controller/progress
portion. Any tuning should preserve exact marginal-coverage results and be
re-profiled on the same corpus and GPU.

### Stage 3 — GA profile

The GA evolution wall time was **343.69 s**. Its internal phase totals were:

| GA phase | Wall time |
|---|---:|
| Population evaluation | 53.23 s |
| Decode and registry | 13.12 s |
| Marginal and fitness | 56.17 s |
| Fitness sharing | 32.67 s |
| Breeding | 184.27 s |
| **Measured evolution wall** | **343.68 s** |

Breeding accounts for about 53.6% of the measured GA evolution wall. The
separate OpenCL profile reports 778 GPU calls, 7.200 s of GPU kernel time,
1.734 s D2H and 7.059 s synchronization wait; host allocation and enqueue were
0.812 s and 0.678 s. The small kernel time relative to the 343.69 s stage wall
means the GA's next optimization targets are primarily CPU-side evolution
work—especially breeding, fitness and registry processing—not just the GPU
kernel. Synchronization wait overlaps GPU activity and should not be added to
kernel time.

### Integrated minimizer — current post-acceleration measurement

The integrated minimizer processed **1,612,586** candidates with **50 probes**
in seven progressive passes (`8+8+8+8+8+8+2`) and **12 workers**. The log
explicitly says `Indexing: in-memory offsets (no temporary database)`. It
retained **1,291,098** rules and removed **321,488 (19.9%)** according to the
minimizer's own result block.

| Minimizer phase | Wall time |
|---|---:|
| Setup | 1.76 s |
| Worker-pool startup | 0.56 s |
| Initial signatures | 21.37 s |
| Refinement signatures | 30.94 s |
| Sort / compact | 5.58 s |
| Final collision resolution | 2.58 s |
| Survivor rebuild | 1.40 s |
| Worker cleanup | 0.20 s |
| **Internal phase total** | **64.40 s** |
| **Integrated stage wall** | **65.04 s** |

The profiler reports **24,792.6 rules/s** and a **3.6%** share of the complete
run. The internal phase sum is 64.40 s; the enclosing stage reports 65.04 s.
This log therefore confirms that minimization is no longer the dominant
end-to-end bottleneck for this workload.

The earlier 2026-12-02 `engine.log` is a **pre-acceleration historical
observation**: 1,029,737 candidates, 8 workers and about 81 s (roughly
12.7k candidates/s). The current profile processes 56.6% more candidates in
65.04 s and reports 24.8k rules/s—approximately 1.95× the earlier observed
throughput. This is useful context for the acceleration, but it is **not a
controlled A/B benchmark**: worker count and candidate corpus differ, and the
older run had a different stage configuration. Do not present the ratio as a
general speedup guarantee.

The final top-level summary reports 321,487 removed, one fewer than the
minimizer-local result of 321,488. The minimizer-local arithmetic is consistent
(1,612,586 − 1,291,098 = 321,488); retain this one-rule reporting discrepancy
in any downstream accounting.

### Host-memory and device-memory observations

| Allocation / structure | Logged size | Interpretation |
|---|---:|---|
| BASE shared loader data | 0.6 MiB | Host shared-memory data segment |
| BASE offsets | 0.6 MiB | Host shared-memory offset segment |
| BASE membership | 1.0 MiB | Loader-reported membership structure |
| BASE shared reservation total | 2.3 MiB | Loader-reported total |
| TARGET shared data | 133.4 MiB | Host shared-memory data segment |
| TARGET offsets | 109.4 MiB | Host shared-memory offset segment |
| TARGET shared reservation total | 242.9 MiB | Loader-reported total |
| BASE + TARGET loader reservation | about 245.2 MiB | Not total process memory |
| CELF target lengths array | 54.7 MiB | Host array |
| CELF target-slot map | 54.7 MiB | Host-side map reported by CELF setup |
| CELF GPU workspace sizing | batch 512; seen-scratch about 876 MB | GPU workspace sizing diagnostic, not host RSS |
| Bloom filter | 128 MiB at an earlier setup point; 256 MiB at later GPU setup | Separate log messages; do not add as one confirmed simultaneous allocation |

The minimizer uses an in-memory offset index and 12 signature workers. CELF
reports a zero-copy host view over shared TARGET bytes and explicitly says
`no Python string materialization` for target hash-map preparation. These are
implementation-path observations, not process-memory samples.

The log does **not** contain peak parent RSS, aggregate worker RSS, Python heap
usage, allocator high-water marks or OS page-cache measurements. Consequently
it cannot establish a peak host-RAM figure or a measured RAM reduction. The
245.2 MiB loader reservation is only the shared BASE/TARGET input reservation;
it excludes rule buffers, signature records, private worker objects, CELF
arrays and other process allocations.

### Historical pre-acceleration run — 2026-12-02 (`engine.log`)

The earlier `engine.log` is retained only as historical context. It used a
different configuration: Stage 0 and Stage 3 were disabled, selection mode
was `frequency` rather than greedy CELF, and the run did not pass `--profile`.
The wrapper reported 764.1 s (12:44.1); the engine reported 741.7 s
(12:21.7). Its minimizer processed 1,029,737 candidates with 8 workers and
50 probes in about 81 s, retaining 792,940 rules. Its BASE/TARGET loader
reservation was about 244.2 MiB. Since both the workload and implementation
state differ, these figures are **not the current performance baseline** and
must not be mixed into the 2026-12-05 wall-clock table.

## Reading performance numbers

- A progress percentage describes the stage whose total is known; it is not
  necessarily the percentage of the complete multi-stage job.
- GPU event time is device execution time. Host enqueue and synchronization
  measurements can overlap with device work and should not be added as if all
  categories were independent.
- Compare runs only when input files, parameters, device, driver and runtime are
  equivalent. The CELF-specific measurement caveats live in
  [`CELF_RANKER.md`](CELF_RANKER.md) and [`RULEST_CELF.md`](RULEST_CELF.md).
