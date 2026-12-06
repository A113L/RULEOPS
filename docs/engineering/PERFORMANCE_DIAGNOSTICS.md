# Performance diagnostics and progress reporting

> [← Documentation index](../README.md)


This page records implementation details that are useful when interpreting
progress output. It is not a benchmark report and does not claim a universal
speedup.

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

## SQLite minimization progress

The minimizer's candidate-evaluation phases have known work counts and retain
percentage progress bars. Inter-pass SQLite statements do not expose a reliable
final work total, even though SQLite's progress handler reports virtual-machine
(VM) instruction activity.

The UI therefore creates an activity indicator lazily, on the first SQLite
progress callback, and reports accumulated VM operations and elapsed time. It
does not display an empty `/?` bar, invent a percentage, or leave a misleading
`0/?` line for very short statements that finish before the first callback.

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
that version 2.8.0 has already improved those measurements further.

## Reading performance numbers

- A progress percentage describes the stage whose total is known; it is not
  necessarily the percentage of the complete multi-stage job.
- GPU event time is device execution time. Host enqueue and synchronization
  measurements can overlap with device work and should not be added as if all
  categories were independent.
- Compare runs only when input files, parameters, device, driver and runtime are
  equivalent. The CELF-specific measurement caveats live in
  [`CELF_RANKER.md`](CELF_RANKER.md) and [`RULEST_CELF.md`](RULEST_CELF.md).
