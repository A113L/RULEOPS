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
Stage 2, integrated minimization and CELF selection. The GPU event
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

## Stage-0 GPU-native profiling and throughput tuning

Stage 0 has a separate profiler because the main `--profile` table only reports
stage-level wall time. Use the same BASE/TARGET inputs and Token-Strip settings
for each comparison, and record the selected device, driver and local size.

```bash
# Automatic timestamped JSON report in reports/
python programs/cli/run_rulest.py BASE.txt TARGET.txt \
  --token-strip-backend gpu --token-strip-gpu-batch 32768 \
  --token-strip-local-size 32 --stage0-profile

# Or choose an explicit report path
python programs/cli/run_rulest.py BASE.txt TARGET.txt \
  --token-strip-backend gpu --token-strip-gpu-batch 32768 \
  --token-strip-local-size 64 --stage0-profile-path reports/s0-local64.json
```

`--stage0-profile` writes `reports/stage0-profile-YYYYMMDD-HHMMSS.json`;
`--stage0-profile-path PATH` enables the same collection and writes exactly to
`PATH`. The report schema is `ruleops.stage0-profile.v1`. It records:

- device/vendor/driver/OpenCL versions, compute units and work-group limits;
- context, queue, kernel-program compilation and BASE upload initialization time;
- requested/effective local size, preferred work-group multiple and retained
  device batch-buffer bytes;
- each batch's word/offset H2D transfers, buffer allocation/reuse, enqueue and
  host preparation, kernel event time, control-buffer synchronization, output
  readback, CPU reference validation/consumption and fallback processing;
- GPU candidate verification rejects/accepts, exact rule-chain dedup hits and
  probes, raw fallback count, output overflow count, dedup arena use/capacity,
  and whether device deduplication was disabled for the remainder of the run;
- totals, effective TARGET words/s and records/s, plus p50/p95 distributions
  for kernel, H2D, D2H, CPU consume, host preparation and submit wall time;
- a `host_record_profile` section that separates record decode, TARGET lookup,
  Hashcat-rule validation, Python `py_apply_chain` parity checks and final
  dedup/emit time, with valid/duplicate/rejected/mismatch counters and separate
  CPU fallback rule counts. After GPU verification/dedup, `gpu_records_seen`
  counts compact records received by the host; the per-batch `gpu_candidates_seen`
  counter counts pre-verification candidates. Fine-grained counters and their
  device atomics are enabled only when Stage-0 profiling is requested.

The Stage-0 GPU path overlaps one submitted batch with CPU consumption of the
previous batch. GPU performs byte-exact candidate replay and global chain
byte-equality dedup in VRAM; Python retains a final interpreter parity check on
the compact unique stream. The device dedup arena is bounded to 144 MiB by
default and falls back losslessly to the host set if exhausted. Consequently,
phase totals can overlap and must not be summed to reconstruct total wall time.
OpenCL event durations are device-side;
`*_wall_ms` fields are host wall-clock measurements. A large `kernel_ms`
relative to H2D/D2H points toward kernel work or occupancy; high CPU consume
time points toward record validation/deduplication; high H2D or D2H indicates
transfer pressure; large `buffer_alloc_ms` on early batches followed by many
reuses is expected. Compare `local_size` values 16, 32, 64 and 128 with the
same batch size and exact same inputs. Do not infer a speedup from source-level
changes alone: run the measurements on the target GPU.

The OpenCL event profile introduces some measurement overhead. For a separate
throughput-only baseline, rerun without `--stage0-profile` after selecting the
best local size.

## Top-N multiprocessing and progress

Top-N affix analysis uses bounded multiprocessing tasks by default when the
input is large enough. `--topn-workers 0` selects CPUs available through
process affinity and cgroup quotas; `--topn-workers 1` forces the serial path;
a positive value selects an explicit process count. Workers scan shared/inherited
wordlist ranges where possible and return compact affix counters, not per-word
results. Tasks are split into several chunks per worker so progress advances as
completed chunks are merged by the parent process.

The Top-N progress bar does not start a background heartbeat thread before
creating its worker pool; the parent process refreshes the same bar as worker
chunks complete. This avoids forking a multithreaded parent and prevents a
second spinner from repainting over the real progress display. The bar has two
labelled phases: 0–30% is the exact affix scan
(the numerator is completed TARGET words reported by worker tasks), and 30–99%
is seed-family generation (the bar advances from attempted candidates and
shows attempts and unique accepted seeds). The last 100% is emitted only after
generation completes. Thus the first phase does not remain at 0% until the full
45-million-word scan finishes: each completed chunk advances the exact scan
count. The two phase percentages are a user-facing stage estimate, not one
mathematically exact denominator for heterogeneous tasks.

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
numeric chains, Stage 2 and CELF exact-verification batches. Residency is attempted only
when every allocation fits the device's maximum allocation and the combined
BASE arrays fit a conservative fraction of the estimated VRAM budget. When
that check fails or an allocation is rejected, the existing bounded word-slice
upload path remains in use. Progress output reports `base=VRAM` or
`base=stream` so the active path is visible.

RULEST and Rule Ranker use a global planning ceiling of **98% of reported device
VRAM**, retaining 2% nominal headroom for the OpenCL driver, display workload and other
GPU processes. This is based on total reported capacity, not live free VRAM: OpenCL's
portable device-info API does not universally expose currently available VRAM. The
98% value is a sizing budget, not a claim that this amount is currently free. Large allocations remain subject to per-allocation
limits and allocation-failure fallbacks; RULEST retains bounded word-slice
uploads, while Rule Ranker falls back to host-resident wordlist chunks.

For meaningful performance comparisons, run the same BASE/TARGET inputs and
settings before and after the change with `--profile`. Compare per-stage wall
time, the Stage-1/Stage-S/Stage-2 combination rates, GPU event timings and
transfer/synchronization overhead. A GPU is required to establish the actual
gain; source-level changes and CPU-only regression tests do not establish a
specific speedup for a particular device.

## Separate Concentrator processing path

Concentrator has its own large-ruleset functional-deduplication implementation.
It is separate from both the integrated RULEST pipeline minimizer and the
standalone Rule Minimizer CLI. Its implementation and progress reporting are
documented in [Concentrator deduplication](CONCENTRATOR_DEDUPLICATION.md).
Do not apply its storage or progress behavior to the Rule Minimizer timings
reported on this page.


The former end-to-end profile snapshot has been retired because its pipeline configuration no longer matches the supported RULEST stages. Capture a fresh `--profile` run on the target workload before making performance comparisons.

## Reading performance numbers

- A progress percentage describes the stage whose total is known; it is not
  necessarily the percentage of the complete multi-stage job.
- GPU event time is device execution time. Host enqueue and synchronization
  measurements can overlap with device work and should not be added as if all
  categories were independent.
- Compare runs only when input files, parameters, device, driver and runtime are
  equivalent. The CELF-specific measurement caveats live in
  [`CELF_RANKER.md`](CELF_RANKER.md) and [`RULEST_CELF.md`](RULEST_CELF.md).
