# RULEST pipeline benchmark — 2026-12-07

> [← Documentation index](../README.md) · [Performance diagnostics](PERFORMANCE_DIAGNOSTICS.md)

## Run summary

This report records one RULEST end-to-end run captured in `engine.log` on
2026-12-07. The measurements belong to this exact workload, configuration,
GPU and software environment; they are not general performance guarantees.
The BASE and TARGET wordlists are not included in this repository snapshot, so
the run cannot be reproduced from this report alone.

| Metric | Result |
|---|---:|
| Total engine runtime | **1,468.5 s (24 min 28.5 s)** |
| TARGET words | 12,914,187 |
| BASE words | 79,866 |
| Exact TARGET recovery after CELF selection | **9,510,924 / 12,914,187 (73.65%)** |
| Final selected rules | **268,392** |
| Pre-selection minimized candidate set | 1,293,865 rules kept |

## Hardware and workload

| Component | Recorded configuration |
|---|---|
| CPU | AMD Ryzen 5 3600 — **6 physical cores / 12 threads** |
| Token-Strip workers | 12 |
| GPU | NVIDIA GeForce RTX 3060 Ti |
| GPU compute units | 38 |
| GPU memory budget reported by the run | approximately 4.2 GB |
| OpenCL work-group size | 512 |
| GPU estimated throughput setting | 120 M/s |

The Ryzen 5 3600 is a 6-core / 12-thread processor, not a 12-physical-core
processor. The log records 12 Token-Strip workers; that worker count should not
be interpreted as a physical-core count.

| Input / memory item | Result |
|---|---:|
| BASE shared-memory footprint | 2.3 MiB |
| TARGET shared-memory footprint | 212.9 MiB |
| TARGET data array | 114.3 MiB |
| TARGET offset array | 98.5 MiB |
| Bloom filter used by the GPU path | 256 MiB |
| Bloom filter fill | 2.377% |
| Estimated Bloom false-positive rate | 0.000032% |

## End-to-end stage timings

The percentages use the 1,468.5-second engine runtime as the denominator.
`Untracked / overhead` is the remainder outside the individually reported
stage timers.

| Stage | Wall time | Share | Reported throughput / count |
|---|---:|---:|---|
| CELF selection | 515.21 s (8:35.21) | 35.1% | 2,523.3 candidates/s; 1,300,052 candidates |
| Stage 2 chain search | 311.36 s (5:11.36) | 21.2% | 7,712.0 chains/s in the stage profile |
| Stage 0 Token-Strip | 222.94 s (3:42.94) | 15.2% | 57,925.8 TARGET words/s; 400,817 rules extracted |
| Stage S seed extraction | 182.97 s (3:02.97) | 12.5% | 11,217.2 rules/chains/s in the stage profile |
| Candidate minimization | 65.11 s (1:05.11) | 4.4% | 24,570.1 rules/s; 1,599,817 raw candidates |
| Bloom build | approximately 4 s | 0.3% | — |
| Stage 1 single-rule GPU pass | 0.37 s | less than 0.1% | 2.703 billion combinations/s |
| Untracked / overhead | approximately 166.5 s (2:46.5) | 11.3% | — |
| **Total** | **1,468.5 s (24:28.5)** | **100%** | |

The stage-profile rates use different units. In particular, combinations/s,
chains/s, rules/s and TARGET words/s describe different operations and must
not be compared as if they were the same throughput measure.

## Stage 0 — Token-Strip extraction

The pass processed 12,914,187 TARGET words against a BASE set of 79,866 words
with 12 workers. The recorded settings were `min-stem=4`, `prefix=8`,
`suffix=8`, and `leet-amb=3`. The work was split into 25,224 ranges, with up to
512 words per range.

It extracted **400,817 rules**:

| Rule depth | Extracted rules |
|---:|---:|
| d1 | 1,050 |
| d2 | 30,565 |
| d3 | 31,528 |
| d4 | 89,239 |
| d5 | 89,425 |
| d6 | 94,213 |
| d7 | 40,231 |
| d8 | 24,566 |
| **Total** | **400,817** |

The extraction-mode counts were: letter 267,052; reverse 60,462; digit-boundary
41,702; insert 24,314; toggle 7,285; duplicate 1; and fold 1. The pass completed
in 222.94 seconds, or approximately 57.9K TARGET words/s.

## Stage 1 — Single-rule GPU pass

The pass evaluated 79,866 BASE words against 12,596 atomic rules (including
five seed rules), for **1,005,992,136 combinations**. It completed in 0.37
seconds, with 6,397 unique rules passing the Bloom check.

| GPU metric | Result |
|---|---:|
| GPU calls | 126 |
| Kernel time | 0.109 s |
| Host allocation | 0.008 s |
| Host enqueue | 0.016 s |
| Average kernel time per call | 0.86 ms |
| Derived combination rate | approximately 2.70 billion/s |

The combination rate is the total tested combinations divided by the recorded
stage duration; it is not a separately measured peak kernel rate.

## Stage S — Seed extraction

Stage S completed in 182.97 seconds and combined the A-string subpass with
numeric and pattern seed generation.

### A-string subpass

- 5,775 top payloads expanded to 196,810 Hashcat-valid positional rules.
- 15,718,427,460 BASE/rule combinations were scanned in approximately four
  seconds, corresponding to roughly **3.93 billion combinations/s**.
- 23,450 unique A-string rules passed the Bloom filter.
- A further 7,224 curated A-string atoms were sampled from the positional
  inventory for Stage 2.

### Numeric and pattern seed pass

The generator produced 1,855,461 chains across eight depth levels (d2–d9).
The GPU seed pass ran 1,763 batches and reported 1,037,132 unique seed chains
passing the Bloom filter.

| GPU seed-pass metric | Result |
|---|---:|
| GPU calls / batches | 1,763 |
| Kernel time | 77.594 s |
| Synchronization wait | 76.998 s |
| Average kernel time per call | 44.01 ms |

The Stage 2 seed-chain provenance summary contained 516,754 unique chains:

| Source | Unique chains |
|---|---:|
| Stage 0 | 390,082 |
| Top-N | 89,288 |
| Custom / seed-file | 37,384 |
| **Total** | **516,754** |

The 1,037,132 Bloom-positive seed-pass count and the 516,754 unique
provenance-count are separate log counters from different parts of the seed
workflow; they are not interchangeable totals.

## Stage 2 — Chain search

Stage 2 completed in 311.36 seconds. Its candidate depths and counts were:

| Chain depth | Candidates |
|---:|---:|
| d2 | 698,891 |
| d3 | 465,927 |
| d4 | 349,445 |
| d5 | 279,556 |
| d6 | 232,963 |
| d7 | 199,683 |
| d8 | 174,722 |

The pass used an atomic pool of 43,270 entries, including 30,674 A-string
atoms. It made 2,813 GPU calls; 1,054,710 unique chain rules passed the Bloom
filter, of which 530,693 contained A-string operations.

| GPU metric | Result |
|---|---:|
| GPU calls | 2,813 |
| Kernel time | 112.8 s |
| Host enqueue | 1.418 s |
| Synchronization wait | 111.833 s |
| Average kernel time per call | 40.1 ms |
| Stage-profile throughput | 7,712.0 chains/s |
| Progress-reporter combination rate | approximately 1.4 billion combinations/s |

The chains/s and combinations/s figures describe different work units. The
synchronization figure is host wait time and overlaps queued GPU execution; it
must not be added to kernel time as an independent duration.

## Minimization and candidate pool

The minimizer evaluated 1,599,817 raw candidates against 50 probe words. It
kept 1,293,865 rules, removing approximately 19.1% of the input, in 65.11
seconds (24,570.1 rules/s). The A-string subset decreased from 530,693 raw
candidates to 512,518 after functional minimization.

The merged CELF candidate pool contained **1,300,052 candidates**. The merge
reported 6,187 externally added candidates and 31,270 candidates that were
already present in extraction.

> **Log consistency note:** the minimizer summary reports 305,952 removed
> candidates, while the final footer reports 305,951. The retained count and
> raw input count are recorded as displayed; the one-rule discrepancy is
> preserved here rather than silently reconciled.

## CELF selection and GPU/CPU profile

CELF selected **268,392 rules** from the 1,300,052-candidate pool. The stage
profile reported 2,523.3 candidates/s. The selection made 411,095 score calls
(135,117 batched and 275,978 singleton) and 947,879 GPU kernel launches across
score, winner-compaction and clear operations.

### GPU accounting

| GPU profile field | Time / amount |
|---|---:|
| GPU profile wall | 257.872 s |
| Kernel time | 184.440 s |
| Host enqueue | 59.518 s |
| Host allocation | 1.097 s |
| H2D transfer | 0.393 s |
| Fill operations | 6.447 s |
| Readback | 0.497 s |
| Synchronization wait | 186.469 s |
| Winner bitmap fetched | 36.3 MiB |

### CPU accounting

| CPU profile field | Time |
|---|---:|
| CPU profile wall | 333.419 s |
| Heap build | 18.364 s |
| Heap push/pop | 10.549 s |
| Score callback wall | 217.875 s |
| Winner commit | 21.449 s |
| Controller / progress / other | 65.182 s |

The CPU and GPU profile sections are separate accounting views. Their wall
figures and sub-counters can overlap and should not be summed to reconstruct
the end-to-end CELF wall time. GPU synchronization wait can also overlap kernel
execution.

## Recovery by selected rules

The exact recovery reported by CELF was 9,510,924 of 12,914,187 TARGET words,
or **73.65%**, using the final 268,392-rule selection.

| Selected rules | TARGET recovery |
|---:|---:|
| 64 | 12.33% |
| 250 | 25.35% |
| 5,000 | 56.80% |
| 10,000 | 62.71% |
| 25,000 | 68.15% |
| 50,000 | 70.59% |
| 150,000 | 72.72% |
| 250,000 | 73.50% |
| 268,392 (final) | **73.65%** |

## Interpretation and caveats

1. This is a single recorded run, not a statistically repeated benchmark.
   Hardware, driver/runtime, BASE/TARGET inputs, tuning and software revision
   all affect the result.
2. Combination rates are not equivalent to chain, rule or word throughput.
   The Stage 1 and A-string combination rates above are derived from the
   recorded combination counts and elapsed time.
3. Synchronization wait is host time spent waiting for queued GPU work and may
   overlap device kernel execution. Do not add it to kernel time as though the
   profile buckets were disjoint.
4. The CPU model was supplied as the machine specification; the engine log
   itself records the 12-worker Token-Strip setting. A Ryzen 5 3600 has 6
   physical cores and 12 threads.
5. The reported recovery is specific to this TARGET set and selected ruleset;
   it should not be extrapolated to other corpora without a matching run.
