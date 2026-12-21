# RULEOPS documentation

This folder contains the maintained guides, operational references and
engineering notes for RULEOPS. Use this page as the documentation entry point;
the project overview, installation and first-run instructions remain in the
repository [README](../README.md).

## Start here

| I want to… | Read |
|---|---|
| Understand the project, install it and run the tools | [Project README](../README.md) |
| Use all RULEOPS tools through the UI or CLI | [User guide — CLI + UI](guides/USER_GUIDE.md) |
| Inspect the complete Stage-S A-string payload and Unicode inventory | [A-string generation inventory](guides/A_STRING_GENERATION.md) |
| Import a curated Hashcat rule file into RULEST CELF | [RULEST CELF seed files](guides/RULEST_CELF_SEEDS.md) |
| Use the Rule Ranker CLI and web workflows | [Rule Ranker guide](guides/RANKER.md) |
| Reduce behaviorally duplicate Hashcat rules with probe signatures | [Rule Minimizer guide](guides/MINIMIZER.md) |
| Extract rule chains from BASE and TARGET wordlists | [Rulestripper quick decomposition](engineering/RULESTRIPPER_QUICK_DECOMPOSITION.md) |
| Understand CELF exact scoring in Rule Ranker | [Rule Ranker CELF internals](engineering/CELF_RANKER.md) |
| Understand Concentrator bigram-weighted Combo and iterative CELF feedback | [Concentrator bigrams + CELF](engineering/CONCENTRATOR_BIGRAM_CELF.md) |
| Understand Concentrator's large-ruleset signature deduplication | [Concentrator deduplication](engineering/CONCENTRATOR_DEDUPLICATION.md) |
| Profile RULEST pipeline stages and OpenCL events | [Performance diagnostics](engineering/PERFORMANCE_DIAGNOSTICS.md) |
| Review a complete RULEST run on Ryzen 5 3600 and RTX 3060 Ti | [RULEST pipeline benchmark — 2026-12-07](engineering/RULEST_PIPELINE_BENCHMARK_2026-12-07.md) |
| Profile Rule Ranker CELF runs | [CELF profiling](engineering/CELF_PROFILING.md) |
| Compare published RULEOPS ruleset results with other benchmark entries | [Ruleset quality benchmark](engineering/RULESET_QUALITY_BENCHMARK.md) |
| Understand Aether's GPU timing, throughput and optimization measurements | [Aether benchmarking methodology](engineering/AETHER_BENCHMARKING.md) |
| Deploy the web app as a Linux service | [systemd deployment](operations/SYSTEMD_SERVICE.md) |
| Configure limits and secure the web server | [Security hardening](operations/SECURITY_HARDENING.md) |

## User guides

| Document | What it covers |
|---|---|
| [User guide — CLI + UI](guides/USER_GUIDE.md) | End-to-end instructions for all UI tools, CLI commands, workflows, storage and troubleshooting |
| [A-string generation inventory](guides/A_STRING_GENERATION.md) | Complete curated Stage-S A-string payload lists, source counts, Unicode code points and insertion positions |
| [Rule Ranker](guides/RANKER.md) | `rank`, `handler` and `postprocess` commands, common pipelines, test coverage and web integration |
| [Rule Minimizer](guides/MINIMIZER.md) | Probe signatures, input-dependent collisions, CLI and Control Center usage, multibyte mode, interpreter limits and output semantics |
| [RULEST CELF seed files](guides/RULEST_CELF_SEEDS.md) | CLI and UI steps for adding a curated rules file as CELF candidates; validation, limits and the difference from Stage S seeds |
| [Reusable input library](guides/INPUT_LIBRARY.md) | Persistent wordlist/rule storage, duplicate handling, selectors and cleanup behavior |
| [PCFG corpus profile](guides/PCFG_PROFILE.md) | Input formats, profile fields, weighted metrics and profile comparisons |
| [Screenshots](guides/SCREENSHOTS.md) | Selected Control Center and workflow screenshots |

## Engineering references

| Document | What it covers |
|---|---|
| [RULEST CELF](engineering/RULEST_CELF.md) | Exact greedy selection, stale zero-gain batching, GPU winner snapshots, compaction and experimental bitmap initialization |
| [Rule Ranker CELF](engineering/CELF_RANKER.md) | Exact scoring, GPU deduplication, winner caching, progress/ETA metrics, profiling fields and benchmark interpretation |
| [Concentrator bigrams + CELF](engineering/CONCENTRATOR_BIGRAM_CELF.md) | Bigram/trigram weighting, best-first Combo and iterative exact GPU CELF feedback |
| [Concentrator deduplication](engineering/CONCENTRATOR_DEDUPLICATION.md) | Concentrator's independent large-ruleset signature map, temporary storage and activity progress reporting |
| [CELF profiling](engineering/CELF_PROFILING.md) | Profiling toggle, first-round candidate diagnostics and interpretation of upper bounds versus exact gains |
| [Memory optimization](engineering/MEMORY_OPTIMIZATION.md) | Shared wordlists, Stage 0 membership, GPU host buffers, large-target processing behavior and measured loader reservations |
| [PCFG-guided optimization](engineering/PCFG_GUIDED_OPTIMIZATION.md) | How aggregate corpus profiles affect Top-N seed budgets and CELF cost-aware ranking |
| [Performance diagnostics](engineering/PERFORMANCE_DIAGNOSTICS.md) | RULEST `--profile`, OpenCL event metrics, run-log interpretation, measured stage timings and comparison caveats |
| [RULEST pipeline benchmark — 2026-12-07](engineering/RULEST_PIPELINE_BENCHMARK_2026-12-07.md) | One complete run: per-stage timings, CPU/GPU profile, candidate counts and exact TARGET recovery |
| [Ruleset quality benchmark](engineering/RULESET_QUALITY_BENCHMARK.md) | Published recovery and efficiency comparison by ruleset size and RULEOPS tool family |
| [Aether benchmarking methodology](engineering/AETHER_BENCHMARKING.md) | GPU Kernel Time, End-to-End Time, throughput, statistical filtering, operator estimates and fastest-first selection |
| [Rulestripper quick decomposition](engineering/RULESTRIPPER_QUICK_DECOMPOSITION.md) | BASE/TARGET decomposition model, extraction families, CLI options, performance design and output semantics |

## Operations and maintenance

| Document | What it covers |
|---|---|
| [Security hardening](operations/SECURITY_HARDENING.md) | HTTP server limits, upload/storage quotas, browser security headers and login throttling |
| [systemd deployment](operations/SYSTEMD_SERVICE.md) | Linux installation, service setup, network restrictions, upgrades, logs and troubleshooting |
| [Tool status metrics](operations/TOOL_STATUS_METRICS.md) | Meaning and scope of the shared run-status cards and ETA |

## Release history

See the [changelog](CHANGELOG.md) for dated features, fixes and compatibility
changes. It is the chronological record; detailed guides above describe the
current supported behavior and relevant implementation constraints. Historical
benchmark values are tied to their stated workload and hardware and should not
be read as general performance guarantees.

## Documentation structure

```text
docs/
├── README.md                 # this index
├── CHANGELOG.md              # chronological project history
├── index.html                # project website / landing page
├── guides/                   # how-to and user-facing references (including MINIMIZER.md)
├── engineering/              # algorithm, GPU and performance details
└── operations/               # deployment, security and runtime behavior
```
