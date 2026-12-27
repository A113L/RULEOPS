# RULEOPS documentation index

This is the central index for the maintained RULEOPS documentation. It links to
all current Markdown guides, engineering references, operations notes and the
release history in this repository. For the project overview, installation and
first-run instructions, start with the [main README](../README.md).

## Important: latest Aether fixes

Aether is distributed as part of RULEOPS; there is no separate Aether package.
To use the latest bug-fixed Aether implementation, obtain the current RULEOPS
build from the [official RULEOPS GitHub repository](https://github.com/A113L/RULEOPS).
The Aether fixes cover GPU kernel-time reporting, retention of the no-op
benchmark as a diagnostic baseline, synchronized live progress and completion
reporting, and the normalized radar-chart presentation. See the
[Aether benchmarking methodology](engineering/AETHER_BENCHMARKING.md) for the
measurement definitions and interpretation notes.

## Start here

| I want to… | Read |
|---|---|
| Understand RULEOPS, install it and launch the Control Center | [Main project README](../README.md) |
| Use the tools through the web UI or command line | [Complete user guide — UI + CLI](guides/USER_GUIDE.md) |
| Understand Aether's GPU timing, throughput, radar chart and optimization metrics | [Aether benchmarking methodology](engineering/AETHER_BENCHMARKING.md) |
| Use Rule Ranker and its CELF post-processing workflow | [Rule Ranker guide](guides/RANKER.md) · [Rule Ranker CELF internals](engineering/CELF_RANKER.md) |
| Generate RULEST candidates and use curated CELF seed files | [RULEST CELF seed files](guides/RULEST_CELF_SEEDS.md) · [RULEST CELF engineering notes](engineering/RULEST_CELF.md) |
| Understand Concentrator's weighted Combo and feedback workflow | [Concentrator bigrams and CELF](engineering/CONCENTRATOR_BIGRAM_CELF.md) |
| Decompose BASE/TARGET wordlists into rule chains | [Rulestripper quick decomposition](engineering/RULESTRIPPER_QUICK_DECOMPOSITION.md) |
| Remove behaviorally equivalent rules | [Rule Minimizer guide](guides/MINIMIZER.md) |
| Validate Hashcat rule syntax and backend compatibility | [Hashcat validation and CI](engineering/HASHCAT_VALIDATION_AND_CI.md) |
| Review performance measurements and profiling output | [Performance diagnostics](engineering/PERFORMANCE_DIAGNOSTICS.md) |
| Secure or deploy the web application | [Security hardening](operations/SECURITY_HARDENING.md) · [systemd deployment](operations/SYSTEMD_SERVICE.md) |
| Find the dated record of changes | [Changelog](CHANGELOG.md) |
| Review the origin and scope of RULEOPS OpenCL kernels | [Kernel provenance statement](KERNEL_PROVENANCE.md) |

## User guides

| Document | What it covers |
|---|---|
| [User guide — CLI + UI](guides/USER_GUIDE.md) | End-to-end instructions for the Control Center, all tools, CLI commands, workflows, reusable storage and troubleshooting |
| [A-string generation inventory](guides/A_STRING_GENERATION.md) | Curated Stage-S A-string payload inventory, source counts, Unicode code points and insertion positions |
| [Rule Ranker](guides/RANKER.md) | `rank`, `handler` and `postprocess` commands, common workflows, CSV analysis and web integration |
| [Rule Minimizer](guides/MINIMIZER.md) | Probe signatures, input-dependent collisions, CLI and Control Center usage, multibyte mode and output semantics |
| [RULEST CELF seed files](guides/RULEST_CELF_SEEDS.md) | Adding a curated Hashcat rule file as CELF candidates, validation, limits and distinction from Stage-S seeds |
| [Reusable input library](guides/INPUT_LIBRARY.md) | Persistent wordlist/rule storage, duplicate handling, selectors and cleanup behavior |
| [PCFG corpus profile](guides/PCFG_PROFILE.md) | Input formats, aggregate profile fields, weighted metrics and profile comparisons |
| [Screenshots](guides/SCREENSHOTS.md) | Selected Control Center and workflow screenshots |

## Engineering references

| Document | What it covers |
|---|---|
| [Aether GPU benchmarking](engineering/AETHER_BENCHMARKING.md) | OpenCL event profiling, GPU Kernel Time, End-to-End Time, throughput, statistical filtering, operator estimates and fastest-first selection |
| [CELF profiling](engineering/CELF_PROFILING.md) | Rule Ranker profiling toggle, first-round candidate diagnostics and interpretation of upper bounds versus exact gains |
| [Rule Ranker CELF](engineering/CELF_RANKER.md) | Exact GPU scoring, deduplication, winner caching, progress/ETA metrics, profiling fields and benchmark interpretation |
| [Comparison: RULEOPS, RuleOptimizer-CUDA and greedy.py](engineering/COMPARISON_RULEOPS_RULEOPTIMIZER_GREEDY.md) | Documented comparison setup, provenance and reported measurements |
| [Concentrator bigrams + CELF](engineering/CONCENTRATOR_BIGRAM_CELF.md) | Weighted Combinatorial generation, operator n-gram weighting and the documented Combo-to-CELF feedback workflow |
| [Concentrator deduplication](engineering/CONCENTRATOR_DEDUPLICATION.md) | Large-ruleset signature deduplication, temporary storage and activity progress reporting |
| [Hashcat validation and CI](engineering/HASHCAT_VALIDATION_AND_CI.md) | Shared rule grammar, parser/validator behavior, backend profiles and CI validation |
| [Memory optimization](engineering/MEMORY_OPTIMIZATION.md) | Shared wordlists, Stage-0 membership, GPU host buffers, large-target processing and loader reservations |
| [PCFG-guided optimization](engineering/PCFG_GUIDED_OPTIMIZATION.md) | How aggregate corpus profiles affect Top-N seed budgets and cost-aware ranking |
| [Performance diagnostics](engineering/PERFORMANCE_DIAGNOSTICS.md) | RULEST `--profile`, OpenCL event metrics, log interpretation, measured stage timings and comparison caveats |
| [Ruleset quality benchmark](engineering/RULESET_QUALITY_BENCHMARK.md) | Published recovery and efficiency comparisons by ruleset size and RULEOPS tool family |
| [Rulestripper quick decomposition](engineering/RULESTRIPPER_QUICK_DECOMPOSITION.md) | BASE/TARGET decomposition, extraction families, CLI options, performance design and output semantics |
| [RULEST CELF](engineering/RULEST_CELF.md) | Greedy selection, GPU execution, winner snapshots, compaction and selection behavior |
| [RULEST pipeline benchmark — 2026-12-07](engineering/RULEST_PIPELINE_BENCHMARK_2026-12-07.md) | One complete RULEST run with stage timings, hardware profile, candidate counts and TARGET recovery |

## Operations and maintenance

| Document | What it covers |
|---|---|
| [Security hardening](operations/SECURITY_HARDENING.md) | HTTP server limits, upload/storage quotas, browser security headers and login throttling |
| [systemd deployment](operations/SYSTEMD_SERVICE.md) | Linux installation, service setup, network restrictions, upgrades, logs and troubleshooting |
| [Tool status metrics](operations/TOOL_STATUS_METRICS.md) | Meaning and scope of shared run-status cards, progress indicators and ETA metrics |

## Release history and project entry points

- [Changelog](CHANGELOG.md) — dated features, fixes and compatibility changes.
- [Main README](../README.md) — project overview, requirements, installation, quick start and pipeline examples.
- [RULEOPS GitHub repository](https://github.com/A113L/RULEOPS) — source code and current project build.
- [RULEOPS documentation website](https://a113l.github.io/RULEOPS/) — published documentation site.

Historical benchmark values are tied to their stated workload and hardware;
they are not universal performance guarantees. Feature descriptions should be
read in the context of the project version identified by the repository's
`VERSION` file and the corresponding changelog entries.

## Documentation structure

```text
docs/
├── README.md                 # this complete documentation index
├── CHANGELOG.md              # chronological project history
├── guides/                   # user-facing how-to guides
├── engineering/              # algorithms, GPU and performance references
├── operations/               # deployment, security and runtime behavior
└── assets/                   # documentation images and benchmark assets
```
