<div align="center">

# RULEOPS

**A GPU-accelerated toolchain for generating, ranking, and optimizing Hashcat password-cracking rules.**

<a href="https://a113l.github.io/RULEOPS/">
  <img
    src="docs/assets/ruleops-rulest-banner.png"
    alt="RuleOps - Hashcat Rule Creation Suite"
    width="100%"
  />

  <br>

  <strong>Rulest · Ranker · Aether · Minimizer · Concentrator · Rulestripper</strong>
</div>

<br>

RULEOPS is a cybersecurity research workbench for building, benchmarking, scoring, and compressing [Hashcat](https://hashcat.net/hashcat/) rulesets. It bundles several complementary tools behind one authenticated local web UI — each also available as a standalone CLI — for studying how rule-based password transformations can be generated and selected more efficiently than hand-tuned rule lists.

> **Intended use.** RULEOPS was built for authorized password-security research and auditing — studying rule-based password guessing and set-coverage optimization (CELF / greedy max-coverage algorithms applied to rule selection) on data you are permitted to test.

## Table of contents

- [Why RULEOPS](#why-ruleops)
- [Components](#components)
- [Hashcat rule-file limits](#hashcat-rule-file-limits)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Typical pipeline](#typical-pipeline)
- [PCFG corpus profiling](#pcfg-corpus-profiling)
- [Repeatable runs (RNG seed)](#repeatable-runs-rng-seed)
- [Project structure](#project-structure)
- [Documentation](#documentation)
- [Testing](#testing)
- [License](#license)
- [Support](#support)

## Why RULEOPS

Hashcat rules turn a guessed base word (`password`) into likely variants (`Passw0rd!`). Public rule sets contain tens of thousands of such transformations, many of them redundant or low-yield against a given target distribution. RULEOPS addresses three related questions:

1. **Generation** — can plausible rule chains be derived empirically from paired base/target wordlists instead of written by hand? → `rulest`, `rulestripper`
2. **Ranking** — given a candidate rule set and a cracked-password sample, which rules contribute the most unique, GPU-scoreable coverage? → `rule_ranker`
3. **Compression** — once ranked, how small a subset reproduces the same coverage via greedy/CELF submodular selection, and which rules are simply redundant? → `rule_ranker` postprocessing, `programs/minimizer.py`

## Components

| Tool | Purpose |
|---|---|
| **RULEST** | Generates candidate rules from BASE/TARGET wordlist pairs (optional Token-Strip pass), GPU-accelerated. Hashcat 8.1 A-string insertions come from a dedicated Stage-S family; Bloom-positive A atoms can feed Stage-2 chains and CELF selection. |
| **Rule Ranker** | Scores a candidate `.rule` file against a wordlist and cracked-password list. Supports adaptive multi-armed-bandit (MAB) mode and a legacy exhaustive mode. |
| **Ranker CELF optimizer** | Greedy/CELF max-coverage selection over ranked candidates, using GPU recomputation for exact marginal-coverage scoring. |
| **Concentrator** | Extracts, generates, and cleans rule collections from existing material. |
| **Aether** | Benchmarks Hashcat rule throughput on an OpenCL GPU, reports raw full-rule GPU/event and host end-to-end metrics, and visualizes isolated operator latency, signed no-op-baseline deltas and estimated payload throughput across adaptive workload sizes and word lengths; can build a fastest-first ruleset under a GPU-time budget. |
| **Rulestripper** | Empirically derives rule chains by decomposing TARGET words into BASE-word stems and transformations. |
| **PCFG Corpus Profiler** | Produces aggregate-only length and character-class statistics for password-auditing; emits no candidate values or rules. |
| **Rule Minimizer** | Removes functionally equivalent rules by comparing output over a probe word set. |
| **Email Rule Extractor** | Browser-only utility that derives candidate rules from email-address naming patterns. |

All server-side tools share one password-protected local web UI (live log, job monitor, run-storage manager, download area) and are also runnable as standalone CLIs.

## Hashcat rule-file limits

RULEOPS enforces one shared contract for ordinary Hashcat `-r` rule files:

- **Max 31 expanded operations per rule**
- **Max 255 UTF-8 bytes per source line by default** (excluding CR/LF, whitespace included, enforced without truncation)

Hashcat counts byte-emitting operands (`$`, `^`, `i`, `o`, `v`, and A-string payload bytes) by bytes, not Unicode characters. Concentrator can apply a lower line-length cap. See [Hashcat validation and CI](docs/engineering/HASHCAT_VALIDATION_AND_CI.md).

Supported operator families, by Hashcat version:

- **8.0** byte-oriented operators: `h`, `H`, `S`, `vNX`, `BNX`
- **8.1**: `NnXY`, and `AN<delimiter>STR<delimiter>` (A-string insertions, with literal UTF-8 payloads, `\xHH` byte escapes, custom delimiters, and embedded whitespace)

**A-string generation is isolated to Stage S.** RULEST does not generate A-string candidates in Stage 0 / Token-Strip or Stage 1 — only the dedicated **Stage-S A-String Insertion family** does. Key facts:

- Built-in inventory: **5,775 UTF-8 payloads → 196,810 Hashcat-valid positional rules** (phrases, years, dates, emoji, Unicode symbols, sampled characters from major writing systems).
- Each payload is emitted only at byte-length-valid positions (`0` to `36 − UTF-8 byte length`), plus append (`z`).
- `--stage-s-a-string-max-rules` defaults to `0` (unlimited); a positive value caps it, with user-uploaded payloads taking priority.
- Generation is streamed in bounded batches and never scans TARGET or the full 196,810-rule inventory into later stages — only A atoms that register a Bloom hit against BASE are promoted into Stage-2's atomic/random-chain pools, by hit count.
- Independent of `--token-strip-max-rules` (ordinary Stage-0 reverse extraction only, defaults to unlimited). The UI exposes a separate A-string toggle; the CLI flag is `--disable-stage-s-a-strings`.
- Stage 0 uses the native OpenCL generator by default (`--token-strip-backend gpu`): the GPU generates complete Token-Strip candidates in bounded batches, while CPU validates emitted records and performs final deduplication. Use `--token-strip-backend auto` to fall back to the CPU reference path if GPU initialization or kernel compilation is unavailable, or `--token-strip-backend cpu` to force CPU-only extraction. Tune uploads with `--token-strip-gpu-batch` (default 32768; 256–65536) and OpenCL lanes per TARGET with `--token-strip-local-size` (16/32/64/128). Capture a dedicated Stage-0 profile with `--stage0-profile` (or `--stage0-profile-path PATH`); it writes per-batch OpenCL event and host timings to JSON. Top-N affix scanning uses multiprocessing by default across CPUs available through affinity/cgroup limits; tune it with `--topn-workers` (0=auto, 1=serial, positive value=explicit worker count).
- Multi-GPU runs shard payloads across devices, each evaluating its own batches against BASE.

The shared parser, validators, and CPU/OpenCL interpreters support explicitly supplied A-string rules everywhere else (Rule Helper, Rule Ranker, CELF, Aether, Concentrator, Minimizer, Rulestripper). Rulestripper can replay supplied A-string rules but does not exhaustively reverse-extract every possible inserted substring.

## Architecture

| Path | Contents |
|---|---|
| `programs/` | Runnable applications: Control Center, Aether, Concentrator, Minimizer |
| `programs/cli/` | CLI entry points: RULEST, Rule Ranker, Rulestripper, Top-N Seed Generator, PCFG Profiler |
| `utilities/` | Shared Hashcat parsing, validation, rule operations, GPU diagnostics, Aether validation |
| `rulest/` | RULEST core engine: OpenCL/GPU kernels, CPU fallback, token stripping, shared-memory utilities |
| `rule_ranker/` | Ranking, CSV post-processing, and CELF selection package |
| `scripts/` | Linux/macOS and Windows launchers, GPU diagnostics |
| `deployment/` | systemd service template and other deployment assets |
| `web/` | Control Center front end and the browser-only Email Rule Extractor |
| `tests/` | Unit, integration, and GPU-path tests |

> Older root-level command paths have moved into these folders — use the paths shown in the examples below.

## Requirements

- Python 3.9+
- `numpy`, `pyopencl`, `tqdm`, `msgpack>=1.0` (see `requirements.txt`)
- A working OpenCL runtime and compatible GPU driver — needed for GPU-accelerated stages of RULEST, Rule Ranker ranking, and CELF selection. CSV-only analysis runs on CPU.

## Installation

```bash
git clone https://github.com/A113L/RULEOPS.git
cd RULEOPS
python -m pip install -r requirements.txt
```

## Quick start

**Windows**

```bat
scripts/start_gui.bat
```

**Linux / macOS**

```bash
chmod +x scripts/start_gui.sh
./scripts/start_gui.sh
```

The terminal prints a local URL (and any detected LAN URL). On first visit, set an application password (12+ characters) to complete one-time setup — see the security notes in the full install docs before exposing this to a LAN.

To choose a specific host/port instead of the default launcher:

```bash
python programs/app.py --host 127.0.0.1 --port 8765
```

### Resetting the admin password

Run from the project root, using the same Python environment as `programs/app.py`:

```bash
python3 -c "import getpass; from programs import app; p=getpass.getpass('New admin password: '); assert len(p)>=12, 'Minimum 12 characters'; app.save_admin_password(p); print('Admin password updated successfully.')"
```

You'll be prompted for a new password (12+ characters, not echoed to the terminal), which replaces the existing one immediately.

## Typical pipeline

```bash
# 1. Generate candidate rules from a base/target wordlist pair
python programs/cli/run_rulest.py BASE.txt TARGET.txt --output candidates.rule

# 2. Rank candidate rules against a wordlist + cracked-password sample (GPU)
python programs/cli/run_ranker.py rank -w wordlist.txt -r candidates.rule -c cracked.txt -o ranking.csv

# 3. Greedy/CELF max-coverage selection down to a target budget
python programs/cli/run_ranker.py postprocess -r ranking.csv -w wordlist.txt -k cracked.txt \
    -o celf_selected.rule --candidates 20000 --budget 5000

# 4. Remove any remaining behaviorally equivalent rules
python programs/minimizer.py celf_selected.rule --output final.rule --workers 4
```

Each step is also available from the Control Center UI.

For RULEST execution profiling, add `--profile` to `run_rulest.py` and capture the terminal output — see [`docs/engineering/PERFORMANCE_DIAGNOSTICS.md`](docs/engineering/PERFORMANCE_DIAGNOSTICS.md). The separate `--topn-profile` flag only supplies PCFG metadata to seed budgeting.

### Curated rule-file candidates in RULEST CELF

RULEST can add curated Hashcat rules directly to its CELF candidate pool. Imported rules are checked for GPU compatibility, chain depth, and duplicates, then scored with the same exact marginal-coverage scoring as generated rules — **they are candidates only**, CELF does not force them into the output. Input-file order is preserved.

```bash
python programs/cli/run_rulest.py BASE.txt TARGET.txt --select-mode greedy \
    --select-budget 5000 --celf-seed-rules curated.rule \
    --celf-seed-max-rules 500 --output celf_selected.rule
```

- Repeat `--celf-seed-rules PATH` to read multiple files; the cap applies across all of them.
- Default import cap is 1,000 unique rules; `--celf-seed-max-rules` accepts any positive integer with no fixed upper bound.
- `--celf-seed-rules` requires `--select-mode greedy`; the separate `--seed-rules` option is unchanged and still feeds Stage S.
- In the web UI: upload a separate file under **Custom CELF seed rules** in Rule selection, then enable **Inject custom CELF seed file**. The regular **Custom Stage S seed rules** file remains dedicated to Stage S.

Full details: [seed-file guide](docs/guides/RULEST_CELF_SEEDS.md).

## PCFG corpus profiling

Produces an aggregate-only profile of a target wordlist: weighted and unweighted length/character-class statistics, input acceptance coverage, class-combination diversity, and consistency checks. **No password values, substrings, affixes, candidates, or rule suggestions are emitted.**

```bash
python programs/cli/run_pcfg_profile.py TARGET.txt --output reports/target-profile.json
```

Compare a new input against a previously generated profile:

```bash
python programs/cli/run_pcfg_profile.py MEDIUM.txt --compare reports/small-profile.json \
  --output reports/medium-profile.json
```

See [`docs/guides/PCFG_PROFILE.md`](docs/guides/PCFG_PROFILE.md) for the report schema, comparison behavior, and frequency-list handling.

## Repeatable runs (RNG seed)

RULEST accepts an optional `--seed` (unsigned 32-bit integer; the Control Center exposes this as **RNG seed**) to make randomized generation steps repeatable when inputs, options, software version, and execution environment are otherwise identical. Leave it unset for a fresh random seed each run; `0` is a valid seed value.

GPU/OpenCL execution can still show rare differences, since parallel reduction and scheduling order can vary between devices and driver versions — a matching seed aids reproducibility but does not guarantee byte-identical results across different GPU vendors or software stacks.

## Project structure

```text
RULEOPS/
├── programs/                         # Runnable applications
│   ├── app.py                        # Authenticated local Control Center
│   ├── aether.py                     # OpenCL benchmarking application
│   ├── concentrator.py               # Rule collection and extraction tool
│   ├── minimizer.py                  # Standalone rule minimizer
│   └── cli/                          # Standalone command-line entry points
│       ├── run_rulest.py
│       ├── run_ranker.py
│       ├── run_rulestripper.py
│       ├── run_topn_seedgen.py
│       └── run_pcfg_profile.py
│
├── utilities/                        # Shared cross-tool helpers
│   ├── hashcat_rule_validation.py    # Shared Hashcat rule parser/validator
│   ├── hashcat_rule_format.py        # Hashcat rule formatting helpers
│   ├── hashcat_rule_ops.py           # Shared rule-operation semantics
│   ├── gpu_diagnostics.py            # OpenCL/PyOpenCL/device diagnostics
│   └── aether_validation.py          # Aether-specific preflight validation
│
├── rulest/                           # RULEST generation and optimization engine
│   ├── cli.py                        # RULEST CLI implementation
│   ├── gpu_engine.py                 # OpenCL execution engine
│   ├── multi_gpu.py                  # Multi-device orchestration
│   ├── selection.py                  # Greedy/CELF selection logic
│   ├── rulestripper.py               # Rule-chain decomposition
│   ├── topn_seedgen.py               # Top-N seed generation
│   └── pcfg_profile.py               # PCFG corpus profiling
│
├── rule_ranker/                       # Rule scoring and CELF ranking package
│   ├── ranker.py                      # Ranking implementation
│   ├── ranker_handler.py              # Ranker orchestration and input handling
│   ├── ranker_postprocess.py          # Ranking post-processing/CELF selection
│   └── celf_recompute_gpu.py          # GPU marginal-coverage recomputation
│
├── scripts/                           # OS-specific launchers and diagnostics
│   ├── start_gui.sh
│   ├── start_gui.bat
│   ├── check_gpu.sh
│   └── check_gpu.bat
├── deployment/                        # Deployment templates (including systemd)
│   └── ruleops.service
├── web/                                # Control Center and browser-tool assets
│   ├── index.html                      # Main Control Center page
│   ├── app.js                          # Main frontend behavior
│   └── email-rule-extractor.*          # Browser-only Email Rule Extractor
├── docs/                                # Project documentation
│   ├── guides/                          # User and tool guides
│   ├── engineering/                     # Algorithms, performance and validation
│   ├── operations/                      # Security, deployment and maintenance
│   └── assets/                          # Documentation images and benchmark data
├── reports/                            # Example PCFG profile reports
├── tests/                              # Unit, integration and regression tests
│   └── ranker_suite/                   # Focused Rule Ranker test suite
│
├── README.md                           # Project overview and quick start
├── VERSION                             # Project version
├── requirements.txt                    # Runtime dependencies
├── requirements-dev.txt                # Development/test dependencies
├── pytest.ini                          # Pytest configuration
├── LICENSE
└── .gitignore
```

## Documentation

The complete documentation index lists **every maintained user guide,
engineering reference, operations note and release-history page**:

- [Full documentation index — all links](docs/README.md)
- [User guide — all tools, UI + CLI](docs/guides/USER_GUIDE.md)
- [Aether GPU benchmarking methodology](docs/engineering/AETHER_BENCHMARKING.md) — OpenCL kernel timing, throughput, measurement interpretation and optimization
- [Rule Ranker guide](docs/guides/RANKER.md) · [Rule Ranker CELF engineering](docs/engineering/CELF_RANKER.md)
- [Concentrator bigrams and CELF](docs/engineering/CONCENTRATOR_BIGRAM_CELF.md)
- [Rulestripper quick decomposition](docs/engineering/RULESTRIPPER_QUICK_DECOMPOSITION.md)
- [Hashcat validation and CI](docs/engineering/HASHCAT_VALIDATION_AND_CI.md)
- [Rule Minimizer guide](docs/guides/MINIMIZER.md)
- [Security hardening](docs/operations/SECURITY_HARDENING.md) · [systemd deployment](docs/operations/SYSTEMD_SERVICE.md)
- [CHANGELOG](docs/CHANGELOG.md) — chronological record of project changes

**Aether update:** Aether is shipped as part of RULEOPS. To use the latest
bug-fixed Aether implementation, use the current build from the [official
RULEOPS GitHub repository](https://github.com/A113L/RULEOPS). The fixes and
measurement notes are summarized in the [Aether benchmarking methodology](docs/engineering/AETHER_BENCHMARKING.md).

## Testing

```bash
pytest
```

The suite in `tests/` covers the core engines, GPU-path parity checks (where an OpenCL device is available), the ranking/CELF pipeline, and the Control Center's web and authentication layers.

## License

See [`LICENSE`](LICENSE) for full terms.

## Support

For help, bug reports, and feedback:

- Email: `nullpointer@i2pmail.org`
- Discord: `a_1_1_3_1`

If RULEOPS is useful to you, a voluntary PayPal donation helps support maintenance and future development — entirely optional, with a donation button available on the app's About page.

---

## Credits

Special thanks to @Pengiunkeeper7 for sharing their expertise and providing valuable assistance with real-world Aether measurements in RULEOPS.
