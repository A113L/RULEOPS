# Aether GPU Rule Benchmarking

> [← Documentation index](../README.md) · [User Guide](../guides/USER_GUIDE.md)

## 1. Purpose and scope

Aether is RULEOPS' OpenCL GPU benchmark for measuring the execution cost of Hashcat rule commands. It runs RULEOPS' OpenCL implementation of the Hashcat rule interpreter against a controlled synthetic word corpus and records per-rule timing and throughput statistics.

Aether answers questions such as:

- Which supported rule commands or command chains execute fastest on a particular GPU?
- How consistent are measured execution times across repeated runs?
- How does GPU execution time compare with the host-side enqueue-and-wait duration?
- Which rules fit within a cumulative GPU-kernel-time budget?

Aether does **not** measure password recovery, hash cracking, rule effectiveness against a TARGET or CRACKED set, or the runtime of a complete Hashcat attack. It does not calculate guesses per second or hashes per second. Its results describe the current Aether OpenCL interpreter, test corpus, device and benchmark configuration—not universal Hashcat performance.

## 2. What is one measured operation?

Aether launches the OpenCL `rule_processor` kernel. For a single-rule measurement, each GPU work-item processes one input word with that rule. The rule is interpreted as a sequence of commands, so a multi-command rule line is measured as one complete chain.

The implementation sets the global work size to:

`work-items per kernel = number of test words × number of rules in the kernel batch`

Aether currently benchmarks one rule at a time, so `operations_per_kernel` is normally equal to the configured number of test words. A word/rule work-item is the unit used for Aether's throughput calculation; it is **not** a password guess, a hash computation, or a count of individual commands within a chain.

The implementation applies the rule transformation to the input data. It does not run a hash function or compare transformed words with a target set.

## 3. Controlled test corpus

Aether does not use a user-supplied WORDLIST as its benchmark corpus. It creates a deterministic corpus from 16 built-in seed words and uses exactly the requested number of entries.

The two corpus modes are:

| Mode | Behavior |
|---|---|
| **Diverse** (default) | Generates deterministic content variants from the 16 seeds. Letter case, digit positions, word length and punctuation positions are preserved; letter and digit values may change. |
| **Identical** (`--identical-dicts`) | Repeats the same 16 seed words until the requested corpus size is reached. |

In diverse mode, variants are generated with BLAKE2s from the seed word, seed index and cycle index. This makes the generated contents reproducible for a given implementation and corpus size. The modes use the same number of work-items and preserve the same word-length and per-position character-class profile; their actual word contents and repetition patterns differ.

The configured `--max-words` value is the exact number of GPU work-items per rule in either mode. The default is 1,000 and remains separate from the isolated-operator profiler maximum; Aether keeps 1,000 words as the first/reference operator tier. The report records the actual and requested counts, corpus mode and generator, seed count, and word-length distribution.

### Buffer limits

The current tester reports these interpreter buffer limits:

- Maximum input word length: 64 bytes.
- Maximum packed rule buffer length: 256 bytes, including its terminator; validation therefore limits a rule line to 255 bytes.
- Maximum output buffer length per transformed word: 512 bytes.

These are implementation limits, not Hashcat-wide limits.

## 4. Rule validation before measurement

Every input rule file is validated before any rule is passed to the Aether kernel. Blank lines and comment lines are counted separately. Each remaining source line is treated as one rule, which may contain multiple sequential commands.

Aether reports four active-rule outcomes:

| Status | Meaning |
|---|---|
| **Benchmarkable** | Valid Hashcat rule-file syntax and every command in the chain is implemented by the current Aether OpenCL interpreter. |
| **Invalid** | Malformed or incomplete syntax, an unknown command, an empty rule, or a rule exceeding Hashcat's 31-operation limit. |
| **CLI-only** | A syntactically recognized Hashcat command that is intended for command-line `-j`/`-k` use rather than an ordinary `-r` rule-file entry. |
| **Unsupported** | Valid Hashcat syntax that Aether cannot execute—for example, an unimplemented operator, a non-ASCII or escaped-byte operand on a command that does not support it, or a rule line exceeding Aether's 255-byte packed limit. |

Only **benchmarkable** lines are measured. Unsupported rules are not silently treated as no-op commands. The validator also retains original source line numbers so that reports and issue lists can be traced back to the input file.

The supported command set is defined by `utilities/aether_validation.py` and the OpenCL interpreter in `programs/aether.py`. It includes supported multi-command chains, Hashcat 8.0 byte-oriented operators `h`, `H`, `S`, `vNX`, `BNX`, and Hashcat 8.1 `NnXY` and `AN<delimiter>STR<delimiter>` string insertion. A-string payloads are processed as bytes; literal UTF-8 and `\xHH` byte escapes are accepted, subject to the 31-operation and 255-byte packed rule limits. The validation report generated by the installed version is authoritative for a given run.

For each input file Aether writes:

- `<name>_validation_report.json` — counts and per-rule validation issues.
- `<name>_invalid_rules.txt`, `<name>_cli_only_rules.txt`, and/or `<name>_unsupported_rules.txt` — line-numbered source entries, written only for categories that contain issues.

## 5. Timing methodology

OpenCL event profiling is always enabled. Aether creates its command queue with `PROFILING_ENABLE`; this is required for the primary metric and is not an optional profiling toggle.

For each rule and each test run, Aether:

1. Allocates the input, rule and output buffers and sets the kernel arguments.
2. Enqueues warm-up kernel launches and waits for them to finish. Warm-up events are excluded from both reported timing metrics. The warm-up count is `max(3, min(10, iterations // 10))`.
3. Starts a host wall-clock timer with `time.perf_counter_ns()`.
4. Enqueues the configured number of measured kernel launches, retaining their OpenCL events.
5. Calls `queue.finish()` to wait for the measured launches to complete, then stops the host timer.
6. Reads each event's device-side `START` and `END` timestamps.

Buffers and kernel argument setup are outside the measured end-to-end interval. The benchmark repeats this procedure for the configured number of test runs.

### 5.1 GPU Kernel Time — primary metric

For each OpenCL event:

`event GPU time = (event.profile.end − event.profile.start) / 1,000,000,000`

This is device-side kernel execution time in seconds. Aether retains every event duration from every independent test run. With the default `--iterations 50 --test-runs 3`, the primary full-rule metric is calculated from all 150 raw OpenCL event samples, grouped by the three independent runs for uncertainty estimation. The reported primary time is the median of those raw samples.

This is the primary metric used to sort rules, rank them in reports and build an optimized ruleset. The JSON field `execution_time_seconds` is retained as a compatibility alias for `gpu_kernel_time_seconds`; both represent GPU-only kernel time.

### 5.2 End-to-End Time — diagnostic metric

End-to-End Time is the host elapsed time around the measured enqueue loop and the final queue-completion wait, divided by the number of iterations. It includes host-side kernel dispatch/enqueue overhead and the wait for GPU work to complete.

It excludes buffer allocation and kernel argument setup. It is a separate diagnostic measurement, not an additional duration to add to GPU Kernel Time. The two intervals overlap in the work they describe and must not be summed as independent cost categories.

Use GPU Kernel Time for Aether's rule-performance ranking. Use End-to-End Time to understand the observed host-plus-completion path for the same benchmark configuration.

## 6. Throughput and operation counts

For each rule:

`operations_per_kernel = test_words × rules_in_kernel_batch`

`GPU operations/second = operations_per_kernel / median GPU Kernel Time`

`End-to-End operations/second = operations_per_kernel / mean End-to-End Time`

Since Aether currently measures one rule per kernel batch, the normal numerator is the number of test words. The report's `total_operations` is:

`test_words × rules_in_kernel_batch × iterations × test_runs`

These rates count Aether word/rule work-items per second. They must not be reported as Hashcat guesses per second, hashes per second, cracked passwords per second, or individual rule commands per second.

## 7. Statistical summary

For the primary full-rule GPU metric, Aether pools **all raw OpenCL event durations** from the configured iterations while retaining their independent-run grouping for the confidence interval. The default CLI/UI configuration (`--iterations 50 --test-runs 3`) therefore produces 150 raw device-event observations per rule. `--test-runs` means independent groups (1–50), not the total raw sample count; the UI labels this as “Independent runs (groups)” and displays the computed total. To request 150 raw observations, use 50 iterations per run × 3 independent groups. It does not reduce each run to one average before calculating the primary median, CV or IQR.

Aether retains every finite raw event sample. IQR fences are used to count possible outliers, not to discard them. The 95% confidence interval for the median is computed with a deterministic hierarchical bootstrap: first resample independent run groups, then resample event observations within each selected run. This respects the fact that events from the same run may share clock, temperature and queue conditions. Three run groups provide limited cluster-level information, so confidence intervals should still be interpreted with that limitation in mind.

The full-rule JSON statistics include:

| Field | Meaning |
|---|---|
| `mean_time` / `median_time` | Mean and median over all retained raw OpenCL event samples; the median is the primary ranking time. |
| `std_time` | Sample standard deviation (`ddof=1`) over raw event samples. |
| `min_time` / `max_time` | Minimum and maximum raw event durations. |
| `cv_percent` | Coefficient of variation: `std_time / mean_time × 100`, calculated from raw events. |
| `sample_size` | Number of finite raw event samples (normally 150 with default settings). |
| `q1_time`, `q3_time`, `iqr_time` | Quartiles and interquartile range over raw events. |
| `p10_time`, `p90_time`, `p95_time` | Raw event duration percentiles. |
| `ci95_low_time`, `ci95_high_time` | Hierarchical-bootstrap 95% confidence interval for the median. |
| `independent_run_count` | Number of run clusters used by the bootstrap. |
| `outlier_count_iqr` | Number of observations outside 1.5×IQR fences; none are removed. |
| `outliers_removed` | Always zero; all raw event samples are retained. |

The interactive report exposes median, 95% CI, P95, IQR, sample count and CV for each rule. GPU operations/second uses the median GPU Kernel Time, matching the primary timing statistic. End-to-End statistics remain a separate summary of per-run host-plus-completion measurements.

## 8. Isolated operator profiling and adaptive heatmaps

Isolated operator profiling is an optional operation and is **OFF by default**. Enable “Profile individual operators” in the Aether UI or pass `--profile-operators` to the CLI to run it. A standard Aether benchmark still performs its full-rule GPU event timing and creates the regular rule-level charts without paying the cost of the isolated operator sweep. When enabled, for each validated rule file, Aether extracts distinct operator-plus-argument signatures and profiles up to 16 representative variants per operator. Each variant is measured as a one-command rule against the empty/no-op Hashcat rule (`:`) using paired OpenCL event timings. The baseline and operator are launched in alternating order to reduce systematic order and clock bias. Event durations use OpenCL event `START..END` timestamps and are stored as integer nanoseconds.

The full-rule benchmark retains its original default of **1,000 words** (`--max-words 1000`). The isolated-operator profiler also retains 1,000 work-items as its first/reference workload tier, then adaptively increases the workload through 25,000, 100,000, 500,000 and up to 1,000,000 work-items. The selected workload is the first tier whose raw operator event reaches the target duration (default 200 µs), or the largest safe tier if the target is not reached. The maximum is bounded by the device-reported global memory budget and maximum single-allocation size. The word corpus is profiled at 8, 16, 32 and 64 input bytes; 65 bytes are reserved in the packed input stride for up to 64 data bytes plus a NUL terminator.

Each final point uses 50 warm-up launches by default (configurable from the Aether UI or `--operator-warmup-launches`) and at least 100 paired operator/no-op samples. When the optional operation is enabled, the UI exposes the target event duration, minimum/maximum paired sample counts, warm-up launches and the maximum profiling work-item count. The profiler can increase sampling up to 1,000 pairs when the 95% confidence interval still overlaps zero or sample variability remains high. The isolated-operator summary retains mean, median, P10, P90, P95, standard deviation, coefficient of variation, sample size and paired-delta confidence intervals. Calibration launches are not included in the reported measurement sample. Full-rule timing statistics use a separate hierarchical bootstrap over raw event samples and independent runs.

For each sampled variant, Aether records: (1) raw operator event latency, (2) paired signed incremental cost `operator_event_ns − no_op_event_ns`, and (3) an estimated useful-payload rate derived from input plus estimated output bytes divided by raw event time. The payload rate is an estimate, **not** a hardware DRAM-bandwidth counter. It does not account for caches, transaction granularity, compression, write allocation, or hidden driver traffic.

Aether preserves the compact classic **RULEOPS 2.9.2-style operator heatmap** (`<name>_heatmap.png`) and, in addition, produces four separate analytical operator heatmaps:

- **Classic operator grid (`<name>_heatmap.png`):** compact, familiar v2.9.2 layout with per-cell signed delta and raw median at the fixed 1,000-word / 16-byte reference. It retains the red/yellow/green grid, operator labels and in-cell values.
- **Operator Kernel Latency:** median raw operator event time, reported in ns, µs or ms depending on magnitude.
- **Incremental Operator Cost:** paired signed operator-minus-no-op delta. Negative measurements are retained rather than clipped to zero.
- **Normalized Operator Cost:** adaptive signed delta divided by selected work-items (ns/word); ns/input-byte is also available in JSON.
- **Estimated Payload Throughput:** estimated useful input/output bytes per second in GB/s; this is a comparative estimate, not physical VRAM bandwidth.

Every operator/input-length cell includes a fixed 1,000-word paired reference. A second adaptive measurement increases the number of work-items through 25k/100k/500k/1M tiers until the requested event duration is reached or the VRAM limit is encountered. The adaptive delta is normalized to ns/word and ns/input-byte; the fixed reference is used for directly comparable raw-latency and signed-delta heatmaps. Diagnostic rows are sorted by observed effect, and rows unresolved at every input length are grouped in the PNG for scanability; every individual command and value remains available in operator JSON and the interactive HTML report. Heatmap color limits use the 2nd–98th percentiles (symmetric around zero for signed metrics) to reduce outlier domination, while cell annotations and JSON retain unclipped values. Raw Hashcat commands are paired with readable semantic descriptions based on Aether’s implemented command behavior.

Measurement statuses are intentionally distinct: `not_significant` means the paired 95% confidence interval crosses zero after sampling; `below_timer_resolution` means the estimated effect is within ten times the device's advertised OpenCL profiling timer resolution while the interval excludes zero; `uncertain` means variation or relative confidence-interval width remains high; `measurable` means the interval excludes zero and the configured precision targets are met. None of these statuses means the operator has exactly zero cost. Time labels automatically scale between nanoseconds, microseconds and milliseconds.

When optional operator profiling is disabled, Aether skips the isolated operator sweep and does not create operator-cost JSON or operator heatmaps. When enabled, the per-operator JSON includes the device timer resolution, fixed 1,000-word reference result, selected adaptive workload tier and reason, failed calibration tiers, warm-up count, paired sample count, word length, raw and baseline summaries, signed delta distribution, confidence interval, status reason, ns/word and ns/input-byte normalization, sampled command strings and per-variant results. The 16-byte input profile remains the compatibility/reference field for existing consumers, while the full per-length matrix is authoritative for the new heatmaps.

The no-op correction estimates incremental device-side kernel time beyond the empty-rule path for the same workload geometry. It is not host-side Python/OpenCL API enqueue overhead, and it is not an exact instruction latency or an additive cost model for arbitrary rule chains. GPU clock changes, thermal state, scheduling, cache behavior, timer resolution and measurement noise can affect small deltas.

The isolated one-command `pN` measurement uses the Aether direct-output fast path: it writes repeated source bytes straight to the result slot instead of materializing them through the generic interpreter's private scratch buffers. Multi-command rules, including chains containing `pN`, continue through the full interpreter.

### How to read Aether's timing charts

- **Operator latency heatmap (`<name>_operator_latency_heatmap.png`):** median raw event duration at the fixed 1,000-word reference. All columns use the same work-item count.
- **Incremental-cost heatmap (`<name>_operator_incremental_heatmap.png`):** paired signed operator-minus-no-op delta at the fixed 1,000-word reference. Negative values are retained.
- **Normalized-cost heatmap (`<name>_operator_normalized_heatmap.png`):** median adaptive signed delta in ns/word. The JSON also includes ns/input-byte.
- **Estimated-throughput heatmap (`<name>_operator_throughput_heatmap.png`):** estimated useful input/output payload rate from the adaptive workload, not a physical DRAM-bandwidth metric. Each cell records its selected work-item count.
- **Rule radar, statistical/distribution charts, sorted rules and fastest-first optimizer:** use complete-rule raw GPU event timings. They do not subtract the isolated-operator no-op baseline.

Operator heatmap values are estimates for isolated one-command execution. They do not model interactions between commands, command position, or all possible argument variants. Compare them only under matching device, driver, runtime, corpus and benchmark settings.

## 9. Reports and visualizations

For each successfully benchmarked input file, Aether can write:

| Artifact | Contents |
|---|---|
| `<name>_performance_report.json` | Run metadata and per-rule GPU, end-to-end, throughput and statistical fields. Includes device name, device type, OpenCL timing method, timer resolution, corpus settings and validation counts. |
| `<name>_sorted.rule` | Original rule commands sorted from lowest to highest GPU Kernel Time. Diagnostic timing comments are placed on standalone comment lines before each rule. |
| `<name>_operator_costs.json` | Optional schema-versioned isolated-operator report in nanoseconds: raw latency, paired signed delta, sample distributions, confidence intervals, measurement status, 1,000-word reference tier, adaptively selected workload, word-length profiles and sampled command variants. |
| `<name>_interactive.html` | Standalone interactive report, when visualization is enabled. |
| `<name>_radar.png` | Radar chart of the fastest 20 rules. Each axis is normalized to a relative 0–100 quality score across the rules shown: 100 is best and 0 is worst. Lower GPU Kernel Time and lower CV receive higher scores; higher GPU throughput receives a higher score. The legend includes the equal-weight arithmetic mean of the three axis scores. |
| `<name>_heatmap.png` | Classic v2.9.2-style compact operator grid at the fixed 1,000-word / 16-byte reference, showing signed delta and raw median. |
| `<name>_operator_latency_heatmap.png` | Raw operator-kernel latency by operator and 8/16/32/64-byte input length at the same 1,000-word reference workload. |
| `<name>_operator_incremental_heatmap.png` | Signed paired operator-minus-no-op delta by operator and input length at the fixed 1,000-word reference workload, with measurement status. |
| `<name>_operator_normalized_heatmap.png` | Adaptive signed incremental cost normalized to ns/word for comparisons across workload sizes. |
| `<name>_operator_throughput_heatmap.png` | Estimated input/output payload throughput by operator and input length; not a hardware DRAM counter. |
| `<name>_statistical.png` | Statistical summary: timing distribution, time-versus-CV view, fastest commands and a fixed-threshold latency histogram (≤10 µs / >10–15 µs / >15 µs). |
| `<name>_distribution.png` | GPU Kernel Time distribution plots, including histogram, box plot, cumulative distribution and violin plot (with a histogram fallback). |

The interactive HTML report shows the number of benchmarked rules, mean and median GPU Kernel Time across rules, and mean GPU throughput. Its rule table includes the exact Hashcat command and semantic description, per-rule median GPU Kernel Time, hierarchical-bootstrap 95% CI for the median, P95, IQR, raw sample count, GPU operations/second, End-to-End Time and CV. It supports command search, pagination, downloading the selected category, and exporting a chosen number of the fastest measured rules. The embedded operator table retains exact variants, descriptions, fixed-reference and adaptive timings, statuses, sample counts and workload-selection reasons.

The rule radar uses raw full-rule OpenCL event times; it does not use the operator heatmap's no-op correction. Radar scores are relative to the Top 20 rules in that chart, not absolute or hardware-independent grades. Kernel Time and CV are inverted so that higher scores are always better; throughput is scored in the normal direction. The three axes have equal weight in the legend's arithmetic mean. Polygon area is only a visual shape cue and must not be used as the overall ranking—compare the displayed mean scores instead. If all visible values for an axis tie, all tied rules receive 100 for that axis.

### Absolute GPU Kernel Latency bands

The statistical summary and interactive report replace the previous tercile-based pie chart with a histogram using fixed descriptive bands: **≤10 µs**, **>10–15 µs**, and **>15 µs**. Counts reflect the actual rule-level median GPU Kernel Time in each band; the proportions are not forced to one-third each. These thresholds are useful for quickly reading one report but are not hardware-independent grades. Compare reports only when device, workload size, kernel build and benchmark settings are equivalent, and always inspect the actual latency values as well as the histogram.

## 10. Fastest-first optimization

When `--optimize` is enabled, Aether reads the generated per-file performance reports, revalidates the records, sorts candidate rules by ascending GPU Kernel Time, and selects rules while both limits remain satisfied:

- `--max-optimize-rules`: maximum number of selected rules (default 500).
- `--max-time`: maximum cumulative GPU Kernel Time in **seconds** (default 30 seconds).

The optimizer adds each selected rule's median GPU Kernel Time to the cumulative budget. It writes `optimized_rules.rule` and `optimized_rules_optimization_report.json`, including the selected records, applied limits and validation rejections.

The cumulative budget is the sum of Aether's per-rule kernel-time measurements under the benchmark workload. It is **not** a prediction of complete Hashcat attack time. The optimizer does not evaluate hash recovery, target coverage, functional equivalence, or password-strength effectiveness. It does not establish that the selected rules reproduce the behavior or coverage of the original input set, and it does not deduplicate repeated rule records. It is a fastest-first timing-based selector, not a coverage-preserving ruleset minimizer.

The UI expresses the time budget in microseconds; the CLI `--max-time` argument is in seconds. For example, 30 seconds corresponds to 30,000,000 microseconds.

## 11. Running Aether

Aether requires PyOpenCL and a working OpenCL GPU device. It intentionally does not fall back to CPU timing: if no OpenCL GPU device is available at the selected platform/device indices, initialization fails.

Basic CLI run:

```bash
python programs/aether.py --rules candidates.rule \
  --output benchmark_results \
  --visualize \
  --iterations 50 \
  --test-runs 3 \
  --max-words 1000
```

Benchmark multiple files:

```bash
python programs/aether.py --rules set_a.rule set_b.rule \
  --output benchmark_results --visualize
```

Use the identical seed dictionary and build a fastest-first selection:

```bash
python programs/aether.py --rules candidates.rule \
  --output benchmark_results \
  --identical-dicts \
  --optimize --max-optimize-rules 500 --max-time 30
```

### Main CLI parameters

| Parameter | Default | Meaning |
|---|---:|---|
| `--rules` / `-r` | Required | One or more rule files or directories. Supported extensions: `.rule`, `.rules`, `.hr`, `.hashcat`, `.txt`. Directory search is recursive. |
| `--output` / `-o` | `./benchmark_results` | Output directory. |
| `--iterations` / `-i` | 50 | Measured kernel launches per test run, per rule. |
| `--test-runs` | 3 | Independent measurement groups per rule (1–50), not total raw samples. |
| `--max-words` | 1,000 | Exact test-corpus size and GPU work-items per rule. |
| `--max-test-rules` | 1,000 | Maximum number of benchmarkable rules tested from each file. |
| `--identical-dicts` | Off | Repeat the 16-word seed dictionary instead of generating diverse variants. |
| `--visualize` | Off in CLI | Generate PNG charts and the interactive HTML report. The Control Center enables visualization by default. |
| `--dpi` | 300 | PNG chart resolution. |
| `--visualization-output` | `<output>/visualizations` | Optional separate visualization directory. |
| `--platform` / `--device` | 0 / 0 | OpenCL platform and GPU device indices. |
| `--optimize` | Off | Create the fastest-first timing-budget selection after benchmarking. |
| `--max-optimize-rules` | 500 | Maximum selected rules and default fastest-rule export count in the HTML report. |
| `--max-time` | 30 seconds | Cumulative GPU Kernel Time budget for the optimizer. |

For the full current option list, run `python programs/aether.py --help`.

## 12. How to make meaningful comparisons

For a defensible comparison:

1. Use the same Aether version and the same input rule files.
2. Use the same corpus mode, `--max-words`, `--iterations`, `--test-runs` and `--max-test-rules`.
3. Use the same physical GPU, OpenCL platform/device, driver and runtime. Aether's report records the device name and profiling timer resolution, but not a complete driver/runtime manifest; record those details alongside the report.
4. For full-rule comparisons, compare raw GPU Kernel Time with raw GPU Kernel Time; do not substitute End-to-End Time or add the two values together. The isolated-operator profile is a separate paired no-op comparison and should not be compared numerically with the full-rule radar or report table.
5. Check validation counts first. Two reports that benchmark different subsets of an input file are not directly equivalent.
6. Examine CV, sample size and outlier count before treating small timing differences as meaningful.
7. Repeat measurements when results are close, noisy or important to a decision.

The identical and diverse corpus modes have matched work-item counts and length/character-class profiles, but not identical contents. Rules with data-dependent behavior can therefore perform differently across the modes. Treat mode changes as workload changes, not as a pure hardware comparison.

Aether measurements are specific to its OpenCL implementation. The interpreter's supported operator set, kernel implementation, compiler, OpenCL runtime, GPU architecture and benchmark settings all affect the result. A rule's lower Aether time means it is cheaper in this measured Aether workload; it does not imply that it recovers more passwords or will necessarily be faster in every real Hashcat attack.

## 13. Implementation references

The measurement and validation behavior described here is implemented primarily in:

- `programs/aether.py` — OpenCL kernel, GPU timing, statistical aggregation, operator profiling, reports, charts and fastest-first selection.
- `utilities/aether_validation.py` — Hashcat rule syntax checks, Aether compatibility checks and validation artifacts.
- `tests/test_aether_rule_validation.py` — validation categories, source-line handling, supported chains and limits.
- `tests/test_aether_optimized_rule_validation.py` — final optimizer validation and rejected-rule reporting.
- `tests/test_aether_interactive_report_export.py` — interactive report data and fastest-rule export behavior.
