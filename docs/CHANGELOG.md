# Changelog

## 2.9.3 — 2026-12-31

### Aether profiling statistics and chart interpretation refinements

- Calculate full-rule GPU Kernel Time from every raw OpenCL event sample (default 3 runs × 50 iterations = 150 samples) instead of reducing each run to a single average before calculating the primary statistic.
- Use the median of raw event durations as the primary timing value and GPU operations/second denominator; report mean, sample standard deviation, CV, min/max, Q1/Q3/IQR, P10/P90/P95, sample count and a hierarchical-bootstrap 95% CI grouped by independent run and event.
- Retain all finite event samples. Count IQR-fence outliers for diagnostics, but do not discard them from the primary distribution. Store raw nanosecond samples grouped by run in the full-rule JSON report.
- Extend the interactive rule table with median, 95% CI, P95, IQR, sample count and CV.
- Replace the equal-sized relative-tercile pie with a fixed-threshold latency histogram (≤10 µs, >10–15 µs, >15 µs); counts now reflect the actual timing distribution.
- Apply percentile-clipped (2nd–98th) heatmap color limits while preserving unclipped cell values in annotations and JSON; use symmetric limits for signed metrics.
- Sort diagnostic operator heatmaps by measured effect, group operators unresolved across every input length, and retain every per-operator measurement in JSON/interactive HTML.
- Add readable semantic descriptions for supported Aether Hashcat operations alongside exact source commands; compact heatmap labels and status legends improve scanability.
- Document the fixed 1,000-word reference as a low-load diagnostic, not a production-scale crack-rate prediction, and distinguish it from adaptive large-workload measurements.


### Aether chart sizing and saved-run path cleanup

- Size Aether gallery previews from each PNG's intrinsic width and height instead of forcing all chart types into a shared square or 16:9 frame; wider charts receive more gallery columns while portrait charts retain their natural proportions.
- Preserve each chart's descriptive caption in the gallery card so the title, explanation and preview are shown together.
- Stop persisting absolute input paths in new run-history and dataset manifests, omit absolute artifact paths from run-history API results, and remove path rows from saved-run history/details while retaining safe relative artifact identifiers for preview and download actions.
- Sanitize legacy saved-run manifests in place when they are read, removing previously persisted input filepaths without changing dataset fingerprints or artifact routing.


### Optional Aether isolated-operator profiling and classic heatmap compatibility

- Make isolated operator profiling an explicit optional operation, disabled by default, available as an Aether UI toggle and the `--profile-operators` CLI flag.
- Keep regular full-rule benchmarking and the 1,000-word baseline independent from the longer isolated-operator sweep.
- Preserve the compact RULEOPS 2.9.2-style operator grid heatmap alongside the four analytical operator heatmaps.
- Add explanatory captions and accessible descriptions for each generated chart in the Aether gallery.

### Aether signed-delta interpretation and chart annotations

- Classify a statistically resolved delta whose 95% confidence interval is entirely below zero as `negative_delta`, not `measurable`; explain that it means the operator event was observed faster than the paired no-op, not that the operator has negative execution cost.
- Aggregate mixtures of statistically significant positive and negative variants as `mixed_sign` rather than silently reporting them as measurable.
- Preserve signed values in JSON and charts while documenting that negative deltas are diagnostic baseline/timing observations and must not be interpreted as negative work or negative bandwidth.
- Add on-image explanations to the classic RULEOPS 2.9.2 heatmap and all four analytical heatmaps, including the Δ formula, positive/negative interpretation, status key, fixed/adaptive workload semantics and payload-throughput limitations.
- Clarify Aether gallery descriptions so users can interpret negative deltas and distinguish estimated logical payload throughput from physical VRAM/DRAM bandwidth.

### Aether operator profiling accuracy and adaptive heatmaps

- Preserve the standard 1,000-word Aether full-rule benchmark as the default baseline and add 1,000 words as the first isolated-operator profiling workload tier.
- Add adaptive operator profiling across 1,000, 25,000, 100,000, 500,000 and up to 1,000,000 work-items, bounded by the device-reported VRAM and maximum-allocation limits.
- Warm up each operator, collect at least 100 paired operator/no-op OpenCL event samples, alternate measurement order, and increase sampling up to 1,000 pairs when the confidence interval or variability requires it.
- Report kernel event latency in nanoseconds and display nanoseconds, microseconds or milliseconds automatically according to magnitude. Retain raw latency, paired signed delta, P10/P90/P95, standard deviation, coefficient of variation and a 95% confidence interval.
- Add 8-, 16-, 32- and 64-byte input-word profiles and keep sampled operator variants individually available in the JSON report.
- Generate operator-latency, signed incremental-cost and estimated input/output-payload-throughput heatmaps. Preserve negative deltas; distinguish statistical non-significance from timer-resolution limits rather than clipping values to zero.
- Label payload throughput as an estimate, not as a hardware DRAM-bandwidth counter.
- Expose adaptive operator-profiling controls in the Aether UI (target event duration, minimum/maximum paired samples, warm-up launches and maximum profiling words) and pass them through the web API to the Aether CLI.
- Keep the full-rule benchmark at its 1,000-word default baseline while the isolated operator profiler independently scales from the 1,000-word reference tier.
- Group the four operator heatmaps with each rule-file dashboard in the Aether results gallery, with wide previews for latency, signed incremental cost, normalized cost and estimated payload throughput.
- Refine operator profiling after early RTX results: run a statistically sampled fixed 1,000-word reference for every operator/input-length cell, separate from the adaptive workload used for long-duration measurements.
- Re-check selected adaptive workload tiers after full sampling and advance to the next tier when the measured event still misses the target; record calibration failures, chosen tier and selection reason.
- Normalize adaptive signed cost to ns/word and ns/input-byte, add a fourth normalized-cost heatmap, and retain the actual selected work-item range in each report cell.
- Split `not_significant`, `below_timer_resolution`, `uncertain` and `measurable` statuses instead of combining statistical overlap with timer-resolution limits.
- Keep negative deltas, report status reasons and sample-cap state, and update the Aether results gallery and benchmark documentation for the fourth operator heatmap.
- Update Aether UI descriptions and cache-busting keys for the v2.9.3 profiler interface.
- Bump the project version, health endpoint, UI badges, startup banner and static cache-busting keys to 2.9.3.

## 2.9.2 — 2026-12-21

### Concentrator Combo, CELF and live diagnostics

- Optimize Aether's isolated `pN` operator benchmark path by writing repeated input bytes directly to the global result slot instead of materializing the same result through two private scratch buffers and an intermediate output array. Multi-command rules continue through the full interpreter. Preserve sampled `pN` command variants and per-variant raw timings in the operator-cost report so expensive repetition counts can be identified.
- Restore no-op baseline correction in Aether operator heatmaps: average sampled raw one-command operator event times first, then calculate `Δ = max(0, mean(raw) − empty-rule (:) OpenCL baseline)`. This aggregation order makes each displayed heatmap delta exactly reproducible from the cell's raw mean and chart-title baseline. Retain raw times, baseline values, signed aggregate deltas and per-variant clipping diagnostics in the operator JSON report. Explain that this estimates incremental device-side kernel time—not host/API launch overhead—and label the heatmap, radar and rule-level charts so their different timing semantics are explicit. Rename the RULEST item to Rulest in the sidebar navigation. Adjust the Aether operator heatmap to a compact, near-landscape grid with canvas dimensions based on the operator count, minimizing unused cells and making the heatmap fill nearly the full exported image area.
- Normalize Aether's radar chart to relative 0–100 quality scores across the displayed Top 20 rules; invert GPU Kernel Time and CV so 100 always means better, retain throughput's higher-is-better direction, and show the equal-weight mean score in the legend. Document that polygon area is not an overall ranking.

- Remove the parent-folder / subfolder-checklist picker. Keep multi-select individual rule files and recursive directory drag-and-drop, including nested rule files.
- Display full-length terminal lines by default with horizontal scrolling; render each ordered status-poll log delta immediately instead of throttling the UI at 20 rows per 500 ms. Keep the visible terminal as an 800-line rolling tail and persist complete stdout in `engine.log`.
- Increase the server-side live log ring to 12,000 events (trimmed to 10,000) and retain up to 20,000 recent lines for the browser log export. Clearly mark when the visible tail omits older lines while the Aether stage/progress monitor continues to show the latest engine state.
- Synchronize Aether's live monitor with discrete engine milestones: track no-op baseline measurement, operator variants and completed rule benchmarks; show completed-work counts separately from the currently running item. Treat the CLI's “Rule performance testing completed” message as output finalization, and mark the run complete only after the subprocess exits successfully.
- Align live progress reporting across RULEST, Rule Ranker, Concentrator, Rulestripper and Rule Minimizer: parse Rule Ranker's custom progress bars, show output-writing/finalization phases, and never treat a RULEST completion banner as process completion. Keep the final job status authoritative to the subprocess exit and run cleanup.
- Emit explicit output-writing and output-saved markers from Rulestripper and Rule Minimizer so their live stage labels reflect the actual artifact write.
- Show the chosen CELF BASE wordlist and cracked-target file names and sizes directly in the Combinatorial panel.
- Raise the fixed and CELF-guided Combinatorial operator-pool ceiling from 160 to 256 while preserving 160 as the default.
- Clear current Concentrator rule inputs and temporary CELF wordlist/target selections when a Concentrator job finishes, without deleting their saved library assets. Protect newly selected inputs from a stale completion poll.
- Expand the Concentrator user guide and add an engineering reference for adjacency-correct bigram counts, trigram backoff, weighted best-first Combo and iterative exact GPU CELF feedback.
- Bump the project version, health endpoint, UI badges, startup banner and static cache-busting keys to 2.9.2.

## 2.9.1 — 2026-12-20

### Concentrator folder import and Extract preview — 2026-12-21

- Add recursive folder selection to Concentrator, uploading supported rule files from nested directories without manual file-by-file selection; raise the collection cap to 512 files while retaining the existing 40 GiB combined limit.
- In Concentrator Extract, allow selecting a parent directory and ticking any combination of its immediate subfolders for one batch upload. Nested files are included, parent-level rule files appear as their own selectable item, and existing 512-file / 40 GiB limits remain enforced.
- Show an automatic Extract preflight count of valid unique rules and duplicate/invalid lines. Use the same rule normalization as the extractor and a disk-backed SQLite index with a small cache to keep preview RAM bounded.

### Performance and Rulestripper follow-up — 2026-12-21

- Reduce CPU-side Stage S preparation by validating and tokenizing external fixed chains once into compact token-id/offset plans; counting and bounded GPU streaming reuse the same plan instead of reparsing the source chains or materializing list-of-lists batches.
- Consolidate Stage-2 source validation into a single spawn-safe shared-memory range pass for atomic rules and imported seed chains. Workers attach to one packed UTF-8 arena and exchange integer ranges plus compact accepted-index/cost/A-string metadata rather than pickled rule strings; retain a serial path for small pools.
- Reuse Stage-2 validation metadata for A-string classification and atom-cost preparation, avoiding repeated seed-chain scans and parser calls. Preallocate known-size compact offset/hash buffers before inserting large Stage-S and Stage-2 pools.
- Bound Stage-S NumPy streaming batches and fill a reusable int32 token buffer directly, avoiding temporary Python list-of-lists and a second conversion copy.
- Rebuild standalone Rulestripper's empirical extraction on OpenCL: inverse TARGET and forward BASE passes, GPU-resident TARGET indexing with full-byte collision checks, exact GPU rule replay and persistent cross-batch chain deduplication. Support all 15 advertised extraction families without CPU extraction fallback; keep packed UTF-8 inputs, compact BASE membership and bounded GPU batches.
- Replace standalone Rulestripper's Python word-length preflight loop with bounded NumPy offset-difference slices. Update its CLI and Control Center to expose GPU batch size instead of CPU worker/chunk controls, and update the About note and decomposition guide to describe the GPU backend and its limits. Optional static toggle/leet seed scaffolding remains host-generated and is separate from empirical BASE/TARGET extraction.
- Add focused regression coverage for shared-memory Stage-2 validation, Stage-S compact plans, Rulestripper GPU dispatch, GPU kernel family wiring and byte-preserving rule output.

- Move Stage-0 candidate replay verification onto the GPU: generated rule chains are applied to their BASE stems and compared byte-for-byte with the same full/trimmed TARGET variant used by the CPU reference path; only verified records reach the host.
- Add exact cross-batch GPU rule deduplication using a 4-byte open-addressed slot table and a bounded byte arena (no probabilistic fingerprint-only equality). Keep a lossless CPU-set fallback if the VRAM arena/table is exhausted or an output batch must be retried.
- Bound Stage-0 dedup VRAM to 144 MiB; on an RTX 3060 Ti the full resident working set is expected to remain below ~200 MiB including BASE and batch buffers. Report arena capacity/usage, table state and device buffer totals in the profiler.
- Disable per-candidate global statistics atomics in ordinary runs; detailed counters are enabled only with `--stage0-profile`, preventing profiling instrumentation from serializing the normal GPU hot path.
- Reduce Python record consumption to unique GPU-verified chains while retaining final Hashcat validator and `py_apply_chain` parity checks on the host. Throttle progress refresh/cache clearing to reduce callback overhead.
- Stage 0 GPU throughput: distribute boundary, reverse/delete, duplicate/fold and insertion candidates across a per-TARGET OpenCL work-group; tune lanes with `--token-strip-local-size` (16/32/64/128).
- Reuse OpenCL batch buffers across the Stage-0 run, reducing driver allocation overhead while keeping host and device memory bounded.
- Add detailed Stage-0 JSON profiling (`--stage0-profile` / `--stage0-profile-path`) with OpenCL event timings, H2D/kernel/readback, host preparation, buffer reuse, per-record CPU decode/validation/apply/dedup timings, fallback timings, initialization costs, and batch percentiles.
- Top-N affix scanning uses bounded, multi-chunk multiprocessing tasks and reports completed TARGET words as chunks return; add `--topn-workers` (0=auto, 1=serial, positive=explicit).
- Replace the competing Top-N heartbeat with one phase-aware progress bar that shows exact affix-scan words/chunks/workers and seed-generation attempts/unique rules; disable the progress heartbeat thread before forking worker processes.
- Use the same affinity- and cgroup-aware CPU availability calculation for Top-N and Stage 0 worker defaults.


## 2.9.0 — 2026-12-20

- Make the GPU-native OpenCL implementation the default Stage-0 Token-Strip backend in the CLI, Control Center and RULEST extractor. Keep `auto` as an explicit GPU-initialization fallback mode and `cpu` as the explicit CPU-only reference path.
- Silence only PyOpenCL's benign `CompilerWarning` during the Stage-0 kernel build; genuine OpenCL compilation failures continue to raise and are reported normally.
- Set the Stage-0 GPU batch default to 32,768 and update the CLI help, Control Center defaults, README and engineering documentation to describe GPU-native candidate generation rather than the retired prefilter path.
- Bump the project version, health endpoint, startup banner, application UI, email utility and documentation index to 2.9.0.

## 2.8.9 — 2026-12-17

- Restore the Stage-0 maximum chunk size to 512 words and the previous 4,096-word aggregate in-flight budget. Eight workers can again process 512-word ranges; larger worker counts share the same aggregate budget rather than being capped at eight.
- Continue RAM-only duplicate reduction across Top-N and Stage 2: Top-N rule deduplication now uses the compact byte/offset index instead of a second full ``set[str]``; multiprocessing Top-N scans dispatch index ranges over inherited/shared wordlists and merge partial Counters as they finish; release scan Counters after constructing the sorted affix inventories; remove temporary long/short/date/popular affix copies.
- Remove Stage-2's per-atom ``dict[str, int]`` cost table. The chain sampler now reads each atom's cost from its existing cost bucket, and hot-atom classification is performed in the same pass using a compact membership index.
- Reuse the Stage-1 atom list as the Stage-2 pool after Stage S instead of keeping a second full list of identical rule references; defer A-string promotion until Stage S has finished consuming its original atom pool. Drop temporary A-string counters and payload inventories after their final consumers.
- Keep A-string payload sampling and processing from creating avoidable list copies; preserve input-list ownership and existing non-mutating helper semantics.

- Complete cleanup of the previously retired RULEST Genetic Algorithm: remove the orphaned implementation, its obsolete regression suite, and the Stage-3 GA engineering note. The supported RULEST pipeline remains Stage 0/1/Stage S/Stage 2 followed by minimization and selection.
- Restore visible pipeline activity logging between extraction stages without changing the version: add timestamped handoff messages for Stage 0, OpenCL initialization, TARGET Bloom build, Stage 1, A-string, Stage S and Stage 2; add one-line heartbeats during long device initialization, Bloom preparation, Top-N generation, external-seed filtering/deduplication, GPU-native Stage-S manifest construction/BASE residency and Stage-2 kernel recompilation. Keep existing progress bars as the primary per-candidate progress display and avoid per-item log spam.
- Reduce Stage-0 peak RAM: keep large shared wordlists on the compact shared fingerprint table instead of promoting them to a full Python ``set[str]``; allow the extractor to consume the Stage-0 result set directly without constructing a sorted duplicate list; remove redundant Stage-0 per-depth chain sets and duplicate chain lists. Automatic Token-Strip worker selection starts with all CPUs available through the process affinity mask and cgroup quota, rather than the host-wide ``multiprocessing.cpu_count()``; it then applies a dynamic available-RAM budget per worker, without a fixed eight-worker ceiling. Stage-0 keeps wordlists in shared byte/offset buffers and scales each worker's range size down as worker count rises, bounding aggregate in-flight candidate work. Unlimited extraction consumes worker result chunks unordered to avoid head-of-line buffering, while capped extraction remains ordered for deterministic prefixes.
- Further reduce Stage-0 parent/worker peak memory without limiting CPU count: keep all single-rule membership in a compact byte arena + ``uint64`` offset/hash index instead of a Python ``set[str]``; avoid materializing another full set for Top-N deduplication and release the compact singles index after its last use. Replace eager Pool ``imap`` result feeding with a bounded ``apply_async`` window of one task per worker, so completed packed result payloads cannot accumulate behind a slow parent consumer. Keep unlimited rule extraction and RAM-only shared-memory operation; no disk backend or fixed eight-worker cap is introduced.
- Fix GPU-native Stage-S and Stage-2 compact-result readbacks for PyOpenCL: size host NumPy destinations to the exact transfer extent and use the buffer-to-host `enqueue_copy` overload without the unsupported `byte_count` keyword; add regression tests for the API contract.
- Add a GPU-native Stage-S A-string generator: raw UTF-8 payload bytes and offsets are uploaded once per batch; insertion positions, append handling and BASE/Bloom evaluation run in OpenCL, and only Bloom-positive rule counts return to the host.
- Add a GPU-native Stage-2 chain generator with device-side cost-aware atom sampling, A-string placement, hot-atom sampling, persistent cross-batch deduplication, BASE/Bloom counting and positive-result compaction. CPU prepares the source atom/cost metadata and manages pipeline budgets; it no longer materializes the generated Stage-2 candidate pool as Python chain strings.
- Stream Stage-S seed-family evaluation by depth and batch for single- and multi-GPU worker modes, reuse resident BASE buffers where available, and avoid re-sending cached BASE data on each worker RPC. Remove the extra flattened copy of the full seed-family set, release Stage-S seed sets before Stage 2, and stop forwarding the unused `prebuilt_sbd` object to GPU workers.
- Move the large built-in Stage-S A–Q candidate expansion to OpenCL: numeric/pattern Cartesian families and date/special E/Q families are represented by compact descriptors and expanded directly into atom-index sequences on the GPU. The host retains only compact manifests, a bounded numeric date table, and source-provided seed chains; it no longer constructs the million-entry SBD string sets.
- Fix Stage-S progress reporting with an exact workload denominator (Cartesian + date + valid external seed rows), phase labels, live counters and ETA; remove interleaved per-200k log messages. Forward progress events from process-isolated GPU workers so multi-GPU mode also shows one global bar instead of waiting for all shards to finish.
- Add live Stage-S processing throughput to A-string, Cartesian, date and external-seed progress bars. Report BASE×candidate comparisons per second (`combos/s`) separately from completed candidate chains per second (`chains/s`), including the aggregated multi-GPU rate; these rates measure end-to-end batch processing rather than Bloom-positive counts.
- Consolidate Stage-S progress reporting to one stage-level progress stream, rather than emitting a separate `1/1` bar for each seed batch. Report unique Bloom-positive chains separately from batch-positive counts.
- Keep the legacy CPU-built SBD path as an explicit compatibility fallback when a device cannot compile or complete the native kernels; abort native multi-GPU merging if any shard fails so incomplete results are never accepted as complete.
- Add multi-GPU Stage-2 budget sharding and deterministic per-worker RNG stream separation; merge identical full-BASE results without double-counting. Bound persistent GPU candidate workspaces by a conservative VRAM planning slice and the device maximum-allocation limit.
- Bump project, health endpoint, UI and startup versions to 2.8.9.
- Separate the Control Center inputs for Stage-S `--seed-rules` and CELF `--celf-seed-rules`; the Stage-S file now feeds only Stage S, while an independently uploaded or library-selected CELF file feeds only CELF. Update the CELF preflight accounting and regression tests for both inputs.
- Add regression coverage for the GPU-native Stage-2 and Stage-S streaming paths.

## 2.8.8 — 2026-12-16

- Increase the global GPU VRAM planning ceiling from 85% to 98% of reported device memory in RULEST and Rule Ranker, leaving 2% nominal headroom. Keep per-allocation checks, preflight warnings, and existing allocation-failure fallbacks; OpenCL-reported global memory is not a measurement of live free VRAM.
- Update the live VRAM estimator, UI labels, runtime diagnostics, health endpoint, startup banner, and project version to 2.8.8.
- Update regression tests to enforce the shared 98% budget in RULEST and Rule Ranker.

## 2026-12-16

### RULEST live VRAM estimator and launch preflight

- Add a live Control Center memory estimator that refreshes when RULEST options, GPU selection, BASE/TARGET inputs, seed rules or user A-string payloads change; show expected and conservative upper peaks, the 98% planning budget, per-device usage, peak buffer breakdown, CELF batch capacity and input/candidate counts.
- Scan selected BASE/TARGET wordlists using RULEST's actual Latin-1 normalization contract, preserving duplicate accepted entries and measuring packed payload bytes; scan A-string payload files with Stage-S UTF-8/whitespace/duplicate semantics and exact expanded rule counts.
- Mirror RULEST's Bloom sizing, TARGET hash-table sizing, CELF batch/scratch sizing, BASE residency thresholds and extraction workspace formulas in a standalone estimator module. Mark generated candidate pools and driver-private allocations as estimates rather than presenting them as exact measurements.
- Check known fixed OpenCL buffers against `CL_DEVICE_MAX_MEM_ALLOC_SIZE`, report the largest estimated candidate allocation separately, block launch for known fixed-buffer violations or invalid inputs, and request confirmation when the conservative VRAM budget or estimated per-buffer limit may be exceeded.
- Re-run the same preflight on the server immediately before launch, include multi-GPU worst-device planning, expose OpenCL max-allocation diagnostics and account for optional experimental CELF lazy bitmap epoch buffers.
- Add regression coverage for file scanning, RTX 3060 Ti / 45M TARGET sizing, per-allocation limits, multi-GPU selection, lazy bitmap buffers and UI launch preflight.

### GPU-resident CELF TARGET hash-table construction

- Move TARGET FNV-1a fingerprinting and indexed open-addressing insertion from NumPy/host RAM into OpenCL kernels using 32-bit atomic slot claims; preserve the existing SplitMix64 slot function and exact byte comparison during CELF lookup.
- Build the occupied bitmap on-device and initialize the active bitmap with a device-to-device copy. Keep the slot-to-target and target-to-slot maps in VRAM instead of retaining table-sized host mirrors.
- Gather winner target IDs and clear selected target IDs through GPU kernels; restore the active bitmap directly from the immutable GPU bitmap.
- Continue uploading the packed TARGET byte payload and its source offsets/lengths from host memory; derived hash-table structures are now created and retained in VRAM.
- Add OpenCL source regression checks for the GPU builder, bitmap generation, device-side maps and shared FNV-1a/SplitMix64 constants.

### Configurable A-string count in Stage-2 random chains

- Add a Control Center selector for one or two A-string atoms in Stage-2 random A-bearing chains; the default remains one to preserve existing behavior.
- Add `--stage2-a-chain-max-a-strings` and `RULEST_STAGE2_A_CHAIN_MAX_A_STRINGS` (accepted values: `1` or `2`) and validate the setting in the web API.
- When two are selected, rotate the pair across every possible chain-position combination, prefer distinct A-string atoms, and reserve the correct minimum operation cost for both A-string and ordinary positions. Depth-two chains may consist of two A-string atoms; explicit seed chains and standalone A-string candidates remain unchanged.
- Add regression coverage for two-A-string chains, position coverage, depth-two behavior, CLI forwarding, and UI selection.

## 2026-12-09

### Stage-2 A-string position coverage and final export headers

- Distribute A-bearing Stage-2 chain attempts round-robin across every chain slot, including the first, intermediate and terminal positions. Advance the position cursor on each forced attempt so rejected or duplicate candidates do not pin sampling to one position.
- Report A-string support in the final ruleset header only when the exported rules actually contain A-string operators; include the exported A-string rule count, the Hashcat 8.1.0+ `AN"STR"` requirement, the implemented CPU/OpenCL byte-oriented insertion backend, and the UTF-8-byte position semantics.
- Remove candidate-stage A-string counters and CELF selection claims from the final header so it does not describe A-string candidates that were not exported.
- Add regression tests for round-robin A-string placement at chain depths 2 and 3, plus final headers with and without exported A-string rules.

### Stage-2 A-string chain sampling balance

- Added a configurable limit for A-string atoms used when composing random Stage-2 chains through `RULEST_STAGE2_A_CHAIN_ATOM_LIMIT` (default: `8192`; `0` selects all eligible A-string atoms).
- Prioritized the curated A-string sampling pool using single-rule Bloom-hit counts: 75% of the available sample budget is assigned to higher-hit atoms, while the remaining 25% is reserved for random exploration.
- Preserved A-string atoms explicitly referenced by imported seed chains, even when their inclusion exceeds the configured sampling limit.
- Added `RULEST_STAGE2_A_CHAIN_FRACTION` (default: `0.15`) to control the share of Stage-2 generation attempts reserved for chains containing an intermediate-position A-string atom. The effective probability is capped at 50%.
- Changed the non-forced random-chain sampler to use ordinary atoms only when an ordinary atom pool is available, preventing A-string-heavy source pools from dominating ordinary chain generation.
- Retained all validated A-string atoms in the Stage-2 source candidate pool and as standalone candidate rules; the sampling limit affects random chain composition only, not candidate eligibility.
- Added regression tests covering hit-prioritized sampling, random exploration, explicit seed preservation, standalone A-atom retention, and ordinary-only generation when the A-chain fraction is set to zero.

### Stage-S custom seed atom-pool completeness

- Include valid custom/seed-file chain tokens when preparing the compact Stage-S GPU atom pool, alongside Stage-1 source atoms.
- Pass the custom seed-chain source to single-GPU and multi-GPU workers once, avoiding a full scan/rebuild of the approximately 1.8M Stage-S chain set when a custom-only token is encountered.
- Preserve the strict missing-token fallback for unexpected inputs not represented by either source pool.

### CELF selection defaults and diagnostics

- Set RULEST CLI and web UI default selection mode to greedy CELF; frequency sorting remains available as an explicit alternative.
- Keep the default CELF selection budget at `0` (unlimited, continue to exact marginal-coverage saturation).
- Clarified that the 150,000 Top-N seed cap is independent and does not limit the final CELF ruleset.
- Added logs for the CELF input candidate count, effective budget, selected count, exact TARGET coverage, and selection stop reason.

## 2.8.7 — 2026-12-09

- Add reusable user A-string payload files to RULEST Stage S. Files are stored in their own library category, accept UTF-8 text with one literal payload per line (including extensionless filenames), preserve payload whitespace, and validate the 1–31 UTF-8 byte boundary.
- Expand user payloads across every Hashcat-valid A-string insertion position plus append, then evaluate them against the BASE→TARGET Bloom filter. User payloads continue to run when built-in seeds or the curated built-in A-string inventory are disabled.
- Add an independent Control Center upload/saved-file selector. The explicit “Disable built-in A-string generation” switch disables only the curated built-in inventory, while uploaded payload files continue to be expanded and Bloom-tested; the UI also displays the ENABLED/DISABLED state.
- Remove the fixed global ceiling on generated Stage-S A-string rules. The Control Center and CLI now use `0` (default) for unlimited generation, while a positive value provides an optional shared cap across uploaded payloads and the built-in inventory; user payloads retain priority.
- Keep A-string candidate expansion streamed in bounded GPU batches, so unlimited mode does not materialize the full expanded rule set in memory.
- Validate uploaded UTF-8 payload files without restricting their total expanded rule count to the built-in inventory size.
- Reuse compact validated atom pools across Stage S and Stage 2 instead of retokenizing million-entry seed/candidate chain pools. Stage 2 derives its atom index from validated source rules and shares it with multi-GPU workers; a strict missing-token fallback rebuilds the exact pool from chains for custom inputs. Stage-2 atom-cost preparation also classifies A-string operators and operation costs in one parser pass.
- Raise the global GPU VRAM planning budget to 85% of reported device memory in RULEST and Rule Ranker, retaining 15% headroom and existing allocation-failure fallbacks; log output now labels the value as a budget rather than free VRAM.

## v2.8.6 — 2026-12-06

- Removed the RULEST Genetic Algorithm stage and its CLI, Web UI, GPU bitmap-evaluation path and tests after observed degradation in generated ruleset quality. The supported extraction pipeline now ends after Stage 2 before minimization/selection.
- Persisted authenticated sessions in `security.sqlite3` (storing hashed session identifiers) so requests handled across app workers or restarts share the same login state; logout and password changes revoke persisted sessions.
- Stopped automatic navigation on authentication mismatches: keep the current page open, pause polling, and offer explicit sign-in/retry actions so redirect loops cannot prevent inspection.
- Reduced SQLite session-lock contention by making `get_session()` read-only, initializing the security schema once per database path, and pruning expired sessions only when creating a session; enabled WAL for concurrent status/API requests.
- Added a concurrent authentication/status-poll regression test and cache-busted the login, app, helper and stylesheet assets.
- Made auth bootstrap failures diagnosable: added a public SQLite-independent `/api/health` probe, report HTTP status/content type/body for non-JSON or failed auth responses, and return structured JSON `503 server_busy` responses with `Retry-After` when the bounded HTTP server reaches its connection limit.
- Raised the default bounded HTTP concurrency from 16 to 32 (still capped at 64 and configurable) to reduce transient auth/API starvation under concurrent UI requests and uploads.
- Restored the missing `#depth-grid` workspace container used by `initDepthOverrides()`, added null-safe depth-override setup, and separated authentication-request diagnostics from workspace initialization errors so DOM failures are not misreported as auth endpoint outages.

## v2.8.5 — 2026-12-06

### Optional aggressive truncation rule filter

- Added an optional, off-by-default filter that drops any rule whose chain contains `x` (extract, `xNM`), `O` (omit, `ONM`) or `'` (truncate-at-position, `'N`). These three commands take numeric position arguments and expand combinatorially, so once a run includes them they tend to dominate a generated or imported candidate pool. `[` and `]` (shift buffer left/right by one character, no position argument) are left unaffected.
- Enforced the filter at `HashcatRuleValidator.validate_rule_for_gpu()`, the single choke point already used by Stage 0/1 atomic rule generation, Stage S, Stage 2 chain search, Token-Strip, Top-N seed generation and RULEST Rulestripper, so enabling it keeps these rules out of every stage with no per-call-site changes.
- Applied the same filter to `--celf-seed-rules` import (`load_celf_seed_rules`), so an imported curated rule file is also filtered before its candidates are counted toward `--celf-seed-max-rules` or handed to CELF; added a dedicated `aggressive_truncation` stat, reported as `aggressive_truncation_excluded=N` in the CELF seed status log when nonzero.
- Added the `--exclude-aggressive-truncation` CLI flag (off by default in RULEST) and a matching "Exclude aggressive truncation rules" toggle in the RULEST web UI, next to "Allow reject rules".
- Enabled aggressive-truncation exclusion by default in the standalone Rulestripper UI and CLI. Its checkbox starts checked; `--no-exclude-aggressive-truncation` explicitly opts back in to `x`, `O` and `'` chains. The shared extraction API also defaults to filtering, including spawned workers and final export.
- Replaced `argparse.BooleanOptionalAction` in the standalone Rulestripper CLI with explicit mutually exclusive enable/disable flags, preserving the default-on policy on older Python `argparse` versions.
- Concentrator and Rule Minimizer are separate tools with their own pipelines and are not affected.

### Byte-safe Unicode previews

- Rule Helper displays valid UTF-8 normally and invalid raw bytes as `\xNN`, without changing the underlying bytes. Added regression coverage for byte-safe previews.

### Unified Hashcat rule limits

- Standardized ordinary `.rule` import and export across RULEOPS using the shared Hashcat parser and validator: a maximum of **31 expanded operations per complete rule** and a default maximum source-line length of **255 UTF-8 bytes**, excluding CR/LF.
- Applied byte-based validation consistently to Concentrator, Rule Minimizer, Rule Helper, Rule Ranker/CELF, Aether, CELF seed import and RULEST chain construction.
- Rejected invalid and oversized rules instead of silently truncating source lines or generated chain output.
- Aligned 256-byte internal buffers to accommodate 255 source bytes plus the terminating NUL byte.
- Counted UTF-8 operand bytes as expanded Hashcat operations for `$`, `^`, `i`, `o`, `v` and `A`.
- Added regression coverage for byte-expanded operation limits, including rejection of rules exceeding 31 operations even when their source lines remain below 255 bytes.
- Added frontend Rule Helper byte validation and updated the corresponding validation, user, minimizer, Aether and project README documentation.

### RULEST profiling and performance documentation refresh

- Documented the RULEST `--profile` switch, the unified per-stage wall-clock
  table and the OpenCL event fields (host allocation/enqueue, kernel, H2D, D2H
  and synchronization wait). Clarified that `--topn-profile` is a PCFG input,
  not execution profiling.
- Added the 2026-12-02 integrated RULEST run observations to the minimizer and
  memory guides: 1,029,737 candidates, 50 progressive probes, eight workers,
  offset-indexed in-memory processing and an approximately 81-second
  minimization interval.
- Distinguished loader-reported shared-memory reservations from process/worker
  RSS and from separately logged Bloom/GPU workspace sizing messages.
- Split Concentrator's independent large-ruleset deduplication notes into a
  dedicated engineering page, keeping them separate from Rule Minimizer docs.
- Updated minimizer memory documentation for the UTF-8 rule blob, offset table,
  shared-memory workers, `memoryview` lookup and bounded signature compaction.
- Removed obsolete storage-backend wording from the Rule Minimizer guide; the
  standalone and integrated minimizers are documented as in-memory paths.
- Marked the 2026-12-02 `engine.log` as a progress log rather than a complete
  `--profile` capture because it contains no `[PROFILE]` table or OpenCL event
  breakdown. Preserved distinct dated run reports without claiming a
  cross-workload speedup.
- Replaced the current performance reference with the 2026-12-05
  `engine(1).log` execution profile: 30:00 total engine wall time; CELF 12:07
  (40.4%); Stage 0 3:41; Stage S 3:07; Stage 2 2:07; and integrated
  minimization 1:05 for 1,612,586 candidates on 12 workers.
- Marked the 2026-12-02 timings as pre-acceleration history, not the current
  baseline. Added CELF CPU/OpenCL accounting, minimizer phase
  timings and explicit RSS measurement limitations from the 2026-12-05 log.

### Python 3.9 CLI compatibility

- Postponed CLI type-annotation evaluation in `rulest/cli.py` so PEP 604 annotations such as `str | None` do not raise a runtime `TypeError` on the Python 3.9 baseline.
- Replaced the standalone Rulestripper boolean CLI action with explicit `--exclude-aggressive-truncation` / `--no-exclude-aggressive-truncation` flags so older `argparse` versions work while filtering stays enabled by default.
- Replaced `argparse.BooleanOptionalAction` in the standalone Rulestripper with explicit mutually exclusive `--exclude-aggressive-truncation` / `--no-exclude-aggressive-truncation` flags, keeping truncation filtering enabled by default on older Python deployments.
- Added regression coverage for postponed PEP 604 annotations and Rulestripper CLI option defaults/opt-out behavior.

## v2.8.0 — 2026-12-06

### Hashcat 8.1 A-string position validation
- Enforce Hashcat's byte-oriented A-string boundary: for a payload of `L` UTF-8 bytes, non-append positions are limited to `0..(36-L)`; append `z` remains available.
- Replace the previous invalid fixed 37-position expansion with **196,810 Hashcat-valid rules** across the existing 5,775 payloads. The former 213,675 count included 16,865 position/payload combinations Hashcat rejects.
- Apply variable per-payload rule budgeting consistently in Stage S, GPU batching, multi-GPU dispatch, parser/builder validation, CLI/UI limits and documentation.
- Add regression coverage for upper legal positions, too-long operands at high positions, UTF-8 byte lengths and streamed batch accounting.

### A-string rule-file interoperability and chain validation

- Serialize safe A-string operands as literal UTF-8 instead of expanding every payload byte into `\xHH`. This keeps Unicode/emoji readable and avoids needless line-length inflation for downstream rule-file readers; backslashes, controls, and invalid UTF-8 retain the escaped-byte fallback. Payload operation counts remain UTF-8-byte based, not Unicode-code-point based.
- Increase Concentrator's default maximum input rule-line length from 31 to 255 UTF-8 bytes in the CLI, interactive settings, Control Center and validation helper. This is only a source-line/buffer bound; the independent Hashcat limit of 31 rule operations is still enforced by the canonical parser.
- Enforce the aggregate 31-operation limit when Stage 2 builds random A-containing chains, when it accepts external seed chains, and during CELF candidate preflight. Byte-expensive A operands can remain eligible as single atoms or in shorter chains instead of creating over-budget exports.
- Add run diagnostics showing representative Bloom-positive A atoms, A-containing Stage-2 hits, A-containing candidates before/after minimization, and the number of A candidates that pass CELF's Hashcat-format preflight.
- Add regression tests for literal UTF-8 serialization, escaped fallback, byte-counted limits, 255-byte Concentrator input, Stage-2 generation and CELF filtering.

### RULEST Stage-S / Stage-2 OpenCL throughput pass

- Map adjacent OpenCL work-items across adjacent BASE words (the dominant contiguous-memory dimension) and map rules/chains to the second NDRange dimension. This avoids under-filled work-groups when a rule or chain batch is smaller than the configured local size.
- Keep Stage-S A-string and count-only chain counters on per-hit atomics. Bloom-positive rates are sparse in the expected workload, so avoid local-memory reductions and their repeated work-group barriers; still eliminate per-hit text/word-index output records and their transfers.
- Remove per-work-item private copies of packed rule atoms. The shared OpenCL `apply()` routine now reads an atom directly from the packed global rule buffer, reducing private scratch usage in Stage 1, chain search, exact recovery and CELF.
- Hash Stage-S A-string insertions directly from the BASE prefix, raw UTF-8 payload and BASE suffix. The specialized path no longer materializes a 512-byte private output array solely to perform the Bloom check; its byte order and Bloom seeds remain identical to the regular path.
- Keep existing rule semantics, Bloom tests, hit counts, bounded uploads and VRAM-resident BASE handling. Add OpenCL source compilation and regression checks for the new mapping, barrier-free count-only path and direct-global rule application. Physical GPU throughput must still be benchmarked on the target device.

### Bloom-positive A-string flow through Stage 2 and CELF

- Promote only Stage-S A-string atoms with one or more BASE→TARGET Bloom hits into the Stage-2 atomic pool and random-chain generator. Their hit counts are merged into the single-rule counter so successful A atoms can become hot Stage-2 building blocks. The full curated inventory is never copied into Stage 2.
- Include A-string atoms in GPU atomic-rule pools by default and require strict chain-index resolution before execution. This prevents a missing A token from silently becoming index `-1` and producing a truncated/space-padded chain result.
- Keep A-string generation isolated from Stage 0 / Token-Strip and Stage 1. Stage S remains the sole automatic generator; only its Bloom-positive results flow into Stage 2 and CELF.
- Update the RULEST guide, README and Hashcat validation reference; add regression tests for promotion, Stage-2 chain generation, strict A-token indexing.

### RULEST GPU chain-count and BASE-residency optimization

- Route Stage-S numeric seed chains and Stage 2 through the existing OpenCL count-only chain kernel. Keep one device-side counter per chain rather than writing and decoding a text/word-index record for every hit; preserve canonical chain keys and duplicate-input Counter semantics.
- Reuse the count-only kernel across the full BASE when the flattened BASE arrays can safely remain resident in VRAM. If the device budget or per-allocation limit is insufficient, continue with bounded word-slice uploads and aggregate the per-slice counters.
- Extend the single-rule kernel with a word offset so Stage 1 and Stage-S A-string batches can address slices of a resident BASE allocation without retransferring the BASE arrays for each launch. Retain the previous bounded upload path as fallback.
- Report whether BASE is resident (`base=VRAM`) or streamed (`base=stream`) in progress output. Add regression tests for count-only aggregation, canonical duplicates, resident/fallback dispatch and offset-based single-rule batches.
- Documented the execution paths and benchmark caveats in `docs/engineering/PERFORMANCE_DIAGNOSTICS.md`. Hardware speedup is not claimed without an RTX/OpenCL benchmark.

### Expanded Stage-S A-string Unicode inventory

- Expanded the fixed A-string inventory from the initial 709 payloads / 26,233 rules to **5,775 UTF-8 payloads / 213,675 theoretical positional combinations**. This was the pre-Hashcat-position-validation count; the current valid inventory is 196,810 rules (see the Unreleased correction above).
- Added curated multilingual phrases, additional common strings, composed emoji sequences, all assigned symbol-category characters from the selected emoji blocks, 1,200 sampled Unicode symbols/punctuation marks and 1,200 letters sampled across major writing systems. Freeze the Unicode 15.1 code-point selections in a data module so the UI/CLI rule cap is identical across Python builds.
- Interleave text, emoji, symbol and script groups so the default inventory covers every category instead of exhausting the budget on one group. The original implementation expanded every payload to all 37 syntactic positions; Hashcat-valid position filtering is documented in the Unreleased correction above.
- Keep runtime bounded by streaming batches; do not mine TARGET or materialize the complete expanded rule family. Update the CLI, Control Center defaults/range, guide and regression tests.
- Added an English reference at `docs/guides/A_STRING_GENERATION.md` containing the complete curated payload lists, source collection counts, frozen Unicode code-point mappings, rotation schedule and filtering rules. Linked it from the documentation index and the RULEST user guide.

### Hashcat 8.1 A-string support and Stage-S-only candidate generation

- Keep `AN<delimiter>STR<delimiter>` as a supported Hashcat 8.1 rule atom in the shared parser, tokenizer and validator. Parsing preserves embedded whitespace, custom delimiters, literal UTF-8 payloads and `\xHH` byte escapes; payload positions and lengths remain byte-oriented and subject to Hashcat's 31-operation rule limit.
- Preserve execution for explicitly supplied A-string rules in the CPU interpreters used by RULEST, Rule Helper preview, Rulestripper replay, Rule Minimizer and Concentrator, and in the OpenCL interpreters used by RULEST, Rule Ranker/CELF and Aether. Rulestripper can replay supplied A-string atoms but deliberately does not reverse-extract every possible inserted substring.
- Generate automatic A-string candidates only in RULEST's dedicated **Stage S · A-String Insertion** family. Stage 0 / Token-Strip does not generate A-string candidates, and the generated Stage-S family is not injected into the Stage-1 atomic sweep. Explicit A-string rules supplied by the user remain valid inputs and can be evaluated through the normal supported single-rule paths.
- Generate A-string payloads only from a fixed, priority-ordered inventory of popular password phrases, keyboard patterns, years, common date strings, emoji and popular Unicode symbols. The current inventory contains 5,775 UTF-8 payloads and expands to **196,810 Hashcat-valid positional rules**; arbitrary TARGET words, substrings and multi-word windows are never scanned or mined.
- Set the Stage-S A-string rule budget to the size of the fixed inventory (default/maximum **196,810**, with `0` disabling this family). Keep `--token-strip-max-rules` independent for ordinary Stage-0 rules, but remove its former **2,500,000** default ceiling: `0` (default) now means unlimited, while a positive value remains an optional early-stop cap. Update the Control Center with the bounded A-string inventory and the unlimited-by-default Token-Strip control.
- Stream the Stage-S family to OpenCL in bounded batches. Multi-GPU runs shard compact payloads across devices, and BASE/Bloom buffers are reused between batches instead of materializing or uploading the complete expanded rule family at once.
- Score generated A-string candidates in their dedicated Stage-S GPU pass and merge their hit counts into the run results. Promote only Bloom-positive A-string atoms into the Stage-2 rule pool so they can be sampled in chain generation. This generation path remains separate from Rule Ranker/CELF execution of explicitly supplied A-string candidates.
- Added regression coverage for parsing and execution, Stage-S-only generation, static curated candidate selection, UTF-8 emoji/symbol payloads, Token-Strip isolation and unlimited mode, explicit user-supplied A rules, batch streaming, multi-GPU dispatch and OpenCL interpreter parity.

### Documentation

- Added a dedicated Rule Minimizer guide with probe-signature semantics, byte-level `L` / `BNX` collision example, CLI/UI usage, Unicode mode and interpreter limitations. Added direct Rule Minimizer and Rulestripper documentation links to the HTML documentation index.

### GPU/CPU throughput and pipeline diagnostics
- Consolidate the Stage-S / Stage-2 GPU throughput path around BASE residency, count-only chain evaluation, adjacent BASE-word work-item mapping and direct packed-rule atom reads; retain bounded streaming fallbacks when VRAM limits prevent residency.
- Prepare Stage-2 atom byte-cost buckets and cumulative weighted-pick tables once per run instead of reparsing the atomic pool and recomputing eligible bucket totals for every sampled atom. Enforce the aggregate Hashcat 31-operation budget throughout chain generation and expose activity during seed import, per-depth generation and GPU-index setup.
- Make Stage-2 seed provenance mutually exclusive (Top-N, custom, Stage-0, other) and report unique totals separately. Rename A-string hit diagnostics so Bloom-positive A atoms are not confused with multi-rule seed chains; report their eligibility for Stage 2 and the zero-hit filtering policy explicitly.
- Extend minimizer records to retain parsed chain depth and hit counts through signature compaction, avoiding a second per-candidate parse during final collision resolution. Raise the worker ceiling to 12 (still clamped to available CPU capacity) and report setup, pool startup, signature, sort/compact, final-resolution, survivor-build and cleanup times.
- Add activity heartbeats around long Stage-2 seed/pool preparation, GPU-index preparation, minimizer compaction and worker startup/cleanup; print stage start/completion markers under profiling. Add explicit per-stage A-string / seed-source diagnostics.
- Update performance diagnostics with the user-supplied RTX 3060 Ti profile, baseline ratios, wall-clock breakdown and measurement caveats. Bump application, CLI and web UI version/cache labels to 2.8.0.

### Historical pre-acceleration profile snapshot (superseded; not the current baseline)

The measurements in this historical snapshot predate the 2026-12-05
post-acceleration profile recorded above. Keep them only as version-history
context; use the 2026-12-05 profile for current performance diagnostics.
- Stage 1: 3.405 G combinations/s (prior baseline 0.900 G/s; 3.78×).
- Stage S numeric seed pass: 1.4 G combinations/s (prior baseline 0.500 G/s; 2.80×). The separate A-string pass scanned 15.718 B BASE×rule combinations in approximately four seconds and produced 23,450 Bloom-positive atoms.
- Stage 2: 1.3 G combinations/s (prior baseline 0.250 G/s; 5.20×); wall time 5:20, including about 100.7 s of measured GPU kernel time and substantial host-side chain preparation.
- Earlier minimization measurement (pre-acceleration): 8:21 for 1,482,984 candidates; 1,173,409 retained and 309,575 removed (20.9%). This is superseded by the 2026-12-05 profile above, which records 65.04 s for 1,612,586 candidates on 12 workers with phase timings. Do not use the older 8:21 value as the current minimizer baseline.

## v2.7.0 — 2026-12-02

### Hashcat 8.1 NnXY support across RULEOPS

- Implemented `NnXY` (replace the zero-based nth occurrence of `X` with `Y`) in the RULEST and Rulestripper CPU interpreters, Rule Minimizer, and Concentrator.
- Enabled NnXY in RULEST, Aether, Rule Ranker and CELF OpenCL interpreters and GPU-rule validation; added NnXY generation and CPU parity regression vectors.
- Extended Concentrator's expanded-rule formatter/parser and Aether preflight validation for the three-operand command.
- Updated the About Rule Helper description and expanded the About Tag Cloud with N-th replacement, occurrence, validation, OpenCL and Hashcat 8.1 topics.
- Added regression coverage for valid and malformed NnXY commands, missing occurrences, base-36 index A, combined chains and About-page copy.
- Corrected RULEST's reverse-fill OpenCL implementation of `vNX` so inserted bytes appear after each Nth input byte; expanded GPU parity vectors for N=1, 2, 3 and non-divisible lengths.

### Published ruleset quality benchmark

- Added an English, charted comparison of RULEOPS-attributed rulesets against the remaining entries in the A113L benchmark, stratified by ruleset size and tool family. Included nine Sapphire rulesets as Concentrator-derived based on project-owner provenance clarification; documented source revision, duplicate rows, assumptions and limitations. See [Ruleset quality benchmark](engineering/RULESET_QUALITY_BENCHMARK.md).

### Independent Persistent Run Archive scrollbars

- Added a separate, keyboard-accessible scroll region to each tool category in **PERSISTENT RUN ARCHIVE**, keeping long histories from scrolling the other tools.
- Added category-specific scrollbar colors for RULEST, Rule Ranker, Concentrator, Rulestripper, Rule Minimizer and Aether, with compact viewport-aware heights and updated frontend cache keys.

### RULEST expanded output format

- Added a RULEST output-format selector for compact Hashcat lines or Concentrator-style expanded operator spacing, available in both CLI and Control Center UI.
- Unified Hashcat operator tokenization between RULEST and Concentrator and included RULEST's `v`/`B` extended operators so expanded output does not silently omit them.

### Explicit RULEST CELF seed logging

- Added startup log messages that always state whether optional CELF seed injection is disabled, enabled, or configured for Stage S only. Enabled imports now report source files, accepted rules, scanned lines, validation rejects, duplicates, depth rejects and limit status, including when zero rules are accepted.
- Added a post-merge summary showing how many external rules were added, how many already existed in extraction, and the final CELF candidate-pool size. Early cancellation before CELF selection is now reported explicitly.

### English user guide for all RULEOPS tools

- Added the complete English CLI + UI guide covering all Control Center tools, standalone CLI utilities, common run/storage workflows, example pipelines and troubleshooting.
- Replaced the earlier Polish-language guide and updated the project README, documentation index and project website links.

### Documentation structure and consolidation

- Reorganized `docs/` into user guides, engineering references and operations documentation, with a central index and updated project-site links.
- Consolidated overlapping CELF, profiling and fix notes into canonical RULEST / Rule Ranker references; removed redundant standalone notes and the duplicated commit digest.
- Corrected stale documentation about wordlist duplicate preservation, Rule Ranker GPU CELF scoring and installation commands.



### Curated RULEST CELF seed candidates

- Added `--celf-seed-rules` / `--celf-seed-max-rules` to import validated, deduplicated rules from one or more curated files into RULEST's CELF candidate pool. Imported rules receive the normal exact marginal-coverage scoring; they are not preselected. The default cap is 1,000, but there is no fixed upper bound: any positive integer is accepted. Added an opt-in web UI toggle that reuses the uploaded Custom seed rules file for CELF, with upload and saved-library selectors directly in Rule selection.
- Added loader regression tests for validation, depth filtering, duplicate handling, candidate caps, imports above 1,000 rules and missing input files.

### Aether report export and validation improvements

- Added a configurable rule count to interactive Aether HTML report downloads. Users can choose how many of the fastest rules to export directly from the report; the export is independent of the optimization setting. Commit: [56c8ac5](https://github.com/A113L/RULEOPS/commit/56c8ac5e6679f707d0ae9c345f3d6a60a0eb9d77).
- Deferred full rule validation until optimized-rule generation. Uploading or selecting a reusable rule file no longer runs the expensive full validation path, avoiding unnecessary delays and upload timeouts. Commits: [aec1a23](https://github.com/A113L/RULEOPS/commit/aec1a2335abe069451a9776b0af51990f31a94b6), [b117348](https://github.com/A113L/RULEOPS/commit/b11734898534fe0276f27aa44a72bd93d1f8dae7).
- Reworked Aether opcode heatmap to benchmark individual one-command rules on the GPU and subtract the no-op baseline; results are grouped by operator and saved to a separate JSON report. Up to four argument variants per operator are sampled to keep profiling bounded.

### Aether Hashcat 8 rule-chain support

- Replaced Aether's one-operation-only kernel dispatch with a sequential OpenCL rule interpreter, allowing supported multi-command Hashcat `-r` lines to execute as complete chains.
- Enabled Aether benchmarking for Hashcat 8.0 `h`, `H`, `S`, `vNX`, and `BNX` operators, including their use inside supported rule chains.
- Expanded the packed rule buffer to 256 bytes so up to 31 three-byte operations are not silently truncated.
- Aligned CLI and directory discovery with the web uploader: `.rule`, `.rules`, `.hr`, `.hashcat`, and `.txt` files are now accepted case-insensitively.
- Updated Aether preflight validation and UI copy to distinguish malformed rules, CLI-only rules, and valid commands not yet implemented by the Aether interpreter.
- Kept unsupported commands out of benchmark results rather than timing them as identity/no-op transformations.

> [← Documentation index](README.md)


## 2026-11-25 — RULEOPS storage quota

- Increased the default aggregate RULEOPS data-storage quota from 10 GiB to 50 GiB. The `RULEOPS_MAX_DATA_STORAGE_BYTES` environment variable can still override the default.

## 2026-11-25 — Absolute file paths in persistent Run storage

- Persistent run history now records the absolute server-side path for each selected input, separately from its display filename and dataset fingerprint.
- Run-history artifact details display absolute paths while retaining relative artifact identifiers for safe preview and download routes.
- Older run manifests remain readable; when they do not contain a recorded input path, the UI clearly marks that path as unavailable.

## 2026-11-25 — Rulestripper: Hashcat 8 extraction modes

- Added reverse extraction for `h` and `H` by decoding lowercase and uppercase hexadecimal output back into BASE candidates.
- Added reverse extraction for `S` using the same byte-level keyboard mapping as Hashcat (the mapping is self-inverse).
- Added reverse extraction for `vNX`, including the terminal inserted byte when the source length is divisible by `N`; `N` supports Hashcat base-36 values 1–35.
- Kept extraction bounded to direct, single-operator matches and verified every candidate by reapplying the generated rule.

## v2.6.5 — Hashcat 8 rule operators across CPU and GPU engines

- Added byte-exact support for Hashcat 8 operators `h` (lowercase hexadecimal),
  `H` (uppercase hexadecimal), `S` (keyboard Shift Case), `vNX` (insert a byte
  after every N input bytes, including a terminal insertion when divisible),
  and `BNX` (add the operand byte modulo 256 at base-36 position N).
- Centralized the byte-level Python semantics in `hashcat_rule_ops.py` and
  aligned RULEST, Rulestripper, Concentrator and Rule Minimizer interpreters.
- Extended the RULEST OpenCL rule-chain kernel and atomic rule generator, both
  Rule Ranker OpenCL kernels, and the Aether OpenCL benchmark kernel.
- Updated Rule Ranker validation so valid `vNX` rules are no longer discarded
  and the five new operators pass the legacy Ranker and current CELF paths.
- Completed Aether preflight validation for the new operators. It benchmarks
  supported single-operation rules and continues to report malformed, CLI-only
  and valid-but-not-benchmarkable rules separately with source line numbers.
- Added CPU semantic, validator, generator and kernel-source regression tests.

## v2.6.5 — Aether Hashcat rule validation and benchmark safety

- Added a Hashcat 8 rule-file preflight validator before Aether GPU timing. It
  reports malformed rules, `-j/-k`-only commands and valid Hashcat commands
  that the current Aether kernel does not implement as separate categories.
- Aether benchmarks only the explicitly supported single-operation subset;
  valid chained rules are reported as unsupported by the current kernel rather
  than receiving misleading timings.
- The Aether upload UI and reusable-library selection show validation counts;
  line-numbered JSON and text reports are saved with each benchmark output.
- Preserved literal `#` and whitespace operands instead of truncating rule
  commands as inline comments, and corrected Hashcat `E` title-case behavior.
- Fixed `_sorted.rule` output so performance metadata is written as standalone
  comment lines and never appended to executable Hashcat rule commands.

## v2.6.5 — Aether run-history unification

- Removed Aether's separate persistent history panel and dedicated history API; previous Aether benchmarks now appear in the shared **Run storage** page alongside every other tool.
- New Aether runs write the common run-history manifest, including per-input output stems and rule counts, so multi-file benchmarks remain grouped by their original rule filenames.
- Migrated existing `.aether-run.json` folders into the unified Run storage view without rewriting or discarding their saved results.
- Unified preview, artifact downloads, whole-run ZIP downloads and run-folder deletion through the shared Run storage endpoints. Aether artifact details are filtered to the selected rule file, while ZIP and deletion actions clearly apply to the complete multi-input run folder.
- Kept the live Aether benchmark gallery for the current run; only persistent history moved to Run storage.


## 2026-11-24 — Persistent run history for the other tools (v2.6.5 follow-up)

- Added a persistent archive to the Run storage page for RULEST, Rule Ranker,
  Concentrator, Rulestripper and Rule Minimizer. Aether remains in its dedicated
  gallery and is intentionally excluded from this shared history.
- Grouped saved runs first by tool and then by the relevant rule filename or
  primary input: RULEST seed rules (or built-in/generated seeds plus TARGET),
  Ranker source rules/CSV, each Concentrator input ruleset, Rulestripper TARGET
  wordlist, and Minimizer input ruleset.
- Added per-run detail pages with safely previewable artifacts, individual
  downloads, status and storage metadata, plus a guarded action to delete one
  complete run folder.
- Added a one-click ZIP download for all artifacts in a selected run; the
  action is enabled only after that run has finished and has saved outputs.
- Added a small run-history manifest alongside the existing dataset fingerprint
  manifest. It records display names and lifecycle status without duplicating
  generated artifacts; older runs continue to use the existing manifest or
  saved command-log inference where available.
- Kept global run-storage cleanup and Aether history behavior separate. Shared
  history preview/download and delete routes enforce authenticated/CSRF access,
  direct `runs/` child validation, regular-file checks, symlink rejection and
  active-job storage locks.
- The Aether separation described above was superseded by the later v2.6.5
  run-history unification entry at the top of this changelog.

## 2026-11-24 — Persistent Aether benchmark gallery (v2.6.5 follow-up)

- Added a persistent Aether run archive backed by the existing `runs/` storage
  folders. Previous benchmark sessions remain available after page reloads and
  application restarts, with each uploaded rule filename shown as a direct link
  to that file's saved charts, interactive report and downloadable artifacts.
- Added a per-run folder deletion action with server-side run identity checks,
  symlink-safe file access, CSRF protection and safeguards against deleting
  storage while a job or upload is active.
- Kept the all-artifacts ZIP download in the existing Aether output-files panel
  on the right and corrected the gallery note so it no longer says the ZIP is
  below the gallery.
- Confirmed the completion chime is wired to successful job completion: the
  Aether launch response registers its job ID, status polling detects the
  matching completed state, and the browser plays the enabled Web Audio chime
  after user interaction unlocks audio. Failed or cancelled runs stay silent.

## 2026-11-24 — Fix Aether interactive report styling (v2.6.5 follow-up)

- Fixed the Aether HTML preview response to send one report-specific Content
  Security Policy instead of combining it with the global application policy.
  Browsers enforce multiple CSP headers cumulatively; the previous combination
  blocked the report's embedded CSS and JavaScript, leaving it unstyled and
  non-interactive. The preview remains sandboxed, script-limited to inline code,
  and has no network access.

## 2026-11-24 — Aether interactive performance reports (v2.6.5 follow-up)

- Added a self-contained interactive HTML report for every visualized Aether
  rule file alongside the existing PNG dashboard. The relative performance
  pie can be selected by tier to inspect the exact Hashcat rule commands,
  GPU Kernel Time, GPU throughput, End-to-End Time and coefficient of variation.
- Added per-tier search, pagination and export of the complete selected tier
  as a standalone `.rule` file. Tier thresholds use the same tie-preserving
  relative grouping as the statistical PNG chart.
- Updated the Aether UI gallery and artifact list to surface interactive HTML
  reports next to the PNG previews, and added a restricted inline-preview route
  for current-run Aether HTML artifacts with a sandboxed Content Security Policy.

## 2026-11-24 — Aether benchmark timing accuracy (v2.6.5 follow-up)

- Fixed the Top 10 chart to show the complete Hashcat rule-file command for
  each result without rank prefixes. Removed 15-character truncation and
  disabled MathText parsing so special rule characters such as `$`, `^` and
  backslashes are displayed literally. The chart title and note now clarify
  that `.rule` files contain commands rather than descriptive rule names.

- Switched Aether's primary timing metric to OpenCL event profiling: each
  rule's GPU Kernel Time is derived from device-side event START/END timestamps,
  with warm-up launches excluded from the sample. The benchmark now requires an
  OpenCL GPU and no longer silently reports CPU-device timings as GPU results.
- Added a separate End-to-End Time diagnostic covering the host enqueue loop
  and queue completion wait. JSON reports and sorted-rule files record both
  metrics; ranking, throughput and the optimization time budget use GPU Kernel
  Time. Corrected throughput to count one word-rule application per kernel
  launch rather than multiplying by the number of benchmark iterations twice.
- Made `cl.command_queue_properties.PROFILING_ENABLE` unconditional for Aether's
  OpenCL command queue. The UI now shows an always-on profiling status and
  explains the distinction between GPU Kernel Time and End-to-End Time; JSON
  metadata records that event profiling was enabled.

- Unified Aether's dictionary-mode workload: both modes now submit exactly
  the configured `Max words` count per rule. Identical mode repeats the same
  16-word seed dictionary; diverse mode generates deterministic content
  variants while preserving the same per-position character classes and
  word-length profile. This removes the previous 16-versus-`Max words`
  workload mismatch.
- Updated the Aether UI with an explicit words-per-rule explanation, a live
  corpus-mode summary, and a clear statement that the two modes use equal
  GPU work-item counts. JSON reports, sorted-rule headers and statistical
  dashboard titles now record the corpus mode and word count.

## 2026-11-23 — RULEOPS v2.6.5

### Aether integration

- Integrated Aether as the seventh tool in the authenticated RULEOPS web
  interface, including rule-file uploads, benchmark controls, live stage and
  run monitoring, per-file dashboard gallery, output downloads and run-history
  handling.
- Added GPU/OpenCL rule-throughput benchmarking, optional fastest-first rule
  optimization, and per-file performance dashboards to the unified workflow.
- Added Aether-specific navigation and active-stage reporting so its progress
  is displayed independently from Concentrator and RULEST.
- Exposed the cumulative optimization budget in microseconds in the web UI and
  convert it to seconds at the Aether CLI boundary, preserving the engine
  interface and report units.
- Updated the About page, project tool count and visible version metadata to
  reflect the seven-tool release.
- Aether reports, sorted-rule files and dashboard images now use the original
  uploaded rule-file names; internal upload IDs are no longer exposed in
  downloadable artifact filenames. Duplicate basenames receive a short
  numeric suffix to keep every output distinct.
- Updated `docs/index.html` to feature Aether and describe the complete set of
  seven integrated tools.
- Balanced Aether's performance categories using tie-preserving relative
  tiers per rule file instead of fixed 10/100 µs cut-offs; the fastest-rules
  chart now shows the delta from the fastest result and places the fastest rule
  at the top.

## 2026-11-21

### Optional functional minimization in RULEST

- Added `--no-minimize` to skip the signature-based functional-equivalence
  pruning stage while retaining the extracted rule candidates.
- Added a positive `Functional rule minimization` toggle to the RULEST engine
  configuration UI. It is enabled by default, preserving the previous pipeline
  behaviour; the setting is passed through the web API to the CLI.
- Run output headers now record when minimization was skipped, and the stage
  profiler reports the user-selected skip state.

### UI: expose `--select-cost-profile` on the Rule selection panel

- Added an optional CELF cost-profile picker (upload JSON or choose a saved
  `reports/*.json` pcfg-profile) next to Cost alpha / Selection budget.
- The selected profile is passed through to `programs/cli/run_rulest.py` as
  `--select-cost-profile`, composing with `--select-cost-alpha` the same way
  the CLI does. Only meaningful when Selection mode is Greedy.
- Reuses the existing `/api/tools/pcfg-profiles` list/load endpoints; no new
  backend storage was required.


## 2026-11-20

### CELF cost-aware selection informed by aggregate corpus profiles

Why: on `--pcfg-max-seeds 0` (unlimited) runs, PCFG-Lite's family-budget
weighting -- adaptive or `--pcfg-profile`-informed -- almost never actually
binds: `generate_seeds()` auto-scales its attempt budget up to match the
observed affix inventory, and the fixed `MIN_SUFFIX_COUNT`/`MIN_YEAR_COUNT`
frequency thresholds, not the family weights, end up being what limits each
family's candidate count on a multi-million-row corpus. The result is a huge
candidate pool whose composition barely differs between configurations, and
downstream CELF then picks the final rule set purely from real per-rule
marginal coverage -- so seed-side tuning has no visible effect on the final
coverage curve at any `--select-budget`, matching observed runs where
coverage differed by ~0.01-0.3 percentage points across cuts from 75k to
220k+ rules of otherwise very differently-generated pools.

Since CELF's own ranking is what actually decides which rules occupy a
small cap, that is also the only place composition-profile information can
still move the needle on a smaller rule set:

- Added `build_profile_cost_weights()` / `_rule_profile_multiplier()` to
  `rulest/selection.py`: given a pcfg-profile summary, each candidate's
  CELF cost is now additionally multiplied by how over/under-represented its
  literal `$c`/`^c` digit/letter/symbol characters are in the corpus (cheap
  for common classes, costlier for rare ones, clamped to [0.4x, 3x]).
  Structural rules with no literal-char tokens (`c`, `u`, `t`, `l`, `:`, ...)
  are unaffected. This changes the actual *ranking order* CELF uses, not
  just which seeds exist in the pool, so it is visible at any cap size.
- `select_rules_by_marginal_coverage(..., cost_profile=...)` accepts a raw
  `ruleops.pcfg-profile.v1` report (dict/path/JSON text) or an
  already-summarized one; `--select-cost-profile PATH` wires it into
  `rulest/cli.py`'s CELF stage. Composes with `--select-cost-alpha` (chain
  depth) -- either or both may be set.
- The existing `cost_alpha<=0` fast path (`_ConstantCosts`, no per-rule
  Python loop) is preserved exactly when no cost profile is supplied, so
  default behaviour and performance are unchanged; the per-rule cost loop
  only runs when a profile is actually given.
- Practical recommendation for anyone chasing bigger differentiation at
  small `--select-budget` sizes: binding `--pcfg-max-seeds` to a few times
  your eventual cap (instead of 0/unlimited) re-enables the seed-side family
  budgets as a real pre-filter, which is cheap and speeds up CELF, but the
  coverage ceiling itself (consistently ~40% across very different rule
  sets against the same base/target in observed runs) looks like a property
  of affix-style rules against that base wordlist, not of any one tool's
  ranking -- raising it further needs structural coverage PCFG-Lite doesn't
  model yet (see the known-gap note in the PCFG-profile entry below), not
  more of the same affix families.

### CELF shared-memory target-table construction

- Changed `_GpuExactScorer` and CELF initialization to retain the original `SharedWordList` instead of converting it into a Python `list[str]`.
- Added a CELF-specific packed view that exposes the existing SharedMemory byte payload and `uint64` record offsets directly. Per-record `int32` lengths are derived without decoding or re-encoding target strings.
- Reworked target fingerprinting and open-addressing insertion into bounded batches. The builder no longer creates corpus-sized `valid_ids` or fingerprint arrays, and fills the target-ID-to-slot map as entries are inserted.
- Removed the table-sized `placed` boolean mask and `flatnonzero()` slot-index array. The immutable occupied bitmap is also reused for host-side active-target resets instead of copied again.
- Released the temporary host fingerprint table immediately after its OpenCL buffer is created. Target order, duplicate entries, target IDs, and the existing CELF matching rules are preserved.

### Top-N budget scaling for unlimited runs

- Removed the small fixed attempt-budget ceiling used by unlimited Top-N generation. The initial budget now starts higher and can grow according to the affix inventory observed during the scan, up to a bounded maximum.
- Scaled internal candidate-pool limits with each family budget instead of relying on small fixed slices, preventing large inputs from being constrained by the previous hard-coded pool sizes.

Commit: [ddfaf08](https://github.com/A113L/RULEOPS/commit/ddfaf08a80e024bcbc0fd30167586d5642cbc85a)

### Expanded PCFG-Lite pattern families

- Added dedicated families for case-only transformations, title-style variants with digit or year suffixes, length adjustment, digit insertion/overwrite, date-shaped patterns, and month/season tokens.
- Assigned the new families separate standard and complementary budget shares, then rebalanced those shares to retain capacity for the established affix and combination families.
- Extended aggregate-profile calibration to use class-combination and length-bucket statistics for relevant case, title, digit, date, and length-adjustment families.
- Added saved-profile discovery and loading in the Top-N UI, while retaining JSON upload; the selected profile can be passed through the CLI/API path to the generator.

Commits: [455629f](https://github.com/A113L/RULEOPS/commit/455629f5a4402f1586b3e65b1c70efc6d5c5a9c5), [fe94a70](https://github.com/A113L/RULEOPS/commit/fe94a70cc055306b772b8534c1b5d7d71d88d732)

### Profile-informed Top-N / PCFG-Lite budget priors

- Added `load_pcfg_profile()` and `summarize_pcfg_profile()` to `rulest.topn_seedgen` to read `ruleops.pcfg-profile.v1` reports and extract aggregate character-class shares for budget calibration. The attached profile is used only as aggregate metadata; it is not treated as a wordlist and contributes no raw passwords, affixes, or candidate values.
- Added `profile_informed_priors()` for both standard and complementary modes. It adjusts the existing priors for rule families associated with digits, special characters, and case transformations, applies bounded multipliers, and renormalizes the weights so their total remains unchanged. Families without a corresponding profile signal keep their configured prior.
- Profile-based priors are applied before the existing per-run adaptive pass. When adaptive budgeting is enabled, the five directly observable prefix, suffix, and year families are then rebalanced using frequency evidence from the current Top-N sample. `--no-adaptive-budget` disables this second pass; combo families without direct scan evidence continue to use their configured, profile-informed priors.
- Added `--pcfg-profile PATH` to the CLI and an optional `pcfg_profile` JSON field to `/api/tools/topn-seeds`. The Top-N panel reads and parses the selected JSON in the browser, then sends the aggregate object to the endpoint without requiring a separate server-side upload. CLI and API results report the digit, symbol, and uppercase shares used for calibration.
- The saved plain profile for `hashmob.medium.found` contains about 12.9 million entries, with digit presence at 77.2%, symbol presence at 2.6%, and uppercase presence at 14.6%. These corpus measurements move the relevant priors away from generic defaults while preserving the overall budget total.
- Scope limitation: this change recalibrates existing rule-family priors; it does not expand the structures represented by PCFG-Lite. For example, the same Medium profile classifies about 14.1% of entries as digits-only, a structure not represented by the current prefix/suffix-oriented families and therefore outside this calibration step.

Commit: [7a95559](https://github.com/A113L/RULEOPS/commit/7a95559fc4705f7662da6ff10498c78569987b83)

### PCFG frequency-weight diagnostics and safe large-count handling

- Added streamed weight diagnostics: minimum/maximum/mean, approximate median/p95/p99 ranges, logarithmic weight buckets, and top-1/top-10/top-100 concentration.
- Added explicit detection of totals and individual weights that exceed signed `int64` and JavaScript safe-integer limits. Aggregation and ratio calculations use Python arbitrary-precision integers and decimal division to avoid fixed-width overflow.
- Added `--input-format auto|plain|count-value` so numeric prefixes are not silently interpreted as frequency counts when the input is a plain wordlist; strict frequency mode accounts for malformed rows.
- Extended consistency checks, CLI warnings, documentation, and regression tests. Existing CHANGELOG history is retained.


### PCFG profile quality and comparison metrics

- Added weighted and unweighted length and character-class distributions so frequency-weighted observations can be distinguished from source-entry counts.
- Added input acceptance coverage, class-combination diversity metrics, weighted-versus-unweighted deltas, and automatic profile consistency checks.
- Added `--compare` to compare a new aggregate profile with a previously saved profile, including distribution changes in percentage points and diversity deltas.
- Expanded the PCFG profile documentation and tests. Existing changelog entries are retained.

### Aggregate PCFG corpus profiling

- Added a standalone PCFG corpus profiler that reports weighted length and broad character-class distributions, plus simple length-policy indicators.
- Supports plain and frequency-formatted wordlists; repeated plain lines remain separate observations and frequency rows use their leading count as weight.
- The report contains aggregate metrics only and does not emit raw values, affixes, password candidates, or Hashcat rules.
- Added CLI entry point `programs/cli/run_pcfg_profile.py`, report documentation, and focused tests.

- Follow-up: removed dictionary deduplication from `load_wordlist()` as well. Every valid input entry is now retained in its original order, including duplicates. The optional Stage 0 membership hash index remains a separate lookup accelerator and does not alter the loaded wordlist.
  Commit: [e2d80a3](https://github.com/A113L/RULEOPS/commit/e2d80a3b70d93a8ddf58de8f9af44739a7fe080b)

- Removed the redundant target-wordlist deduplication pass from the initial CELF phase. Most source dictionaries are already deduplicated upstream, so sorting and compacting them again added startup time without providing value. A later loader change also stopped filtering repeated entries, preserving the source wordlist exactly.
  Commit: [fd95de0](https://github.com/A113L/RULEOPS/commit/fd95de0fd81c5ab199c276d635b52bac44aacfdc)

### Top-N / PCFG-Lite seed generation

- Added lightweight pattern profiling over the first *N* entries of the TARGET wordlist to derive seed rules from observed digit, special-character, prefix, suffix, and year patterns.
- Added adaptive family budgets that blend observed TARGET frequencies with static family priors; adaptive budgeting can be disabled.
- Added complementary mode to favor patterns that Stage 0 is less likely to produce.
- Extended numeric prefix/suffix analysis from 4 to 8 digits, with a higher minimum frequency for longer affixes and a reserved share of the budget for them.
- Integrated Top-N generation into the web UI and CLI. Generated seeds can be registered as the active seed upload for a subsequent RULEST run.
- Fixed `0 = unlimited` handling for the Top-N input and seed limits, and added Top-N to the GUI active-stage display.

Commits: [57dec98](https://github.com/A113L/RULEOPS/commit/57dec983411e59386fdf52186a48c66e48a6d6eb), [94e00a1](https://github.com/A113L/RULEOPS/commit/94e00a1303b543602500c08cc2e0fdd5a926683a), [e12d285](https://github.com/A113L/RULEOPS/commit/e12d2854220076c8568dbc83fa03cfc7b72acd4c)

### Parallel Top-N affix scanning

- Added multiprocessing for the CPU-bound affix scan.
- Uses all detected logical CPU cores by default for inputs of at least 50,000 passwords; smaller inputs retain the single-process path to avoid multiprocessing overhead.
- Added a worker-count parameter for callers that need to control parallelism.

Commit: [2c4dbb2](https://github.com/A113L/RULEOPS/commit/2c4dbb22fc5b7d7560ab35200e4557633f53b423)

### Stage S seed-family expansion

- Expanded the built-in seed families from A–M to A–Q.
- Added **N** for combined prefixes and suffixes, **O** for internal character/digit insertions, **P** for extended numeric patterns, and **Q** for date-plus-special-character combinations.
- Added additional combinations involving transformations, dates, and special characters at higher rule depths.

Commit: [fb9f587](https://github.com/A113L/RULEOPS/commit/fb9f587f2a03d986d698b1b96ce8eeab38fea84b)

### CELF memory cleanup

- Explicitly released large temporary rule-pool and deduplication structures once CELF inputs had been prepared.
- Added garbage-collection points before the long-running selection/output phases to reduce retained memory overhead.

Commit: [4c8d042](https://github.com/A113L/RULEOPS/commit/4c8d04243c3a28bbce4f9d25e6c09ba3f5408bde)

### Project website

- Added the public RULEOPS project website and SVG favicon.
- Updated the website content and layout, and linked the site from the README.

Commits: [8c91610](https://github.com/A113L/RULEOPS/commit/8c9161081f1297805bac25228306489ceb169e97), [3fac18f](https://github.com/A113L/RULEOPS/commit/3fac18f006615f90c132da52d72804fc4041033c), [9c44cfa](https://github.com/A113L/RULEOPS/commit/9c44cfa0e304e75aeff1a10e0d190fcdf06defee), [598c439](https://github.com/A113L/RULEOPS/commit/598c439e4c6fc2cbf82f2c6bf4dc2664de44da36)

## 2026-11-19

### Unified pause, resume, and early-quit controls

- Unified `p` (pause), `r` (resume), and `q` (early quit) handling across RULEST pipeline stages and worker processes.
- Started the run-wide controller before wordlist loading so long input-loading operations can also be interrupted.
- Added safe partial-result handling and skipped later expensive stages when an early quit makes them unnecessary.
- Extended the web control endpoint to accept `early_quit` and `quit` aliases.

Commit: [686c69c](https://github.com/A113L/RULEOPS/commit/686c69c1dd8542141d8f736224a44b59d176264a)

### Rule minimizer memory optimization

- Reworked the standalone and integrated minimizers to use compact NumPy records, fixed-width signatures, and source indexes.
- Processed candidates in batches and refined signature collisions progressively.
- Moved minimizer candidate indexing to compact offset-indexed in-memory processing.
- Added and updated minimizer tests.

Commit: [19d10f4](https://github.com/A113L/RULEOPS/commit/19d10f41dcd1defca76bad2b4f112f7042289356)

### Runtime directory initialization

- Added a shared initializer that recreates the `runs/` and `uploads/` directories, including missing parent directories, when the application starts.
- Added tests for missing runtime directories.

Commit: [eddc2f3](https://github.com/A113L/RULEOPS/commit/eddc2f37fc28c4c612de3e814099a37330be1d46)

### Admin password reset instructions

- Documented a command-line procedure for resetting the local admin password.
- The procedure prompts for the new password without echoing it and enforces a minimum length of 12 characters.

Commit: [3d4c360](https://github.com/A113L/RULEOPS/commit/3d4c360c7ab1523212767e723be1a457ca61ada9)

### Stage 0 memory reduction (RAM-only)

- Replace each worker's range-wide `set[str]` result with a compact byte arena and uint64 offset index; worker IPC now transfers packed rule records instead of pickled Python string sets.
- Stream unlimited Stage-0 results directly into the extractor's final single-rule and chain collections, avoiding a second full `ts_all` result set during partitioning.
- Keep wordlists and BASE membership in shared memory with offsets/hash indexes. No disk-backed spill, SQLite, or temporary-file backend is introduced.
- Preserve unlimited Stage-0 output by default; automatically use all CPUs that fit the current available-RAM budget (512 MiB/worker by default), with no hard worker-count ceiling. Generate candidates lazily instead of accumulating per-word/per-range Python sets; store both singles and multi-rule chains in compact byte arenas with offset/hash indexes. Reduce the in-flight word budget to 1,024 and clear temporary Top-N and Stage-S deduplication structures immediately after their final consumer. Keep the implementation RAM-only.
