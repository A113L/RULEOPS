# Per-tool run status metrics

> [← Documentation index](../README.md)


Every RULEOPS tool now presents the same five-card run summary:

- **Engine Status** — idle, running, paused, stopping, completed, stopped or failed.
- **Active Stage** — the latest pipeline phase reported by the active tool.
- **Elapsed Time** — wall-clock time for that tool's current or most recent run.
- **Output Files** — output artifacts owned by that tool's run.
- **ETA** — a live estimate for the active stage, derived from elapsed stage time and reported progress. It is recalculated as progress updates; it is not a guarantee for the complete multi-stage run. The display waits for enough progress to avoid publishing unstable early estimates, and shows paused, finishing, or unavailable states when appropriate.

The server-backed tools (RULEST, Rule Ranker, Concentrator, Rulestripper, Rule Minimizer and Aether) consume the existing `/api/status` payload. A card is populated only when `data.tool` matches its tool key; other tool cards remain idle and show zero outputs. Output lists and their counters are scoped the same way so one tool's artifacts are not displayed as another tool's results.

All server-backed tools share the same subprocess lifecycle. A CLI banner such as `DONE`, `... complete`, or `... results saved` is treated as a phase message, not as the authoritative job state. The server changes the job to `completed` only after the child process exits successfully and run cleanup/output manifests have finished. Progress parsers cover both tqdm-style bars and Rule Ranker's custom in-place progress renderer; file-writing and post-write summary markers are separate phases. RULEST completion banners and tool-specific “complete” messages are not allowed to set the final job state.

Email Rule Extractor runs fully in the browser, so its five cards are driven by its local file-processing and download lifecycle. Extraction processes input in yielding batches so the UI can report processed lines and calculate a live ETA without freezing the page. Its output-file count changes to one when extraction generates a downloadable `.rule` artifact and resets when the input is cleared or replaced.

Top-N Seed Generator is a separate synchronous `/api/tools/topn-seeds` request, not a `run_worker` job. Its UI currently shows a single “Generating…” state until the request returns; the generator's internal progress bar is not connected to the shared live monitor. This is a known progress-visibility limitation, not the subprocess/log-tail completion issue described above. Email Rule Extractor runs in the browser and reports processed/total line counts in yielding batches. Saved PCFG profile loading is a lightweight file-read operation rather than a tracked processing job.
