# Concentrator bigram generation and iterative CELF feedback

This note documents the weighted Combinatorial generator and the optional Combo → exact CELF workflow in RULEOPS 2.9.2. It describes the implementation in `programs/concentrator.py`, `programs/cli/concentrator_celf_workflow.py`, `rule_ranker/celf_recompute_gpu.py` and the web integration in `programs/app.py` / `web/`.

## Weighted Combinatorial generation

The Combo dispatcher uses the weighted path when the normalized source contains at least 50 unique rules and `--combo-uniform` was not specified. Otherwise it reports the reason and uses the legacy uniform Cartesian-product path. The default operator pool size is 160, configurable from the UI between 16 and 256 with `CONCENTRATOR_POOL_SIZE` as the environment-level setting.

The adaptive pool draws approximately two thirds of its slots from corpus-ranked operators and one sixth from the curated crack-focused token list. The remaining one sixth is reserved for tokens observed in positive CELF feedback. Quotas are limited by available unique tokens, duplicate slots are not wasted, and unused quota is deterministically returned to the other sources. Operators in `NEVER_PRODUCE_OPS` are excluded.

`build_operator_bigram_weights()` builds three probability layers from the complete source-rule counts:

1. **Start distribution:** weighted frequency of the first token in each source rule.
2. **Bigram transitions:** weighted counts for each adjacent `(left, right)` pair, provided both tokens belong to the pool. Tokens outside the pool are not filtered out before the adjacency scan; this preserves the original sequence and prevents false adjacency across a missing token.
3. **Trigram contexts:** weighted counts for contiguous `(first, second, third)` triples when all tokens belong to the pool.

Each row uses additive smoothing (default `0.5`), so unobserved transitions receive a non-zero floor. Trigram rows are interpolated toward the bigram row conditioned on the last token. The interpolation strength is `count / (count + backoff_strength)`; `CONCENTRATOR_TRIGRAM_BACKOFF` defaults to `8.0` and is clamped to at least `0.1`. Sparse trigram contexts therefore rely more on the bigram estimate; frequent contexts rely more on their trigram counts.

`generate_rules_weighted()` runs an ordered best-first search using negative log transition probabilities as path costs. It processes one token-length bucket at a time, validates generated rules, filters banned and wasteful adjacent token pairs, and limits the priority-queue size. The length budget is uniform when no CELF length data exists. With feedback, up to 35% by default can be allocated proportionally to historical positive marginal gain by rule length (`CONCENTRATOR_CELF_LENGTH_MIX`, bounded internally to 0–0.65). At most 5% of each bucket is reserved for the curated synthetic corpus.

The bigram model is a corpus-derived transition prior over rule operators. It is not a password-target-specific score and does not guarantee that any individual generated rule will crack a particular target.

## Iterative Combo → exact GPU CELF

The iterative workflow is opt-in. The web UI starts it only when **CELF-guided iterative generation** is checked in the Combinatorial panel. It requires:

- GPU/OpenCL enabled (the backend rejects `no_gpu` for this workflow);
- a selected BASE wordlist (`ranker_wordlist` input-library field);
- a selected cracked-target list (`ranker_cracked` input-library field).

OpenCL initialization for a normal Combo or validation run is not evidence that CELF ran. The checkbox and the two selected inputs are what activate this workflow.

The web backend wraps the regular Combo command with `programs/cli/concentrator_celf_workflow.py`. It validates 1–5 cycles, a CELF budget of 1–100,000 (default 5,000), pool size 16–256 (default 160), value mix 0–0.60 (default 0.25), and a candidate target up to 2,000,000.

For every cycle the orchestrator:

1. Runs Concentrator Combo. The first cycle has corpus-only priors.
2. Runs `python -m rule_ranker.celf_recompute_gpu` against the generated rules, selected BASE wordlist and cracked targets.
3. Writes the selected rules and exact marginal-gain feedback using schema `ruleops.celf-feedback.v1`.
4. Supplies that feedback to the next Combo cycle through `CONCENTRATOR_CELF_FEEDBACK`.

The feedback parser accepts the exported JSON and supported CSV forms. Positive gains are transformed with `log1p` before they contribute to token/start/transition weights; this compresses unusually large gains. `CONCENTRATOR_CELF_VALUE_MIX` defaults to 0.25 and is clamped to 0–0.60. Where there is usable feedback, the learned generation distribution blends corpus counts with the feedback distribution. The operator-pool quota also uses feedback-ranked tokens, and the per-length quota can use historical marginal gain.

The last cycle writes the final `*_celf_selected.rule` output. Intermediate generated rules, CELF-selected sets and per-cycle JSON feedback remain in the run directory and are exposed by the normal output/history system. A successful CELF stage must write both the selected-rules output and the expected feedback file; missing feedback is treated as a workflow error rather than silently pretending the next cycle was trained.

## Web input lifecycle and diagnostics

The rule source picker accepts multi-selected individual rule files. To import a folder tree, drop the folder(s) onto the Concentrator upload area; the browser's recursive entry API enumerates nested files and only supported extensions are uploaded. The parent-folder checklist UI has been removed. The existing 512-file and 40 GiB combined limits remain enforced.

CELF BASE and cracked-target selectors show the currently selected filename and size directly in the Combinatorial panel. At the end of a Concentrator job, the current temporary rule collection and Ranker wordlist/target selections are cleared from the page and server upload staging area. Persistent library assets are not deleted and remain selectable for subsequent runs.

The web terminal defaults to non-wrapped lines so long Combo/CELF messages can be read with horizontal scrolling. The browser queues log rows and appends a small batch every 500 ms (20 rows per flush), caps the visible DOM at 800 rows, and retains up to 20,000 recent text entries for the export action. The API ring buffer keeps up to 12,000 entries before trimming to 10,000. The server's `engine.log` continues to write each cleaned full line independently of the visible terminal cap. If an extreme burst exceeds the browser's pending-queue cap, the terminal shows a dropped-pending-events note; consult the run's `engine.log` for the full persisted stream.

## Adaptive operator pool and exploration (RULEOPS 2.9.2 maintenance update)

The weighted Combinatorial path includes three optional ideas from the original
Concentrator generator while retaining its established 2.9.2 defaults, bigram /
trigram model, CELF feedback, Hashcat validation and wasteful-adjacency filters.
The optional controls are **disabled by default** so a normal run keeps the
previous operator-pool size, occurrence ranking and best-first output policy.
Enable them individually and benchmark against the same target set before
making them standard for a corpus.

- **Adaptive pool sizing:** when `Auto-size operator pool` is enabled, the
  selected vocabulary is the smallest size `k` for which
  `sum(k ** length)` across the requested length range reaches
  `target * 1.35`. The UI's `Operator pool size` is a hard ceiling, not the
  effective size. The estimate has a minimum of 16 operators and is only a
  search-space estimate; validation, duplicate removal and pruning can still
  reduce the final output. Disabled by default; when disabled, the configured
  pool size (160 by default) is used as before.
- **Rule-presence weighting:** operator ranking can blend raw token occurrence
  frequency with per-source-line token presence.
  `CONCENTRATOR_COMBO_PRESENCE_MIX` controls the presence share (0–1, default
  `0.0`, disabled). A source line contributes one presence count per token,
  even when that token repeats several times on the line; duplicate copies of
  a rule count as separate source lines. Presence counts are collected during
  the initial parallel file scan only when this option is enabled.
- **Uniform exploration:** `CONCENTRATOR_COMBO_EXPLORATION_SHARE` reserves a
  portion of each length bucket for uniformly sampled operator chains (0–0.50,
  default `0.0`, disabled). Smaller Cartesian spaces are visited in a seeded
  random permutation; larger spaces use bounded sampling. Every explored
  chain still passes the same token round-trip, syntax, banned-operator and
  wasteful-pair checks. If exploration cannot fill its reservation, remaining
  slots return to best-first generation. The default seed is `42` and can be
  changed with `CONCENTRATOR_COMBO_EXPLORATION_SEED`.

The web UI exposes all three controls as opt-in experiments. In CELF-guided
mode the workflow passes these settings to every Combo iteration. No project
version change is made; the project version remains `2.9.2`.
