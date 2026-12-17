"""
GPUExtractor: the top-level pipeline orchestrator. Wires together device
selection, Stage 0 (ordinary Token-Strip), Stage 1 (single-rule GPU sweep),
Stage S (built-in seed families A-Q plus the dedicated A-string insertion
family), and Stage 2 (rule-chain GPU search) into one
`extract_rules()` call, and owns the single-vs-multi-GPU decision.
"""
import time
import sys
from collections import Counter

from . import worker_state, state
from .common import (
    log_info, log_warn, log_error, log_debug, log_section,
    bold, green, cyan, yellow, _kb, HashcatRuleValidator,
    MAX_HASHCAT_CHAIN, TIME_SAFETY_FACTOR, split_rule_chain,
)
from .devices import get_all_devices, get_all_gpu_only_devices, calculate_dynamic_parameters
from .kernel_source import GPUCompatibleRulesGenerator
from .gpu_engine import GPUEngine
from .multi_gpu import MultiGPUEngine
from .chain_pool import merge_bloom_positive_a_string_hits
from .token_strip import (
    extract_token_strip_rules, _log_token_strip_stats, _generate_toggle_chain_seeds,
)
from .profiling import stage_profiler
from .progress import ActivityHeartbeat
from utilities.hashcat_rule_validation import contains_a_string_operator
from .a_string_family import (
    DEFAULT_STAGE_S_A_STRING_MAX_RULES, count_a_string_rules,
    select_top_a_string_payloads, select_a_string_chain_atoms,
    limit_a_string_payloads,
)

class GPUExtractor:
    def __init__(self, base_count, target_count, max_depth, device_spec=None,
                 target_hours=0.5, max_chains=None, seed_rules_file=None, bloom_mb=None,
                 builtin_seeds=True, bloom_no_shard=False,
                 token_strip=False, token_strip_min_stem=4, token_strip_max_prefix=4,
                 token_strip_max_suffix=4, token_strip_min_leet_amb=3,
                 token_strip_workers=0, token_strip_chunk_size=0,
                 token_strip_bloom_mb=0, token_strip_max_rules=0,
                 stage_s_a_string_max_rules=DEFAULT_STAGE_S_A_STRING_MAX_RULES,
                 stage_s_a_string_enabled=True, a_string_payloads=None, rng_seed=None,
                 topn_seeds=False, topn_n=400000, topn_max_seeds=150000, topn_complementary=False,
                 topn_adaptive=True, topn_profile=None, topn_inject_cap=100000):
        self.base_count = base_count
        self.target_count = target_count
        self.user_max_depth = max_depth
        self.device_spec = device_spec
        self.max_chains = max_chains
        self.seed_rules_file = seed_rules_file
        self.bloom_mb = bloom_mb
        self.builtin_seeds = builtin_seeds
        self.bloom_no_shard = bloom_no_shard
        self.token_strip = token_strip
        self.token_strip_min_stem = token_strip_min_stem
        self.token_strip_max_prefix = token_strip_max_prefix
        self.token_strip_max_suffix = token_strip_max_suffix
        self.token_strip_min_leet_amb = token_strip_min_leet_amb
        self.token_strip_workers = token_strip_workers
        self.token_strip_chunk_size = token_strip_chunk_size
        self.token_strip_bloom_mb = token_strip_bloom_mb
        self.token_strip_max_rules = max(0, int(token_strip_max_rules))
        self.stage_s_a_string_max_rules = int(stage_s_a_string_max_rules)
        if self.stage_s_a_string_max_rules < 0:
            raise ValueError("Stage-S A-string rule limit must be 0 (unlimited) or a positive integer.")
        # This switch controls only the curated built-in inventory. User-file
        # payloads are independent inputs and remain active when it is off.
        self.stage_s_a_string_enabled = bool(stage_s_a_string_enabled)
        self.a_string_payloads = [bytes(value) for value in (a_string_payloads or ())]
        self.rng_seed = rng_seed
        self.topn_seeds = bool(topn_seeds)
        # NOTE: 0 (or a negative number) is the documented "unlimited" value
        # for both of these (Web UI fields, CLI --topn-n/--topn-max-seeds,
        # and generate_seeds() itself) -- so this must check for None, not
        # falsiness, or a real 0 silently gets replaced by the default below.
        self.topn_n = int(topn_n) if topn_n is not None else 400000
        self.topn_max_seeds = int(topn_max_seeds) if topn_max_seeds is not None else 150000
        self.topn_complementary = bool(topn_complementary)
        self.topn_adaptive = bool(topn_adaptive)
        self.topn_profile = topn_profile
        # 0 = no quality inject cap (inject every non-duplicate chain).
        self.topn_inject_cap = int(topn_inject_cap) if topn_inject_cap is not None else 100000
        self.params = calculate_dynamic_parameters(base_count, target_count, None, target_hours,
                                                   bloom_mb_override=bloom_mb, bloom_no_shard=bloom_no_shard)
        self.params['MAX_CHAIN_DEPTH'] = self.user_max_depth
        self._apply_runtime_params()
        self.rules_gen = GPUCompatibleRulesGenerator()
        self.gpu_engine = None
        self.validator = HashcatRuleValidator()

    def load_seed_rules(self):
        if not self.seed_rules_file: return []
        seeds = []
        try:
            with open(self.seed_rules_file,'r',encoding='utf-8',errors='surrogateescape') as f:
                for line_number, line in enumerate(f, 1):
                    if line_number % 8192 == 0 and _kb.poll():
                        log_warn("[SEED] Early exit while reading custom seed rules")
                        break
                    line=line.strip('\n\r')
                    if line and not line.startswith('#') and self.validator.validate_rule_for_gpu(line):
                        seeds.append(line)
            log_info(f"[SEED] Loaded {bold(str(len(seeds)))} seed rules")
        except Exception as e: log_warn(f"Seed load failed: {e}")
        return seeds

    def _apply_runtime_params(self):
        """Re-attach settings that calculate_dynamic_parameters does not own.

        This method must run after every replacement of ``self.params``.
        Missing these keys silently resets worker-side validation in
        multiprocessing/spawn runs.
        """
        self.params.update({
            'RNG_SEED': self.rng_seed,
            'ALLOW_REJECT_RULES': bool(state.ALLOW_REJECT_RULES),
            'EXCLUDE_AGGRESSIVE_TRUNCATION': bool(
                state.EXCLUDE_AGGRESSIVE_TRUNCATION
            ),
        })

    def _note_gpu_phase(self, stage_name):
        """Fold the just-finished GPU call's detailed host/event breakdown
        (GpuPhaseProfile, same shape CELF's profiler uses) into `stage_name`'s
        row in the unified profiling table. Call this right after a stage's
        GPU call returns, before the next GPU-heavy call overwrites the
        engine's `_last_gpu_phase_profile`. Silently does nothing when the
        engine has no such data (profiling disabled or process-isolated run) --
        the coarse per-stage wall time keeps working regardless."""
        getter = getattr(self.gpu_engine, "last_gpu_phase_summary", None)
        if getter is None:
            return
        try:
            summary = getter()
        except Exception:
            return
        if summary:
            stage_profiler.note(stage_name, extra=summary)

    def extract_rules(self, base_words, target_words, **depth_overrides):
        all_counts = Counter()

        def _validated_counts():
            return Counter({
                rule: count for rule, count in all_counts.items()
                if HashcatRuleValidator.validate_rule_for_gpu(rule)
            })

        if _kb.poll():
            log_warn("[QUIT] Extraction skipped before Stage 0 / GPU initialization")
            return _validated_counts()
        rules = self.rules_gen.generate_gpu_compatible_rules()
        ts_singles = []
        # Keep Stage-0 multi-rule seeds in one membership structure. The old
        # ts_chains list + per-depth ts_sbd sets duplicated references to the
        # same rule strings and inflated the Stage-0 peak on large corpora.
        s0_chain_set = set()
        topn_seed_chains = []
        builtin_set = set(rules)
        all_seeds = self.load_seed_rules()
        self._custom_seeds_snapshot = set(all_seeds)
        if _kb.poll():
            log_warn("[QUIT] Stopped while loading seed rules — skipping extraction")
            return _validated_counts()
        n_s0_chains_to_stage2 = 0
        ts_extra_singles = []  # defined early to avoid UnboundLocalError

        if self.token_strip:
            log_section("STAGE 0 — Token-Strip Rule Extraction (Core + Insert)")
            with stage_profiler.track("STAGE 0 — Token-Strip", unit="word") as _s0t:
                n_base = len(base_words)
                limit_desc = f"{self.token_strip_max_rules:,}" if self.token_strip_max_rules > 0 else "unlimited"
                log_info(f"[S0]    {len(target_words):,} target words  base {n_base:,}  min-stem={self.token_strip_min_stem}  prefix={self.token_strip_max_prefix}  suffix={self.token_strip_max_suffix}  leet-amb={self.token_strip_min_leet_amb}  bloom-mb={self.token_strip_bloom_mb}  max-rules={limit_desc}")
                s0_max_depth = min(self.user_max_depth, MAX_HASHCAT_CHAIN)
                # Pass the raw list so token_strip can build either an exact set
                # or a compact Bloom filter (avoids a temporary full set[str]
                # when the user requested the low-RAM path).
                ts_all = extract_token_strip_rules(target_words, base_words, max_depth=s0_max_depth,
                                                   min_stem_len=self.token_strip_min_stem,
                                                   max_prefix_len=self.token_strip_max_prefix,
                                                   max_suffix_len=self.token_strip_max_suffix,
                                                   max_leet_ambiguity=self.token_strip_min_leet_amb,
                                                   workers=self.token_strip_workers,
                                                   chunk_size=self.token_strip_chunk_size,
                                                   bloom_mb=self.token_strip_bloom_mb,
                                                   max_rules=self.token_strip_max_rules,
                                                   return_set=True)
                if _kb.poll():
                    log_warn("[S0] Early exit — skipping later stages after preserving completed Stage 0 work")
                    stage_profiler.note("STAGE 0 — Token-Strip", extra="partial: early exit")
                    return _validated_counts()
                for r in ts_all:
                    d = len(split_rule_chain(r))
                    if d == 1:
                        ts_singles.append(r)
                    elif 2 <= d <= self.user_max_depth:
                        s0_chain_set.add(r)
                    else:
                        log_debug(f"[S0] Dropping chain depth {d} > user max depth {self.user_max_depth}: {r}")
                _log_token_strip_stats(len(target_words), ts_all, inject_sbd=self.builtin_seeds)
                # Release the complete Stage-0 result set as soon as its rules
                # have been partitioned; downstream stages retain only the
                # singles list and unique multi-chain set they actually need.
                del ts_all
                if self.user_max_depth >= 2:
                    toggle_max_depth = min(12, self.user_max_depth)
                    toggle = _generate_toggle_chain_seeds(toggle_max_depth)
                    for tc in toggle:
                        if _kb.poll():
                            break
                        d = len(split_rule_chain(tc))
                        if 2 <= d <= self.user_max_depth:
                            s0_chain_set.add(tc)
                ts_extra_singles = [r for r in ts_singles if r not in builtin_set]
                if s0_chain_set:
                    # No intermediate ts_chains list or per-depth defaultdict.
                    all_seeds.extend(s0_chain_set)
                n_s0_chains_to_stage2 = len(s0_chain_set)
                _s0t.set_count(len(target_words))

        if self.token_strip:
            log_info(
                f"[PIPELINE] STAGE 0 complete: {len(ts_singles):,} single-rule candidates, "
                f"{len(s0_chain_set):,} unique multi-rule chains; next: GPU initialization / Bloom build"
            )
        else:
            log_info("[PIPELINE] STAGE 0 disabled; proceeding to GPU initialization / Bloom build")

        if _kb.poll():
            log_warn("[QUIT] Stage 0 finished at a safe boundary — skipping GPU stages")
            for stage_name in (
                "Bloom filter build", "STAGE 1 — Single Rule Search",
                "STAGE S — Seed Extraction", "STAGE 2 — Rule Chain Search",
            ):
                stage_profiler.note(stage_name, extra="skipped: early exit")
            return _validated_counts()

        is_explicit_multi = (
            self.device_spec is not None
            and self.device_spec != 'all'
            and ',' in self.device_spec
        )
        line_mode = not getattr(sys.stdout, "isatty", lambda: False)()
        log_info("[PIPELINE] Preparing OpenCL device context(s)")
        with ActivityHeartbeat("[GPU] Initializing OpenCL device(s)", interval=1.0, line_mode=line_mode):
            if self.device_spec == 'all' or is_explicit_multi:
                if is_explicit_multi:
                    # User (or the RCR GUI) passed an explicit comma-separated
                    # device list, e.g. "--device 0,1". Use exactly those specs
                    # instead of auto-discovering every GPU on the system.
                    specs = [s.strip() for s in self.device_spec.split(',') if s.strip()]
                    if not specs:
                        log_error(f"[GPU]  No valid device IDs parsed from '{self.device_spec}'"); return all_counts
                else:
                    gpu_devs = get_all_gpu_only_devices()
                    if not gpu_devs:
                        log_error("[GPU]  No GPU devices found for --device all"); return all_counts
                    all_devs = get_all_devices()
                    specs = [str(i) for i, (_p, d) in enumerate(all_devs) if d in gpu_devs]
                if len(specs) > 1:
                    self.gpu_engine = MultiGPUEngine(self.params)
                    if not self.gpu_engine.initialize_gpu(specs):
                        return all_counts
                else:
                    self.gpu_engine = GPUEngine(self.params)
                    if not self.gpu_engine.initialize_gpu(specs[0] if specs else None):
                        return all_counts
            else:
                self.gpu_engine = GPUEngine(self.params)
                if not self.gpu_engine.initialize_gpu(self.device_spec):
                    return all_counts
        log_info("[PIPELINE] OpenCL device context ready; preparing TARGET Bloom filter")
        if _kb.poll():
            log_warn("[QUIT] GPU initialized — stopping before bloom-filter preparation")
            return _validated_counts()

        self.params = calculate_dynamic_parameters(self.base_count, self.target_count, self.gpu_engine.device,
                                                   self.params['TARGET_SECONDS']/3600,
                                                   bloom_mb_override=self.bloom_mb, bloom_no_shard=self.bloom_no_shard)
        seed_pass_depth = max(9, self.user_max_depth)  # seed pass explores numeric/year patterns that need
                                                        # depth >=9 regardless of the user's general --max-depth
        self.params['MAX_CHAIN_DEPTH'] = seed_pass_depth
        # calculate_dynamic_parameters returns a fresh dict. Reapply all
        # runtime flags before handing the snapshot to a single- or multi-GPU
        # engine; otherwise spawned workers silently revert to defaults.
        self._apply_runtime_params()
        self.gpu_engine.params = self.params

        topn_injected_set = set()

        # --- Top-N in-memory seeds (after Stage 0 so we can dedupe) ----------
        if self.topn_seeds and not _kb.poll():
            try:
                from .topn_seedgen import generate_seeds
                # self.topn_n <= 0 means "unlimited": analyze every target word,
                # not a zero-length slice (max(0, 0) == 0 used to do exactly that).
                sample = target_words if self.topn_n <= 0 else target_words[: self.topn_n]
                mode = "complementary" if self.topn_complementary else "standard"
                budget_mode = "adaptive" if self.topn_adaptive else "static"
                max_seeds_label = "unlimited" if self.topn_max_seeds <= 0 else f"{self.topn_max_seeds:,}"
                log_section(f"TOP-N — In-memory seed generation (deduped, {mode})")
                log_info(
                    f"[TOPN]   Analysing {len(sample):,} target passwords → up to {max_seeds_label} seeds ({budget_mode} budget)"
                )
                line_mode = not getattr(sys.stdout, "isatty", lambda: False)()
                with ActivityHeartbeat(
                    f"[TOPN] Analysing {len(sample):,} target words and generating seed candidates",
                    interval=1.0, line_mode=line_mode,
                ):
                    topn_raw = generate_seeds(
                        sample,
                        max_seeds=self.topn_max_seeds,
                        complementary=self.topn_complementary,
                        adaptive=self.topn_adaptive,
                        pcfg_profile=self.topn_profile,
                    )

                known = set(all_seeds)
                known.update(ts_singles)
                known.update(builtin_set)
                known.update(ts_extra_singles)

                topn_new = []
                n_dup_s0 = 0
                n_dup_other = 0
                s0_known = set(ts_singles) | s0_chain_set
                for rule in topn_raw:
                    if rule in s0_known:
                        n_dup_s0 += 1
                        continue
                    if rule in known:
                        n_dup_other += 1
                        continue
                    topn_new.append(rule)
                    known.add(rule)

                # Quality-first ordering: pure $digit/$digit chains score low
                # (Stage 0 already covers them); case/leet/insert/title score high.
                # Empirically ~60–100k high-quality seeds beat 300k+ digit-heavy
                # floods in Stage S / Stage 2 hit counts.
                def _topn_quality(rule: str) -> tuple:
                    parts = split_rule_chain(rule)
                    depth = len(parts)
                    pure_digit = depth >= 1 and all(
                        (p.startswith("$") or p.startswith("^"))
                        and len(p) == 2
                        and p[1].isdigit()
                        for p in parts
                    )
                    has_case = any(
                        p in ("c", "u", "l", "C", "t", "r")
                        or (len(p) == 2 and p[0] == "T" and p[1].isdigit())
                        for p in parts
                    )
                    has_leet = any(len(p) >= 3 and p[0] == "s" for p in parts)
                    has_insert = any(len(p) >= 3 and p[0] in "io" for p in parts)
                    has_special = any(
                        (p.startswith("$") or p.startswith("^"))
                        and len(p) == 2
                        and not p[1].isdigit()
                        for p in parts
                    )
                    has_yearish = any(
                        (p.startswith("$") or p.startswith("^"))
                        and len(p) == 2
                        and p[1].isdigit()
                        for p in parts
                    ) and depth >= 4
                    # Mild diversity preference only — pure digit chains stay
                    # competitive (high-yield on digit-heavy corpora). Avoid
                    # stacking a hard penalty on top of profile budget cuts.
                    score = 0
                    if pure_digit:
                        score += min(depth, 6)
                    else:
                        score += 2
                    if has_case:
                        score += 5
                    if has_leet:
                        score += 4
                    if has_insert:
                        score += 4
                    if has_special:
                        score += 2
                    if has_yearish:
                        score += 2
                    if depth >= 2:
                        score += 1
                    return (score, depth, rule)

                topn_new.sort(key=_topn_quality, reverse=True)

                # Soft cap on chain injection (--topn-inject-cap). Atomic rules
                # are cheap and always kept. 0 = inject every non-duplicate chain.
                inject_cap = int(getattr(self, "topn_inject_cap", 100000) or 0)
                n_single = 0
                n_chain = 0
                n_chain_capped = 0
                for rule in topn_new:
                    depth = len(split_rule_chain(rule))
                    if depth <= 1:
                        all_seeds.append(rule)
                        topn_injected_set.add(rule)
                        n_single += 1
                    else:
                        if depth <= self.user_max_depth or depth <= 9:
                            if inject_cap > 0 and n_chain >= inject_cap:
                                n_chain_capped += 1
                                continue
                            topn_seed_chains.append(rule)
                            all_seeds.append(rule)
                            topn_injected_set.add(rule)
                            n_chain += 1

                cap_note = (
                    f" · quality-capped {n_chain_capped:,} low-priority chains "
                    f"(inject_cap={inject_cap:,})"
                    if n_chain_capped else ""
                )
                log_info(
                    f"[TOPN]   Kept {bold(cyan(str(n_single + n_chain)))} new seeds "
                    f"({n_single} atomic, {n_chain} chains) · "
                    f"skipped {n_dup_s0} Stage-0 dupes, {n_dup_other} other dupes "
                    f"from {len(topn_raw):,} generated [{mode}]{cap_note}"
                )
            except Exception as exc:
                log_warn(f"[TOPN]   In-memory generation failed: {exc}")

        # s0_chain_set was built once during Stage 0; no secondary buckets are needed.

        extra_seeds = [s for s in all_seeds if len(split_rule_chain(s)) <= 1]
        extra_valid = [s for s in extra_seeds if s not in builtin_set]
        rules_phase1 = list(dict.fromkeys(rules + ts_extra_singles + extra_valid))
        # Stage 2 receive ordinary rules, Bloom-positive A atoms, and a
        # bounded sample of the curated A family. Bloom-positive-only A atoms
        # are biased toward terminal use; the sample allows A operations to
        # participate before later ordinary operators as well.
        rules_phase2 = list(rules_phase1)
        seed_chains = [
            s for s in all_seeds
            if 1 < len(split_rule_chain(s)) <= self.user_max_depth
        ]

        # Attribute each unique multi-rule seed to exactly one source. The old
        # counters overlapped (a custom chain could also be in the Stage-0
        # merged pool), which made the Stage-2 injection line look as if the
        # source totals exceeded the number of unique chains.
        seed_chain_set = set(seed_chains)
        custom_seed_set = set(getattr(self, "_custom_seeds_snapshot", set()))
        topn_seed_set = seed_chain_set.intersection(topn_injected_set)
        custom_only_set = seed_chain_set.intersection(custom_seed_set).difference(topn_seed_set)
        s0_only_set = seed_chain_set.intersection(s0_chain_set).difference(topn_seed_set, custom_only_set)
        other_seed_count = len(seed_chain_set) - len(topn_seed_set) - len(custom_only_set) - len(s0_only_set)
        self._stage2_seed_breakdown = {
            "s0": len(s0_only_set),
            "topn": len(topn_seed_set),
            "custom": len(custom_only_set),
            "other": other_seed_count,
            "seed_chains_total": len(seed_chain_set),
        }


        if extra_valid: log_info(f"[SEED] {len(extra_valid)} seed single-rule(s) added to STAGE 1")
        if seed_chains and self.user_max_depth<2: log_warn(f"[SEED] {len(seed_chains)} chain seed(s) ignored — requires --max-depth >= 2")

        worker_state.p0_worker_base_set = set()

        if not base_words or not target_words:
            log_warn("Empty wordlist(s), aborting extraction")
            return Counter()
        if _kb.poll():
            log_warn("[QUIT] Skipping bloom-filter build")
            return _validated_counts()
        log_info("[GPU]  Building bloom filter on GPU …")
        line_mode = not getattr(sys.stdout, "isatty", lambda: False)()
        with ActivityHeartbeat(
            "[GPU] Compiling extraction kernels and building TARGET Bloom filter",
            interval=1.0, line_mode=line_mode,
        ):
            with stage_profiler.track("Bloom filter build", unit="word") as _bft:
                if not self.gpu_engine.compile_kernel(): return all_counts
                bloom_filter = self.gpu_engine.generate_bloom_filter_gpu(target_words)
                self.gpu_engine.upload_bloom_filter(bloom_filter)
                _bft.set_count(len(target_words))
                self._note_gpu_phase("Bloom filter build")
        log_info("[PIPELINE] TARGET Bloom filter is resident; handing off to STAGE 1")

        if _kb.poll():
            log_warn("[QUIT] Bloom filter ready — skipping Stage 1 and later stages")
            return _validated_counts()

        log_section("STAGE 1 — Single Rule Search")
        seed_note = f"  ({len(extra_valid)} from seeds)" if extra_valid else ""
        log_info(f"[S1]    {len(base_words):,} base words × {len(rules_phase1):,} atomic rules{seed_note}")
        t0 = time.time()
        with stage_profiler.track("STAGE 1 — Single Rule Search", unit="combo") as _s1t:
            single = self.gpu_engine.process_all_words_single_rule(base_words, rules_phase1, bloom_filter)
            _s1t.set_count(len(base_words) * len(rules_phase1))
            self._note_gpu_phase("STAGE 1 — Single Rule Search")
        t1 = time.time()
        all_counts.update(single)
        log_info(
            f"[PIPELINE] STAGE 1 complete: {len(single):,} unique Bloom-positive rules; "
            "next: STAGE S seed extraction"
        )
        if _kb.poll():
            log_warn("[QUIT] Stage 1 stopped at a safe batch boundary — saving its completed results")
            return _validated_counts()

        seed_hits = Counter()
        a_string_hits = Counter()
        # User payload files are an independent Stage-S input. They are still
        # scanned when --no-builtin-seeds is active; that switch only disables
        # generated/curated seed inventories.
        stage_s_has_work = self.builtin_seeds or bool(self.a_string_payloads)
        if stage_s_has_work and not _kb.poll():
            log_section("STAGE S — Seed Extraction (families A-Q + A-String insertion)")
            log_info("[PIPELINE] Entered STAGE S; A-string scan and GPU-native seed-family stream will run in sequence")
            with stage_profiler.track("STAGE S — Seed Extraction") as _sst:
                stage_s_rule_count = 0
                custom_payloads = limit_a_string_payloads(
                    self.a_string_payloads, self.stage_s_a_string_max_rules,
                )
                custom_rule_count = count_a_string_rules(custom_payloads)
                remaining_a_budget = (
                    0 if self.stage_s_a_string_max_rules == 0
                    else max(0, self.stage_s_a_string_max_rules - custom_rule_count)
                )
                builtin_payloads = []
                if (
                    self.builtin_seeds and self.stage_s_a_string_enabled
                    and (self.stage_s_a_string_max_rules == 0 or remaining_a_budget > 0)
                    and not _kb.poll()
                ):
                    builtin_payloads = select_top_a_string_payloads(
                        max_rules=remaining_a_budget, rule_fraction=1.0,
                    )

                # User-supplied payloads have priority, then the optional
                # curated inventory fills the remaining shared rule budget.
                a_payloads = [*custom_payloads, *builtin_payloads]
                stage_s_rule_count = count_a_string_rules(a_payloads)
                if custom_rule_count:
                    log_info(
                        f"[A-STRING] User file: {len(custom_payloads):,} unique UTF-8 payloads "
                        f"→ {custom_rule_count:,} positional rules (all valid positions + append)"
                    )
                if builtin_payloads:
                    log_info(
                        f"[A-STRING] Built-in inventory: {len(builtin_payloads):,} payloads "
                        f"→ {count_a_string_rules(builtin_payloads):,} positional rules"
                    )
                if stage_s_rule_count and not _kb.poll():
                    log_info(
                        f"[A-STRING] Scanning {len(a_payloads):,} payloads → "
                        f"{stage_s_rule_count:,} Hashcat-valid rules (UTF-8 byte-length-aware + append); "
                        "streamed to GPU in bounded batches"
                    )
                    a_string_hits = self.gpu_engine.process_a_string_family(
                        base_words, a_payloads, bloom_filter,
                        max_rules=self.stage_s_a_string_max_rules,
                    )
                    all_counts.update(a_string_hits)
                    if a_string_hits:
                        # Keep exact-hit A rules hot, but do not use that
                        # Bloom-only subset as the entire A universe: an A
                        # rule may be intermediate before another transform.
                        rules_phase2 = merge_bloom_positive_a_string_hits(
                            rules_phase2, single, a_string_hits,
                        )

                    a_chain_atoms = select_a_string_chain_atoms(
                        a_payloads,
                        max_rules=min(8_192, stage_s_rule_count),
                    )
                    if a_chain_atoms:
                        before_a_pool = len(rules_phase2)
                        rules_phase2 = list(dict.fromkeys([
                            *rules_phase2, *a_chain_atoms,
                        ]))
                        added_a_atoms = len(rules_phase2) - before_a_pool
                        log_info(
                            f"[A-STRING] Stage-2 chain pool: {added_a_atoms:,} additional "
                            f"A atoms sampled from {stage_s_rule_count:,}; original positions preserved"
                        )
                    log_info(
                        f"[A-STRING] {bold(green(str(len(a_string_hits))))} A-string rules "
                        "produced BASE→TARGET Bloom hits; "
                        f"{bold(cyan(str(len(a_string_hits))))} atoms are eligible for Stage 2"
                    )
                    if a_string_hits:
                        examples = [
                            f"{rule} ({hits:,})"
                            for rule, hits in a_string_hits.most_common(5)
                        ]
                        log_info("[A-STRING] Bloom-positive examples: " + " | ".join(examples))
                elif not stage_s_rule_count:
                    if self.a_string_payloads and self.stage_s_a_string_max_rules > 0:
                        log_info(
                            "[A-STRING] No complete payload fits the configured total rule limit "
                            f"({self.stage_s_a_string_max_rules:,}); increase it or set 0 for unlimited"
                        )
                    elif not self.stage_s_a_string_enabled and not self.a_string_payloads:
                        log_info("[A-STRING] Curated built-in inventory disabled; no user payload file selected")
                    else:
                        log_info("[A-STRING] No valid A-string payloads selected")

                log_info(
                    f"[PIPELINE] A-string phase finished: {len(a_string_hits):,} Bloom-positive rules; "
                    "moving to built-in and external seed families"
                )
                external_seed_chains = []
                if self.builtin_seeds:
                    # Keep Stage-S family construction GPU-native: only the
                    # compact Cartesian manifest and streamed fixed/date rows
                    # are sent to workers. Do not materialize the old million-
                    # entry defaultdict(set) in the parent process.
                    n_s0_total = len(s0_chain_set)
                    n_topn_total = len(topn_seed_chains)
                    line_mode = not getattr(sys.stdout, "isatty", lambda: False)()
                    with ActivityHeartbeat(
                        "[STAGE S] Preparing external seed stream (Stage 0 / Top-N / seed files)",
                        interval=1.0, line_mode=line_mode,
                    ) as activity:
                        custom_seed_chains = []
                        custom_source = self._custom_seeds_snapshot
                        for position, chain in enumerate(custom_source):
                            if position % 4096 == 0:
                                activity.set_desc(
                                    f"[STAGE S] Filtering custom seed sources | checked={position:,}/{len(custom_source):,}"
                                )
                                if _kb.poll():
                                    break
                            depth = len(split_rule_chain(chain))
                            if 1 < depth <= seed_pass_depth:
                                custom_seed_chains.append(chain)
                        n_file_total = len(custom_seed_chains)

                        # Build the external stream from the single retained source
                        # containers; do not reconstruct and retain another per-
                        # depth mapping of the same Stage-0/Top-N strings.
                        activity.set_desc(
                            f"[STAGE S] Merging source chains | Stage-0={n_s0_total:,}, Top-N={n_topn_total:,}, files={n_file_total:,}",
                            force=True,
                        )
                        for source_name, source in (("Stage-0", s0_chain_set), ("Top-N", topn_seed_chains)):
                            if _kb.poll():
                                break
                            for position, chain in enumerate(source):
                                if position % 8192 == 0 and _kb.poll():
                                    break
                                depth = len(split_rule_chain(chain))
                                if 1 < depth <= seed_pass_depth:
                                    external_seed_chains.append(chain)
                            activity.set_desc(
                                f"[STAGE S] Merged {source_name} source | rows={len(external_seed_chains):,}"
                            )
                        external_seed_chains.extend(custom_seed_chains)
                        activity.set_desc(
                            f"[STAGE S] Removing duplicate external chains | candidates={len(external_seed_chains):,}",
                            force=True,
                        )
                        external_seed_chains = list(dict.fromkeys(external_seed_chains))
                        activity.set_desc(
                            f"[STAGE S] External seed stream ready | unique={len(external_seed_chains):,}",
                            force=True,
                        )

                    if n_s0_total:
                        log_info(
                            f"[SEED]    STAGE 0 supplied {bold(cyan(str(n_s0_total)))} chain(s) "
                            "to the GPU-native Stage-S stream"
                        )
                    if n_topn_total:
                        log_info(
                            f"[SEED]    Top-N supplied {bold(cyan(str(n_topn_total)))} chain(s) "
                            "to the GPU-native Stage-S stream"
                        )
                    if n_file_total:
                        log_info(
                            f"[SEED]    Seed files supplied {bold(cyan(str(n_file_total)))} chain(s) "
                            "to the GPU-native Stage-S stream"
                        )
                    if custom_seed_chains:
                        log_info(
                            f"[SEED]    Custom seeds supplied {bold(cyan(str(len(custom_seed_chains))))} "
                            "chain(s) to the GPU-native Stage-S stream"
                        )

                    sbd = {}
                    if not _kb.quit_requested:
                        log_info(
                            "[SEED]    Building compact family manifest; Cartesian numeric/pattern "
                            "and date families are enumerated by OpenCL; only source-provided chains are streamed"
                        )
                        log_info(
                            f"[PIPELINE] Dispatching STAGE S GPU-native work: "
                            f"depth<=d{seed_pass_depth}, external={len(external_seed_chains):,} chains"
                        )
                        seed_hits = self.gpu_engine.run_seed_extraction_pass(
                            base_words, None, bloom_filter, rules_phase1,
                            extra_seed_chains=external_seed_chains,
                            max_depth=seed_pass_depth,
                        )
                        if seed_hits is None:
                            # Never silently drop a shard if a GPU cannot compile
                            # or execute the new native Stage-S kernel. Fall back
                            # to the established CPU-built SBD representation;
                            # this is slower and more RAM hungry, but preserves
                            # result coverage on older/unsupported OpenCL devices.
                            log_warn(
                                "[SEED] GPU-native Stage S did not complete; "
                                "using the compatibility seed-family builder"
                            )
                            sbd = self.gpu_engine.build_numeric_seed_families(
                                max_depth=seed_pass_depth
                            ) or {}
                            for chain in external_seed_chains:
                                parts = split_rule_chain(chain)
                                if (2 <= len(parts) <= seed_pass_depth
                                        and HashcatRuleValidator.validate_rule_for_gpu(chain)):
                                    sbd.setdefault(len(parts), set()).add(chain)
                            if not _kb.poll():
                                seed_hits = self.gpu_engine.run_seed_extraction_pass(
                                    base_words, sbd, bloom_filter, rules_phase1,
                                    extra_seed_chains=external_seed_chains,
                                )
                        if seed_hits:
                            all_counts.update(seed_hits)
                else:
                    sbd = {}
                    log_info("[SEED] Built-in numeric/pattern seed families skipped; user A-string payload scan remains enabled")

                _sst.set_count(len(external_seed_chains) + stage_s_rule_count, unit="rule/chain")
                self._note_gpu_phase("STAGE S — Seed Extraction")
                log_info(
                    f"[PIPELINE] STAGE S complete: A-string={len(a_string_hits):,} Bloom-positive, "
                    f"external sources={len(external_seed_chains):,}; next: STAGE 2 preparation"
                )
            # Stage S no longer materializes deterministic seed-family sets.
            # Keep the defensive clear for legacy/fallback callers before
            # allocating Stage-2 buffers.
            if sbd:
                sbd.clear()
                sbd = {}
            ts = time.time()
        else:
            if _kb.quit_requested:
                log_warn("[SEED]    Skipped — early exit")
                stage_profiler.note("STAGE S — Seed Extraction", extra="skipped: early exit")
            else:
                log_info(f"[SEED]    {yellow('Skipped')} (--no-builtin-seeds; no user A-string payloads)")
                stage_profiler.note("STAGE S — Seed Extraction", extra="skipped: no built-in seeds or user A-string payloads")
            sbd = {}
            ts = t1

        if _kb.poll():
            log_warn("[QUIT] Seed extraction complete — skipping Stage 2")
            stage_profiler.note("STAGE 2 — Rule Chain Search", extra="skipped: early exit")
            return _validated_counts()

        self.params['MAX_CHAIN_DEPTH'] = self.user_max_depth
        self.gpu_engine.params = self.params
        log_info(f"[PIPELINE] Preparing STAGE 2 GPU kernels for max depth {self.user_max_depth}")
        line_mode = not getattr(sys.stdout, "isatty", lambda: False)()
        with ActivityHeartbeat(
            f"[STAGE 2] Recompiling OpenCL kernels for max depth {self.user_max_depth}",
            interval=1.0, line_mode=line_mode,
        ):
            stage2_gpu_ready = self.gpu_engine.compile_kernel(force=True)
        if not stage2_gpu_ready:
            log_warn("Failed to recompile kernel for Stage 2 depth")
        # If this is a MultiGPUEngine and every device ended up disabled (e.g. a
        # driver hung during compile and was dropped), or a single GPUEngine got
        # poisoned the same way, there's nothing left to run Stage 2 on — skip it
        # cleanly instead of calling into a dead engine.
        no_gpu_left = (hasattr(self.gpu_engine, 'engines') and not self.gpu_engine.engines) or \
                      (not hasattr(self.gpu_engine, 'engines') and self.gpu_engine.context is None)
        if no_gpu_left:
            log_error("[S2]    No usable GPU remaining — skipping STAGE 2")

        if self.user_max_depth > 1 and not _kb.poll() and not no_gpu_left:
            log_section("STAGE 2 — Rule Chain Search")
            bd = getattr(self, "_stage2_seed_breakdown", None) or {}
            log_info(
                f"[S2]    Seed provenance (exclusive: Top-N > custom > Stage-0 > other) → "
                f"Stage-0={bold(cyan(str(bd.get('s0', 0))))} · "
                f"Top-N={bold(cyan(str(bd.get('topn', 0))))} · "
                f"custom={bold(cyan(str(bd.get('custom', 0))))} · "
                f"other={bold(cyan(str(bd.get('other', 0))))} · "
                f"unique_seed_chains={bd.get('seed_chains_total', len(seed_chains) if seed_chains else 0):,}"
            )
            _a_atoms_s2 = sum(1 for _rule in rules_phase2 if contains_a_string_operator(_rule))
            _a_seed_chains_s2 = sum(
                1 for _chain in (seed_chains or ()) if contains_a_string_operator(_chain)
            )
            log_info(
                f"[S2]    Atomic pool: {len(rules_phase2):,} entries "
                f"({_a_atoms_s2:,} A-string atoms, Bloom-positive only); "
                f"explicit A-containing seed chains={_a_seed_chains_s2:,}"
            )
            log_info(
                f"[A-STRING] Stage-2 atoms available={_a_atoms_s2:,}; "
                "A-string atoms and seed chains retain their original positions"
            )

            remaining = max(0, self.params['TARGET_SECONDS'] - (t1-t0))
            budget = remaining * self.params['EST_COMBOS_PER_SEC'] * TIME_SAFETY_FACTOR
            depths = list(range(2, self.user_max_depth+1))
            if budget>0 and base_words and depths:
                depth_budgets = {d: max(0, int(budget/len(depths)/(len(base_words)*d))) for d in depths}
            else:
                depth_budgets = {d:0 for d in depths}
            MIN_CHAINS = 5_000
            depth_budgets = {d: max(v, MIN_CHAINS) for d,v in depth_budgets.items()}
            for d in depths:
                key = f'depth{d}_override'
                if key in depth_overrides and depth_overrides[key] is not None:
                    depth_budgets[d] = depth_overrides[key]
                depth_budgets[d] = max(0, depth_budgets[d])
            if self.max_chains:
                total = sum(depth_budgets.values())
                if total > self.max_chains:
                    scale = self.max_chains / total
                    depth_budgets = {d: int(v*scale) for d,v in depth_budgets.items()}
            for d, bgt in depth_budgets.items():
                self.params[f'CHAIN_GEN_LIMIT_{d}'] = bgt
            log_info(f"[S2]    depth 2-{self.user_max_depth} | " + " | ".join(f"d{d}:{v:,}" for d,v in depth_budgets.items()))
            # IMPORTANT: with a single in-process GPUEngine, self.params and
            # gpu_engine.params were always the *same* dict object, so mutating
            # self.params in place (just above) was automatically visible to the
            # engine — no re-push needed. With process-isolated workers
            # (MultiGPUEngine/ProcessEngineProxy) that's no longer true: each
            # "params =" assignment ships a *copy* of the dict into the worker
            # process over IPC, so any mutation made afterwards (like the
            # CHAIN_GEN_LIMIT_* budgets we just computed) never reaches the
            # workers unless we push it again here. Without this, every worker
            # reads CHAIN_GEN_LIMIT_* as 0, generates ~no chains, and STAGE 2
            # finishes suspiciously fast with an almost-empty result.
            self.gpu_engine.params = self.params
            log_info(
                f"[PIPELINE] Dispatching STAGE 2: {len(rules_phase2):,} atomic pool entries, "
                f"{len(seed_chains):,} explicit seed chains, {sum(depth_budgets.values()):,} generated-chain budget"
            )
            with stage_profiler.track("STAGE 2 — Rule Chain Search", unit="chain") as _s2t:
                chains = self.gpu_engine.process_all_words_chain_rules(
                    base_words, rules_phase2, self.user_max_depth,
                    bloom_filter, single, seed_chains=seed_chains,
                )
                _s2t.set_count(sum(depth_budgets.values()))
                self._note_gpu_phase("STAGE 2 — Rule Chain Search")
            all_counts.update(chains)
            log_info(
                f"[PIPELINE] STAGE 2 complete: {len(chains):,} unique Bloom-positive chains; "
                f"total accumulated rules={len(all_counts):,}"
            )
        else:
            reason = "early exit" if _kb.poll() else ("no usable GPU" if no_gpu_left else "--max-depth 1")
            stage_profiler.note("STAGE 2 — Rule Chain Search", extra=f"skipped: {reason}")
            log_info(f"[PIPELINE] STAGE 2 skipped: {reason}")

        final_counts = _validated_counts()
        log_info(
            f"[PIPELINE] Extraction pipeline finished: {len(final_counts):,} validated rules; "
            "all completed stages handed off successfully"
        )
        return final_counts
