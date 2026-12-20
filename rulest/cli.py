"""
Command-line entry point: argument parsing and the Stage 0/1/S/2 pipeline
summary/report printing that wraps GPUExtractor.extract_rules().
"""
from __future__ import annotations

import os
import sys
import gc
import time
import shutil
import argparse
import atexit
import datetime
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import state
from .common import (
    print_banner, _print_controls, log_info, log_warn, log_error,
    bold, cyan, green, yellow, red, dim, _kb, set_global_seed,
    MAX_HASHCAT_CHAIN, BUILTIN_PROBES, EarlyExitRequested, split_rule_chain,
    HashcatRuleValidator, is_aggressive_truncation_rule,
)
from .devices import list_devices
from .extractor import GPUExtractor
from .a_string_family import (
    DEFAULT_STAGE_S_A_STRING_MAX_RULES,
    load_a_string_payload_file,
)
from .token_strip import (
    DEFAULT_TOKEN_STRIP_MAX_RULES, resolve_token_strip_workers,
    resolve_token_strip_chunk_size,
)
from .multi_gpu import MultiGPUEngine
from .minimize import minimize_by_signature
from .selection import select_rules_by_marginal_coverage
from .celf_seed_rules import load_celf_seed_rules, format_celf_seed_status_messages
from .io_utils import load_wordlist
from .profiling import stage_profiler
from utilities.hashcat_rule_format import format_hashcat_rule
from utilities.hashcat_rule_validation import contains_a_string_operator



def _apply_output_rule_policy(
    rule: str, *, exclude_aggressive_truncation: bool,
) -> str | None:
    """Apply final export validation and the explicitly requested truncation filter."""
    if not isinstance(rule, str) or not rule:
        return None
    if rule == ':':
        return rule
    if exclude_aggressive_truncation and is_aggressive_truncation_rule(rule):
        return None
    if not HashcatRuleValidator.validate_rule_for_gpu(rule):
        return None
    return rule


def _apply_output_policy_to_counts(counts, *, exclude_aggressive_truncation: bool):
    """Return output counts and the number of rejected candidate chains."""
    output = Counter()
    removed = 0
    for rule, count in counts.items():
        accepted = _apply_output_rule_policy(
            rule, exclude_aggressive_truncation=exclude_aggressive_truncation,
        )
        if accepted is None:
            removed += 1
            continue
        output[accepted] += count
    return output, removed


def _write_a_string_output_header(stream, a_rule_count: int) -> None:
    """Describe A-string support only when A-string rules are really exported."""
    if a_rule_count <= 0:
        return
    stream.write(f'# A-string rules  : {a_rule_count:,} exported\n')
    stream.write('# A-string support: Hashcat 8.1.0+ AN"STR" syntax required for execution\n')
    stream.write('# A-string backend: RULEOPS CPU reference and OpenCL apply() implement byte-oriented insertion\n')
    stream.write('# A-string positions: UTF-8-byte based; positions 0-35, or z to append\n')


def main():
    ap = argparse.ArgumentParser(prog='rulest', description='GPU-Compatible Hashcat Rules Engine (optimized)',
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # Every option below takes a single-letter short form alongside its long
    # name (e.g. --select-budget / -b), normalized the same way -o/--output
    # already worked, so any flag can be used either way. A handful of rare/
    # dangerous switches (--bloom-no-shard, --allow-reject-rules) and the
    # numbered --depthN-chains family intentionally have no short form —
    # one letter per depth (2..10) would eat most of the alphabet for
    # options nobody runs from memory anyway.
    ap.add_argument('base_wordlist', nargs='?')
    ap.add_argument('target_wordlist', nargs='?')
    ap.add_argument('-o','--output', default='rulest_output.txt')
    ap.add_argument('--output-format', choices=['line', 'expanded'], default='line',
                    help='Rule file format: compact Hashcat lines (default) or operator-spaced expanded format, like Concentrator.')
    ap.add_argument('-d', '--device', default=None, metavar='SPEC',
                    help='Device index, name substring, "all" to run every detected GPU in parallel, '
                         'or a comma-separated list of indices (e.g. "0,1") to run only those GPUs in parallel '
                         '(default: auto-select best single GPU)')
    ap.add_argument('-L', '--list-devices', action='store_true')
    ap.add_argument('-m', '--max-depth', type=int, default=2)
    ap.add_argument('-t', '--target-hours', type=float, default=0.5)
    ap.add_argument('-c', '--max-chains', type=int, default=0)
    ap.add_argument('-B', '--bloom-mb', type=int, default=0)
    ap.add_argument('--bloom-no-shard', action='store_true')
    ap.add_argument('-r', '--seed-rules', default=None)
    for i in range(2,11):
        ap.add_argument(f'--depth{i}-chains', type=int, default=None, dest=f'depth{i}_chains')
    ap.add_argument('--allow-reject-rules', action='store_true')
    ap.add_argument('-n', '--no-builtin-seeds', action='store_true',
                    help='Skip built-in Stage-S numeric/pattern seed families. A supplied --a-string-payload-file is still processed.')
    ap.add_argument('--no-minimize', action='store_true',
                    help='Skip signature-based functional minimization and keep the extracted rule set as-is.')
    topn = ap.add_argument_group('Top-N Seed Injection (in-memory)')
    topn.add_argument('--topn-seeds', action='store_true',
                      help='Generate Top-N seeds from the target wordlist in memory and inject '
                           'them into Stage S / Stage 1 (no intermediate .rule file).')
    topn.add_argument('--topn-n', type=int, default=400000, metavar='N',
                      help='How many top target passwords to analyse (default 400000).')
    topn.add_argument('--topn-max-seeds', type=int, default=150000, metavar='N',
                      help='Max Top-N seed rules to generate (0 = unlimited; default 150000). This limits seed injection only, not the final CELF-selected ruleset.')
    topn.add_argument('--topn-complementary', action='store_true',
                      help='Bias Top-N toward patterns Stage 0 rarely emits '
                           '(leet+year, reverse+digit, transform+year+special, …).')
    topn.add_argument('--topn-no-adaptive-budget', action='store_false', dest='topn_adaptive', default=True,
                      help='Disable data-driven family-budget reallocation for Top-N and use only '
                           'the static priors (adaptive budgeting is on by default).')
    topn.add_argument('--topn-profile', default=None, metavar='PATH',
                      help='Path to a ruleops.pcfg-profile.v1 JSON report (e.g. reports/pcfg.hashmob.medium.json). '
                           'Nudges Top-N family budgets using aggregate composition stats.')
    topn.add_argument('--topn-inject-cap', type=int, default=100000, metavar='N',
                      help='Max Top-N chain seeds injected into Stage S / Stage 2 after quality sort '
                           '(atomic seeds are always kept). 0 = no cap. Default 100000.')
    topn.add_argument('--topn-workers', type=int, default=0, metavar='N',
                      help='Top-N affix scan worker processes: 0 = all CPUs available through affinity/cgroup limits (default), 1 = serial, positive = explicit worker count.')
    stage_s = ap.add_argument_group('STAGE S — Built-in seed families')
    stage_s.add_argument('--stage-s-a-string-max-rules', type=int, default=DEFAULT_STAGE_S_A_STRING_MAX_RULES, metavar='N',
                         help='Maximum total Stage-S A-string rules across user-file and built-in payloads; 0 = unlimited (default). Positive values cap the shared total. User payloads have priority; positions use UTF-8 byte lengths and every valid insertion position plus append.')
    stage_s.add_argument('--disable-stage-s-a-strings', action='store_true',
                         help='Disable only the curated built-in A-string inventory; a supplied --a-string-payload-file is still processed.')
    stage_s.add_argument('--a-string-payload-file', default=None, metavar='PATH',
                         help='UTF-8 text file with one literal payload per line. Each payload is expanded across every Hashcat-valid A-string position and append, then checked against the BASE→TARGET Bloom filter. This input is independent of built-in seed switches.')
    pt = ap.add_argument_group('STAGE 0 — Token-Strip')
    pt.add_argument('-T', '--token-strip', action='store_true')
    pt.add_argument('--token-strip-min-stem', type=int, default=4)
    pt.add_argument('--token-strip-max-prefix', type=int, default=4)
    pt.add_argument('--token-strip-max-suffix', type=int, default=4)
    pt.add_argument('--token-strip-min-leet-amb', type=int, default=3)
    pt.add_argument('--token-strip-workers', type=int, default=0,
                    help='Worker processes (0 = all CPUs available through affinity/cgroup limits; positive values set an explicit count).')
    pt.add_argument('--token-strip-chunk-size', type=int, default=512,
                    help='Words per Stage-0 CPU worker task (default 512; values above 512 are clamped).')
    pt.add_argument('--token-strip-backend', choices=('gpu', 'auto', 'cpu'), default='gpu',
                    help='Stage 0 backend: gpu (default; OpenCL generation + exact verification + global dedup), auto (GPU-native with CPU fallback on initialization failure), or cpu (CPU-only reference path). CPU replays unique GPU records for final parity.')
    pt.add_argument('--token-strip-gpu-batch', type=int, default=32768, metavar='N',
                    help='TARGET words per Stage-0 native OpenCL generation batch (default 32768; clamped to 1..65536; output buffer retries smaller batches on overflow).')
    pt.add_argument('--token-strip-local-size', type=int, choices=(16, 32, 64, 128), default=32, metavar='N',
                    help='Stage-0 OpenCL lanes per TARGET work-group (default 32). Benchmark 16/32/64/128 on your GPU.')
    pt.add_argument('--stage0-profile', action='store_true',
                    help='Enable detailed Stage-0 OpenCL/host profiling and write reports/stage0-profile-*.json.')
    pt.add_argument('--stage0-profile-path', default=None, metavar='PATH',
                    help='Write detailed Stage-0 profile JSON to PATH (also enables profiling).')
    pt.add_argument('--token-strip-max-rules', type=int, default=DEFAULT_TOKEN_STRIP_MAX_RULES, metavar='N',
                    help='Optional maximum unique ordinary Stage-0 Token-Strip rules; 0 (default) means unlimited. A-string candidates are generated separately in Stage S.')
    pt.add_argument('--token-strip-bloom-mb', type=int, default=0,
                    help='Stage 0 base membership: 0 = exact set[str] (default), '
                         '>0 = Bloom filter of this many MB, <0 = auto '
                         '(exact for small bases, ~8 bits/item Bloom for large). '
                         'False positives only cost CPU; every hit is still '
                         'verified by the rule chain.')
    stage2 = ap.add_argument_group('STAGE 2 — Random chain composition')
    stage2.add_argument('--stage2-a-chain-atom-limit', type=int, default=None, metavar='N',
                        help='Maximum A-string atoms sampled for random Stage-2 chain composition; 0 = all eligible atoms. Explicit seed-chain atoms are always retained. Default: 8192.')
    stage2.add_argument('--stage2-a-chain-fraction', type=float, default=None, metavar='P',
                        help='Requested fraction of Stage-2 generation attempts reserved for a chain with A-string atom(s) (0.0–1.0; effective share is capped at 0.50). Default: 0.15.')
    stage2.add_argument('--stage2-a-chain-max-a-strings', type=int, choices=(1, 2), default=None, metavar='N',
                        help='Number of A-string atoms composed into reserved random Stage-2 chains: 1 or 2. Default: 1. Applies only to random A-bearing chains; explicit seed chains are unchanged.')
    sel = ap.add_argument_group('Rule Selection (post-processing)')
    sel.add_argument('-M', '--select-mode', choices=['frequency', 'greedy'], default='greedy',
                      help="greedy (default): CELF marginal-coverage selection against the real TARGET wordlist. "
                           "Use frequency to sort by raw GPU hit count instead.")
    sel.add_argument('-b', '--select-budget', type=int, default=0,
                      help="Max rules to keep with --select-mode greedy (0 = run to "
                           "saturation, i.e. until no remaining rule adds new coverage).")
    sel.add_argument('-s', '--select-budgets', default=None,
                      help="Comma-separated list of budgets (e.g. '100,1000,10000,150000') to "
                           "additionally emit as separate prefix files '<output>.<budget>.txt' "
                           "cut from the same greedy ordering — lets you compare recovery vs. "
                           "budget without rerunning coverage eval for each size.")
    sel.add_argument('-a', '--select-cost-alpha', type=float, default=0.0,
                      help="gain(r) = new_recovery(r) / depth(r)**alpha. 0 (default) = pure "
                           "marginal coverage. >0 favors shorter/cheaper chains among rules "
                           "with similar marginal gain.")
    sel.add_argument('--select-cost-profile', type=Path, default=None,
                      help="Optional ruleops.pcfg-profile.v1 JSON report (see programs/cli/run_pcfg_profile.py "
                           "/ --pcfg-profile on programs/cli/run_topn_seedgen.py). Multiplies each candidate's "
                           "cost by how over/under-represented its literal digit/letter/symbol "
                           "characters are in this corpus, so CELF's cost-aware ranking -- which "
                           "decides what actually lands in a small --select-budget, unlike the "
                           "seed pool's own family budgets once that pool is generated unlimited "
                           "-- favors characteristically common, cheap literals over rare ones. "
                           "Works with or without --select-cost-alpha (chain-depth cost).")
    sel.add_argument('--celf-seed-rules', action='append', default=[], metavar='PATH',
                     help='Add a curated Hashcat rule file directly to the CELF candidate pool. '
                          'May be repeated; imported rules are validated and exact-scored, not preselected.')
    sel.add_argument('--celf-seed-max-rules', type=int, default=1000, metavar='N',
                     help='Maximum unique external CELF seed candidates across all files (any positive integer; default 1000).')
    ap.add_argument('--exclude-aggressive-truncation', action='store_true',
                    help="Optional filter: never generate or import rules whose chain contains "
                         "x (extract), O (omit) or ' (truncate-at-position) -- the three "
                         "position-parametrized commands that expand combinatorially and tend "
                         "to dominate a candidate pool. Applied at the earliest point (Stage 0/1 "
                         "atomic rule generation) and to --celf-seed-rules imports, so these "
                         "rules are never passed to CELF in the first place. [ and ] are left "
                         "unaffected. Off by default.")
    sel.add_argument('-e', '--exact-recovery', action='store_true',
                      help="Explicitly report exact distinct target-word recovery after greedy "
                           "selection. Greedy coverage is already exact: bloom-positive GPU "
                           "hits are resolved through the exact verification kernel before CELF "
                           "selection, so this flag adds reporting only (no second GPU pass).")
    ap.add_argument('-S', '--seed', type=int, default=None, metavar='N',
                    help='RNG seed. With a fixed --seed, repeated runs on the same BASE/TARGET '
                         'wordlists and the same other flags produce identical output (same rules, '
                         'same order): chain sampling and any other '
                         'randomized step become deterministic, and so does Python\'s string-hash-'
                         'dependent set ordering (this flag re-execs the process once, early, with '
                         'PYTHONHASHSEED fixed accordingly). Default: unset = a different, random '
                         'sequence every run, as before. Note GPU floating-point reduction order can '
                         'in rare cases still vary independently of this flag.')
    ap.add_argument('-D', '--debug', action='store_true')
    ap.add_argument('-p', '--profile', action='store_true',
                    help='Enable profiling: prints a per-stage wall-clock breakdown table '
                         '(STAGE 0-2, bloom build, minimization, selection/CELF) at the end '
                         'of the run, with GPU-level CELF detail folded into the Selection '
                         'row. Equivalent to setting RULEST_PROFILE=1 (and implies the finer '
                         'RULEST_CELF_PROFILE=1 GPU-event accounting); use for tuning, not '
                         'for normal runs, since the CELF side adds a little per-call overhead.')
    # RULEOPS_STAGE2_A_STRING_UI_CONFIG_V1
    args = ap.parse_args()

    # Pass explicit CLI/UI values to the existing Stage-2 sampler without
    # changing its defaults or overriding environment values when omitted.
    if args.stage2_a_chain_atom_limit is not None:
        if args.stage2_a_chain_atom_limit < 0:
            ap.error('--stage2-a-chain-atom-limit must be 0 (all) or a positive integer')
        os.environ['RULEST_STAGE2_A_CHAIN_ATOM_LIMIT'] = str(args.stage2_a_chain_atom_limit)
    if args.stage2_a_chain_fraction is not None:
        if not 0.0 <= args.stage2_a_chain_fraction <= 1.0:
            ap.error('--stage2-a-chain-fraction must be between 0.0 and 1.0')
        os.environ['RULEST_STAGE2_A_CHAIN_FRACTION'] = str(args.stage2_a_chain_fraction)
    if args.stage2_a_chain_max_a_strings is not None:
        os.environ['RULEST_STAGE2_A_CHAIN_MAX_A_STRINGS'] = str(args.stage2_a_chain_max_a_strings)

    if args.select_cost_profile is not None and not args.select_cost_profile.is_file():
        log_error(f"--select-cost-profile not found: {args.select_cost_profile}")
        sys.exit(1)

    if args.seed is not None:
        # Python randomizes str/bytes hashing per-process (PYTHONHASHSEED),
        # which changes the iteration order of plain set()s (rule chains are
        # frequently deduped/collected into a set() before being consumed) —
        # dicts are insertion-ordered and unaffected, but sets aren't. That
        # can't be fixed by calling random.seed()/np.random.seed() after the
        # fact; the interpreter has to start with PYTHONHASHSEED already set.
        # So: re-exec ourselves, once, with it pinned to a value derived from
        # --seed, before doing anything else. The guard on os.environ avoids
        # re-execing forever if it's already set correctly (e.g. the user set
        # it in their shell, or this *is* the re-exec).
        _wanted_hashseed = str(args.seed % (2**32))
        if os.environ.get('PYTHONHASHSEED') != _wanted_hashseed:
            os.environ['PYTHONHASHSEED'] = _wanted_hashseed
            os.execv(sys.executable, [sys.executable] + sys.argv)
        set_global_seed(args.seed)

    state.RNG_SEED = args.seed
    state.ALLOW_REJECT_RULES = args.allow_reject_rules
    state.set_exclude_aggressive_truncation(args.exclude_aggressive_truncation)
    state.VERBOSE = args.debug
    # Single switch for every profiling signal in the pipeline: the always-cheap
    # per-stage wall-clock table (STAGE 0-2, bloom build, minimize, selection) and
    # the heavier per-call GPU-event CELF accounting inside gpu_engine.py, which is
    # itself gated on this same env var so it stays off unless asked for. Either the
    # flag (-p/--profile) or the env var (for scripted/GUI launches that don't go
    # through argparse) turns both on together -- no more needing to know there
    # were two switches.
    profiling_on = args.profile or os.environ.get("RULEST_PROFILE") == "1" or \
                   os.environ.get("RULEST_CELF_PROFILE") == "1"
    if profiling_on:
        os.environ["RULEST_CELF_PROFILE"] = "1"
    stage_profiler.configure(profiling_on)
    print_banner()
    log_info(
        "[CONFIG] Aggressive truncation filter: "
        + ("ON (x/O/' chains excluded)" if state.EXCLUDE_AGGRESSIVE_TRUNCATION else "OFF (x/O/' chains allowed)")
    )
    _print_controls()
    if args.list_devices: list_devices(); sys.exit(0)
    if not args.base_wordlist or not args.target_wordlist:
        ap.print_help(); print(); log_error("Both BASE and TARGET wordlists required"); sys.exit(1)
    if args.stage_s_a_string_max_rules < 0:
        log_error('--stage-s-a-string-max-rules must be 0 (unlimited) or a positive integer')
        sys.exit(1)
    a_string_payloads = []
    if args.a_string_payload_file:
        try:
            # Parse and validate the complete user inventory. The optional run-time
            # cap is applied later in Stage S, where file order defines priority.
            # Zero is unlimited, including for large user-supplied payload files.
            a_string_payloads = load_a_string_payload_file(args.a_string_payload_file)
            log_info(
                f"[A-STRING] Loaded {len(a_string_payloads):,} user UTF-8 payload(s) "
                f"from {args.a_string_payload_file}"
            )
        except (OSError, ValueError) as exc:
            log_error(f"Could not load A-string payload file: {exc}")
            sys.exit(1)
    if args.celf_seed_max_rules < 1:
        log_error('--celf-seed-max-rules must be at least 1')
        sys.exit(1)
    if args.celf_seed_rules and args.select_mode != 'greedy':
        log_error('--celf-seed-rules requires --select-mode greedy')
        sys.exit(1)
    if args.max_depth > MAX_HASHCAT_CHAIN:
        log_warn(f"Depth capped to {MAX_HASHCAT_CHAIN}"); args.max_depth=MAX_HASHCAT_CHAIN
    elif args.max_depth < 1:
        log_error("--max-depth >=1")
        sys.exit(1)
    celf_seed_rules = []
    celf_seed_stats = None
    if args.celf_seed_rules:
        try:
            celf_seed_rules, celf_seed_stats = load_celf_seed_rules(
                args.celf_seed_rules,
                max_rules=args.celf_seed_max_rules,
                max_depth=args.max_depth,
                exclude_aggressive_truncation=args.exclude_aggressive_truncation,
            )
            celf_seed_rules = list(dict.fromkeys(
                accepted
                for rule in celf_seed_rules
                if (accepted := _apply_output_rule_policy(
                    rule,
                    exclude_aggressive_truncation=bool(args.exclude_aggressive_truncation),
                )) is not None
            ))
        except (OSError, ValueError) as exc:
            log_error(f'[CELF SEED] {exc}')
            sys.exit(1)
    for message in format_celf_seed_status_messages(
        args.celf_seed_rules,
        celf_seed_rules,
        celf_seed_stats,
        max_rules=args.celf_seed_max_rules,
        max_depth=args.max_depth,
        stage_seed_path=args.seed_rules,
    ):
        log_info(message)

    log_info(f"  base      : {bold(args.base_wordlist)}")
    log_info(f"  target    : {bold(args.target_wordlist)}")
    shard_note = yellow('[sharding forced off]') if args.bloom_no_shard else dim('(auto: shard if >512MB)')
    log_info(f"  depth     : {bold(str(args.max_depth))}  |  hours: {bold(str(args.target_hours))}  |  bloom: {bold(str(args.bloom_mb or 'auto'))}MB  {dim('(GPU-only)')}  {shard_note}")
    if args.seed_rules: log_info(f"  seeds     : {bold(args.seed_rules)}")
    if args.no_minimize:
        log_info(f"  minimize  : {yellow('disabled')} — functional-equivalence pruning will be skipped")
    else:
        log_info(f"  minimize  : {green('enabled')} — signature-based functional minimization")
    if getattr(args, "topn_seeds", False):
        mode = "complementary" if getattr(args, "topn_complementary", False) else "standard"
        prof = getattr(args, "topn_profile", None)
        prof_note = f"  profile={prof}" if prof else ""
        cap = getattr(args, "topn_inject_cap", 100000)
        cap_note = f", inject_cap={cap:,}" if cap and cap > 0 else ", inject_cap=none"
        log_info(f"  topn      : {green('enabled')} [{mode}] — in-memory injection "
                 f"(top_n={getattr(args,'topn_n',400000):,}, max_seeds={getattr(args,'topn_max_seeds',150000):,}, workers={getattr(args,'topn_workers',0) or 'auto'}{cap_note}){prof_note}")
    if args.seed is not None:
        log_info(f"  rng seed  : {bold(str(args.seed))}  {dim('(deterministic — reruns on the same data will match)')}")
    print()

    _EXCL = dim('[time budget: excluded]')
    _INCL = dim('[time budget: included]')

    if args.token_strip:
        _inj = green('→ STAGE S sbd → STAGE 2') if not args.no_builtin_seeds else yellow('→ STAGE 1 only → STAGE 2')
        bloom_desc = args.token_strip_bloom_mb
        if bloom_desc == 0:
            bloom_desc = 'exact'
        elif bloom_desc < 0:
            bloom_desc = 'auto'
        else:
            bloom_desc = f'{bloom_desc}MB'
        s0_workers = resolve_token_strip_workers(args.token_strip_workers) if args.token_strip_backend == "cpu" else 0
        s0_cpu_batch = resolve_token_strip_chunk_size(args.token_strip_chunk_size) if args.token_strip_backend == "cpu" else 0
        s0_profile_path = getattr(args, "stage0_profile_path", None) or ("auto" if getattr(args, "stage0_profile", False) else None)
        log_info(f"  {bold(cyan('STAGE 0'))}  : {green('enabled')} — {('CPU exact-match' if args.token_strip_backend == 'cpu' else 'GPU-native generation + exact GPU verification/dedup + CPU reference parity')}  min-stem={args.token_strip_min_stem}  prefix={args.token_strip_max_prefix}  suffix={args.token_strip_max_suffix}  leet-amb={args.token_strip_min_leet_amb}  workers={s0_workers}  cpu-batch={s0_cpu_batch}  bloom={bloom_desc}  backend={args.token_strip_backend}  gpu-batch={args.token_strip_gpu_batch:,}  local-size={args.token_strip_local_size}  profile={'on' if s0_profile_path else 'off'}  {_inj}  {_EXCL}")
    else:
        log_info(f"  {bold(dim('STAGE 0'))}  : {red('disabled')}")

    log_info(f"  {bold(cyan('STAGE 1'))}  : {green('enabled')} — single-rule GPU sweep  {_INCL}")

    if not args.no_builtin_seeds:
        a_string_status = (
            'A-string insertion'
            if not args.disable_stage_s_a_strings
            else 'built-in A-string inventory disabled'
        )
        a_string_limit = (
            'unlimited' if args.stage_s_a_string_max_rules == 0
            else f'{args.stage_s_a_string_max_rules:,} rules'
        )
        log_info(f"  {bold(cyan('STAGE S'))}  : {green('enabled')} — numeric/pattern seed families A-Q + {a_string_status} (A-string limit {a_string_limit})  {_EXCL}")
    else:
        log_info(f"  {bold(dim('STAGE S'))}  : {red('disabled')}  (--no-builtin-seeds)")

    log_info(f"  {bold(cyan('STAGE 2'))}  : {green('enabled')} — rule-chain GPU search  depth 2-{args.max_depth}  {_INCL}")

    if args.select_mode == 'greedy':
        budget_note = 'unbounded (saturation)' if args.select_budget <= 0 else f'{args.select_budget:,}'
        log_info(f"  {bold(cyan('SELECT'))}  : {green('greedy')} — CELF marginal-coverage over real TARGET  "
                 f"budget={budget_note}  cost_alpha={args.select_cost_alpha}")
        if args.select_cost_profile:
            log_info(f"            cost profile: {args.select_cost_profile} "
                     f"(digit/letter/symbol literals cost-weighted by corpus composition)")
        if args.select_budgets:
            log_info(f"            budget sweep: {args.select_budgets}")
    else:
        log_info(f"  {bold(dim('SELECT'))}  : {dim('frequency')} — explicitly selected raw GPU hit-count sorting (CELF skipped)")
    print()

    # Start the one run-wide controller before reading either corpus. The
    # same control stream is inherited by Stage 0, minimizer and GPU workers.
    _kb.start()
    atexit.register(_kb.stop)

    # Keep both corpora resident in Shared Memory. The loader also checks the
    # shared controller between file blocks, so q can stop this phase cleanly.
    base_words = None
    target_words = None
    try:
        base_words = load_wordlist(
            args.base_wordlist,
            retain_membership_index=bool(args.token_strip and (args.token_strip_bloom_mb == 0 or args.token_strip_backend != "cpu")),
        )
        target_words = load_wordlist(args.target_wordlist)
    except EarlyExitRequested:
        log_warn("[QUIT] Early exit during wordlist loading — no rules had been generated")
        for _wordlist in (base_words, target_words):
            close_wordlist = getattr(_wordlist, "close", None)
            if callable(close_wordlist):
                try:
                    close_wordlist()
                except Exception:
                    pass
        _kb.stop()
        return
    print()
    if _kb.poll():
        log_warn("[QUIT] Early exit after wordlist loading — GPU initialization skipped")
        for _wordlist in (base_words, target_words):
            close_wordlist = getattr(_wordlist, "close", None)
            if callable(close_wordlist):
                try:
                    close_wordlist()
                except Exception:
                    pass
        _kb.stop()
        return

    t_start = time.time()
    stage_profiler.begin_run()
    extractor = GPUExtractor(
        len(base_words), len(target_words), args.max_depth, args.device,
        args.target_hours, args.max_chains, args.seed_rules, args.bloom_mb,
        builtin_seeds=not args.no_builtin_seeds,
        bloom_no_shard=args.bloom_no_shard,
        token_strip=args.token_strip,
        token_strip_min_stem=args.token_strip_min_stem,
        token_strip_max_prefix=args.token_strip_max_prefix,
        token_strip_max_suffix=args.token_strip_max_suffix,
        token_strip_min_leet_amb=args.token_strip_min_leet_amb,
        token_strip_workers=args.token_strip_workers,
        token_strip_chunk_size=args.token_strip_chunk_size,
        token_strip_backend=args.token_strip_backend,
        token_strip_gpu_batch=args.token_strip_gpu_batch,
        token_strip_local_size=args.token_strip_local_size,
        stage0_profile_path=(args.stage0_profile_path or ("auto" if args.stage0_profile else None)),
        token_strip_bloom_mb=args.token_strip_bloom_mb,
        token_strip_max_rules=args.token_strip_max_rules,
        stage_s_a_string_max_rules=args.stage_s_a_string_max_rules,
        stage_s_a_string_enabled=not args.disable_stage_s_a_strings,
        a_string_payloads=a_string_payloads,
        rng_seed=args.seed,
        topn_seeds=args.topn_seeds,
        topn_n=args.topn_n,
        topn_max_seeds=args.topn_max_seeds,
        topn_complementary=args.topn_complementary,
        topn_adaptive=args.topn_adaptive,
        topn_profile=getattr(args, "topn_profile", None),
        topn_inject_cap=getattr(args, "topn_inject_cap", 100000),
        topn_workers=getattr(args, "topn_workers", 0),
    )
    depth_overrides = {f'depth{i}_override': getattr(args, f'depth{i}_chains') for i in range(2,11)}
    # Greedy CELF selection (below) still needs one live GPU from this same
    # pool: it runs after extract_rules() returns, on extractor.gpu_engine
    # directly (CELF is single-GPU only -- see _resolve_single_engine in
    # selection.py -- but it reuses whichever device survived extraction
    # rather than opening a second one). So a MultiGPUEngine must NOT be
    # shut down here when selection is still going to use it: doing so
    # used to terminate every worker process right after Stage 0-3 and
    # leave Selection holding a dead engine, surfacing later as either a
    # hang or an unrelated-looking AttributeError deep in _GpuExactScorer.
    # Non-greedy ('frequency') mode never touches the GPU again, so it's
    # still safe -- and good practice -- to free the pool immediately.
    try:
        raw_counts = extractor.extract_rules(base_words, target_words, **depth_overrides)
    finally:
        if isinstance(extractor.gpu_engine, MultiGPUEngine) and (args.select_mode != 'greedy' or _kb.quit_requested):
            extractor.gpu_engine.shutdown()
    # Keep keyboard listener alive through minimize + coverage + CELF +
    # local-search so [p]/[r]/[q] work on every stage, not only STAGE 0–2.

    if args.select_mode != 'greedy' or _kb.quit_requested:
        # Frequency mode / an early-quit greedy run no longer touches either corpus after extraction/minimize
        # input collection. Release engine caches/callbacks before closing the
        # shared segments, then free both wordlists before the expensive
        # minimization pass (important for 400MB+ TARGET files).
        gpu_engine = getattr(extractor, "gpu_engine", None)
        if gpu_engine is not None:
            try:
                release = getattr(gpu_engine, "release_run_references", None)
                if callable(release):
                    release()
            except Exception as exc:
                log_warn(f"[RAM] Could not release GPU word references: {exc}")
        for _wordlist_name, _wordlist in (("base_words", base_words), ("target_words", target_words)):
            close_wordlist = getattr(_wordlist, "close", None)
            if callable(close_wordlist):
                try:
                    close_wordlist()
                except Exception as exc:
                    log_warn(f"[RAM] Could not close {_wordlist_name}: {exc}")
        del target_words
        gc.collect()
    if _kb.quit_requested: log_warn("[QUIT]  Early exit — saving partial results")
    raw_candidate_count = len(raw_counts)
    raw_a_candidates = sum(1 for rule in raw_counts if contains_a_string_operator(rule))
    log_info(f"\n[GPU]  Raw bloom-filter candidates: {bold(cyan(str(raw_candidate_count)))}")
    if raw_a_candidates:
        log_info(f"[A-STRING] Raw A-containing candidates before minimization: {raw_a_candidates:,}")
    print()

    if _kb.quit_requested:
        log_warn("[MIN] Skipped — early exit requested; preserving discovered candidates without functional minimization")
        final_counts = raw_counts
        stage_profiler.note("Minimization (dedup)", extra="skipped: early exit")
    elif args.no_minimize:
        log_info("[MIN] Disabled by user — preserving all extracted candidates without functional-equivalence pruning")
        final_counts = raw_counts
        stage_profiler.note("Minimization (dedup)", extra="disabled by user")
    else:
        with stage_profiler.track("Minimization (dedup)", unit="rule") as _mint:
            final_counts = minimize_by_signature(raw_counts, BUILTIN_PROBES)
            _mint.set_count(raw_candidate_count)
    final_counts, policy_removed = _apply_output_policy_to_counts(
        final_counts,
        exclude_aggressive_truncation=bool(args.exclude_aggressive_truncation),
    )
    if policy_removed:
        log_info(
            f"[POLICY] Final candidate policy: removed={policy_removed:,}; "
            f"aggressive_truncation={'excluded' if args.exclude_aggressive_truncation else 'allowed'}"
        )
    if ':' not in final_counts: final_counts[':'] = 0
    final_a_candidates = sum(1 for rule in final_counts if contains_a_string_operator(rule))
    if raw_a_candidates or final_a_candidates:
        log_info(
            f"[A-STRING] Candidates after functional minimization: {final_a_candidates:,} "
            f"(from {raw_a_candidates:,} raw A-containing candidates)"
        )

    # The raw Counter can contain millions of Python dict entries.  It is no
    # longer needed once minimization has returned; keeping it alive through
    # CELF unnecessarily doubles a large part of the rule-count memory.
    del raw_counts
    gc.collect()

    if args.select_mode == 'greedy' and _kb.quit_requested:
        # A quit can arrive during minimization, after the extraction cleanup
        # branch above. CELF will be skipped, so release its retained inputs now.
        gpu_engine = getattr(extractor, "gpu_engine", None)
        if isinstance(gpu_engine, MultiGPUEngine):
            gpu_engine.shutdown()
        if gpu_engine is not None:
            try:
                release = getattr(gpu_engine, "release_run_references", None)
                if callable(release):
                    release()
            except Exception as exc:
                log_warn(f"[RAM] Could not release GPU references after early quit: {exc}")
        for _wordlist_name, _wordlist in (("base_words", base_words), ("target_words", target_words)):
            close_wordlist = getattr(_wordlist, "close", None)
            if callable(close_wordlist):
                try:
                    close_wordlist()
                except Exception as exc:
                    log_warn(f"[RAM] Could not close {_wordlist_name} after early quit: {exc}")
        target_words = None
        gc.collect()

    depth_dist = defaultdict(int)
    for index, r in enumerate(final_counts):
        if index % 16384 == 0 and _kb.poll():
            break
        if r != ':': depth_dist[len(split_rule_chain(r))] += 1
    ds = '  '.join(f"d{d}:{depth_dist[d]:,}" for d in sorted(depth_dist))
    final_rules = len(final_counts) - (1 if ':' in final_counts else 0)
    removed = max(0, raw_candidate_count - len(final_counts))

    # Greedy CELF consumes the rule pool directly; sorting millions of rules
    # by frequency here was unused work and an avoidable large temporary list.
    si = None
    if args.select_mode != 'greedy' or _kb.quit_requested:
        si = (
            list(final_counts.items())
            if _kb.quit_requested else
            sorted(final_counts.items(), key=lambda kv: (-kv[1], len(split_rule_chain(kv[0])), kv[0]))
        )
        if _kb.quit_requested and si:
            # Sorting is a single C/Python sort operation, so it cannot be
            # interrupted mid-flight. Switch back to discovery order as soon
            # as it returns, then skip every later expensive selection phase.
            si = None
            si = list(final_counts.items())
    def _write_ruleset_file(path, ordered_rules, sort_desc, extra_header=None):
        # Last line of defense: every writer (frequency, CELF and budget
        # sweeps) must honor the same active validator flags, even if an
        # upstream stage or imported candidate path accidentally bypassed it.
        before_export_validation = len(ordered_rules)
        ordered_rules = list(dict.fromkeys(
            accepted
            for rule in ordered_rules
            if (accepted := _apply_output_rule_policy(
                rule,
                exclude_aggressive_truncation=bool(args.exclude_aggressive_truncation),
            )) is not None
        ))
        dropped_at_export = before_export_validation - len(ordered_rules)
        if dropped_at_export:
            log_warn(
                f"[OUT] Final validator removed {dropped_at_export:,} rule(s) "
                "that violate the active export policy"
            )
        output_a_rule_count = sum(1 for rule in ordered_rules if contains_a_string_operator(rule))
        quit_at_write_start = _kb.quit_requested
        with open(path, 'w', encoding='utf-8') as f:
            f.write("# rulest — GPU-Compatible Hashcat Rules Engine (optimized)\n")
            f.write(f"# Generated      : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# Base           : {os.path.basename(args.base_wordlist)}\n")
            f.write(f"# Target         : {os.path.basename(args.target_wordlist)}\n")
            f.write(f"# Depth          : 1-{args.max_depth}\n")
            f.write(f"# Format         : {args.output_format}\n")
            f.write(
                "# Aggressive truncation: "
                + ("excluded (x/O/')\n" if args.exclude_aggressive_truncation else "allowed (x/O/')\n")
            )
            _write_a_string_output_header(f, output_a_rule_count)
            bloom_mb = args.bloom_mb if args.bloom_mb>0 else "auto"
            f.write(f"# Bloom          : {bloom_mb} MB  (sharding: {'disabled' if args.bloom_no_shard else 'auto'})\n")
            f.write(f"# STAGE 0        : core + insert mode  GPU-verified candidates\n")
            f.write("#\n")
            f.write(f"# GPU raw candidates      : {raw_candidate_count:,}\n")
            if args.no_minimize:
                f.write("# Minimization            : skipped (--no-minimize)\n")
                f.write("#   Functional pruning    : disabled; extracted candidates retained\n")
            else:
                f.write("# Minimization            : in-memory offset index (compact records)\n")
                f.write(f"#   Probe words           : {len(BUILTIN_PROBES)}  (built-in)\n")
                f.write(f"#   Equiv. rules removed  : {removed:,}\n")
            f.write("#\n")
            f.write(f"# Rules kept     : {len(ordered_rules):,}\n")
            f.write(f"# Sorted by      : {sort_desc}\n")
            if extra_header:
                for line in extra_header:
                    f.write(f"# {line}\n")
            if _kb.quit_requested:
                f.write("# EARLY EXIT: partial run; remaining work was skipped.\n")
            f.write(":\n")
            written = 0
            for index, r in enumerate(ordered_rules):
                if not quit_at_write_start and index % 8192 == 0 and _kb.poll():
                    break
                if r != ':':
                    f.write(format_hashcat_rule(r, args.output_format) + "\n")
                    written += 1
            if written < len(ordered_rules) and _kb.quit_requested:
                f.write(f"# EARLY EXIT: wrote {written:,} of {len(ordered_rules):,} requested rules.\n")
            return written

    if args.select_mode == 'greedy' and not _kb.quit_requested:
        if isinstance(extractor.gpu_engine, MultiGPUEngine) and not extractor.gpu_engine.engines:
            log_error("[GPU]  No GPU device is available for selection -- every GPU "
                      "became unresponsive during extraction. Re-run with a single, "
                      "healthy --device.")
            sys.exit(1)
        candidate_rules = [r for r in final_counts if r != ':']
        if celf_seed_stats is not None:
            # final_counts is already a hash table; use it for overlap checks
            # instead of materializing another set the size of a huge candidate pool.
            celf_seed_new = [rule for rule in celf_seed_rules if rule not in final_counts]
            celf_seed_stats.already_present += len(celf_seed_rules) - len(celf_seed_new)
            candidate_rules.extend(celf_seed_new)
            log_info(
                f"[CELF SEED] Candidate merge complete | external_added={len(celf_seed_new):,} | "
                f"already_in_extraction={celf_seed_stats.already_present:,} | "
                f"CELF_candidate_pool={len(candidate_rules):,}"
            )
        # load_wordlist preserves every valid wordlist entry, including repeats.
        n_target = len(target_words)
        budget = args.select_budget if args.select_budget > 0 else None
        celf_candidate_count = len(candidate_rules)
        log_info(
            f"[CELF] Input candidate pool: {celf_candidate_count:,} rule(s) | "
            f"budget={'unlimited (0 = saturation)' if budget is None else f'{budget:,}'} | "
            f"Top-N seed cap ({args.topn_max_seeds:,} by default) is independent of CELF output"
        )

        try:
            with stage_profiler.track("Selection (CELF greedy)", unit="candidate") as _selt:
                selected, covered_mask = select_rules_by_marginal_coverage(
                    extractor.gpu_engine,
                    base_words,
                    target_words,
                    candidate_rules,
                    args.max_depth,
                    budget=budget,
                    cost_alpha=args.select_cost_alpha,
                    cost_profile=args.select_cost_profile,
                )
                _selt.set_count(len(candidate_rules))
        finally:
            if isinstance(extractor.gpu_engine, MultiGPUEngine):
                extractor.gpu_engine.shutdown()

        if _kb.quit_requested and not selected:
            log_warn("[CELF] Early exit before the first winner — saving discovered candidates in discovery order")
            ordered_rules = [rule for rule in final_counts if rule != ':']
            top_selected = None
            sort_desc = "discovery order (early quit before greedy winner)"
        else:
            ordered_rules = [rule for rule, _gain in selected]
            top_selected = list(selected)
            sort_desc = (
                f"greedy marginal coverage (CELF upper-bound + GPU recompute, "
                f"cost_alpha={args.select_cost_alpha})"
            )
        # candidate_rules was only needed to build the CELF input above;
        # both branches have now resolved ordered_rules from it (or from
        # final_counts directly, on an early quit). final_counts itself is
        # still read by the end-of-run summary below, but this duplicate
        # multi-million-entry list is pure dead weight for the rest of the
        # run (output writing + any --select-budgets sweep below).
        del candidate_rules
        gc.collect()
        n_covered = int(covered_mask.sum())
        recovery_pct = n_covered / max(1, n_target)
        if _kb.quit_requested:
            celf_stop_reason = "early quit requested"
        elif budget is not None and len(selected) >= budget:
            celf_stop_reason = "explicit selection budget reached"
        else:
            celf_stop_reason = "marginal-coverage saturation (no remaining positive exact gain)"
        log_info(
            f"[CELF] Completed: selected={len(selected):,}/{celf_candidate_count:,} candidate(s) | "
            f"stop={celf_stop_reason} | exact TARGET coverage={n_covered:,}/{n_target:,} ({recovery_pct:.2%})"
        )
        extra_header = [
            f"SELECT mode     : greedy (budget="
            f"{'unbounded/saturation' if budget is None else budget})",
            f"Target recovery : {n_covered:,}/{n_target:,} "
            f"({recovery_pct:.2%}) (exact distinct target coverage)",
        ]
        if _kb.quit_requested:
            extra_header.append("EARLY EXIT       : partial greedy selection stopped at a safe batch boundary")
        if args.exact_recovery:
            extra_header.append(
                f"Exact recovery  : {n_covered:,}/{n_target:,} "
                f"({recovery_pct:.2%}) (GPU exact verification; no coverage matrix)"
            )

        output_rules_written = _write_ruleset_file(args.output, ordered_rules, sort_desc, extra_header)
        log_info(
            f"[OUT] Greedy ruleset written to: {bold(args.output)} "
            f"({bold(str(output_rules_written))} rules written, recovery {bold(f'{recovery_pct:.2%}')})"
        )

        if args.select_budgets and not _kb.quit_requested:
            budgets = sorted({
                int(value) for value in args.select_budgets.split(',')
                if value.strip() and int(value) > 0
            })
            base, ext = os.path.splitext(args.output)
            ext = ext or '.txt'
            print()
            log_info(
                f"[OUT] Budget sweep — cutting the same greedy ordering at {len(budgets)} sizes:"
            )
            for size in budgets:
                sub = ordered_rules[:size]
                # CELF marginal gains are disjoint increments, so their sum
                # yields exact union recovery for each prefix.
                n_sub_covered = sum(gain for _rule, gain in selected[:size])
                sub_pct = n_sub_covered / max(1, n_target)
                sub_path = f"{base}.{size}{ext}"
                sub_extra = [
                    f"SELECT mode     : greedy (budget={size}, prefix of full greedy ordering)",
                    f"Target recovery : {n_sub_covered:,}/{n_target:,} ({sub_pct:.2%})",
                ]
                _write_ruleset_file(
                    sub_path, sub,
                    f"greedy marginal coverage (CELF GPU recompute), budget={size}",
                    sub_extra,
                )
                log_info(
                    f"       budget={size:>9,} rules={len(sub):>9,} "
                    f"recovery={sub_pct:.2%} -> {sub_path}"
                )

        del target_words
        gc.collect()
    else:
        if args.select_mode == 'greedy' and _kb.quit_requested and celf_seed_stats is not None:
            log_warn(
                "[CELF SEED] File validation completed, but external candidates were not "
                "merged because the run was stopped before CELF selection."
            )
        ordered_rules = [r for r, _ in si if r != ':']
        # si is fully superseded by ordered_rules now (final_counts is
        # still needed below for the end-of-run frequency summary) --
        # drop this duplicate multi-million-entry (rule, count) list.
        del si
        gc.collect()
        top_selected = None  # frequency mode: final summary uses GPU hit counts
        if _kb.quit_requested:
            sort_desc = "discovery order (frequency sort / greedy selection skipped by early quit)"
            extra_header = ["EARLY EXIT       : remaining selection and sorting skipped; discovered candidates saved"]
        else:
            sort_desc = "GPU frequency (descending, UTF-8)"
            extra_header = None
        output_rules_written = _write_ruleset_file(args.output, ordered_rules, sort_desc, extra_header)
        log_info(f"[OUT]  Rules written to: {bold(args.output)} ({output_rules_written:,} rules)")

        if args.select_budgets and not _kb.quit_requested:
            # Cut the SAME frequency-descending ordering at the same sizes
            # used for the greedy budget sweep, so benchmark runs compare
            # like-for-like rule-COUNT (not "whatever frequency mode felt
            # like keeping"). No coverage/recovery % here — frequency mode
            # never builds the coverage matrix (that's greedy-only, and
            # expensive); if you need recovery numbers for frequency-mode
            # prefixes too, run them through evaluate_full_coverage
            # separately (or just diff actual hashcat/john crack counts
            # between the two rulesets, which is presumably the point of
            # the benchmark anyway).
            budgets = sorted({int(b) for b in args.select_budgets.split(',') if b.strip()})
            base, ext = os.path.splitext(args.output)
            ext = ext or '.txt'
            print()
            log_info(f"[OUT]  Budget sweep — cutting the same frequency ordering at {len(budgets)} sizes:")
            for b in budgets:
                sub = ordered_rules[:b]
                sub_path = f"{base}.{b}{ext}"
                sub_extra = [
                    f"SELECT mode     : frequency (budget={b}, prefix of full frequency ordering)",
                ]
                _write_ruleset_file(sub_path, sub, f"GPU frequency (descending, UTF-8), budget={b}", sub_extra)
                log_info(f"       budget={b:>9,}  rules={len(sub):>9,}  -> {sub_path}")

    elapsed = time.time()-t_start
    stage_profiler.report()
    sep = '─' * shutil.get_terminal_size((80,24)).columns
    print()
    log_info(cyan(sep))
    log_info(f"  {bold('DONE')}  rulest finished in {bold(f'{elapsed:.1f}s')}")
    log_info(cyan(sep))
    log_info(f"  GPU raw candidates : {bold(str(raw_candidate_count))}")
    log_info(f"  Rules kept         : {bold(green(str(final_rules)))}  {dim('('+ds+')')}")
    log_info(f"  Rules removed      : {bold(red(str(removed)))}")
    log_info(f"  Output file        : {bold(args.output)}")
    log_info(cyan(sep))
    if args.select_mode == 'greedy' and top_selected:
        # Show the greedy (or greedy+local-search) selection order — the
        # rules that actually made it into the output ruleset, ranked by
        # the order CELF picked them (plain greedy) or by each rule's final
        # since swaps happen in place and no longer leave position
        # meaningful — see local_search_improve()'s docstring). Gain is the
        # CELF marginal coverage at selection time for plain greedy, or
        # that same final exclusive-contribution count after local search.
        top = top_selected[:20]
        label = "greedy selection order"
        print(); log_info(f"  Top {len(top)} rules by {label}:")
        for i, (r, gain) in enumerate(top, 1):
            if isinstance(gain, (int, float)) and gain > 0:
                gain_s = f"{gain:.2f}" if isinstance(gain, float) else str(int(gain))
            else:
                gain_s = "—"
            freq = final_counts.get(r, 0)
            log_info(
                f"  {dim(str(i).rjust(3)+'.')}  {dim(f'd={len(split_rule_chain(r))}')}  "
                f"{r:<42s}  gain={cyan(gain_s)}  {dim(f'freq={freq}')}"
            )
    else:
        if _kb.quit_requested:
            top = [(r, c) for r, c in final_counts.items() if r != ':'][:20]
        else:
            top = sorted(
                [(r, c) for r, c in final_counts.items() if r != ':'],
                key=lambda kv: (-kv[1], len(split_rule_chain(kv[0])), kv[0]),
            )[:20]
        if top:
            print(); log_info(f"  Top {len(top)} rules by GPU frequency:")
            for i, (r, c) in enumerate(top, 1):
                log_info(
                    f"  {dim(str(i).rjust(3)+'.')}  {dim(f'd={len(split_rule_chain(r))}')}  "
                    f"{r:<42s}  {cyan(str(c))}"
                )
    print()

    # Explicitly release GPU-side NumPy views before closing the shared
    # wordlist mappings. Stage 2 and CELF can cache a zero-copy flattened
    # BASE view in GPUEngine._base_words_precomputed.
    gpu_engine = getattr(extractor, "gpu_engine", None)
    if isinstance(gpu_engine, MultiGPUEngine):
        try:
            gpu_engine.shutdown()
        except Exception as exc:
            log_warn(f"[RAM] Could not shut down GPU workers: {exc}")
    if gpu_engine is not None:
        try:
            release_run_references = getattr(gpu_engine, "release_run_references", None)
            if release_run_references is not None:
                release_run_references()
            else:
                release_word_cache = getattr(gpu_engine, "release_word_cache", None)
                if release_word_cache is not None:
                    release_word_cache()
        except Exception as exc:
            log_warn(f"[RAM] Could not release cached GPU word views: {exc}")

    # Both wordlists are no longer needed. Close them deterministically
    # instead of relying on interpreter-shutdown destructors. target_words
    # may already have been deleted in frequency mode / after CELF selection.
    for _name in ("base_words", "target_words"):
        _wordlist = locals().get(_name)
        if _wordlist is not None:
            close_wordlist = getattr(_wordlist, "close", None)
            if close_wordlist is not None:
                try:
                    close_wordlist()
                except Exception as exc:
                    log_warn(f"[RAM] Could not close {_name}: {exc}")

    _kb.stop()
