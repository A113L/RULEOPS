"""
Lightweight Top-N Seed Generator for RULEOPS / rulest.

Modes:
  - standard: mix of frequent affixes + short chains (default)
  - complementary: bias toward patterns Stage 0 token-strip rarely emits
    (leet+year, transform+year+special, reverse+digit, capitalize+special, …)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

# Support both package execution and direct ``python rulest/topn_seedgen.py``
# invocation without falling back to a weaker, length-only rule validator.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from .common import (
        SPECIAL_CHARS_TOP,
        SPECIAL_CHARS_CORE,
        LEET_OPS,
        HashcatRuleValidator,
        split_rule_chain,
    )
    from .token_strip import _OffsetRuleBuffer, _stage0_available_cpu_count
except ImportError:  # pragma: no cover - direct script execution
    from rulest.common import (
        SPECIAL_CHARS_TOP,
        SPECIAL_CHARS_CORE,
        LEET_OPS,
        HashcatRuleValidator,
        split_rule_chain,
    )
    from rulest.token_strip import _OffsetRuleBuffer, _stage0_available_cpu_count


try:
    from .progress import ProgressBar
except Exception:  # pragma: no cover
    ProgressBar = None  # type: ignore


DEFAULT_TOP_N = 400_000
DEFAULT_MAX_SEEDS = 15_000
DEFAULT_MIN_SEEDS = 0
DEFAULT_HARD_CAP = None  # no upper limit

MAX_AFFIX_LEN = 4
# All-digit suffixes/prefixes are scanned over a wider window than special-char
# or year affixes: real-world leaks are full of long numeric tails (dates like
# ddmmyyyy/yyyymmdd, phone-number fragments, PINs) that a 4-char cap silently
# drops entirely, no matter how common they are in the sample.
MAX_DIGIT_AFFIX_LEN = 8
MIN_SUFFIX_COUNT = 3
# Affixes longer than MAX_AFFIX_LEN carry more entropy (more distinct possible
# values), so a hit count that would be meaningful at length 4 is much more
# likely to be coincidental at length 8 -- require more repeats before trusting it.
MIN_LONG_DIGIT_SUFFIX_COUNT = 5
# A length-L digit suffix is always at least as frequent as the length-(L-1)
# suffix it contains (every password ending in "15061995" also ends in
# "1995", "995", "95", ...), so a single count-sorted list, truncated by
# budget, silently starves longer/more-specific digit affixes (full dates,
# phone-number tails) in favor of shorter/more-generic ones every time.
# Reserve this fraction of the suffix_digit/prefix_digit budgets for affixes
# longer than MAX_AFFIX_LEN specifically, so they always get a guaranteed
# share instead of only the leftovers after short ones take everything.
LONG_DIGIT_BUDGET_RESERVE = 0.30
MIN_YEAR_COUNT = 2
# How much weight the hand-tuned FAMILY_BUDGET_* priors keep once real
# per-family evidence has been observed in THIS sample, for the five
# directly-measurable "primary" affix families (see _adaptive_primary_budgets).
# 0.0 = fully data-driven, 1.0 = ignore the data and use only the static table.
ADAPTIVE_BUDGET_SHRINKAGE = 0.35
_PRIMARY_BUDGET_FAMILIES = (
    "suffix_digit", "prefix_digit", "suffix_special", "prefix_special", "year",
)

# Core affix/combo families keep roughly their pre-expansion weight so the
# Top-N set does not shrink when new low-cardinality families are added.
# New families take a modest slice; generate_seeds also oversubscribes the
# attempt budget slightly (see budget_base) so they do not displace core hits.
FAMILY_BUDGET_STANDARD = {
    "suffix_digit": 0.16,
    "prefix_digit": 0.05,
    "suffix_special": 0.06,
    "prefix_special": 0.03,
    "year": 0.09,
    "leet_basic": 0.07,
    "depth2_digit_special": 0.10,
    "depth2_transform": 0.07,
    "leet_year": 0.07,
    "transform_year_special": 0.06,
    "reverse_digit": 0.04,
    "cap_special_digit": 0.04,
    # High-ROI pcfg-lite expansions (modest shares — few unique rules each)
    "case_only": 0.03,
    "title_digit": 0.04,
    "title_year": 0.03,
    "length_adjust": 0.02,
    "insert_digit": 0.04,
    "date_pattern": 0.03,
    "season_month": 0.01,
}

FAMILY_BUDGET_COMPLEMENTARY = {
    "suffix_digit": 0.04,
    "prefix_digit": 0.02,
    "suffix_special": 0.03,
    "prefix_special": 0.02,
    "year": 0.05,
    "leet_basic": 0.09,
    "depth2_digit_special": 0.07,
    "depth2_transform": 0.07,
    "leet_year": 0.15,
    "transform_year_special": 0.13,
    "reverse_digit": 0.09,
    "cap_special_digit": 0.08,
    "case_only": 0.03,
    "title_digit": 0.03,
    "title_year": 0.03,
    "length_adjust": 0.02,
    "insert_digit": 0.03,
    "date_pattern": 0.02,
    "season_month": 0.01,
}

# Season / month tokens for the season_month family (appended as $c sequences).
SEASON_MONTH_TOKENS = (
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec",
    "spring", "summer", "autumn", "fall", "winter",
)


# ---------------------------------------------------------------------------
# PCFG aggregate-profile-informed priors
#
# rulest/pcfg_profile.py (ruleops.pcfg-profile.v1) reports only aggregate,
# privacy-preserving composition stats for a corpus (length buckets,
# character-class presence/combinations, diversity) -- no passwords,
# affixes, or candidate values. The per-run adaptive budgeting in
# _adaptive_primary_budgets() already reallocates the 5 directly-measurable
# families using evidence from the Top-N sample itself, but the FAMILY_BUDGET_*
# tables below it -- including all 7 families that have no direct per-family
# evidence and are otherwise always static -- are still hand-tuned guesses.
# When an aggregate profile is supplied, these functions nudge those same
# tables toward the corpus's *actually observed* digit/symbol/uppercase
# prevalence before the per-run adaptive pass runs on top, so even the
# purely-static combo families benefit from real, representative data
# instead of a one-size-fits-all guess.
# ---------------------------------------------------------------------------

# "Typical" shares implicitly assumed by the hand-tuned FAMILY_BUDGET_*
# tables, in the absence of any corpus profile. These are deliberately in
# the middle of the plausible range for general-purpose leaked-password
# corpora; a supplied profile's measured shares are compared against them,
# not treated as ground truth on their own.
# Baselines match typical leaked-password composition more closely than the
# old (0.55 / 0.20 / 0.30) priors. Hashmob-like corpora sit near digits~0.75,
# symbols~0.03, uppercase~0.15 -- using inflated symbol/upper baselines made
# every real profile smash special/case families for no gain.
_PROFILE_BASELINE_SHARE = {"digits": 0.65, "symbols": 0.05, "uppercase": 0.18}
# Very tight clamps: profile is a soft prior nudge only.
_PROFILE_MULT_MIN = 0.90
_PROFILE_MULT_MAX = 1.15
# Productive digit affixes — never cut on digit-heavy corpora (Stage 0 does
# not replace Top-N coverage of long/rare digit tails). Mild boost only.
_DIGIT_AFFIX_FAMILIES = ("suffix_digit", "prefix_digit")
# Structured digit patterns (NOT title_* — those have their own group to
# avoid double application of multipliers).
_DIGIT_STRUCTURE_FAMILIES = ("insert_digit", "date_pattern")
# Title families: case + digit/year. Applied exactly once (was double-hit
# when title_digit sat in both structure and upper groups).
_TITLE_FAMILIES = ("title_digit", "title_year")
_SYMBOL_SENSITIVE_FAMILIES = (
    "suffix_special", "prefix_special", "depth2_digit_special",
    "cap_special_digit", "transform_year_special",
)
_UPPER_SENSITIVE_FAMILIES = (
    "depth2_transform", "case_only",
)
_LENGTH_SENSITIVE_FAMILIES = ("length_adjust",)
# Floor before renormalize — keep diversity without starving productive families.
_PROFILE_FAMILY_FLOOR = 0.85


def load_pcfg_profile(source: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    """Load a `ruleops.pcfg-profile.v1` report from a dict, a file path, or
    raw JSON text, and return the parsed dict as-is (schema is not enforced
    here beyond being valid JSON -- summarize_pcfg_profile() below tolerates
    missing sections).
    """
    if isinstance(source, dict):
        return source
    if isinstance(source, Path):
        with source.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    if isinstance(source, str):
        # A raw JSON blob (e.g. "{...}") is not a valid OS path and can even
        # exceed the filesystem's max path length, which raises OSError
        # rather than returning False -- so treat "is this a path" as best-
        # effort and fall back to parsing the string as JSON either way.
        try:
            is_path = Path(source).is_file()
        except OSError:
            is_path = False
        if is_path:
            with Path(source).open("r", encoding="utf-8") as fh:
                return json.load(fh)
        return json.loads(source)
    raise TypeError(f"Unsupported PCFG profile source type: {type(source)!r}")


def summarize_pcfg_profile(profile: Dict[str, Any]) -> Dict[str, float]:
    """Reduce a full pcfg-profile.v1 report to the handful of composition
    shares used to inform family-budget priors (see module docstring above).
    Missing or malformed sections default to the baseline (share == 1.0
    multiplier, i.e. no nudge), so a partial or older-schema report degrades
    gracefully instead of raising.
    """
    comp = profile.get("composition") or {}
    presence = comp.get("weighted_class_presence") or comp.get("unweighted_class_presence") or {}
    combinations = (
        comp.get("weighted_class_combinations")
        or comp.get("unweighted_class_combinations")
        or {}
    )
    length = profile.get("length") or {}
    length_hist = length.get("weighted_histogram") or length.get("unweighted_histogram") or {}

    total = (
        profile.get("input", {}).get("weighted_observations")
        or profile.get("input_coverage", {}).get("profiled_entries")
        or sum(presence.values())
        or 1
    )
    total = max(1, int(total))

    len_total = max(1, sum(length_hist.values())) if length_hist else 1
    combo_total = max(1, sum(int(v) for v in combinations.values())) if combinations else 1

    def _combo(*parts: str) -> float:
        key = "+".join(parts)
        return float(combinations.get(key, 0)) / combo_total

    return {
        "digit_share": presence.get("digits", 0) / total,
        "symbol_share": presence.get("symbols", 0) / total,
        "uppercase_share": presence.get("uppercase", 0) / total,
        "lowercase_share": presence.get("lowercase", 0) / total,
        "short_length_share": length_hist.get("2-7", 0) / len_total,
        "mid_length_share": length_hist.get("8-11", 0) / len_total,
        "long_length_share": sum(
            v for k, v in length_hist.items() if k not in ("2-7", "8-11")
        ) / len_total,
        # dual_class_boost inputs from class-combination distribution
        "lower_digit_combo_share": _combo("lowercase", "digits"),
        "lower_upper_digit_combo_share": _combo("lowercase", "uppercase", "digits"),
        "pure_lower_share": _combo("lowercase"),
        "pure_digit_share": _combo("digits"),
        "profiled_entries": total,
    }


def _profile_share_multiplier(observed_share: float, baseline_share: float) -> float:
    if baseline_share <= 0:
        return 1.0
    return min(_PROFILE_MULT_MAX, max(_PROFILE_MULT_MIN, observed_share / baseline_share))


def profile_informed_priors(budgets_src: Dict[str, float], profile_summary: Dict[str, float]) -> Dict[str, float]:
    """Gently nudge family priors from an aggregate PCFG profile.

    Each family is multiplied by **at most one** class of factor (no stacking).
    Digit-heavy corpora (hashmob-like) must NOT cut suffix/prefix digit budgets
    — those families remain the most productive; quality sorting at inject time
    already prefers structured chains when a hard inject-cap is hit.
    """
    digit_share = float(profile_summary.get("digit_share", _PROFILE_BASELINE_SHARE["digits"]))
    symbol_share = float(profile_summary.get("symbol_share", _PROFILE_BASELINE_SHARE["symbols"]))
    upper_share = float(profile_summary.get("uppercase_share", _PROFILE_BASELINE_SHARE["uppercase"]))
    mid = float(profile_summary.get("mid_length_share", 0.5))
    long_ = float(profile_summary.get("long_length_share", 0.1))
    ld = float(profile_summary.get("lower_digit_combo_share", 0.35))
    lud = float(profile_summary.get("lower_upper_digit_combo_share", 0.10))
    pure_l = float(profile_summary.get("pure_lower_share", 0.20))

    digit_mult = _profile_share_multiplier(digit_share, _PROFILE_BASELINE_SHARE["digits"])
    symbol_mult = _profile_share_multiplier(symbol_share, _PROFILE_BASELINE_SHARE["symbols"])
    upper_mult = _profile_share_multiplier(upper_share, _PROFILE_BASELINE_SHARE["uppercase"])
    length_mult = min(_PROFILE_MULT_MAX, max(_PROFILE_MULT_MIN, 0.85 + 0.25 * mid + 0.2 * long_))

    # Mild structure/title/case lifts — never invert digit affix budgets.
    structure_boost = min(_PROFILE_MULT_MAX, max(1.0, 0.92 + 0.25 * ld + 0.15 * lud))
    title_boost = min(
        _PROFILE_MULT_MAX,
        max(_PROFILE_MULT_MIN, 0.5 * upper_mult + 0.5 * structure_boost),
    )
    case_boost = min(
        _PROFILE_MULT_MAX,
        max(_PROFILE_MULT_MIN, 0.5 * upper_mult + 0.5 * (0.9 + 0.3 * pure_l + 0.3 * lud)),
    )

    # Digit affixes: only boost when under-represented; never cut when heavy.
    affix_digit_mult = max(1.0, digit_mult) if digit_share >= _PROFILE_BASELINE_SHARE["digits"] else digit_mult
    affix_digit_mult = min(_PROFILE_MULT_MAX, max(1.0, affix_digit_mult))

    adjusted = dict(budgets_src)
    for k in _DIGIT_AFFIX_FAMILIES:
        if k in adjusted:
            adjusted[k] = adjusted[k] * affix_digit_mult
    for k in _DIGIT_STRUCTURE_FAMILIES:
        if k in adjusted:
            adjusted[k] = adjusted[k] * structure_boost
    for k in _TITLE_FAMILIES:
        if k in adjusted:
            adjusted[k] = adjusted[k] * title_boost  # once only
    for k in _SYMBOL_SENSITIVE_FAMILIES:
        if k in adjusted:
            adjusted[k] = adjusted[k] * symbol_mult
    for k in _UPPER_SENSITIVE_FAMILIES:
        if k in adjusted:
            adjusted[k] = adjusted[k] * case_boost
    for k in _LENGTH_SENSITIVE_FAMILIES:
        if k in adjusted:
            adjusted[k] = adjusted[k] * length_mult

    # Floor: no family drops below floor * prior (absolute mass, pre-renorm).
    for k, prior in budgets_src.items():
        if k in adjusted and prior > 0:
            adjusted[k] = max(adjusted[k], prior * _PROFILE_FAMILY_FLOOR)

    total = sum(adjusted.values()) or 1.0
    return {k: v / total for k, v in adjusted.items()}


def _is_digit_str(s: str) -> bool:
    # s.isdigit() alone is True for Unicode "digit" characters (e.g. the
    # superscript '\u00b2') that int() cannot parse, which used to crash
    # _looks_like_year() below with ValueError on real-world wordlists.
    # Hashcat rule families only care about plain ASCII 0-9 anyway.
    return bool(s) and s.isascii() and s.isdigit()


def _is_special_str(s: str) -> bool:
    return bool(s) and all(c in SPECIAL_CHARS_TOP for c in s)


def _looks_like_year(s: str) -> bool:
    if not s.isascii():
        return False
    if len(s) == 2 and s.isdigit():
        v = int(s)
        return 0 <= v <= 40 or 60 <= v <= 99
    if len(s) == 4 and s.isdigit():
        v = int(s)
        return 1950 <= v <= 2035
    return False


def _looks_like_date(s: str) -> bool:
    """True for common 6/8-digit date-shaped tails (ddmmyy, yyyymmdd, etc.)."""
    if not s or not s.isascii() or not s.isdigit():
        return False
    n = len(s)
    if n == 6:
        # ddmmyy / mmddyy / yymmdd — accept any all-digit 6-char as date-ish
        return True
    if n == 8:
        # yyyymmdd or ddmmyyyy
        y1, y2 = int(s[:4]), int(s[4:])
        if 1950 <= y1 <= 2035:
            return True
        if 1950 <= y2 <= 2035:
            return True
        return True
    return False


def _rule_append_token(token: str) -> str:
    """Build a Hashcat multi-char append rule: $a$b$c for token 'abc'."""
    return "".join(f"${c}" for c in token)


def stream_top_n(path: Path, top_n: int, encoding: str = "latin-1") -> List[str]:
    # top_n <= 0 means "unlimited": no early-break cap, no slicing of the result.
    unlimited = top_n is None or top_n <= 0

    freq: Counter = Counter()
    plain: List[str] = []
    has_counts = False

    with path.open("r", encoding=encoding, errors="ignore") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            m = re.match(r"^(\d+)[\t ]+(.+)$", line)
            if m and len(m.group(2)) >= 2:
                has_counts = True
                cnt = int(m.group(1))
                pw = m.group(2).strip()
                if 2 <= len(pw) <= 64:
                    freq[pw] += cnt
            else:
                if 2 <= len(line) <= 64:
                    plain.append(line)
            if not unlimited:
                if not has_counts and len(plain) >= top_n * 2:
                    break
                if has_counts and i > top_n * 8:
                    break

    if has_counts and freq:
        if unlimited:
            return [pw for pw, _ in freq.most_common()]
        return [pw for pw, _ in freq.most_common(top_n)]

    seen = set()
    out = []
    for w in plain:
        if w not in seen:
            seen.add(w)
            out.append(w)
            if not unlimited and len(out) >= top_n:
                break
    return out


def _scan_password_affixes(pw: str, suffixes: Counter, prefixes: Counter, years: Counter) -> None:
    """Accumulate one password's suffix/prefix/year affix hits in place.

    Lengths up to MAX_AFFIX_LEN are checked for digit, special-char and
    year-shaped affixes (unchanged behavior). Lengths beyond that, up to
    MAX_DIGIT_AFFIX_LEN, are checked for all-digit affixes only -- covers
    long numeric tails (dates, phone fragments, PINs) without blowing up
    the special-char/year combinatorics, which don't benefit from it.
    """
    n = len(pw)
    if n < 3:
        return
    max_len = min(MAX_DIGIT_AFFIX_LEN, n - 1)
    for L in range(1, max_len + 1):
        suf = pw[-L:]
        pre = pw[:L]
        if L <= MAX_AFFIX_LEN:
            if _is_digit_str(suf) or _is_special_str(suf) or _looks_like_year(suf):
                suffixes[suf] += 1
            if _is_digit_str(pre) or _is_special_str(pre):
                prefixes[pre] += 1
            if _looks_like_year(suf):
                years[suf] += 1
        else:
            if _is_digit_str(suf):
                suffixes[suf] += 1
            if _is_digit_str(pre):
                prefixes[pre] += 1


def extract_affixes(passwords: Iterable[str]) -> Tuple[Counter, Counter, Counter]:
    suffixes: Counter = Counter()
    prefixes: Counter = Counter()
    years: Counter = Counter()
    for pw in passwords:
        _scan_password_affixes(pw, suffixes, prefixes, years)
    return suffixes, prefixes, years


# Below this many passwords, splitting into worker chunks and paying
# process start-up/IPC cost is a net loss vs. just scanning in-process.
MIN_PASSWORDS_FOR_PARALLEL_SCAN = 50_000


def default_worker_count() -> int:
    """Return CPUs available through the process affinity and cgroup quota."""
    try:
        return max(1, int(_stage0_available_cpu_count()))
    except Exception:
        try:
            count = os.cpu_count()
        except Exception:
            count = None
        return max(1, int(count or 1))


def resolve_affix_scan_workers(n_passwords: int, workers: Optional[int] = None) -> int:
    """Resolve the actual process count for the CPU-bound Top-N affix scan."""
    n_passwords = max(0, int(n_passwords))
    requested = default_worker_count() if workers is None or int(workers) <= 0 else int(workers)
    if n_passwords < MIN_PASSWORDS_FOR_PARALLEL_SCAN:
        return 1
    # Keep each process busy with a meaningful contiguous range.
    useful = max(1, n_passwords // (MIN_PASSWORDS_FOR_PARALLEL_SCAN // 5))
    return max(1, min(max(1, requested), useful))


_AFFIX_WORKER_PASSWORDS = None


def _init_affix_worker(passwords) -> None:
    """Attach one shared/inherited word source per worker, not per task."""
    global _AFFIX_WORKER_PASSWORDS
    _AFFIX_WORKER_PASSWORDS = passwords


def _extract_affixes_range(bounds: Tuple[int, int]):
    """Scan one index range and return its exact completed-word count."""
    start, stop = bounds
    suffixes: Counter = Counter()
    prefixes: Counter = Counter()
    years: Counter = Counter()
    words = _AFFIX_WORKER_PASSWORDS
    for index in range(start, stop):
        _scan_password_affixes(words[index], suffixes, prefixes, years)
    return stop - start, suffixes, prefixes, years


def _extract_affixes_chunk(passwords_chunk: Iterable[str]):
    """Spawn-only fallback for plain Python lists; scan one bounded chunk."""
    chunk = passwords_chunk if hasattr(passwords_chunk, "__len__") else list(passwords_chunk)
    return len(chunk), *extract_affixes(chunk)


def _has_shared_word_source(words) -> bool:
    """Recognize SharedWordList and lazy views layered over it."""
    current = words
    for _ in range(4):
        if hasattr(current, "shared_descriptor"):
            return True
        current = getattr(current, "_words", None)
        if current is None:
            return False
    return False


def extract_affixes_parallel(
    passwords: List[str], workers: Optional[int] = None, progress_callback=None,
) -> Tuple[Counter, Counter, Counter]:
    """Scan affixes across CPU cores and report progress as chunks finish.

    Work is split into several bounded tasks per worker, rather than one huge
    range per process. This keeps all processes busy near the end of the scan
    and lets the parent update a truthful word-count progress bar. On fork and
    SharedWordList/spawn paths, workers receive only integer ranges or shared
    descriptors; no sliced list of tens of millions of Python string refs is
    created.
    """
    n_pw = len(passwords)
    workers = resolve_affix_scan_workers(n_pw, workers)

    if workers <= 1:
        result = extract_affixes(passwords)
        if progress_callback is not None:
            progress_callback(n_pw, n_pw, 1, 1)
        return result

    # Eight tasks per worker provide useful load balancing for skewed word
    # lengths while keeping IPC and Counter merge overhead modest. The lower
    # bound prevents tiny tasks on medium-sized lists.
    chunk_size = max(10_000, -(-n_pw // (workers * 8)))
    n_tasks = (n_pw + chunk_size - 1) // chunk_size

    suffixes: Counter = Counter()
    prefixes: Counter = Counter()
    years: Counter = Counter()
    completed_words = 0
    completed_chunks = 0

    # "fork" workers inherit the source list; SharedWordList/lazy views carry
    # only a pair of shared-memory descriptors under "spawn". In both cases
    # send integer ranges to workers instead of materializing per-worker lists
    # of millions of Python string references.
    ctx_name = "fork" if "fork" in __import__("multiprocessing").get_all_start_methods() else "spawn"
    ctx = get_context(ctx_name)
    use_index_ranges = ctx_name == "fork" or _has_shared_word_source(passwords)
    if use_index_ranges:
        tasks = ((start, min(n_pw, start + chunk_size)) for start in range(0, n_pw, chunk_size))
        with ctx.Pool(
            processes=workers,
            initializer=_init_affix_worker,
            initargs=(passwords,),
        ) as pool:
            for n_done, s_part, p_part, y_part in pool.imap_unordered(
                _extract_affixes_range, tasks, chunksize=1,
            ):
                suffixes.update(s_part)
                prefixes.update(p_part)
                years.update(y_part)
                s_part.clear(); p_part.clear(); y_part.clear()
                completed_words += int(n_done)
                completed_chunks += 1
                if progress_callback is not None:
                    progress_callback(completed_words, n_pw, completed_chunks, n_tasks)
    else:
        # On spawn with an ordinary list, each task is a bounded slice. The
        # generator plus Pool's limited prefetch prevents all chunks being
        # materialized in the parent at once.
        chunks = (passwords[i:i + chunk_size] for i in range(0, n_pw, chunk_size))
        with ctx.Pool(processes=workers) as pool:
            for n_done, s_part, p_part, y_part in pool.imap_unordered(
                _extract_affixes_chunk, chunks, chunksize=1,
            ):
                suffixes.update(s_part)
                prefixes.update(p_part)
                years.update(y_part)
                s_part.clear(); p_part.clear(); y_part.clear()
                completed_words += int(n_done)
                completed_chunks += 1
                if progress_callback is not None:
                    progress_callback(completed_words, n_pw, completed_chunks, n_tasks)

    return suffixes, prefixes, years


def _budgeted_affixes(items: list, budget: int, reserve_frac: float = LONG_DIGIT_BUDGET_RESERVE) -> list:
    """Select long and short affixes without cloning the complete input list.

    ``items`` is already sorted by descending count. The selection preserves
    the old long-affix reservation and short-pool backfill semantics, but
    avoids allocating separate ``long_items`` and ``short_items`` lists.
    """
    budget = max(0, int(budget))
    if budget <= 0 or not items:
        return []
    long_count = sum(1 for item in items if len(item[0]) > MAX_AFFIX_LEN)
    short_count = len(items) - long_count
    if not long_count or not short_count:
        selected = []
        for affix, _count in items:
            selected.append(affix)
            if len(selected) >= budget:
                break
        return selected

    n_long_min = min(long_count, int(budget * reserve_frac))
    n_short = min(short_count, max(0, budget - n_long_min))
    n_long = min(long_count, n_long_min + max(0, budget - n_long_min - n_short))

    # One pre-sized output list replaces separate long/short lists plus their
    # concatenated copy. Long affixes occupy the reserved prefix.
    selected = [None] * (n_long + n_short)
    long_position = 0
    short_position = n_long
    for affix, _count in items:
        if len(affix) > MAX_AFFIX_LEN:
            if long_position < n_long:
                selected[long_position] = affix
                long_position += 1
        elif short_position < n_long + n_short:
            selected[short_position] = affix
            short_position += 1
        if long_position >= n_long and short_position >= n_long + n_short:
            break
    return selected


def _min_count_for(affix: str) -> int:
    """Longer affixes carry more entropy, so demand more repeats before trusting one."""
    return MIN_SUFFIX_COUNT if len(affix) <= MAX_AFFIX_LEN else MIN_LONG_DIGIT_SUFFIX_COUNT


def _adaptive_primary_budgets(suffixes: Counter, prefixes: Counter, years: Counter,
                               budgets_src: dict, budget_base: int,
                               shrinkage: float = ADAPTIVE_BUDGET_SHRINKAGE) -> dict:
    """Reallocate the five directly-observable affix families' combined budget
    share by how much of THIS sample's evidence mass each one actually holds,
    instead of a fixed prior -- this is the actual "probabilistic" half of
    PCFG (grammar probabilities estimated from the corpus, not hand-tuned).

    The seven synthetic depth-2/combo families (leet_year, reverse_digit, ...)
    have no direct per-family evidence from this lightweight scan, so they are
    left exactly as the static table set them; only the mass that the static
    table itself allocated to the five primary families is redistributed
    *among* those five, never taken from or given to the combo families.
    """
    static_sub = {k: budgets_src.get(k, 0.0) for k in _PRIMARY_BUDGET_FAMILIES}
    static_sum = sum(static_sub.values())
    if static_sum <= 0:
        return {}
    static_share = {k: v / static_sum for k, v in static_sub.items()}

    data_mass = {
        "suffix_digit": sum(c for s, c in suffixes.items() if _is_digit_str(s)),
        "prefix_digit": sum(c for s, c in prefixes.items() if _is_digit_str(s)),
        "suffix_special": sum(c for s, c in suffixes.items() if _is_special_str(s)),
        "prefix_special": sum(c for s, c in prefixes.items() if _is_special_str(s)),
        "year": sum(years.values()),
    }
    total_mass = sum(data_mass.values())
    data_share = (
        {k: v / total_mass for k, v in data_mass.items()}
        if total_mass > 0 else static_share
    )

    shrinkage = min(1.0, max(0.0, float(shrinkage)))
    blended = {
        k: shrinkage * static_share[k] + (1.0 - shrinkage) * data_share[k]
        for k in _PRIMARY_BUDGET_FAMILIES
    }
    bsum = sum(blended.values()) or 1.0
    blended = {k: v / bsum for k, v in blended.items()}

    return {
        k: max(40, int(budget_base * static_sum * blended[k]))
        for k in _PRIMARY_BUDGET_FAMILIES
    }


def _rule_append(s: str) -> str:
    return " ".join(f"${c}" for c in s)


def _rule_prepend(s: str) -> str:
    return " ".join(f"^{c}" for c in reversed(s))


def _valid(rule: str) -> bool:
    try:
        return HashcatRuleValidator.validate_rule_for_gpu(rule)
    except Exception:
        return False


def generate_seeds(
    passwords: List[str],
    max_seeds: int = DEFAULT_MAX_SEEDS,
    complementary: bool = False,
    show_progress: bool = True,
    adaptive: bool = True,
    workers: Optional[int] = None,
    pcfg_profile: Optional[Union[str, Path, Dict[str, Any]]] = None,
) -> List[str]:
    max_seeds = max(0, int(max_seeds)) if max_seeds else 0
    # 0 / negative => unlimited (still practical soft stop via family budgets)
    unlimited = max_seeds <= 0
    if unlimited:
        max_seeds = 10**9  # practical unbounded
    budgets_src = FAMILY_BUDGET_COMPLEMENTARY if complementary else FAMILY_BUDGET_STANDARD
    if pcfg_profile is not None:
        profile_summary = summarize_pcfg_profile(load_pcfg_profile(pcfg_profile))
        budgets_src = profile_informed_priors(budgets_src, profile_summary)
    # Scale family budgets. Oversubscribe slightly vs max_seeds so low-cardinality
    # expansion families (case_only, length_adjust, …) cannot shrink the core
    # affix yield: each family still respects its own budget, and the final
    # list is truncated to max_seeds after generation (insertion order keeps
    # early high-value families).
    #
    # Unlimited MUST NOT use the old 25_000 hard cap — on 10M+ corpora that
    # produced only ~50–70k seeds. Start large; after the affix scan we raise
    # further from observed inventory (see below).
    if unlimited:
        budget_base = 500_000
    else:
        budget_base = max(max_seeds, int(max_seeds * 1.20))
    # A static baseline is always available immediately (used as-is for the
    # synthetic combo families, and as the pre-adaptive fallback for the
    # five primary ones until the affix scan below has real evidence).
    # Renormalize shares so hand-tuned tables need not sum to exactly 1.0.
    share_total = sum(budgets_src.values()) or 1.0
    budgets = {k: max(40, int(budget_base * (v / share_total))) for k, v in budgets_src.items()}

    # Unified progress: 0-30% affix scan, 30-100% family generation
    try:
        n_pw = max(1, len(passwords))
        bar = None
        if show_progress and ProgressBar is not None:
            # Do not start a heartbeat thread before the multiprocessing Pool
            # forks; the parent refreshes on every completed chunk/candidate.
            bar = ProgressBar(
                total=100, desc="TOP-N affix scan", unit="%",
                min_interval=0.25, heartbeat=False,
            )
            bar.update(0)

        # Affix pass is the genuinely CPU-bound, embarrassingly-parallel part
        # of Top-N. Report completed input words from the parent as each
        # multiprocessing chunk returns; never leave the bar at 0% while the
        # workers are scanning tens of millions of entries.
        effective_workers = resolve_affix_scan_workers(n_pw, workers)
        use_parallel = effective_workers > 1
        scan_started = __import__("time").monotonic()

        def _scan_progress(done, total, chunks_done, chunks_total):
            if bar is None:
                return
            pct = min(30, int(__import__("math").ceil(30 * int(done) / max(1, int(total)))))
            if pct > bar.n:
                # Use ProgressBar.update() rather than assigning .n so its
                # trailing-window rate and ETA are based on worker completions.
                bar.update(pct - bar.n, refresh=False)
            rate = int(done / max(1e-9, __import__("time").monotonic() - scan_started))
            bar.set_postfix_str(
                f"affix scan | {int(done):,}/{int(total):,} words | "
                f"workers={effective_workers} | {int(chunks_done)}/{int(chunks_total)} chunks "
                f"| {rate:,} words/s",
                refresh=False,
            )
            bar.refresh()

        if use_parallel:
            suffixes, prefixes, years = extract_affixes_parallel(
                passwords, workers=effective_workers, progress_callback=_scan_progress,
            )
        elif n_pw > 5000:
            suffixes = Counter()
            prefixes = Counter()
            years = Counter()
            step = max(1, n_pw // 120)
            for i, pw in enumerate(passwords):
                _scan_password_affixes(pw, suffixes, prefixes, years)
                if (i + 1) % step == 0 or i + 1 == n_pw:
                    _scan_progress(i + 1, n_pw, min(120, (i + 1 + step - 1) // step), 120)
        else:
            suffixes, prefixes, years = extract_affixes(passwords)
            _scan_progress(n_pw, n_pw, 1, 1)

        if bar is not None:
            if bar.n < 30:
                bar.update(30 - bar.n, refresh=False)
            bar.set_description("TOP-N seed generation", refresh=False)
            # Start a fresh rate/ETA window for the second, distinct phase.
            bar.reset_rate_window()
            bar.set_postfix_str(
                f"affix scan complete | {n_pw:,} words | workers={effective_workers} | "
                f"{__import__('time').monotonic() - scan_started:.1f}s",
                refresh=False,
            )
            bar.refresh(force=True)

        # Unlimited: grow attempt budget from observed affix inventory so a
        # multi-million target is not stuck at the provisional 500k base when
        # the scan found far more distinct digit/special/year affixes.
        if unlimited:
            n_inventory = len(suffixes) + len(prefixes) + len(years)
            # ~3 attempt slots per distinct affix, clamped to a sane ceiling.
            data_base = max(budget_base, min(2_000_000, max(100_000, n_inventory * 3)))
            if data_base > budget_base:
                budget_base = data_base
                budgets = {
                    k: max(40, int(budget_base * (v / share_total)))
                    for k, v in budgets_src.items()
                }

        # Data-driven reallocation of the five directly-observable families'
        # combined budget share, now that the scan above has real evidence
        # from THIS sample to work with (see _adaptive_primary_budgets).
        if adaptive:
            adaptive_budgets = _adaptive_primary_budgets(suffixes, prefixes, years, budgets_src, budget_base)
            budgets.update(adaptive_budgets)

        dig_suf = sorted(
            [(s, c) for s, c in suffixes.items() if _is_digit_str(s) and c >= _min_count_for(s)],
            key=lambda x: (-x[1], x[0]),
        )
        sp_suf = sorted(
            [(s, c) for s, c in suffixes.items() if _is_special_str(s) and c >= MIN_SUFFIX_COUNT],
            key=lambda x: (-x[1], x[0]),
        )
        dig_pre = sorted(
            [(s, c) for s, c in prefixes.items() if _is_digit_str(s) and c >= _min_count_for(s)],
            key=lambda x: (-x[1], x[0]),
        )
        sp_pre = sorted(
            [(s, c) for s, c in prefixes.items() if _is_special_str(s) and c >= MIN_SUFFIX_COUNT],
            key=lambda x: (-x[1], x[0]),
        )
        year_items = sorted(
            [(s, c) for s, c in years.items() if c >= MIN_YEAR_COUNT],
            key=lambda x: (-x[1], x[0]),
        )
        # The sorted/filtered affix lists are now the authoritative views.
        # Drop the three Counters so their hash tables and duplicate key
        # references do not remain resident during seed construction.
        suffixes.clear()
        prefixes.clear()
        years.clear()

        if len(dig_suf) < 50:
            have = {x[0] for x in dig_suf}
            dig_suf = dig_suf + [(str(i), 1) for i in range(10) if str(i) not in have]
        if len(year_items) < 30:
            have = {x[0] for x in year_items}
            for y in [str(y) for y in range(2015, 2027)] + [f"{y:02d}" for y in list(range(0, 30)) + list(range(90, 100))]:
                if y not in have:
                    year_items.append((y, 1))

        seeds: List[str] = []
        # Keep the canonical output list, but replace the second full Python
        # string set with the shared compact byte-arena membership index.
        seen = _OffsetRuleBuffer()
        _add_count = [0]
        _attempt_count = [0]
        _target_for_bar = max(1, min(max_seeds, budget_base) if not unlimited else budget_base)
        _estimated_attempts = max(2_000, int(sum(budgets.values()) * 1.45 + 2_000))

        def add(rule: str) -> bool:
            _attempt_count[0] += 1
            accepted = bool(rule and _valid(rule) and seen.add(rule))
            if accepted:
                seeds.append(rule)
                _add_count[0] += 1
            if bar is not None and _attempt_count[0] % 256 == 0:
                # Attempts, not only successful unique rules, move the bar.
                # Duplicate-heavy corpora therefore still show real progress.
                frac = min(0.99, _attempt_count[0] / max(1, _estimated_attempts))
                next_progress = max(bar.n, min(99, 30 + int(69 * frac)))
                if next_progress > bar.n:
                    bar.update(next_progress - bar.n, refresh=False)
                bar.set_postfix_str(
                    f"seed generation | attempts={_attempt_count[0]:,} | "
                    f"unique={len(seeds):,} | workers={effective_workers}",
                    refresh=False,
                )
                bar.refresh()
            return accepted

        # --- High-ROI expansions first (survive max_seeds truncation) --------
        for r in (":", "l", "u", "c", "C", "t", "r"):
            add(r)
        for i in range(10):
            add(f"T{i}")

        n = 0
        for d in "0123456789":
            add(f"c ${d}")
            n += 1
        for a in "0123456789":
            for b in "0123456789":
                add(f"c ${a}${b}")
                n += 1
                if n >= budgets.get("title_digit", 40):
                    break
            if n >= budgets.get("title_digit", 40):
                break

        n = 0
        for s, _ in year_items[: max(1, budgets.get("title_year", 40))]:
            add(f"c {_rule_append(s)}")
            add(f"C {_rule_append(s)}")
            n += 2
            if n >= budgets.get("title_year", 40):
                break

        for r in ("]", "[", "D0", "D1", "D2", "D3", "y4", "Y4"):
            add(r)

        n = 0
        for pos in "01234":
            for d in "0123456789":
                add(f"i{pos}{d}")
                n += 1
                if n >= budgets.get("insert_digit", 50):
                    break
            if n >= budgets.get("insert_digit", 50):
                break
        for pos in "0123":
            for d in "0123456789":
                add(f"o{pos}{d}")
                n += 1
                if n >= budgets.get("insert_digit", 50):
                    break
            if n >= budgets.get("insert_digit", 50):
                break

        # --- Core affix families (restored weight) --------------------------
        for s in _budgeted_affixes(dig_suf, budgets["suffix_digit"]):
            add(_rule_append(s))
        for s in _budgeted_affixes(dig_pre, budgets["prefix_digit"]):
            add(_rule_prepend(s))
        for s, _ in sp_suf[: budgets["suffix_special"]]:
            add(_rule_append(s))
        for ch in SPECIAL_CHARS_CORE:
            add(f"${ch}")
        for s, _ in sp_pre[: budgets["prefix_special"]]:
            add(_rule_prepend(s))
        for ch in SPECIAL_CHARS_CORE:
            add(f"^{ch}")
        for s, _ in year_items[: budgets["year"]]:
            add(_rule_append(s))
            add(_rule_prepend(s))

        for op in LEET_OPS:
            add(op)
            for d in "1234567890":
                add(f"{op} ${d}")
                if len(seeds) > max_seeds * 0.55:
                    break

        # Slice pools scale with family budgets (old hard-caps of 40–1200
        # starved unlimited runs on large corpora).
        def _pool(n_budget: int, floor: int = 80, ceil: int = 50_000) -> int:
            return max(floor, min(ceil, int(n_budget)))

        n = 0
        for s, _ in dig_suf[: _pool(budgets["depth2_digit_special"], 200, 20_000)]:
            if len(s) > 3:
                continue
            for ch in SPECIAL_CHARS_CORE:
                add(f"{_rule_append(s)} ${ch}")
                add(f"${ch} {_rule_append(s)}")
                n += 2
                if n >= budgets["depth2_digit_special"]:
                    break
            if n >= budgets["depth2_digit_special"]:
                break

        transforms = ["c", "u", "l", "C", "t", "r"]
        n = 0
        dig_popular_budget = _pool(budgets["depth2_transform"], 100, 10_000)
        year_popular_budget = _pool(budgets["depth2_transform"] // 2, 50, 5_000)
        def _iter_popular():
            for position, (s, _count) in enumerate(dig_suf):
                if position >= dig_popular_budget:
                    break
                if len(s) <= 3:
                    yield s
            for position, (s, _count) in enumerate(year_items):
                if position >= year_popular_budget:
                    break
                yield s
        for t in transforms:
            for s in _iter_popular():
                add(f"{t} {_rule_append(s)}")
                n += 1
                if n >= budgets["depth2_transform"]:
                    break
            if n >= budgets["depth2_transform"]:
                break

        n = 0
        for op in LEET_OPS:
            for s, _ in year_items[: _pool(budgets["leet_year"], 50, 5_000)]:
                add(f"{op} {_rule_append(s)}")
                add(f"{_rule_append(s)} {op}")
                n += 2
                if n >= budgets["leet_year"]:
                    break
            if n >= budgets["leet_year"]:
                break

        n = 0
        for t in ("c", "u", "l", "C", "r"):
            for s, _ in year_items[: _pool(budgets["transform_year_special"], 40, 4_000)]:
                for ch in SPECIAL_CHARS_CORE[:5]:
                    add(f"{t} {_rule_append(s)} ${ch}")
                    add(f"{t} ${ch} {_rule_append(s)}")
                    n += 2
                    if n >= budgets["transform_year_special"]:
                        break
                if n >= budgets["transform_year_special"]:
                    break
            if n >= budgets["transform_year_special"]:
                break

        n = 0
        for s, _ in dig_suf[: _pool(budgets["reverse_digit"], 100, 10_000)]:
            if len(s) > 3:
                continue
            add(f"r {_rule_append(s)}")
            add(f"{_rule_append(s)} r")
            n += 2
            if n >= budgets["reverse_digit"]:
                break
        for s, _ in year_items[: _pool(budgets["reverse_digit"] // 2, 40, 4_000)]:
            add(f"r {_rule_append(s)}")
            n += 1
            if n >= budgets["reverse_digit"]:
                break

        n = 0
        for t in ("c", "C", "u"):
            for ch in SPECIAL_CHARS_CORE:
                for d in "1234567890":
                    add(f"{t} ${ch} ${d}")
                    add(f"{t} ${d} ${ch}")
                    n += 2
                    if n >= budgets["cap_special_digit"]:
                        break
                if n >= budgets["cap_special_digit"]:
                    break
            if n >= budgets["cap_special_digit"]:
                break

        # --- date_pattern: 6/8-digit date-shaped suffixes from the sample --
        n = 0
        for s, _ in dig_suf:
            if not _looks_like_date(s):
                continue
            add(_rule_append(s))
            n += 1
            if n >= budgets.get("date_pattern", 40):
                break
        # Structural year+month scaffolds (yyyy01 … yyyy12) when sample is thin
        if n < budgets.get("date_pattern", 40) // 2:
            for y in range(2015, 2027):
                ys = str(y)
                for mm in ("01", "06", "12"):
                    add(f"${ys[0]}${ys[1]}${ys[2]}${ys[3]}${mm[0]}${mm[1]}")
                    n += 1
                    if n >= budgets.get("date_pattern", 40):
                        break
                if n >= budgets.get("date_pattern", 40):
                    break

        # --- season_month: jan..dec / seasons as multi-char appends --------
        n = 0
        for tok in SEASON_MONTH_TOKENS:
            add(_rule_append_token(tok))
            add(f"c {_rule_append_token(tok)}")
            n += 2
            if n >= budgets.get("season_month", 20):
                break

        if len(seeds) < max_seeds:
            for s, _ in year_items:
                for t in transforms:
                    for ch in SPECIAL_CHARS_CORE:
                        add(f"{t} {_rule_append(s)} ${ch}")
                        if len(seeds) >= max_seeds:
                            break
                    if len(seeds) >= max_seeds:
                        break
                if len(seeds) >= max_seeds:
                    break

        if len(seeds) < max_seeds:
            for s, _ in dig_suf:
                if len(s) > 4:
                    continue
                for t in transforms:
                    add(f"{t} {_rule_append(s)}")
                    if len(seeds) >= max_seeds:
                        break
                if len(seeds) >= max_seeds:
                    break

        if not unlimited and len(seeds) > max_seeds:
            # Prefer structured/case/leet over pure digit-append chains when
            # truncating — matches Stage S/S2 empirical hit density.
            def _q(rule: str) -> tuple:
                parts = split_rule_chain(rule)
                depth = len(parts)
                pure_digit = depth >= 1 and all(
                    (p.startswith("$") or p.startswith("^"))
                    and len(p) == 2 and p[1].isdigit()
                    for p in parts
                )
                has_case = any(
                    p in ("c", "u", "l", "C", "t", "r")
                    or (len(p) == 2 and p[0] == "T" and p[1].isdigit())
                    for p in parts
                )
                has_leet = any(len(p) >= 3 and p[0] == "s" for p in parts)
                has_insert = any(len(p) >= 3 and p[0] in "io" for p in parts)
                # Mild diversity tilt only — pure digit remains viable.
                score = min(depth, 6)
                if not pure_digit:
                    score += 2
                if has_case:
                    score += 4
                if has_leet:
                    score += 3
                if has_insert:
                    score += 3
                return (score, depth)

            seeds.sort(key=_q, reverse=True)
            seeds = seeds[:max_seeds]
        seen.clear()
    except Exception:
        if "seen" in locals():
            seen.clear()
        # Always stop the background heartbeat thread on failure too --
        # otherwise it keeps writing stray 'TOP-N: NN%' lines into the
        # log forever (it's a daemon thread with its own refresh loop),
        # long after the failure itself was already logged.
        if bar is not None:
            bar.close()
        raise
    if bar is not None:
        if bar.n < 100:
            bar.update(100 - bar.n, refresh=False)
        bar.refresh(force=True)
        bar.close()
    return seeds


def write_seeds(seeds: List[str], out_path: Path) -> None:
    invalid = [rule for rule in seeds if not HashcatRuleValidator.validate_rule_for_gpu(rule)]
    if invalid:
        raise ValueError(
            f"Refusing to export {len(invalid)} invalid seed rule(s); every rule must satisfy "
            "the 31-operation / 255 UTF-8-byte Hashcat -r contract."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        fh.write("# Top-N seed rules generated by rulest.topn_seedgen\n")
        fh.write(f"# count={len(seeds)}\n")
        for r in seeds:
            fh.write(r + "\n")


def run(
    target_path: Path,
    output_path: Path,
    top_n: int = DEFAULT_TOP_N,
    max_seeds: int = DEFAULT_MAX_SEEDS,
    encoding: str = "latin-1",
    complementary: bool = False,
    adaptive: bool = True,
    workers: Optional[int] = None,
    pcfg_profile: Optional[Union[str, Path, Dict[str, Any]]] = None,
) -> dict:
    profile_summary = None
    if pcfg_profile is not None:
        profile_summary = summarize_pcfg_profile(load_pcfg_profile(pcfg_profile))

    passwords = stream_top_n(target_path, top_n, encoding=encoding)
    seeds = generate_seeds(
        passwords, max_seeds=max_seeds, complementary=complementary, adaptive=adaptive,
        workers=workers, pcfg_profile=pcfg_profile,
    )
    write_seeds(seeds, output_path)
    return {
        "target": str(target_path),
        "top_n_requested": top_n,
        "passwords_loaded": len(passwords),
        "seeds_generated": len(seeds),
        "output": str(output_path),
        "complementary": complementary,
        "adaptive": adaptive,
        "workers": default_worker_count() if workers is None or int(workers) <= 0 else int(workers),
        "affix_scan_workers": resolve_affix_scan_workers(len(passwords), workers),
        "affix_scan_parallel": resolve_affix_scan_workers(len(passwords), workers) > 1,
        "pcfg_profile_applied": profile_summary is not None,
        "pcfg_profile_summary": profile_summary,
    }


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="topn-seedgen")
    p.add_argument("target", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("topn_seeds.rule"))
    p.add_argument("-n", "--top-n", type=int, default=DEFAULT_TOP_N,
                    help="How many top TARGET entries to analyze. 0 (or negative) = unlimited (scan the whole file).")
    p.add_argument("-m", "--max-seeds", type=int, default=DEFAULT_MAX_SEEDS)
    p.add_argument("--encoding", default="latin-1")
    p.add_argument("--complementary", action="store_true")
    p.add_argument("--no-adaptive-budget", action="store_false", dest="adaptive", default=True,
                    help="Disable data-driven family-budget reallocation and use only the static priors.")
    p.add_argument("-w", "--workers", type=int, default=0,
                    help="CPU worker processes for the affix scan. 0 = all CPUs available to this process; "
                         "use 1 to force single-core.")
    p.add_argument("--pcfg-profile", type=Path, default=None,
                    help="Optional ruleops.pcfg-profile.v1 JSON report (see programs/cli/run_pcfg_profile.py). "
                         "Nudges the family-budget priors toward this corpus's measured digit/"
                         "symbol/uppercase prevalence before per-run adaptive budgeting runs.")
    args = p.parse_args(argv)
    if not args.target.is_file():
        print(f"error: target not found: {args.target}", file=sys.stderr)
        return 1
    if args.pcfg_profile is not None and not args.pcfg_profile.is_file():
        print(f"error: --pcfg-profile not found: {args.pcfg_profile}", file=sys.stderr)
        return 1
    stats = run(
        args.target, args.output,
        top_n=args.top_n, max_seeds=args.max_seeds,
        encoding=args.encoding, complementary=args.complementary, adaptive=args.adaptive,
        workers=args.workers, pcfg_profile=args.pcfg_profile,
    )
    mode = "complementary" if stats["complementary"] else "standard"
    scan_mode = "multiprocessing" if stats.get("affix_scan_parallel") else "single-process"
    print(f"[topn-seedgen] mode={mode} loaded {stats['passwords_loaded']:,} → {stats['seeds_generated']:,} seeds → {stats['output']} "
          f"(affix-scan={scan_mode}, workers={stats.get('affix_scan_workers', 1)})")
    if stats.get("pcfg_profile_applied"):
        ps = stats["pcfg_profile_summary"]
        print(
            "[topn-seedgen] pcfg-profile applied: "
            f"digits={ps['digit_share']*100:.1f}% symbols={ps['symbol_share']*100:.1f}% "
            f"uppercase={ps['uppercase_share']*100:.1f}% (from {ps['profiled_entries']:,} profiled entries)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
