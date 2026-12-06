"""
Stage 3 (--genetic): a genetic algorithm that evolves rule *chains* against
the GPU-scored fitness of how many target words they explain, using
diversity-aware selection (Jaccard distance over covered-word signatures)
to avoid collapsing onto near-duplicate high-scoring chains.
"""
import os
import time
import math
import shutil
import random
import threading
import queue
import concurrent.futures
import bisect
from collections import Counter
from functools import lru_cache

import numpy as np
from tqdm import tqdm

from .common import (
    log_info, log_warn, bold, green, cyan, _fmt_speed, _kb,
    STANDARD_PROGRESS_BAR_FORMAT,
    HashcatRuleValidator, BUILTIN_PROBES, split_rule_chain,
)
from .minimize import compute_rule_signature_hash
from .multi_gpu import MultiGPUEngine
from .chain_pool import normalize_a_string_terminal
from .gpu_worker import ProcessEngineProxy
from .profiling import GpuPhaseProfile
from utilities.hashcat_rule_validation import (
    contains_a_string_operator, hashcat_rule_operation_count, parse_hashcat_rule,
)

# Lookup table for fast population counts on compact Stage 3 hit bitmaps.
# Portable 8-bit population-count lookup. Avoid int.bit_count(), which is not
# available on older Python runtimes used by some RULEOPS deployments.
_POPCOUNT8 = np.zeros(256, dtype=np.uint8)
for _popcount_i in range(1, 256):
    _POPCOUNT8[_popcount_i] = _POPCOUNT8[_popcount_i >> 1] + (_popcount_i & 1)
_GA_DEFAULT_MAX_SAMPLE_WORDS = 1_000_000
_GA_DEFAULT_MAX_FULL_SWEEP_WORDS = 2_000_000
_DELETE_OPERATORS = frozenset(("D", "[", "]"))


@lru_cache(maxsize=100_000)
def _delete_operator_count(rule: str) -> int:
    """Count byte-deleting Hashcat operations in one rule/chain."""
    parsed = parse_hashcat_rule(rule, max_operations=31, max_line_bytes=255)
    if not parsed.valid:
        return 32  # Treat malformed input as over-budget; validator rejects it too.
    return sum(1 for operator, _args in parsed.signatures if operator in _DELETE_OPERATORS)


def _is_hit_bitmap(value):
    return isinstance(value, np.ndarray) and value.dtype == np.uint8 and value.ndim == 1


def _hit_count(value):
    """Count hit words for compact bitmaps or legacy sets.

    NumPy 2.x provides a vectorized integer population-count ufunc. Prefer it
    when present because it avoids the 256-entry lookup gather and temporary
    expanded byte array; retain the portable lookup for older NumPy releases.
    """
    if _is_hit_bitmap(value):
        bitwise_count = getattr(np, "bitwise_count", None)
        if callable(bitwise_count):
            return int(bitwise_count(value).sum(dtype=np.uint64))
        return int(_POPCOUNT8[value].sum(dtype=np.uint64))
    return len(value)


def _ga_progress_fields(rules, hits, speed, budget_left):
    """Build the common Stage-style GA postfix without losing hit metrics."""
    return {
        "rules": cyan(f"{int(rules):,}"),
        "hits": cyan(f"{int(hits):,}"),
        "spd": green(str(speed)),
        "budget": f"{max(0.0, float(budget_left)):.0f}s",
    }


def _ga_uses_full_sweep(generation, do_subsample, full_sweeps_enabled, every):
    """Avoid an expensive generation-zero full pass when subsampling is on."""
    return (not do_subsample) or (
        bool(full_sweeps_enabled) and int(generation) > 0 and int(generation) % max(1, int(every)) == 0
    )


class GeneticRuleEvolver:
    def __init__(self, gpu_engine, base_words, rule_pool, max_depth,
                 pop_size=200, elite_frac=0.15, tournament_k=4, crossover_p=0.80,
                 mut_replace_p=0.60, mut_insert_p=0.20, mut_delete_p=0.20,
                 seed_hits=None, known_rules=None,
                 parsimony_alpha=0.05, sharing_sigma=0.5,
                 normalize_a_strings=False, max_delete_ops=1):
        self.gpu_engine = gpu_engine
        self.base_words = base_words
        self.normalize_a_strings = bool(normalize_a_strings)
        self.max_delete_ops = max(0, min(31, int(max_delete_ops)))
        self.delete_ops_pruned = 0
        self.rule_pool = []
        for rule in rule_pool:
            if contains_a_string_operator(rule):
                operations = split_rule_chain(rule)
                normalized = normalize_a_string_terminal(operations)
                if normalized != operations and self.normalize_a_strings:
                    normalized_rule = ' '.join(normalized)
                    if HashcatRuleValidator.validate_rule_for_gpu(normalized_rule):
                        rule = normalized_rule
            self.rule_pool.append(rule)
        # Keep Stage-S A atoms in the evolution/mutation universe, but use an
        # ordinary-only pool for generation-zero construction. This removes
        # their population seeding effect without making Bloom-positive
        # A-string operations unavailable to later mutation/crossover.
        self.ordinary_rule_pool = [
            rule for rule in self.rule_pool if not contains_a_string_operator(rule)
        ]
        self.initial_rule_pool = self.ordinary_rule_pool or self.rule_pool
        # GA may still use a single deletion when it is useful, but it should
        # not stack several independent shortening operations in one chain.
        self.non_deleting_rule_pool = [
            rule for rule in self.rule_pool if _delete_operator_count(rule) == 0
        ]
        self.non_deleting_ordinary_pool = [
            rule for rule in self.ordinary_rule_pool if _delete_operator_count(rule) == 0
        ]
        self.max_depth = max(2, max_depth)
        self.pop_size = pop_size
        self.elite_frac = elite_frac
        self.tournament_k = tournament_k
        self.crossover_p = crossover_p
        total = mut_replace_p+mut_insert_p+mut_delete_p
        if total<=0: total=1.0
        self._mut_weights = [mut_replace_p/total, mut_insert_p/total, mut_delete_p/total]
        self.seed_hits = seed_hits or Counter()
        # Do not inject Stage-S A-string hits as precomputed GA seeds. They
        # remain available in rule_pool for mutation/crossover exploration.
        self.seed_chains_sorted = [
            r for r, _ in sorted(self.seed_hits.items(), key=lambda kv: -kv[1])
            if (not contains_a_string_operator(r)
                and _delete_operator_count(r) <= self.max_delete_ops
                and HashcatRuleValidator.validate_rule_for_gpu(r))
        ] if self.seed_hits else []
        # Cache the byte-oriented Hashcat operation cost for each atomic token.
        # A-string UTF-8 bytes count individually, so mutation/crossover can
        # retain them without creating over-31-operation rule files.
        self._operation_cost_cache = {}
        for rule in set(self.rule_pool) | set(self.initial_rule_pool):
            cost = hashcat_rule_operation_count(rule)
            if cost is not None:
                self._operation_cost_cache[rule] = cost
        self._pool_cost_buckets_cache = {}
        self._pool_terminal_split_cache = {}
        self.known_rules = known_rules or set()
        self._sig_cache = {}
        self._sig_cache_max = 50000
        self._sig_to_best = {}
        # -- Feature: CPU/GPU pipelining (see _start_prefetch) --
        self._prefetch_q = None
        self._prefetch_stop = None
        self._prefetch_thread = None
        # -- Feature: word subsampling (see _pick_generation_words) --
        self.active_words = base_words
        self._sample_offset = 0
        self._ga_cached_engines = {}
        # Only built when --profile is on (RULEST_CELF_PROFILE=1): the same
        # host/GPU-event breakdown CELF and STAGE 1/S/2 already report, now
        # accumulated across this whole GA run (every generation x engine
        # call adds to the same accumulator, unlike STAGE 1/S/2 which get a
        # fresh one per stage) since a single generation's GPU time is too
        # small to be a useful row on its own. Only ever passed to in-process
        # engines -- see _eval_on_engine -- so multi-GPU setups with
        # ProcessEngineProxy workers just don't get this detail (the coarse
        # STAGE 3 wall-time row from StageProfiler still shows up either way).
        self._gpu_profile = GpuPhaseProfile() if os.environ.get("RULEST_CELF_PROFILE") == "1" else None
        # -- Feature: parsimony pressure (Occam's razor) --
        # Divides fitness by (1 + parsimony_alpha*(depth-2)) so that among two
        # chains with equal marginal coverage, the shorter one wins ties. Keeps
        # depth-2 chains (the cheapest possible) unpenalized, scales up slowly.
        self.parsimony_alpha = parsimony_alpha
        # -- Feature: fitness sharing (structural diversity pressure) --
        # sigma is the Jaccard-distance niche radius: individuals whose token
        # sets are closer than this to each other compete for shared fitness,
        # discouraging the population from converging on near-identical chains.
        self.sharing_sigma = sharing_sigma
        # -- Feature: cross-generation hit cache --
        # Elites (and any chain that happens to reappear verbatim) are re-sent
        # to the GPU every generation even though their hit set against the
        # *same* active_words hasn't changed. Cache by (chain_str) -> (active_words
        # identity, hit-set) and skip GPU evaluation on a hit; invalidated
        # automatically whenever active_words changes (subsample rotation or
        # full-sweep boundary), since the id() won't match.
        self._hit_cache = {}
        self._hit_cache_max = 20000
        # Bound retained hit maps by bytes as well as entry count.  The old
        # entry-only cap let a large GA population pin gigabytes of Python
        # sets on a large wordlist.
        self._hit_cache_max_bytes = 256 * 1024 * 1024
        self._hit_cache_bytes = 0
        self._sample_words_view = None
        self._sample_words_key = None

    def _get_sig(self, chain_str):
        if chain_str not in self._sig_cache:
            if len(self._sig_cache) > self._sig_cache_max:
                for k in list(self._sig_cache.keys())[:self._sig_cache_max//10]:
                    del self._sig_cache[k]
            self._sig_cache[chain_str] = compute_rule_signature_hash(chain_str, BUILTIN_PROBES)
        return self._sig_cache[chain_str]

    def _update_sig_registry(self, raw_map):
        new=0
        for cs, hits in raw_map.items():
            if hits<=0: continue
            sig = self._get_sig(cs)
            if sig.startswith('__UNSUPPORTED__'): continue
            if sig not in self._sig_to_best or hits>self._sig_to_best[sig][1]:
                self._sig_to_best[sig] = (cs, hits)
                new+=1
        for sig,(best,_) in self._sig_to_best.items():
            self.known_rules.add(best)
        return new

    def _sig_is_covered(self, cs):
        if not self._sig_to_best: return False
        sig = self._get_sig(cs)
        return sig in self._sig_to_best

    def _mutate_adaptive(self, tokens):
        tokens = self._mutate(tokens)
        for _ in range(2):
            if not self._sig_is_covered(' '.join(tokens)):
                break
            tokens = self._mutate(tokens)
        return tokens

    def initial_population(self, hot_rules):
        # A-string atoms are kept out of generation-zero construction. They
        # remain in self.rule_pool and can enter later through mutation,
        # crossover and the asynchronous exploration queue.
        hot = [rule for rule in hot_rules if not contains_a_string_operator(rule)][:50]
        initial_pool = self.initial_rule_pool
        pop_set = set()
        n_hot = int(self.pop_size*0.3)
        n_seeded = int(self.pop_size*0.3)
        tries=0
        while len(pop_set)<n_hot and tries<n_hot*20:
            tries+=1
            if len(hot)>=2:
                a,b = random.sample(hot,2)
            elif len(hot)==1:
                a,b = hot[0], random.choice(initial_pool)
            else: break
            pop_set.add((a,b))
        tries=0
        while len(pop_set)<n_hot+n_seeded and tries<(n_hot+n_seeded)*20:
            tries+=1
            depth = random.randint(3,self.max_depth) if self.max_depth>=3 and random.random()<0.7 else random.randint(2,self.max_depth)
            if hot:
                tok = [random.choice(hot)] + [random.choice(initial_pool) for _ in range(depth-1)]
                random.shuffle(tok)
            else:
                tok = self._random_chain(depth, pool=initial_pool)
            pop_set.add(tuple(tok))
        n_fill = self.pop_size - len(pop_set)
        fill_set = set()
        if self.seed_chains_sorted:
            novel = [s for s in self.seed_chains_sorted if s not in self.known_rules]
            known = [s for s in self.seed_chains_sorted if s in self.known_rules]
            pool = novel if len(novel)>=n_fill//2 else novel+known
            if pool:
                selected = random.sample(pool[:max(n_fill*3,100)], min(n_fill, len(pool)))
                for sc in selected:
                    tok = split_rule_chain(sc)
                    if 2<=len(tok)<=self.max_depth and HashcatRuleValidator.validate_rule_for_gpu(sc):
                        fill_set.add(tuple(tok))
        fill_tries=0
        while len(fill_set)<n_fill and fill_tries<n_fill*20:
            fill_tries+=1
            d = random.randint(3,self.max_depth) if self.max_depth>=3 and random.random()<0.6 else random.randint(2,self.max_depth)
            fill_set.add(tuple(self._random_chain(d, pool=initial_pool)))
        pop_set.update(fill_set)
        pop = [list(ind) for ind in pop_set]
        while len(pop)<self.pop_size:
            d = random.randint(3,self.max_depth) if self.max_depth>=3 and random.random()<0.5 else random.randint(2,self.max_depth)
            pop.append(self._random_chain(d, pool=initial_pool))
        return [self._clamp(ind) for ind in pop[:self.pop_size]]

    def _pool_cost_buckets(self, pool):
        """Return cached weighted atom buckets, plus an ordinary/A split.

        The original four-item tuple is retained for compatibility with the
        existing helper/tests. The side cache lets normalization mode sample
        ordinary prefixes and terminal A atoms independently. Default mode
        uses the combined buckets and allows A atoms at arbitrary positions.
        """
        cache_key = id(pool)
        cached = self._pool_cost_buckets_cache.get(cache_key)
        if cached is not None:
            return cached
        buckets = {}
        ordinary_buckets = {}
        a_string_buckets = {}
        for rule in pool:
            cost = self._operation_cost_cache.get(rule)
            if cost is None:
                cost = hashcat_rule_operation_count(rule)
                if cost is not None:
                    self._operation_cost_cache[rule] = cost
            if cost is None or not 1 <= cost <= 31:
                continue
            buckets.setdefault(cost, []).append(rule)
            target = a_string_buckets if contains_a_string_operator(rule) else ordinary_buckets
            target.setdefault(cost, []).append(rule)

        def _pack(source):
            costs = sorted(source)
            ordered = [source[cost] for cost in costs]
            prefix = []
            running = 0
            for bucket in ordered:
                running += len(bucket)
                prefix.append(running)
            return source, costs, ordered, prefix

        result = _pack(buckets)
        self._pool_cost_buckets_cache[cache_key] = result
        self._pool_terminal_split_cache[cache_key] = (
            _pack(ordinary_buckets),
            _pack(a_string_buckets),
            sum(len(items) for items in ordinary_buckets.values()),
            sum(len(items) for items in a_string_buckets.values()),
        )
        return result

    @staticmethod
    def _pick_budgeted_atom(buckets, costs, max_cost, ordered_buckets=None, prefix_totals=None):
        """Uniformly pick an eligible atom in O(log number-of-cost-classes).

        The prefix counts are precomputed once for each immutable pool. The
        former implementation re-summed all eligible buckets and walked them
        for every atom in every random chain, making GA breeding increasingly
        CPU-bound as the evolution pool grew (notably with Bloom-positive
        A-string atoms).
        """
        if not costs:
            return None
        if ordered_buckets is None or prefix_totals is None:
            # Backward-compatible path for direct callers/tests.
            ordered_buckets = [buckets[cost] for cost in costs]
            running = 0
            prefix_totals = []
            for bucket in ordered_buckets:
                running += len(bucket)
                prefix_totals.append(running)
        bucket_limit = bisect.bisect_right(costs, max_cost) - 1
        if bucket_limit < 0:
            return None
        eligible_total = prefix_totals[bucket_limit]
        if eligible_total <= 0:
            return None
        draw = random.randrange(eligible_total)
        bucket_index = bisect.bisect_right(prefix_totals, draw, 0, bucket_limit + 1)
        previous_total = prefix_totals[bucket_index - 1] if bucket_index else 0
        bucket = ordered_buckets[bucket_index]
        return bucket[draw - previous_total]

    def _random_chain(self, depth=0, pool=None):
        """Generate chains using the selected A-string placement policy.

        Without normalization, choose from the full atom pool at every
        position so A operations can occur anywhere. With normalization,
        preserve the terminal-A sampling strategy and place A atoms last.
        """
        if depth <= 0:
            depth = random.randint(2, self.max_depth)
        depth = max(1, min(int(depth), self.max_depth, 31))
        source = self.rule_pool if pool is None else pool
        all_data = self._pool_cost_buckets(source)
        ordinary_data, a_string_data, ordinary_count, a_string_count = self._pool_terminal_split_cache[id(source)]
        ordinary_buckets, ordinary_costs, ordinary_ordered, ordinary_prefix = ordinary_data
        a_buckets, a_costs, a_ordered, a_prefix = a_string_data
        if not ordinary_costs and not a_costs:
            return []

        if not self.normalize_a_strings:
            _all_buckets, all_costs, all_ordered, all_prefix = all_data
            if not all_costs:
                return []
            min_cost = all_costs[0]
            if depth * min_cost > 31:
                depth = max(1, 31 // min_cost)
            tokens = []
            remaining = 31
            for index in range(depth):
                reserve = (depth - index - 1) * min_cost
                token = self._pick_budgeted_atom(
                    _all_buckets, all_costs, remaining - reserve,
                    all_ordered, all_prefix,
                )
                if token is None:
                    break
                tokens.append(token)
                remaining -= self._operation_cost_cache[token]
            return tokens

        if a_string_count and ordinary_count:
            use_terminal_a = random.random() < (
                1.0 - (ordinary_count / (ordinary_count + a_string_count)) ** depth
            )
        else:
            use_terminal_a = bool(a_string_count)

        def pick(data, max_cost):
            buckets, costs, ordered, prefix = data
            return self._pick_budgeted_atom(buckets, costs, max_cost, ordered, prefix)

        tokens = []
        remaining = 31
        if use_terminal_a:
            if ordinary_costs:
                min_ordinary = ordinary_costs[0]
                min_a = a_costs[0]
                max_prefix_depth = max(0, (31 - min_a) // max(1, min_ordinary))
                prefix_depth = min(max(1, depth - 1), max_prefix_depth)
                for index in range(prefix_depth):
                    reserve = (prefix_depth - index - 1) * min_ordinary + min_a
                    token = pick(ordinary_data, remaining - reserve)
                    if token is None:
                        return []
                    tokens.append(token)
                    remaining -= self._operation_cost_cache[token]
            terminal = pick(a_string_data, remaining)
            if terminal is None:
                return []
            tokens.append(terminal)
        else:
            min_cost = ordinary_costs[0] if ordinary_costs else a_costs[0]
            source_data = ordinary_data if ordinary_costs else a_string_data
            if depth * min_cost > 31:
                depth = max(1, 31 // min_cost)
            for index in range(depth):
                reserve = (depth - index - 1) * min_cost
                token = pick(source_data, remaining - reserve)
                if token is None:
                    break
                tokens.append(token)
                remaining -= self._operation_cost_cache[token]
        return tokens

    def _random_depth_biased(self):
        return random.randint(3,self.max_depth) if self.max_depth>=3 and random.random()<0.5 else random.randint(2,self.max_depth)

    # -- Pipelining: overlap CPU random-chain generation with GPU eval -------
    # The GA's true dependency chain (eval -> fitness -> breed -> eval...) is
    # inherently serial per generation: next_pop can't be built before this
    # generation's fitness is known. But a meaningful slice of the CPU-side
    # breeding work is NOT dependent on this generation's fitness at all —
    # it's pure random exploration: the "fill remaining slots" loop, the
    # stagnation-refresh population, and the crossover-fallback branch (when
    # a bred child collides with an already-known signature) all just need
    # *some* fresh random chain, drawn from the same rule_pool/depth
    # distribution regardless of what generation N's results were. We
    # generate those in a background thread that runs continuously for the
    # whole evolve() call, so while the GPU is busy evaluating a population,
    # the CPU is already producing tomorrow's random candidates instead of
    # sitting idle waiting for the GPU and only then starting to generate
    # them. No staleness is introduced into the actual selection/fitness
    # logic — this only pipelines the parts of breeding that were always
    # independent of the current population.
    def _start_prefetch(self):
        self._prefetch_stop = threading.Event()
        self._prefetch_q = queue.Queue(maxsize=max(64, self.pop_size*4))
        def _worker():
            while not self._prefetch_stop.is_set():
                try:
                    ind = tuple(self._clamp(self._random_chain(self._random_depth_biased())))
                    self._prefetch_q.put(ind, timeout=0.5)
                except queue.Full:
                    continue
                except Exception:
                    continue
        self._prefetch_thread = threading.Thread(target=_worker, daemon=True, name='ga-prefetch')
        self._prefetch_thread.start()

    def _stop_prefetch(self):
        if self._prefetch_stop is not None:
            self._prefetch_stop.set()
        self._prefetch_thread = None

    def _get_prefetched(self, avoid_set, max_tries=8):
        """Pull a pre-generated random chain not already in avoid_set. Falls back
        to synchronous generation if the prefetch buffer is empty (e.g. right at
        the start of evolve() before the background thread has filled it, or if
        CPU breeding is briefly outpacing the prefetch thread) — correctness is
        never compromised, this is purely a speed optimization."""
        q = self._prefetch_q
        if q is not None:
            for _ in range(max_tries):
                try:
                    ind = q.get_nowait()
                except queue.Empty:
                    break
                if ind not in avoid_set:
                    return self._clamp(list(ind))
        return self._clamp(self._random_chain(self._random_depth_biased()))

    def _clamp(self, tokens):
        """Clamp a GA chain without allowing deletion operators to stack.

        Rule-pool entries can themselves contain more than one Hashcat op, so
        flatten them first. Keep the earliest useful deletion (when the budget
        is nonzero) and remove only excess ``D``, ``[`` or ``]`` operations.
        A-string order is otherwise preserved unless normalization is enabled.
        """
        expanded = []
        for token in tokens:
            expanded.extend(split_rule_chain(str(token)))
        tokens = expanded[:self.max_depth]
        if self.normalize_a_strings:
            tokens = normalize_a_string_terminal(tokens)

        delete_positions = [
            index for index, token in enumerate(tokens)
            if _delete_operator_count(token) > 0
        ]
        while len(delete_positions) > self.max_delete_ops:
            remove_index = delete_positions.pop()  # retain earlier operations
            tokens.pop(remove_index)
            self.delete_ops_pruned += 1
            delete_positions = [
                index for index, token in enumerate(tokens)
                if _delete_operator_count(token) > 0
            ]

        while tokens and not HashcatRuleValidator.validate_rule_for_gpu(' '.join(tokens)):
            tokens.pop()

        safe_ordinary = self.non_deleting_ordinary_pool
        safe_any = self.non_deleting_rule_pool
        if not tokens:
            safe_pool = safe_ordinary or safe_any
            if safe_pool:
                tokens = [random.choice(safe_pool)]
        if len(tokens) == 1 and contains_a_string_operator(tokens[0]) and safe_ordinary:
            # Keep A-string atoms available without accidentally adding a
            # second deletion operator merely to meet the two-op GA depth.
            prefix = random.choice(safe_ordinary)
            candidate = [prefix, tokens[0]]
            if HashcatRuleValidator.validate_rule_for_gpu(' '.join(candidate)):
                tokens = candidate

        while tokens and len(tokens) < 2 and not contains_a_string_operator(tokens[-1]):
            safe_pool = safe_ordinary or safe_any
            if not safe_pool:
                break
            extra = self._random_chain(1, pool=safe_pool)
            if not extra:
                break
            candidate = tokens + extra[:1]
            if (self._delete_count(candidate) <= self.max_delete_ops
                    and HashcatRuleValidator.validate_rule_for_gpu(' '.join(candidate))):
                tokens = candidate
            else:
                break
        return tokens

    @staticmethod
    def _delete_count(tokens):
        return sum(_delete_operator_count(token) for token in tokens)

    def _tournament_select(self, fitness):
        k = min(self.tournament_k, len(fitness))
        contenders = random.sample(fitness, k)
        return list(max(contenders, key=lambda x:x[1])[0])

    def _sharing_denoms(self, pop):
        """Exact token-set Jaccard sharing using an inverted sparse index.

        The previous dense ``population × vocabulary`` matrix multiply did
        work proportional to ``N²V`` even though every individual contains at
        most ``max_depth`` distinct atoms. Build token -> individual postings
        instead, then accumulate pair intersections only for individuals that
        actually share a token. The resulting Jaccard distances and sharing
        denominators are mathematically identical to the dense reference.
        """
        n = len(pop)
        sigma = self.sharing_sigma
        if sigma <= 0 or n <= 1:
            return [1.0] * n

        postings = {}
        sizes = np.zeros(n, dtype=np.int16)
        for row, individual in enumerate(pop):
            unique = set(individual)
            sizes[row] = len(unique)
            for token in unique:
                postings.setdefault(token, []).append(row)

        if not postings:
            return [1.0] * n

        # A rule chain cannot exceed 31 Hashcat byte-operations; its number of
        # distinct atoms is therefore <=31, so uint8 intersection counts are
        # exact and compact. Duplicate atoms inside a chain are deduplicated
        # above to preserve the original set-based metric.
        intersections = np.zeros((n, n), dtype=np.uint8)
        for members in postings.values():
            if len(members) <= 1:
                continue
            indices = np.asarray(members, dtype=np.intp)
            intersections[np.ix_(indices, indices)] += np.uint8(1)

        inter = intersections.astype(np.float32, copy=False)
        union = sizes[:, None].astype(np.float32) + sizes[None, :].astype(np.float32)
        union -= inter
        jaccard = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        sharing = np.maximum(0.0, jaccard - (1.0 - sigma))
        sharing /= sigma
        np.fill_diagonal(sharing, 0.0)
        return (1.0 + sharing.sum(axis=1)).tolist()

    def _crossover(self, p1, p2):
        if len(p1)<2 or len(p2)<2 or random.random()>self.crossover_p:
            return list(p1), list(p2)
        cut1 = random.randint(1,len(p1)-1)
        cut2 = random.randint(1,len(p2)-1)
        c1 = self._clamp(p1[:cut1] + p2[cut2:])
        c2 = self._clamp(p2[:cut2] + p1[cut1:])
        return c1, c2

    def _mutate(self, tokens):
        tokens = list(tokens)
        if not tokens:
            return self._clamp(self._random_chain(self._random_depth_biased()))

        # Replace/insert may place an A-string anywhere, including in front
        # of ordinary operations or alongside an existing A-string. _clamp
        # preserves that order by default and moves A atoms to the end only
        # when explicit normalization is enabled.
        op = random.choices(['replace','insert','delete'], weights=self._mut_weights)[0]
        if op == 'replace':
            idx = random.randrange(len(tokens))
            tokens[idx] = random.choice(self.rule_pool)
        elif op == 'insert' and len(tokens) < self.max_depth:
            idx = random.randint(0, len(tokens))
            tokens.insert(idx, random.choice(self.rule_pool))
        elif op == 'delete' and len(tokens) > 2:
            idx = random.randrange(len(tokens))
            tokens.pop(idx)
        else:
            idx = random.randrange(len(tokens))
            tokens[idx] = random.choice(self.rule_pool)
        return self._clamp(tokens)

    def _eval_on_engine(self, eng, chains, hit_words):
        """Run one engine's chain slice against the active word view already
        cached through set_base_words(), and merge compact local-index hit
        bitmaps into hit_words. Each chain only ever belongs to one
        engine's slice, so different threads never write the same hit_words key
        -- no locking needed.

        result's keys are expected to be exactly the chain strings in `chains`
        (hence also already present as keys in hit_words, pre-seeded by
        evaluate_population()). If the GPU/kernel ever reports a key that
        isn't one of ours -- e.g. a chain string corrupted by depth
        truncation -- treat it as a bad/unusable hit and warn instead of
        raising: a KeyError here would blow up an entire multi-hour GPU
        sweep over what's fundamentally bad data for a handful of chains.
        """
        # Pass the accumulator only to a real in-process GPUEngine -- a
        # ProcessEngineProxy call crosses a process boundary, so mutating a
        # GpuPhaseProfile object inside it wouldn't be visible back here
        # anyway (the proxy would need to serialize the accumulated numbers
        # back, which it doesn't do). Single-GPU runs are the common case
        # this detail is meant for.
        # A-string rules can enter Stage 3 from Stage-S Bloom-positive hits.
        # Rebuild the exact atom pool for this population slice before the
        # worker encodes chain indices; otherwise an A token (or any token
        # from a later generation) can silently become index -1.
        prepare = getattr(eng, "prepare_rule_pool", None)
        if callable(prepare):
            prepared = prepare(chains)
            if prepared is False:
                raise RuntimeError("GPU worker failed to prepare the GA atomic-rule pool")
        if getattr(self, "_gpu_profile", None) is not None and not isinstance(eng, ProcessEngineProxy):
            result = eng.evaluate_chains_for_ga(chains, _profile=self._gpu_profile)
        else:
            result = eng.evaluate_chains_for_ga(chains)
        for rule_str, idx_set in result.items():
            bucket = hit_words.get(rule_str)
            if bucket is None:
                log_warn(
                    f"[S3] GPU returned hits for unrecognized chain string "
                    f"{rule_str!r} (not in the requested batch) — discarding "
                    f"{_hit_count(idx_set)} hit(s) instead of crashing."
                )
                continue
            if _is_hit_bitmap(idx_set):
                # Each chain is assigned to exactly one engine. Replace the
                # initially-empty placeholder with the compact worker result.
                hit_words[rule_str] = idx_set
            else:
                # Compatibility for test doubles and older worker payloads.
                bucket |= idx_set

    def _eval_counts_on_engine(self, eng, chains):
        """Exact-verification path that returns counts, never per-word maps."""
        prepare = getattr(eng, "prepare_rule_pool", None)
        if callable(prepare):
            prepared = prepare(chains)
            if prepared is False:
                raise RuntimeError("GPU worker failed to prepare the GA verification rule pool")
        if getattr(self, "_gpu_profile", None) is not None and not isinstance(eng, ProcessEngineProxy):
            return eng.evaluate_chains_for_ga(
                chains, _profile=self._gpu_profile, return_counts=True
            )
        return eng.evaluate_chains_for_ga(chains, return_counts=True)

    def last_gpu_phase_summary(self):
        """Format this GA run's accumulated GpuPhaseProfile the same way
        gpu_engine.py's `celf_profile_summary()`/`last_gpu_phase_summary()`
        format theirs, for extractor.py to fold into the unified per-stage
        table's "STAGE 3 — Genetic Algorithm" row. None if profiling wasn't
        on, or if every generation ran on a ProcessEngineProxy (multi-GPU)
        and nothing was ever recorded in-process."""
        if self._gpu_profile is None:
            return None
        return self._gpu_profile.summary()

    def _ensure_base_words_cached(self, eng):
        # Cache the flattened active_words once per engine per distinct word set
        # (same trick Stage 2 uses via _run_chains_against_words -> set_base_words).
        # active_words changes across generations when word subsampling (Feature 3)
        # is enabled — a fresh random subsample object each time a sampling block
        # starts, or self.base_words itself on full-sweep generations — so this
        # naturally re-flattens only when the word set actually changes, not
        # every single generation. Without this caching, _run_chain_kernel would
        # fall through to prepare_words_data()/_flatten() and re-encode the
        # entire word batch from scratch on every generation x chain-batch x
        # word-batch call, which is what made Stage 3 slow in the first place.
        if self._ga_cached_engines.get(id(eng)) is not self.active_words:
            eng.set_base_words(self.active_words)
            self._ga_cached_engines[id(eng)] = self.active_words

    def evaluate_population(self, population):
        """Returns {chain_str: compact hit bitmap} for self.active_words
        (indices are local to whatever word set
        is active this generation — see evolve()'s word-subsampling logic — not
        necessarily the full base_words). Tracking word identity (not just a hit
        count) is what makes marginal-coverage-gain fitness possible in evolve().

        Fans out across every active GPU when self.gpu_engine is a MultiGPUEngine,
        the same way Stage 1/2/Seed do: split the (small) population's chain batch
        across engines and run each slice against all of self.active_words on its
        own GPU in parallel, then merge. Each chain only ever runs on one engine, so
        merging hit_words is just a dict union — no cross-engine set merging needed.

        Cross-generation cache: elites carried over unchanged from the previous
        generation (and any other chain that happens to repeat verbatim) are
        served from self._hit_cache instead of re-run on GPU, as long as
        active_words hasn't changed since the cached result was recorded (see
        __init__ for the invalidation rule). Only genuinely new/unseen chains,
        or ones whose cache entry belongs to a stale active_words set, hit the
        GPU this generation."""
        cs = list(dict.fromkeys(' '.join(tok) for tok in population))
        valid = [c for c in cs if HashcatRuleValidator.validate_rule_for_gpu(c)]
        hit_words = {c: set() for c in cs}
        if not valid: return hit_words

        aw_id = id(self.active_words)
        to_eval = []
        for c in valid:
            cached = self._hit_cache.get(c)
            if cached is not None and cached[0] == aw_id:
                hit_words[c] = cached[1]
                # Move a useful elite hit map to the newest end of the cache.
                self._hit_cache.pop(c, None)
                self._hit_cache[c] = cached
            else:
                to_eval.append(c)
        if not to_eval:
            return hit_words

        engines = self.gpu_engine.engines if isinstance(self.gpu_engine, MultiGPUEngine) else [self.gpu_engine]
        engines = [e for e in engines if not getattr(e, 'disabled', False)]
        if not engines: return hit_words

        for eng in engines:
            self._ensure_base_words_cached(eng)

        def _remember(chains):
            for c in chains:
                value = hit_words[c]
                size = int(value.nbytes) if _is_hit_bitmap(value) else max(64, len(value) * 72)
                old = self._hit_cache.pop(c, None)
                if old is not None:
                    old_value = old[1]
                    self._hit_cache_bytes -= (
                        int(old_value.nbytes) if _is_hit_bitmap(old_value)
                        else max(64, len(old_value) * 72)
                    )
                self._hit_cache[c] = (aw_id, value)
                self._hit_cache_bytes += size
            while self._hit_cache and (
                len(self._hit_cache) > self._hit_cache_max
                or self._hit_cache_bytes > self._hit_cache_max_bytes
            ):
                _old_key, (_old_id, old_value) = self._hit_cache.popitem()
                self._hit_cache_bytes -= (
                    int(old_value.nbytes) if _is_hit_bitmap(old_value)
                    else max(64, len(old_value) * 72)
                )
            self._hit_cache_bytes = max(0, self._hit_cache_bytes)

        if len(engines) == 1:
            self._eval_on_engine(engines[0], to_eval, hit_words)
            _remember(to_eval)
            return hit_words

        # Split the chain batch across GPUs, proportionally to each engine's
        # measured throughput for 'ga' work if MultiGPUEngine has calibrated it
        # (either from earlier GA generations, or bootstrapped from Stage 1/2/
        # Seed's 'words'/'chains' measurements the first time — see fallback
        # logic below). Population sizes are typically small (hundreds), so
        # slices can be tiny with many GPUs — that's fine, each GPU still
        # tests its slice against all of active_words, which is the expensive
        # axis. Every chain lands in exactly one slice, so no locking is
        # needed: each thread only ever writes to the hit_words[rule_str]
        # entries for its own chains.
        if isinstance(self.gpu_engine, MultiGPUEngine):
            slices = self.gpu_engine.weighted_split(to_eval, kind='ga', engines=engines)
        else:
            n = len(engines)
            chunk = max(1, (len(to_eval) + n - 1) // n)
            slices = [to_eval[i*chunk:(i+1)*chunk] for i in range(n)]

        def _timed_eval(eng, sl):
            t0 = time.time()
            self._eval_on_engine(eng, sl, hit_words)
            if isinstance(self.gpu_engine, MultiGPUEngine) and sl:
                self.gpu_engine.record_speed(eng, 'ga', len(sl), time.time()-t0)

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(engines)) as pool:
            futs = [pool.submit(_timed_eval, eng, sl)
                    for eng, sl in zip(engines, slices) if sl]
            for f in futs:
                try:
                    f.result()
                except Exception as exc:
                    log_warn(f"[S3]    GPU worker error: {exc}")
        _remember(to_eval)
        return hit_words

    def evolve(self, hot_rules, generations, time_budget,
               word_sample_frac=0.25, full_sweep_every=4):
        """word_sample_frac / full_sweep_every implement Feature 3 (stratified
        word subsampling): most generations evaluate the population against a
        systematic, phase-shifted sample of base_words instead of the entire
        wordlist. Generation zero is always sampled when subsampling is active,
        so a large target never blocks before the first generation progress
        update. For moderate lists, periodic full sweeps are retained; for very
        large lists they are disabled and every generation uses a bounded
        sample. Sampled hit counts are scaled by len(base_words)/len(sample)
        for selection/bookkeeping, then candidate counts are corrected against
        the full wordlist in bounded, count-only verification batches. That
        final exact-verification phase is separate from the GA generation time
        budget and reports its own progress."""
        if not self.rule_pool: log_warn("[S3] empty rule pool"); return Counter()
        if time_budget<=0: log_warn("[S3] no time budget"); return Counter()
        start = time.time()
        phase_wall = {
            "population-evaluation": 0.0,
            "decode-and-registry": 0.0,
            "marginal-and-fitness": 0.0,
            "fitness-sharing": 0.0,
            "breeding": 0.0,
        }
        profile_run = bool(self._gpu_profile is not None or os.environ.get("RULEST_PROFILE") == "1")
        all_new = Counter()
        all_new_hits_total = 0
        n_elite = max(1, int(self.pop_size*self.elite_frac))
        stagnation = 0
        best_ever = 0
        log_info(f"[S3]    pop={self.pop_size}  max_gen={generations}  elite={self.elite_frac:.0%}  budget={time_budget:.0f}s  pool={len(self.rule_pool):,}  known={len(self.known_rules):,}  max-delete-ops={self.max_delete_ops}")
        base_word_count = len(self.base_words)
        max_sample_words = max(100_000, int(os.environ.get(
            "RULEST_GA_MAX_SAMPLE_WORDS", str(_GA_DEFAULT_MAX_SAMPLE_WORDS)
        )))
        max_full_sweep_words = max(0, int(os.environ.get(
            "RULEST_GA_MAX_FULL_SWEEP_WORDS", str(_GA_DEFAULT_MAX_FULL_SWEEP_WORDS)
        )))
        effective_sample_frac = min(
            float(word_sample_frac), max_sample_words / max(1, base_word_count)
        )
        do_subsample = 0.0 < effective_sample_frac < 1.0 and base_word_count >= 2000
        full_sweeps_enabled = base_word_count <= max_full_sweep_words
        if do_subsample:
            estimated_sample = min(base_word_count, max_sample_words,
                                   max(1, int(round(base_word_count * effective_sample_frac))))
            log_info(
                f"[S3]    Word subsampling: ~{effective_sample_frac:.1%}/gen "
                f"({estimated_sample:,}/{base_word_count:,} words); "
                f"full sweeps every {full_sweep_every} gens "
                f"only when wordlist ≤ {max_full_sweep_words:,} words"
            )
            if not full_sweeps_enabled:
                log_info(
                    "[S3]    Large-wordlist mode: per-generation full sweeps disabled; "
                    "candidate counts are corrected in the final exact verification pass."
                )
        pop = self.initial_population(hot_rules)
        last_gen=0
        ncols = shutil.get_terminal_size((80,24)).columns
        t0 = time.time()
        total_combos = 0
        self._start_prefetch()
        try:
            with tqdm(total=generations, desc=green("  STAGE 3 "), unit="gen", ncols=ncols,
                      bar_format=STANDARD_PROGRESS_BAR_FORMAT) as pbar:
                budget_stop = threading.Event()
                progress_lock = threading.Lock()
                progress_state = {
                    "rules": 0,
                    "hits": 0,
                    "spd": _fmt_speed(0),
                }

                def _render_ga_postfix(refresh=False):
                    # The heartbeat preserves the latest metrics; tqdm's
                    # set_postfix replaces the entire postfix rather than
                    # merging fields supplied by another thread.
                    with progress_lock:
                        snapshot = dict(progress_state)
                    left = max(0.0, time_budget - (time.time() - start))
                    fields = _ga_progress_fields(
                        snapshot["rules"], snapshot["hits"], snapshot["spd"], left
                    )
                    pbar.set_postfix(fields, refresh=refresh)

                def _budget_heartbeat():
                    while not budget_stop.wait(1.0):
                        _render_ga_postfix(refresh=True)

                budget_thread = threading.Thread(
                    target=_budget_heartbeat, name="ga-budget-heartbeat", daemon=True
                )
                budget_thread.start()
                _render_ga_postfix(refresh=True)
                for gen in range(generations):
                    last_gen=gen
                    if _kb.poll(): break
                    if time.time()-start >= time_budget: break

                    # Do not force a full scan on generation zero (or on the
                    # last generation): on a multi-million-word list that
                    # means the first visible progress update can be minutes
                    # away.  Large lists use a bounded sample each generation;
                    # exact counts are restored in the final candidate pass.
                    is_full = _ga_uses_full_sweep(
                        gen, do_subsample, full_sweeps_enabled, full_sweep_every
                    )
                    if is_full:
                        self.active_words = self.base_words
                        scale = 1.0
                        phase_label = "full"
                    else:
                        step = max(2, int(math.ceil(1.0 / effective_sample_frac)))
                        # Keep the exact same lazy range-view object for all
                        # generations in a sample block.  Recreating the view
                        # each generation changed id(active_words), invalidated
                        # every cache entry, and retained useless stale hit maps.
                        starts_new_sample_block = (
                            (full_sweeps_enabled and gen % full_sweep_every == 1)
                            or (not full_sweeps_enabled and gen % full_sweep_every == 0)
                        )
                        if self._sample_offset is None or starts_new_sample_block:
                            self._sample_offset = random.randint(0, step - 1)
                        sample_key = (self._sample_offset, step)
                        if self._sample_words_view is None or self._sample_words_key != sample_key:
                            self._sample_words_view = self.base_words[self._sample_offset::step]
                            self._sample_words_key = sample_key
                        self.active_words = self._sample_words_view
                        scale = base_word_count / max(1, len(self.active_words))
                        phase_label = "sample"

                    _render_ga_postfix(refresh=True)
                    budget_left = max(0.0, time_budget - (time.time() - start))
                    log_info(
                        f"[S3]    Generation {gen + 1}/{generations}: {phase_label} scan "
                        f"of {len(self.active_words):,}/{base_word_count:,} words; "
                        f"budget left={budget_left:.0f}s"
                    )
                    phase_started = time.perf_counter()
                    hit_words = self.evaluate_population(pop)
                    phase_wall["population-evaluation"] += time.perf_counter() - phase_started
                    if _kb.quit_requested:
                        log_warn("[S3] Early exit — discarding the in-progress generation")
                        break
                    phase_started = time.perf_counter()
                    raw = {c: _hit_count(hits) for c, hits in hit_words.items()}
                    raw_scaled = raw if scale==1.0 else {c: int(round(h*scale)) for c,h in raw.items()}
                    self._update_sig_registry(raw_scaled)
                    for cs, hits in raw_scaled.items():
                        if hits > 0 and HashcatRuleValidator.validate_rule_for_gpu(cs):
                            previous_hits = all_new[cs]
                            if hits > previous_hits:
                                all_new[cs] = hits
                                all_new_hits_total += int(hits - previous_hits)
                    phase_wall["decode-and-registry"] += time.perf_counter() - phase_started

                    # --- Marginal coverage gain (submodular greedy) ---
                    # Process individuals in descending order of raw hit count and credit each
                    # one only for the base_words it covers that no higher-priority individual
                    # in this generation already covered. This is what "efficiency" means in
                    # the concentrator/Pareto sense: a chain that duplicates coverage already
                    # provided by a better individual contributes ~0 fitness, regardless of its
                    # own raw hit count, so the population stops rewarding near-duplicates.
                    # (Uses raw, unscaled hit_words — bitmaps or legacy sets are only
                    # compared within this same generation/sample, so scaling matters only
                    # for cross-generation bookkeeping above.)
                    phase_started = time.perf_counter()
                    order = sorted(pop, key=lambda ind: -raw.get(' '.join(ind), 0))
                    bitmap_mode = any(_is_hit_bitmap(v) for v in hit_words.values())
                    if bitmap_mode:
                        exemplar = next(v for v in hit_words.values() if _is_hit_bitmap(v))
                        covered = np.zeros_like(exemplar)
                        # One reusable scratch bitmap is enough: invert
                        # `covered` into it, AND with the current hit row, count
                        # the new bits, then OR the full hit row into `covered`.
                        gain_scratch = np.empty_like(covered)
                    else:
                        covered = set()
                        gain_scratch = None
                    marginal = {}
                    for ind in order:
                        cs_i = ' '.join(ind)
                        hits = hit_words.get(cs_i, set())
                        if bitmap_mode:
                            if _is_hit_bitmap(hits):
                                np.bitwise_not(covered, out=gain_scratch)
                                np.bitwise_and(hits, gain_scratch, out=gain_scratch)
                                marginal[cs_i] = _hit_count(gain_scratch)
                                np.bitwise_or(covered, hits, out=covered)
                            elif hits:
                                # Compatibility for legacy/test engines: build
                                # the temporary bitmap in reusable scratch memory.
                                idx = np.fromiter((int(i) for i in hits), dtype=np.uint32)
                                gain_scratch.fill(0)
                                np.bitwise_or.at(
                                    gain_scratch, idx >> 3,
                                    np.left_shift(np.uint8(1), (idx & 7).astype(np.uint8)),
                                )
                                # Preserve the raw legacy set bitmap while
                                # reusing one scratch row for marginal bits.
                                raw_set_bitmap = gain_scratch.copy()
                                np.bitwise_not(covered, out=gain_scratch)
                                np.bitwise_and(raw_set_bitmap, gain_scratch, out=gain_scratch)
                                marginal[cs_i] = _hit_count(gain_scratch)
                                gain_scratch[:] = raw_set_bitmap
                                np.bitwise_or(covered, gain_scratch, out=covered)
                            else:
                                marginal[cs_i] = 0
                        else:
                            gain = len(hits - covered)
                            marginal[cs_i] = gain
                            covered |= hits

                    # Novelty bonus now checks functional-signature membership (_sig_is_covered)
                    # instead of an exact string match against known_rules. A syntactically
                    # different chain that is functionally identical (on BUILTIN_PROBES) to an
                    # already-known rule no longer gets rewarded as if it were novel.
                    #
                    # Parsimony pressure: divide by (1 + alpha*(depth-2)) so that among
                    # two chains covering the same words, the shorter (cheaper, more
                    # general) one wins ties instead of the GA drifting toward
                    # needlessly long chains that cover nothing extra.
                    def _base_fit(ind):
                        cs_i = ' '.join(ind)
                        gain = marginal.get(cs_i, 0)
                        novelty = 1 if self._sig_is_covered(cs_i) else 2
                        depth_penalty = 1.0 + self.parsimony_alpha * max(0, len(ind)-2)
                        return (gain * novelty) / depth_penalty

                    # _base_fit(ind) is computed once per individual here and
                    # reused below for shared_fitness — it used to be computed
                    # a second time per individual in a separate generator
                    # expression, doubling the fitness-evaluation cost of
                    # every generation for no reason (the raw base fitness is
                    # identical both times; only the sharing denominator
                    # differs).
                    base_fits = [_base_fit(ind) for ind in pop]
                    fitness = sorted(
                        zip((tuple(ind) for ind in pop), base_fits),
                        key=lambda x: -x[1])
                    best = fitness[0][1] if fitness else 0
                    phase_wall["marginal-and-fitness"] += time.perf_counter() - phase_started

                    # Fitness sharing: elites (used below for next_pop and reporting)
                    # are still picked from the raw `fitness` above, so the single
                    # best-found chain each generation is never discarded for being
                    # "too similar" to something else. Sharing only reshapes the
                    # odds during tournament selection of *parents*, spreading
                    # reproductive opportunity away from crowded structural niches.
                    phase_started = time.perf_counter()
                    share_denoms = self._sharing_denoms(pop)
                    shared_fitness = sorted(
                        [(tuple(ind), fitness_val / share_denoms[i])
                         for i, (ind, fitness_val) in enumerate(
                             zip(pop, base_fits))],
                        key=lambda x: -x[1])
                    phase_wall["fitness-sharing"] += time.perf_counter() - phase_started
                    total_combos += len(pop) * len(self.active_words)
                    elapsed = time.time()-t0
                    spd = _fmt_speed(total_combos / elapsed if elapsed>0 else 0)
                    if best>best_ever: best_ever=best; stagnation=0
                    else: stagnation+=1
                    # ``hits`` is the aggregate per-chain hit count across the
                    # unique GA candidates seen so far. It intentionally mirrors
                    # Stage 1/2's sum of rule hits, so overlapping chains count
                    # separately rather than pretending to be distinct words.
                    with progress_lock:
                        progress_state["rules"] = len(all_new)
                        progress_state["hits"] = all_new_hits_total
                        progress_state["spd"] = spd
                    phase_started = time.perf_counter()
                    if stagnation>=5:
                        stagnation=0
                        n_ref = max(1, int(self.pop_size*0.3))
                        refresh = []
                        refresh_set = {fitness[0][0]} if fitness else set()
                        rt=0
                        while len(refresh)<n_ref and rt<n_ref*20:
                            rt+=1
                            ind = tuple(self._get_prefetched(refresh_set))
                            if ind not in refresh_set:
                                refresh.append(list(ind)); refresh_set.add(ind)
                        keep = [list(ind) for ind,_ in fitness[:self.pop_size-n_ref]]
                        pop = keep+refresh
                        pbar.update(1)
                        _render_ga_postfix(refresh=False)
                        phase_wall["breeding"] += time.perf_counter() - phase_started
                        continue
                    elites = [list(ind) for ind,_ in fitness[:n_elite]]
                    next_pop = elites[:]
                    next_set = {tuple(e) for e in elites}
                    breed_attempts=0
                    while len(next_pop)<self.pop_size and breed_attempts<(self.pop_size-len(next_pop))*8:
                        breed_attempts+=1
                        p1 = self._tournament_select(shared_fitness)
                        p2 = self._tournament_select(shared_fitness)
                        c1,c2 = self._crossover(p1,p2)
                        c1 = self._mutate_adaptive(c1)
                        c2 = self._mutate_adaptive(c2)
                        for c in (c1,c2):
                            if len(next_pop)>=self.pop_size: break
                            key = tuple(c)
                            if key in next_set: continue
                            if self._sig_is_covered(' '.join(c)):
                                c = self._get_prefetched(next_set)
                                key = tuple(c)
                                if key in next_set: continue
                            next_pop.append(c); next_set.add(key)
                    fill_attempts=0
                    while len(next_pop)<self.pop_size and fill_attempts<self.pop_size*4:
                        fill_attempts+=1
                        ind = tuple(self._get_prefetched(next_set))
                        if ind not in next_set:
                            next_pop.append(list(ind)); next_set.add(ind)
                    pop = next_pop[:self.pop_size]
                    phase_wall["breeding"] += time.perf_counter() - phase_started
                    pbar.update(1)
                    _render_ga_postfix(refresh=False)
        finally:
            try:
                budget_stop.set()
                budget_thread.join(timeout=2.0)
            except Exception:
                pass
            self._stop_prefetch()

        # Correct sampled hit estimates against the full wordlist.  Do this
        # in small candidate batches: keeping a bitmap for every chain ever
        # seen (potentially thousands) at once can itself exceed RAM on a
        # multi-million-word target list.
        if do_subsample and all_new and not _kb.quit_requested:
            verify_chains = list(all_new.keys())
            # Count-only verification has no per-hit output buffer anymore,
            # so a somewhat wider candidate batch amortizes per-launch setup
            # without creating the old hit-record memory spike. Keep it bounded
            # and configurable for devices with unusual memory/driver limits.
            try:
                configured_verify_batch = int(os.environ.get("RULEOPS_GA_VERIFY_BATCH_SIZE", "128"))
            except (TypeError, ValueError):
                configured_verify_batch = 128
            verify_batch_size = max(16, min(256, configured_verify_batch))
            n_verify_batches = (len(verify_chains) + verify_batch_size - 1) // verify_batch_size
            log_info(
                f"[S3]    Exact verification: {len(verify_chains):,} candidate chain(s) "
                f"against {base_word_count:,} words in {n_verify_batches:,} bounded batch(es)..."
            )
            self.active_words = self.base_words
            engines = self.gpu_engine.engines if isinstance(self.gpu_engine, MultiGPUEngine) else [self.gpu_engine]
            engines = [e for e in engines if not getattr(e, 'disabled', False)]
            exact_counts = Counter()
            verify_hits_total = 0
            if engines:
                for eng in engines:
                    self._ensure_base_words_cached(eng)
                verify_started = time.time()
                try:
                    with tqdm(total=len(verify_chains), desc=green("  S3 VERIFY "), unit="chain",
                              ncols=ncols, leave=False,
                              bar_format=STANDARD_PROGRESS_BAR_FORMAT) as verify_bar:
                        for offset in range(0, len(verify_chains), verify_batch_size):
                            if _kb.poll():
                                break
                            batch = verify_chains[offset:offset + verify_batch_size]
                            if len(engines) == 1:
                                batch_counts = self._eval_counts_on_engine(engines[0], batch)
                            else:
                                slices = self.gpu_engine.weighted_split(batch, kind='ga', engines=engines)
                                batch_counts = {}
                                def _verify_slice(eng, sl):
                                    return self._eval_counts_on_engine(eng, sl)
                                with concurrent.futures.ThreadPoolExecutor(max_workers=len(engines)) as pool:
                                    futs = [pool.submit(_verify_slice, eng, sl)
                                            for eng, sl in zip(engines, slices) if sl]
                                    for f in futs:
                                        try:
                                            batch_counts.update(f.result())
                                        except Exception as exc:
                                            log_warn(f"[S3]    Verify worker error: {exc}")
                            for chain, count in batch_counts.items():
                                if count:
                                    exact_counts[chain] = int(count)
                                    verify_hits_total += int(count)
                            verify_bar.update(len(batch))
                            verify_elapsed = max(0.001, time.time() - verify_started)
                            verify_bar.set_postfix({
                                "rules": cyan(f"{len(exact_counts):,}"),
                                "hits": cyan(f"{verify_hits_total:,}"),
                                "spd": green(_fmt_speed(verify_bar.n / verify_elapsed, "chains")),
                            }, refresh=False)
                finally:
                    # The full BASE copy is useful only during this correction
                    # pass. Release it before CELF/other stages need the VRAM.
                    for eng in engines:
                        try:
                            if isinstance(eng, ProcessEngineProxy):
                                eng.release_ga_verify_base_buffers()
                            else:
                                eng._release_ga_verify_base_buffers()
                        except Exception as exc:
                            log_warn(f"[S3]    Could not release GA verify BASE buffer: {exc}")
            all_new = exact_counts
            all_new_hits_total = verify_hits_total

        elapsed = time.time()-start
        if profile_run:
            log_info(
                "[S3 PROFILE] phase wall totals: "
                + ", ".join(f"{name}={seconds:.2f}s" for name, seconds in phase_wall.items())
                + f"; measured-evolution-wall={elapsed:.2f}s"
            )
        log_info(f"[S3]    Evolution complete — {bold(green(str(len(all_new))))} unique chains passed bloom filter  ({bold(cyan(f'{all_new_hits_total:,}'))} aggregate hits; {bold(cyan(str(len(self._sig_to_best))))} distinct functional signatures)  ({elapsed:.1f}s, {last_gen+1} generation(s))")
        if self.delete_ops_pruned:
            log_info(f"[S3]    Deletion operations removed by GA chain budget: {self.delete_ops_pruned:,}")
        return all_new
