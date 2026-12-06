from __future__ import annotations

from pathlib import Path

from collections import Counter

import pytest

from rulest.chain_pool import (
    build_chain_sequence_indices,
    collect_atomic_rule_tokens,
    merge_bloom_positive_a_string_hits,
    rank_ga_hot_rules_without_a_strings,
)
from rulest.genetic import GeneticRuleEvolver
from rulest.gpu_engine import GPUEngine
from rulest.a_string_family import select_a_string_chain_atoms


def test_stage2_ga_and_celf_chain_pool_include_a_strings_by_default():
    a_rule = r'A2/\x78\x79/'
    chain = f'{a_rule} l'

    shared_pool = collect_atomic_rule_tokens([chain])
    ordinary_only = collect_atomic_rule_tokens([chain], include_a_strings=False)

    assert shared_pool == [a_rule, 'l']
    assert ordinary_only == ['l']


def test_chain_sequence_builder_indexes_a_string_atoms_as_real_operations():
    a_rule = r'A2/\x78\x79/'
    chains = [a_rule, f'{a_rule} u']
    rule_index = {token: index for index, token in enumerate(
        collect_atomic_rule_tokens(chains, include_a_strings=True)
    )}

    indices, depths, truncated = build_chain_sequence_indices(
        chains, rule_index, 4, strict=True,
    )

    assert depths == [1, 2]
    assert truncated == 0
    assert indices[0] == rule_index[a_rule]
    assert indices[4] == rule_index[a_rule]
    assert indices[5] == rule_index['u']
    assert indices[1:4] == [-1, -1, -1]
    assert indices[6:8] == [-1, -1]


def test_strict_sequence_builder_rejects_missing_atomic_tokens():
    with pytest.raises(ValueError, match='missing from the atomic rule pool'):
        build_chain_sequence_indices(
            ['A2"xy"'], {}, 4,
        )


def test_celf_candidate_setup_includes_a_strings_and_uses_strict_indices():
    root = Path(__file__).resolve().parents[1]
    source = (root / 'rulest' / 'gpu_engine.py').read_text(encoding='utf-8')

    celf_setup = source[
        source.index('    def celf_prepare_candidate_pool('):
        source.index('    def ', source.index('    def celf_prepare_candidate_pool(') + 8)
    ]
    assert 'prepare_rule_pool(chains, include_a_strings=True)' in celf_setup
    assert '_compute_chain_seqs(chains, strict=True)' in celf_setup

    exact_verify = source[
        source.index('    def verify_pairs_exact('):
        source.index('    def ', source.index('    def verify_pairs_exact(') + 8)
    ]
    assert '_compute_chain_seqs(selected_chains, strict=True)' in exact_verify


def test_only_positive_a_string_hits_are_promoted_into_later_stage_pools():
    a_hit = 'A2"xy"'
    a_miss = 'A3"zz"'
    ordinary = 'u'
    single = Counter({ordinary: 7})

    promoted = merge_bloom_positive_a_string_hits(
        [ordinary], single, {a_hit: 3, a_miss: 0, 'l': 9},
    )

    assert promoted == [ordinary, a_hit]
    assert single == Counter({ordinary: 7, a_hit: 3})


def test_stage2_chain_generator_accepts_and_prioritizes_a_string_atoms(monkeypatch):
    a_rule = 'A2"xy"'
    chain = f'u {a_rule}'
    eng = GPUEngine.__new__(GPUEngine)
    eng.params = {'CHAIN_GEN_LIMIT_2': 1}
    seen = {}

    def fake_gen(depth, budget, valid, hot, existing, _unused, **kwargs):
        seen['valid'] = list(valid)
        seen['hot'] = list(hot)
        seen['existing'] = set(existing)
        seen['prepared'] = kwargs.get('prepared')
        return {chain}

    eng._gen_random_chains = fake_gen
    monkeypatch.setattr('rulest.gpu_engine._kb.poll', lambda: False)

    generated = eng.generate_informed_chains(
        [a_rule, 'u'], Counter({a_rule: 4}), 2, seed_chains=[chain],
    )

    assert a_rule in seen['valid']
    assert a_rule in seen['hot']
    assert chain in generated
    assert chain in seen['existing']
    assert seen['prepared'] is not None
    assert a_rule in seen['prepared']['cost_by_rule']


def test_stage2_preserves_nonterminal_a_seed_when_normalization_is_disabled(monkeypatch):
    a_rule = 'A2"xy"'
    nonterminal_chain = f'{a_rule} x01 O01'
    normalized_chain = f'x01 O01 {a_rule}'
    eng = GPUEngine.__new__(GPUEngine)
    eng.params = {'CHAIN_GEN_LIMIT_2': 1}
    seen = {}

    def fake_gen(depth, budget, valid, hot, existing, _unused, **kwargs):
        seen['existing'] = set(existing)
        return set()

    eng._gen_random_chains = fake_gen
    monkeypatch.setattr('rulest.gpu_engine._kb.poll', lambda: False)
    eng.generate_informed_chains(
        [a_rule, 'u', 'x01', 'O01'], Counter({a_rule: 4}), 2,
        seed_chains=[nonterminal_chain],
    )

    # Default-off means preserve the original operation order and keep the
    # non-terminal A-containing seed in the Stage-2 candidate pool.
    assert nonterminal_chain in seen['existing']
    assert normalized_chain not in seen['existing']


def test_stage2_preserves_nonterminal_a_pool_atom_when_normalization_is_disabled(monkeypatch):
    a_rule = 'A2"xy"'
    interleaved_atom = f'u {a_rule} x01'
    normalized_atom = f'u x01 {a_rule}'
    eng = GPUEngine.__new__(GPUEngine)
    eng.params = {'CHAIN_GEN_LIMIT_2': 1}
    seen = {}

    def fake_gen(depth, budget, valid, hot, existing, _unused, **kwargs):
        seen['valid'] = list(valid)
        return set()

    eng._gen_random_chains = fake_gen
    monkeypatch.setattr('rulest.gpu_engine._kb.poll', lambda: False)
    eng.generate_informed_chains(
        [interleaved_atom], Counter({interleaved_atom: 4}), 2,
    )

    assert interleaved_atom in seen['valid']
    assert normalized_atom not in seen['valid']


def test_stage2_normalizes_nonterminal_a_seed_when_enabled(monkeypatch):
    a_rule = 'A2"xy"'
    nonterminal_chain = f'{a_rule} x01 O01'
    normalized_chain = f'x01 O01 {a_rule}'
    eng = GPUEngine.__new__(GPUEngine)
    eng.params = {'CHAIN_GEN_LIMIT_2': 1, 'NORMALIZE_A_STRINGS': True}
    seen = {}

    def fake_gen(depth, budget, valid, hot, existing, _unused, **kwargs):
        seen['existing'] = set(existing)
        return set()

    eng._gen_random_chains = fake_gen
    monkeypatch.setattr('rulest.gpu_engine._kb.poll', lambda: False)
    eng.generate_informed_chains(
        [a_rule, 'u', 'x01', 'O01'], Counter({a_rule: 4}), 2,
        seed_chains=[nonterminal_chain],
    )

    assert normalized_chain in seen['existing']
    assert nonterminal_chain not in seen['existing']


class _FakeGAEngine:
    def __init__(self):
        self.prepared = []

    def prepare_rule_pool(self, chains):
        self.prepared.append(list(chains))
        return True

    def evaluate_chains_for_ga(self, chains, **kwargs):
        if kwargs.get('return_counts'):
            return {chain: 2 for chain in chains}
        return {chain: {1} for chain in chains}


def test_ga_prepares_a_string_tokens_for_each_population_slice():
    a_rule = 'A2"xy"'
    chain = f'{a_rule} u'
    evolver = GeneticRuleEvolver.__new__(GeneticRuleEvolver)
    evolver._gpu_profile = None
    engine = _FakeGAEngine()
    hit_words = {chain: set()}

    evolver._eval_on_engine(engine, [chain], hit_words)
    counts = evolver._eval_counts_on_engine(engine, [chain])

    assert engine.prepared == [[chain], [chain]]
    assert hit_words[chain] == {1}
    assert counts == {chain: 2}


def test_stage2_and_ga_preserve_composite_atoms_with_nonterminal_a_by_default():
    a_then_x = 'A2"xy" x01'
    x_then_a = 'x01 A2"xy"'  # the normalized form of a_then_x
    safe_terminal_a = 'u A2"xy"'
    eng = GPUEngine.__new__(GPUEngine)
    prepared = eng._build_chain_generation_data(
        [a_then_x, safe_terminal_a, 'u'], [],
    )
    # Normalization is off by default, so the composite atom is retained as-is.
    assert a_then_x in prepared['cost_by_rule']
    assert x_then_a not in prepared['cost_by_rule']
    assert safe_terminal_a in prepared['cost_by_rule']

    evolver = GeneticRuleEvolver(
        gpu_engine=None, base_words=[],
        rule_pool=[a_then_x, safe_terminal_a, 'u'], max_depth=4,
    )
    assert a_then_x in evolver.rule_pool
    assert x_then_a not in evolver.rule_pool
    assert safe_terminal_a in evolver.rule_pool


def test_stage2_generated_chain_places_a_string_before_ordinary_operator_when_normalization_off(monkeypatch):
    a_rule = 'A2"xy"'
    engine = GPUEngine.__new__(GPUEngine)
    engine.params = {'NORMALIZE_A_STRINGS': False}

    # Force the dedicated non-terminal A sampling path and pick its only
    # available A atom followed by the only ordinary atom.
    draws = iter([0, 0, 0])
    monkeypatch.setattr('rulest.gpu_engine.random.random', lambda: 0.0)
    monkeypatch.setattr('rulest.gpu_engine.random.randrange', lambda _n: next(draws))

    chains = engine._gen_random_chains(
        2, 1, [a_rule, 'u'], [], set(), set(),
    )
    assert chains == {f'{a_rule} u'}


def test_stage2_generated_chain_keeps_a_string_terminal_when_normalization_on(monkeypatch):
    a_rule = 'A2"xy"'
    engine = GPUEngine.__new__(GPUEngine)
    engine.params = {'NORMALIZE_A_STRINGS': True}

    draws = iter([0, 0])
    monkeypatch.setattr('rulest.gpu_engine.random.random', lambda: 0.0)
    monkeypatch.setattr('rulest.gpu_engine.random.randrange', lambda _n: next(draws))

    chains = engine._gen_random_chains(
        2, 1, [a_rule, 'u'], [], set(), set(),
    )
    assert chains == {f'u {a_rule}'}


def test_stage2_and_ga_normalize_composite_atoms_with_nonterminal_a_when_enabled():
    a_then_x = 'A2"xy" x01'
    x_then_a = 'x01 A2"xy"'
    eng = GPUEngine.__new__(GPUEngine)
    eng.params = {'NORMALIZE_A_STRINGS': True}
    prepared = eng._build_chain_generation_data(
        [a_then_x, 'u'], [], normalize_a_strings=True,
    )
    assert a_then_x not in prepared['cost_by_rule']
    assert x_then_a in prepared['cost_by_rule']

    evolver = GeneticRuleEvolver(
        gpu_engine=None, base_words=[], rule_pool=[a_then_x, 'u'], max_depth=4,
        normalize_a_strings=True,
    )
    assert a_then_x not in evolver.rule_pool
    assert x_then_a in evolver.rule_pool


def test_ga_clamp_preserves_nonterminal_a_by_default_and_normalizes_when_enabled():
    a_rule = 'A2"xy"'
    original = [a_rule, 'u']
    normalized = ['u', a_rule]

    preserve = GeneticRuleEvolver(
        gpu_engine=None, base_words=[], rule_pool=[a_rule, 'u'], max_depth=4,
    )
    normalize = GeneticRuleEvolver(
        gpu_engine=None, base_words=[], rule_pool=[a_rule, 'u'], max_depth=4,
        normalize_a_strings=True,
    )

    assert preserve._clamp(original) == original
    assert normalize._clamp(original) == normalized


def test_ga_random_chain_can_place_a_string_before_ordinary_atom_by_default(monkeypatch):
    a_rule = 'A2"xy"'
    evolver = GeneticRuleEvolver(
        gpu_engine=None, base_words=[], rule_pool=[a_rule, 'u'], max_depth=2,
    )
    # A-string payloads cost two byte-operations here, so their cost bucket
    # follows the one-operation ordinary atom in the weighted picker.
    draws = iter([1, 0])
    monkeypatch.setattr('rulest.genetic.random.randrange', lambda _n: next(draws))

    assert evolver._random_chain(2) == [a_rule, 'u']


def test_ga_hot_seed_list_excludes_a_strings_but_keeps_them_in_the_full_pool():
    a_high = 'A2"one"'
    a_low = 'A3"two"'
    ordinary = Counter({'u': 8, 'l': 5, 'c': 3})
    single_hits = Counter({a_high: 100, a_low: 90, **ordinary})

    hot = rank_ga_hot_rules_without_a_strings(single_hits)

    assert hot == ['u', 'l', 'c']
    evolver = GeneticRuleEvolver(
        gpu_engine=None, base_words=[], rule_pool=[a_high, a_low, 'u', 'l'],
        max_depth=3, seed_hits=Counter({f'{a_high} u': 50, 'u l': 10}),
    )
    assert a_high in evolver.rule_pool
    assert a_low in evolver.rule_pool
    assert evolver.seed_chains_sorted == ['u l']


def test_ga_initial_population_excludes_a_strings_even_when_they_are_in_the_evolution_pool():
    a_high = 'A2"one"'
    a_low = 'A3"two"'
    evolver = GeneticRuleEvolver(
        gpu_engine=None, base_words=[], rule_pool=[a_high, a_low, 'u', 'l', 'c'], max_depth=3,
        pop_size=30, seed_hits=Counter({f'{a_high} u': 50, 'u l': 10}),
    )
    population = evolver.initial_population([a_high, a_low, 'u', 'l', 'c'])

    assert len(population) == 30
    assert a_high in evolver.rule_pool and a_low in evolver.rule_pool
    assert a_high not in evolver.initial_rule_pool and a_low not in evolver.initial_rule_pool
    assert all(not any(token.startswith('A') for token in individual) for individual in population)


def test_ga_mutation_can_still_select_a_string_atoms_after_initial_seeding(monkeypatch):
    a_rule = 'A2"one"'
    evolver = GeneticRuleEvolver(
        gpu_engine=None, base_words=[], rule_pool=[a_rule, 'u', 'l'], max_depth=3,
    )
    monkeypatch.setattr('rulest.genetic.random.choices', lambda *_a, **_k: ['replace'])
    monkeypatch.setattr('rulest.genetic.random.randrange', lambda _n: 0)
    monkeypatch.setattr(
        'rulest.genetic.random.choice',
        lambda source: a_rule if source is evolver.rule_pool else source[0],
    )

    mutated = evolver._mutate(['u', 'l'])
    assert mutated[0] == a_rule



def test_stage2_random_chain_generation_respects_total_hashcat_operation_budget(monkeypatch):
    from utilities.hashcat_rule_validation import hashcat_rule_operation_count

    long_a = 'A0"abcdefghijklmnopqrstuvwx"'  # 24 byte-operations
    eng = GPUEngine.__new__(GPUEngine)
    eng.params = {}  # Default-off: the A atom may be sampled at any position.
    monkeypatch.setattr('rulest.gpu_engine._kb.poll', lambda: False)
    generated = eng._gen_random_chains(
        3, 64, [long_a, 'u', 'l'], [long_a], set(), set(),
    )
    assert generated
    assert all(hashcat_rule_operation_count(chain) is not None for chain in generated)
    assert all(hashcat_rule_operation_count(chain) <= 31 for chain in generated)
    a_chains = [chain for chain in generated if 'A' in chain]
    assert a_chains
    assert any(any(token.startswith('A') for token in chain.split()[:-1]) for chain in a_chains)


def test_stage2_and_ga_keep_a_terminal_chain_when_payload_uses_most_of_budget(monkeypatch):
    from utilities.hashcat_rule_validation import hashcat_rule_operation_count

    # 29 inserted bytes leave room for only two ordinary one-operation atoms.
    large_a = 'A0"' + ('p' * 29) + '"'
    eng = GPUEngine.__new__(GPUEngine)
    eng.params = {'NORMALIZE_A_STRINGS': True}
    monkeypatch.setattr('rulest.gpu_engine._kb.poll', lambda: False)
    generated = eng._gen_random_chains(
        8, 24, [large_a, 'u', 'l'], [], set(), set(),
    )
    a_chains = [chain.split() for chain in generated if 'A' in chain]
    assert a_chains
    assert all(parts[-1] == large_a for parts in a_chains)
    assert all(len(parts) <= 3 for parts in a_chains)
    assert all(hashcat_rule_operation_count(' '.join(parts)) <= 31 for parts in a_chains)

    evolver = GeneticRuleEvolver(
        gpu_engine=None, base_words=[], rule_pool=[large_a, 'u', 'l'], max_depth=8,
        normalize_a_strings=True,
    )
    for _ in range(40):
        chain = evolver._random_chain(8)
        if large_a in chain:
            assert chain[-1] == large_a
            assert len(chain) <= 3
            assert hashcat_rule_operation_count(' '.join(chain)) <= 31


def test_ga_random_mutation_pool_keeps_a_strings_but_never_exceeds_31_operations():
    from utilities.hashcat_rule_validation import hashcat_rule_operation_count, validate_rule_for_gpu

    a_rule = 'A0"longpayload"'
    evolver = GeneticRuleEvolver(
        _FakeGAEngine(), ['base'], [a_rule, 'u', 'l'], 4,
        pop_size=12,
    )
    samples = [evolver._random_chain(3) for _ in range(80)]
    assert any(any(token.startswith('A') for token in chain) for chain in samples)
    assert all(1 <= len(chain) <= 4 for chain in samples)
    assert any(
        any(token.startswith('A') for token in chain[:-1])
        for chain in samples if any(token.startswith('A') for token in chain)
    )
    assert all(hashcat_rule_operation_count(' '.join(chain)) <= 31 for chain in samples)
    assert all(validate_rule_for_gpu(' '.join(chain)) for chain in samples)



def test_celf_preflight_rejects_over_31_byte_ops_but_keeps_utf8_a_strings():
    from rulest.selection import _celf_candidate_is_eligible

    assert _celf_candidate_is_eligible('A0"😀" u')
    oversized = 'A0"' + ('x' * 31) + '" u'
    assert not _celf_candidate_is_eligible(oversized)


def test_ga_clamp_normalizes_a_string_to_the_end_without_discarding_operations():
    from rulest.genetic import GeneticRuleEvolver

    a_rule = 'A0"payload"'
    evolver = GeneticRuleEvolver(
        gpu_engine=None, base_words=[], rule_pool=[a_rule, 'u', 'x01'], max_depth=5,
        normalize_a_strings=True,
    )

    # Move A behind x01 and O01 instead of discarding them: ordinary
    # operations keep their relative order (u, x01, O01), A moves after them.
    clamped = evolver._clamp(['u', a_rule, 'x01', 'O01'])
    assert clamped[-1] == a_rule
    assert clamped == ['u', 'x01', 'O01', a_rule]


def test_ga_mutation_and_crossover_normalize_rather_than_truncate_after_a_string(monkeypatch):
    from rulest.genetic import GeneticRuleEvolver

    a_rule = 'A0"payload"'
    evolver = GeneticRuleEvolver(
        gpu_engine=None, base_words=[], rule_pool=[a_rule, 'u', 'x01', 'O01'], max_depth=5,
        crossover_p=1.0, normalize_a_strings=True,
    )

    # Force A replacement into an interior position: the ordinary operations
    # on both sides of it are kept, and A is normalized to the end.
    monkeypatch.setattr('rulest.genetic.random.choices', lambda *_a, **_k: ['replace'])
    monkeypatch.setattr('rulest.genetic.random.randrange', lambda _n: 1)
    monkeypatch.setattr('rulest.genetic.random.choice', lambda _pool: a_rule)
    mutated = evolver._mutate(['u', 'x01', 'O01'])
    assert mutated[-1] == a_rule
    assert mutated == ['u', 'O01', a_rule]
    assert not any(token.startswith('A') for token in mutated[:-1])

    randint_values = iter([2, 1])
    monkeypatch.setattr('rulest.genetic.random.random', lambda: 0.0)
    monkeypatch.setattr('rulest.genetic.random.randint', lambda _a, _b: next(randint_values))
    monkeypatch.setattr('rulest.genetic.random.randrange', lambda _n: 0)
    crossed, _sibling = evolver._crossover(['u', a_rule, 'x01'], ['l', 'O01', 'c'])
    # p1[:2] + p2[1:] = ['u', a_rule, 'O01', 'c']; normalized keeps the
    # ordinary operations' order (u, O01, c) and moves A to the end.
    assert crossed == ['u', 'O01', 'c', a_rule]
    assert crossed[-1] == a_rule


def test_a_string_chain_pool_sample_spans_payloads_and_positions():
    from utilities.hashcat_rule_ops import parse_hashcat_string_insert
    from utilities.hashcat_rule_validation import validate_rule_for_gpu

    payloads = [b"alpha", b"beta", "😎".encode("utf-8"), b"password"]
    selected = select_a_string_chain_atoms(payloads, max_rules=16)

    assert len(selected) == 16
    assert len(set(selected)) == 16
    parsed = [parse_hashcat_string_insert(rule) for rule in selected]
    assert len({payload for _position, payload in parsed}) > 1
    assert len({position for position, _payload in parsed}) > 1
    assert all(validate_rule_for_gpu(rule) for rule in selected)


def test_a_string_chain_pool_sample_respects_small_limits():
    payloads = [b"abc", b"xyz"]
    assert select_a_string_chain_atoms(payloads, max_rules=0) == []
    assert len(select_a_string_chain_atoms(payloads, max_rules=3)) == 3
