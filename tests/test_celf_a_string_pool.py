from __future__ import annotations

from pathlib import Path

from collections import Counter

import pytest

from rulest.chain_pool import (
    build_chain_sequence_indices,
    collect_atomic_rule_tokens,
    merge_bloom_positive_a_string_hits,
)
from rulest.gpu_engine import GPUEngine
from rulest.a_string_family import select_a_string_chain_atoms


def test_stage2_and_celf_chain_pool_include_a_strings_by_default():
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
    assert any(a_rule in bucket for bucket in seen['prepared']['all_buckets'])


def test_stage2_preserves_composite_atoms_with_nonterminal_a():
    a_then_x = 'A2"xy" x01'
    x_then_a = 'x01 A2"xy"'  # the alternate ordering of a_then_x
    safe_terminal_a = 'u A2"xy"'
    eng = GPUEngine.__new__(GPUEngine)
    prepared = eng._build_chain_generation_data(
        [a_then_x, safe_terminal_a, 'u'], [],
    )
    # Composite A-string atoms are retained in their supplied order.
    assert any(a_then_x in bucket for bucket in prepared['all_buckets'])
    assert not any(x_then_a in bucket for bucket in prepared['all_buckets'])
    assert any(safe_terminal_a in bucket for bucket in prepared['all_buckets'])


def test_stage2_generated_chain_can_place_a_string_before_ordinary_operator(monkeypatch):
    a_rule = 'A2"xy"'
    engine = GPUEngine.__new__(GPUEngine)

    # Force the dedicated non-terminal A sampling path and pick its only
    # available A atom followed by the only ordinary atom.
    draws = iter([0, 0, 0])
    monkeypatch.setattr('rulest.gpu_engine.random.random', lambda: 0.0)
    monkeypatch.setattr('rulest.gpu_engine.random.randrange', lambda _n: next(draws))

    chains = engine._gen_random_chains(
        2, 1, [a_rule, 'u'], [], set(), set(),
    )
    assert chains == {f'{a_rule} u'}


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


def test_celf_preflight_rejects_over_31_byte_ops_but_keeps_utf8_a_strings():
    from rulest.selection import _celf_candidate_is_eligible

    assert _celf_candidate_is_eligible('A0"😀" u')
    oversized = 'A0"' + ('x' * 31) + '" u'
    assert not _celf_candidate_is_eligible(oversized)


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




def test_stage2_generation_caches_exact_atomic_universe_from_valid_sources(monkeypatch):
    a_rule = 'A2"xy"'
    composite = 'c$1'
    chain = f'{composite} {a_rule}'
    eng = GPUEngine.__new__(GPUEngine)
    eng.params = {'CHAIN_GEN_LIMIT_2': 1}

    def fake_gen(depth, budget, valid, hot, existing, _unused, **kwargs):
        return {chain}

    eng._gen_random_chains = fake_gen
    monkeypatch.setattr('rulest.gpu_engine._kb.poll', lambda: False)

    generated = eng.generate_informed_chains(
        [a_rule, composite, 'u'], Counter({a_rule: 4}), 2,
        seed_chains=[chain],
    )

    assert chain in generated
    # The compact pool must split composite rules and retain A atoms exactly
    # as prepare_rule_pool(chain_set) would, without rescanning generated chains.
    assert eng._last_generated_atomic_rules == collect_atomic_rule_tokens(
        [a_rule, composite, 'u'],
    )


def test_prepare_atomic_rule_pool_matches_chain_derived_pool():
    eng = GPUEngine({})
    chains = ['A2"hello world" u', 'c$1 ^x', 'u']
    expected = collect_atomic_rule_tokens(chains)

    eng.prepare_atomic_rule_pool(expected)

    assert eng.gpu_rules == expected
    assert eng.rule_index == {rule: index for index, rule in enumerate(expected)}
