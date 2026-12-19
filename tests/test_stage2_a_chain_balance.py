from collections import Counter
from itertools import count

from rulest.gpu_engine import GPUEngine


def test_stage2_a_atom_sampler_prioritizes_hits_and_keeps_explicit_seed_atoms(monkeypatch):
    a_hot = 'A2"hot"'
    a_mid = 'A2"mid"'
    a_low = 'A2"low"'
    a_seed = 'A2"seed"'
    a_explore = 'A2"explore"'
    ordinary = 'u'
    valid = [a_hot, a_mid, a_low, a_seed, a_explore, ordinary]

    monkeypatch.setattr(
        'rulest.gpu_engine.random.sample',
        lambda population, count: list(population[-count:]) if count else [],
    )
    selected = GPUEngine._select_stage2_a_chain_atoms(
        valid,
        Counter({a_hot: 100, a_mid: 50, a_low: 10, a_explore: 1}),
        [f'{a_seed} {ordinary}'],
        max_atoms=4,
    )

    assert len(selected) == 4
    assert a_seed in selected
    assert a_hot in selected
    assert a_mid in selected
    assert a_explore in selected


def test_a_sampling_limit_does_not_remove_standalone_atoms_from_stage2_pool():
    a_one = 'A2"one"'
    a_two = 'A2"two"'
    ordinary = 'u'
    prepared = GPUEngine._build_chain_generation_data(
        [a_one, a_two, ordinary], [], a_chain_atoms=[a_one],
    )

    assert {rule for bucket in prepared['all_buckets'] for rule in bucket} == {a_one, a_two, ordinary}
    assert prepared['a_string_count'] == 1
    assert prepared['a_string_buckets'] == [[a_one]]


def test_zero_a_chain_fraction_keeps_random_combinations_ordinary_only(monkeypatch):
    a_rule = 'A2"payload"'
    ordinary = ['u', 'l', 'c', 't', 'x01', 'x02', 'x03', 'x04']
    valid = [a_rule, *ordinary]
    engine = GPUEngine.__new__(GPUEngine)
    prepared = GPUEngine._build_chain_generation_data(
        valid, [], a_chain_atoms=[a_rule],
    )

    monkeypatch.setenv('RULEST_STAGE2_A_CHAIN_FRACTION', '0')
    monkeypatch.setattr('rulest.gpu_engine._kb.poll', lambda: False)
    generated = engine._gen_random_chains(
        2, 20, valid, [], set(), set(), prepared=prepared,
    )

    assert len(generated) == 20
    assert all(a_rule not in chain for chain in generated)


def test_stage2_a_chains_round_robin_across_first_middle_and_terminal_slots(monkeypatch):
    a_rules = [f'A1"{char}"' for char in 'abcdefg']
    ordinary = ['u', 'l', 'c', 'r', 'd', 'f', 't']
    valid = [*a_rules, *ordinary]
    engine = GPUEngine.__new__(GPUEngine)
    prepared = GPUEngine._build_chain_generation_data(valid, [], a_chain_atoms=a_rules)

    monkeypatch.setenv('RULEST_STAGE2_A_CHAIN_FRACTION', '1')
    monkeypatch.setattr('rulest.gpu_engine._kb.poll', lambda: False)
    monkeypatch.setattr('rulest.gpu_engine.random.random', lambda: 0.0)
    draws = count()
    monkeypatch.setattr(
        'rulest.gpu_engine.random.randrange',
        lambda stop: next(draws) % stop,
    )

    for depth in (2, 3):
        generated = engine._gen_random_chains(
            depth, 5, valid, [], set(), set(), prepared=prepared,
        )

        assert len(generated) == 5
        observed_positions = {
            index
            for chain in generated
            for index, token in enumerate(chain.split())
            if token.startswith('A')
        }
        assert observed_positions == set(range(depth))
        assert all(
            sum(token.startswith('A') for token in chain.split()) == 1
            for chain in generated
        )


def test_stage2_a_chains_support_two_distinct_a_string_atoms(monkeypatch):
    a_rules = [f'A1"{char}"' for char in 'abcdefgh']
    ordinary = ['u', 'l', 'c', 'r', 'd', 'f']
    valid = [*a_rules, *ordinary]
    engine = GPUEngine.__new__(GPUEngine)
    prepared = GPUEngine._build_chain_generation_data(valid, [], a_chain_atoms=a_rules)

    monkeypatch.setenv('RULEST_STAGE2_A_CHAIN_FRACTION', '1')
    monkeypatch.setenv('RULEST_STAGE2_A_CHAIN_MAX_A_STRINGS', '2')
    monkeypatch.setattr('rulest.gpu_engine._kb.poll', lambda: False)
    monkeypatch.setattr('rulest.gpu_engine.random.random', lambda: 0.0)
    draws = count()
    monkeypatch.setattr(
        'rulest.gpu_engine.random.randrange',
        lambda stop: next(draws) % stop,
    )

    generated = engine._gen_random_chains(
        3, 12, valid, [], set(), set(), prepared=prepared,
    )

    assert len(generated) == 12
    assert all(sum(token.startswith('A') for token in chain.split()) == 2 for chain in generated)
    observed_positions = {
        tuple(index for index, token in enumerate(chain.split()) if token.startswith('A'))
        for chain in generated
    }
    assert observed_positions == {(0, 1), (0, 2), (1, 2)}
    assert all(len({token for token in chain.split() if token.startswith('A')}) == 2 for chain in generated)


def test_stage2_two_a_strings_can_fill_a_depth_two_chain(monkeypatch):
    a_rules = ['A1"a"', 'A1"b"', 'A1"c"']
    engine = GPUEngine.__new__(GPUEngine)
    prepared = GPUEngine._build_chain_generation_data(a_rules, [], a_chain_atoms=a_rules)

    monkeypatch.setenv('RULEST_STAGE2_A_CHAIN_FRACTION', '1')
    monkeypatch.setenv('RULEST_STAGE2_A_CHAIN_MAX_A_STRINGS', '2')
    monkeypatch.setattr('rulest.gpu_engine._kb.poll', lambda: False)
    monkeypatch.setattr('rulest.gpu_engine.random.random', lambda: 0.0)

    generated = engine._gen_random_chains(
        2, 3, a_rules, [], set(), set(), prepared=prepared,
    )

    assert len(generated) == 3
    assert all(sum(token.startswith('A') for token in chain.split()) == 2 for chain in generated)
