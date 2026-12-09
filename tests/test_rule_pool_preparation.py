"""
Regression tests for GPUEngine and MultiGPUEngine rule-pool preparation.

Bug recap: gpu_engine.verify_pairs_exact() intentionally narrows
gpu_rules/rule_index down to just the atomic tokens of whatever chains it
was last called with (see its docstring in gpu_engine.py). The batch loop
in evaluate_full_coverage() calls verify_pairs_exact() once per batch,
*after* evaluate_population() for that same batch. On the next batch,
evaluate_population() -> _compute_chain_seqs() looks tokens up in
rule_index.get(r, -1); any token that wasn't part of the *previous*
batch's narrowed set silently resolves to -1. The GPU chain kernel still
appends that token's separator space to the found-string buffer before
noticing the -1 and bailing out, so it reports a truncated, space-padded
chain string (e.g. "^t ") that no longer matches the original chain
string used as a chain-pool dictionary key — raising
KeyError('^t ') deep inside a multi-hour GPU run.

The fix is GPUEngine.prepare_rule_pool()/MultiGPUEngine.prepare_rule_pool(),
called once per batch in selection.py right before evaluate_population().
These current engine-facing checks do not require a real GPU.
"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from rulest.gpu_engine import GPUEngine
from rulest.multi_gpu import MultiGPUEngine
from rulest import selection


class TestGPUEnginePrepareRulePool:
    def test_rebuilds_rule_index_from_chain_tokens(self):
        eng = GPUEngine({})
        eng.prepare_rule_pool(["^t X", "l"])
        assert set(eng.rule_index.keys()) == {"^t", "X", "l"}
        assert set(eng.gpu_rules) == {"^t", "X", "l"}

    def test_second_call_replaces_not_merges(self):
        """This is the exact shape of the bug: a later, narrower call must
        not leave stale tokens from an earlier call lying around, and must
        not silently keep only their intersection either — it fully
        replaces the index to match the chains it's given right now."""
        eng = GPUEngine({})
        eng.prepare_rule_pool(["^t X", "l"])
        eng.prepare_rule_pool(["u c"])
        assert set(eng.rule_index.keys()) == {"u", "c"}
        assert "^t" not in eng.rule_index
        assert "X" not in eng.rule_index
        assert "l" not in eng.rule_index

    def test_prepare_rule_pool_indexes_a_string_atoms_as_single_tokens(self):
        eng = GPUEngine({'MAX_CHAIN_DEPTH': 4})
        a_rule = 'A2"hello world"'
        chain = f'{a_rule} u'

        eng.prepare_rule_pool([chain])
        seqs, depths = eng._compute_chain_seqs([chain])

        assert set(eng.rule_index) == {a_rule, 'u'}
        assert depths == [2]
        assert seqs[0] == eng.rule_index[a_rule]
        assert seqs[1] == eng.rule_index['u']

    def test_rule_index_values_are_dense_indices(self):
        eng = GPUEngine({})
        eng.prepare_rule_pool(["b a"])
        # atomic tokens are sorted, so indices are deterministic
        assert eng.rule_index == {"a": 0, "b": 1}
        assert eng.gpu_rules == ["a", "b"]

    def test_covers_every_token_across_a_full_batch(self):
        """The actual failure mode: evaluate_full_coverage() must hand the
        WHOLE batch's chains to prepare_rule_pool(), not just the ones with
        bloom hits, so evaluate_population()'s _compute_chain_seqs() never
        sees a -1 for any token appearing anywhere in the batch."""
        eng = GPUEngine({})
        chunk = ["^t", "^t X", "l u c", "3 2 s"]
        eng.prepare_rule_pool(chunk)
        expected_tokens = {tok for c in chunk for tok in c.split()}
        assert set(eng.rule_index.keys()) == expected_tokens
        for c in chunk:
            for tok in c.split():
                assert eng.rule_index[tok] >= 0


class FakeRulePoolEngine:
    def __init__(self, idx):
        self.idx = idx
        self.device = SimpleNamespace(name=f"GPU-{idx}")
        self.disabled = False
        self.rule_index = {}
        self.calls = []

    def prepare_rule_pool(self, chains):
        self.calls.append(list(chains))
        self.rule_index = {tok: i for i, tok in
                            enumerate(sorted({t for c in chains for t in c.split()}))}
        return True


class TestMultiGPUEnginePrepareRulePool:
    def test_broadcasts_to_every_active_engine(self):
        m = MultiGPUEngine({})
        m.engines = [FakeRulePoolEngine(0), FakeRulePoolEngine(1), FakeRulePoolEngine(2)]
        chunk = ["^t X", "l u"]

        ok = m.prepare_rule_pool(chunk)

        assert ok is True
        for eng in m.engines:
            assert eng.calls == [chunk]
            assert set(eng.rule_index.keys()) == {"^t", "X", "l", "u"}

    def test_skips_disabled_engines(self):
        m = MultiGPUEngine({})
        dead = FakeRulePoolEngine(0)
        dead.disabled = True
        alive = FakeRulePoolEngine(1)
        m.engines = [dead, alive]

        m.prepare_rule_pool(["a b"])

        assert dead.calls == []
        assert alive.calls == [["a b"]]

    def test_every_engine_gets_the_full_batch_not_a_shard(self):
        """evaluate_population() may later shard this same batch's chains
        across engines by weighted_split(); prepare_rule_pool() must give
        every engine the FULL batch's token universe up front, since any
        engine could end up evaluating any chain in the batch."""
        m = MultiGPUEngine({})
        m.engines = [FakeRulePoolEngine(0), FakeRulePoolEngine(1)]
        chunk = [f"r{i} s{i}" for i in range(10)]

        m.prepare_rule_pool(chunk)

        full_universe = {tok for c in chunk for tok in c.split()}
        for eng in m.engines:
            assert set(eng.rule_index.keys()) == full_universe




def test_stage_s_compact_pool_includes_custom_seed_file_tokens(monkeypatch):
    """Custom-only seed tokens must be in the first compact pool, not trigger
    a second full scan of the ~million-entry Stage-S chain collection."""
    from collections import Counter

    eng = GPUEngine.__new__(GPUEngine)
    eng.bloom_buf = object()
    eng.program = object()
    eng._gpu_rules = []
    captured = {}

    def capture_pool(pool):
        captured['pool'] = list(pool)
        eng._gpu_rules = list(pool)
        eng.rule_index = {rule: i for i, rule in enumerate(pool)}
        return True

    def fake_scan(base_words, chains, desc, silent, **kwargs):
        captured['chains'] = list(chains)
        return Counter()

    eng.prepare_atomic_rule_pool = capture_pool
    eng.prepare_rule_pool = lambda _chains: (_ for _ in ()).throw(
        AssertionError('custom seed tokens should be included before GPU dispatch')
    )
    eng._run_chains_count_only = fake_scan
    monkeypatch.setattr('rulest.gpu_engine._kb.poll', lambda: False)

    phase1_atoms = ['^0', '$1', 'u']
    custom_seed_chains = ['^X $Y', 'l c']
    sbd = {1: {'^0'}, 2: {'^0 $1', 'u $1', '^X $Y', 'l c'}}
    eng.run_seed_extraction_pass(
        ['base'], sbd, object(), phase1_atoms,
        _silent=True, extra_seed_chains=custom_seed_chains,
    )

    assert set(captured['pool']) == {'^0', '$1', 'u', '^X', '$Y', 'l', 'c'}
    assert set(captured['chains']) == sbd[2]


def test_chain_count_runner_falls_back_to_complete_pool_on_missing_custom_token(monkeypatch):
    import numpy as np
    from collections import Counter

    eng = GPUEngine.__new__(GPUEngine)
    eng.context = object()
    eng.queue = object()
    eng.kernel_chain_count = object()
    eng.params = {'CHAINS_PER_BATCH': 1, 'WORD_SUB_BATCH': 1, 'MAX_CHAIN_DEPTH': 2}
    eng._base_words_precomputed = None
    eng.set_base_words = lambda _words: setattr(
        eng, '_base_words_precomputed',
        (np.zeros(1, dtype=np.uint8), np.array([0], dtype=np.int32), np.array([1], dtype=np.int32)),
    )
    eng._ensure_base_word_device_buffers = lambda: True
    eng._run_chain_count_sweep = lambda batch, _precomputed=None, _profile=None: {batch[0]: 1}

    calls = {'sequences': 0, 'pool': 0}

    def compute(_batch):
        calls['sequences'] += 1
        if calls['sequences'] == 1:
            raise ValueError("GPU candidate sequence contains 1 token missing from the atomic rule pool")
        return [0, -1], [1]

    def rebuild(chains):
        calls['pool'] += 1
        assert list(chains) == ['^0 $1']
        eng.rule_index = {'^0': 0, '$1': 1}
        return True

    eng._compute_chain_seqs = compute
    eng.prepare_rule_pool = rebuild

    result = eng._run_chains_count_only(['base'], ['^0 $1'], _silent=True)

    assert result == Counter({'^0 $1': 1})
    assert calls == {'sequences': 2, 'pool': 1}


def test_stage2_uses_precomputed_atomic_pool_not_candidate_chain_rescan():
    from collections import Counter

    eng = GPUEngine.__new__(GPUEngine)
    eng.bloom_buf = object()
    eng.program = object()
    eng._last_generated_atomic_rules = ['A2"xy"', 'u']
    eng.rule_index = {'old': 0}
    eng._gpu_rules = ['old']
    eng._rules_version = 0
    captured = {}

    eng.generate_informed_chains = lambda *_args, **_kwargs: ['A2"xy" u']
    eng.prepare_atomic_rule_pool = lambda atoms: captured.setdefault('atoms', list(atoms)) or True
    eng.prepare_rule_pool = lambda _chains: (_ for _ in ()).throw(
        AssertionError('large candidate chain pool should not be rescanned')
    )
    eng._run_chains_count_only = lambda *_args, **_kwargs: Counter()

    eng.process_all_words_chain_rules([], [], 2, object(), Counter())

    assert captured['atoms'] == ['A2"xy"', 'u']


def test_stage_s_multigpu_pool_includes_custom_seed_file_tokens(monkeypatch):
    """Every GPU worker receives the same compact pool including custom-only atoms."""
    from collections import Counter
    from types import SimpleNamespace

    class FakeSeedEngine:
        def __init__(self, name):
            self.device = SimpleNamespace(name=name)
            self.disabled = False
            self.queue = None
            self.bloom_buf = object()
            self.program = object()
            self.rule_index = {}
            self.received_pool = None

        def prepare_atomic_rule_pool(self, atoms):
            self.received_pool = list(atoms)
            self.rule_index = {atom: i for i, atom in enumerate(atoms)}
            return True

        def _run_chains_count_only(self, base_words, chains, desc, *args, **kwargs):
            return Counter()

    monkeypatch.setattr('rulest.multi_gpu.time.sleep', lambda _seconds: None)
    m = MultiGPUEngine({})
    gpu = FakeSeedEngine('NVIDIA GeForce RTX')
    igpu = FakeSeedEngine('Intel Graphics')
    m.engines = [gpu, igpu]

    sbd = {2: {'^0 $1', '^X $Y', 'l c'}}
    m.run_seed_extraction_pass(
        ['base'], sbd, object(), ['^0', '$1', 'u'],
        extra_seed_chains=['^X $Y', 'l c'],
    )

    expected = {'^0', '$1', 'u', '^X', '$Y', 'l', 'c'}
    assert set(gpu.received_pool) == expected
    assert set(igpu.received_pool) == expected
