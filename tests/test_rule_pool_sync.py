"""Regression tests for GPU rule-pool synchronization.

The active coverage here is intentionally independent of the removed Genetic
Algorithm.  It protects GPUEngine/MultiGPUEngine.prepare_rule_pool(), which is
still used by the remaining GPU chain-evaluation paths.
"""
from types import SimpleNamespace

from rulest.gpu_engine import GPUEngine
from rulest.multi_gpu import MultiGPUEngine


class TestGPUEnginePrepareRulePool:
    def test_rebuilds_rule_index_from_chain_tokens(self):
        eng = GPUEngine({})
        eng.prepare_rule_pool(["^t X", "l"])
        assert set(eng.rule_index.keys()) == {"^t", "X", "l"}
        assert set(eng.gpu_rules) == {"^t", "X", "l"}

    def test_second_call_replaces_not_merges(self):
        """A narrower later call must replace, not retain, stale tokens."""
        eng = GPUEngine({})
        eng.prepare_rule_pool(["^t X", "l"])
        eng.prepare_rule_pool(["u c"])
        assert set(eng.rule_index.keys()) == {"u", "c"}
        assert "^t" not in eng.rule_index
        assert "X" not in eng.rule_index
        assert "l" not in eng.rule_index

    def test_rule_index_values_are_dense_indices(self):
        eng = GPUEngine({})
        eng.prepare_rule_pool(["b a"])
        assert eng.rule_index == {"a": 0, "b": 1}
        assert eng.gpu_rules == ["a", "b"]

    def test_covers_every_token_across_a_full_batch(self):
        eng = GPUEngine({})
        chunk = ["^t", "^t X", "l u c", "3 2 s"]
        eng.prepare_rule_pool(chunk)
        expected_tokens = {tok for chain in chunk for tok in chain.split()}
        assert set(eng.rule_index.keys()) == expected_tokens
        for chain in chunk:
            for token in chain.split():
                assert eng.rule_index[token] >= 0


class FakeRulePoolEngine:
    def __init__(self, idx):
        self.idx = idx
        self.device = SimpleNamespace(name=f"GPU-{idx}")
        self.disabled = False
        self.rule_index = {}
        self.calls = []

    def prepare_rule_pool(self, chains):
        self.calls.append(list(chains))
        self.rule_index = {
            token: i
            for i, token in enumerate(sorted({t for chain in chains for t in chain.split()}))
        }
        return True


class TestMultiGPUEnginePrepareRulePool:
    def test_broadcasts_to_every_active_engine(self):
        engine = MultiGPUEngine({})
        engine.engines = [FakeRulePoolEngine(0), FakeRulePoolEngine(1), FakeRulePoolEngine(2)]
        chunk = ["^t X", "l u"]

        ok = engine.prepare_rule_pool(chunk)

        assert ok is True
        for gpu in engine.engines:
            assert gpu.calls == [chunk]
            assert set(gpu.rule_index.keys()) == {"^t", "X", "l", "u"}

    def test_skips_disabled_engines(self):
        engine = MultiGPUEngine({})
        dead = FakeRulePoolEngine(0)
        dead.disabled = True
        alive = FakeRulePoolEngine(1)
        engine.engines = [dead, alive]

        engine.prepare_rule_pool(["a b"])

        assert dead.calls == []
        assert alive.calls == [["a b"]]

    def test_every_engine_gets_the_full_batch_not_a_shard(self):
        engine = MultiGPUEngine({})
        engine.engines = [FakeRulePoolEngine(0), FakeRulePoolEngine(1)]
        chunk = [f"r{i} s{i}" for i in range(10)]

        engine.prepare_rule_pool(chunk)

        full_universe = {token for chain in chunk for token in chain.split()}
        for gpu in engine.engines:
            assert set(gpu.rule_index.keys()) == full_universe
