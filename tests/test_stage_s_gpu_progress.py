from __future__ import annotations

import threading
import time
from collections import Counter
from types import SimpleNamespace


def _shard_size(total: int, shard: int, shards: int) -> int:
    return max(0, (total - shard + shards - 1) // shards) if shard < total else 0


def test_multigpu_stage_s_progress_uses_global_candidate_total(monkeypatch):
    import rulest.multi_gpu as multi_gpu_module
    from rulest.multi_gpu import MultiGPUEngine
    from rulest.stage_s_gpu import (
        build_stage_s_gpu_manifest,
        build_stage_s_date_manifest,
        count_stage_s_fixed_sequences,
    )

    seeds = ["l $1", "u ^2 $3", "l"]
    depth = 4
    manifest = build_stage_s_gpu_manifest(depth, seeds)
    dates = build_stage_s_date_manifest(depth, manifest["atom_index"])
    cart = int(manifest["cartesian_count"])
    date = int(dates["candidate_count"])
    fixed = count_stage_s_fixed_sequences(depth, manifest["atom_index"], seeds)
    expected_total = cart + date + fixed

    class RecordingTqdm:
        instances = []

        def __init__(self, *, total, **kwargs):
            self.total = total
            self.n = 0
            self.postfix = None
            self.instances.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def set_postfix(self, **kwargs):
            self.postfix = kwargs

        def update(self, count):
            self.n += count

    monkeypatch.setattr(multi_gpu_module, "tqdm", RecordingTqdm)

    class FakeEngine:
        disabled = False
        device = SimpleNamespace(name="Fake GPU")

        def run_seed_extraction_pass(
            self, base_words, sbd, bloom_filter, phase1_rules, **kwargs
        ):
            shard, shard_count = kwargs["_stage_s_shard"]
            callback = kwargs["_progress_callback"]
            shard_total = sum(
                _shard_size(total, shard, shard_count)
                for total in (cart, date, fixed)
            )
            callback(shard_total, "complete")
            return Counter({f"chain-{shard}": 1})

    engine = MultiGPUEngine.__new__(MultiGPUEngine)
    engine._params = {"MAX_CHAIN_DEPTH": depth}
    engine.engines = [FakeEngine(), FakeEngine()]

    result = engine.run_seed_extraction_pass(
        ["base"], None, object(), [], extra_seed_chains=seeds, max_depth=depth
    )

    assert len(result) == 2
    assert len(RecordingTqdm.instances) == 1
    pbar = RecordingTqdm.instances[0]
    assert pbar.total == expected_total
    assert pbar.n == expected_total
    assert pbar.postfix is not None
    assert "spd" in pbar.postfix
    assert "chains/s" in pbar.postfix


def test_stage_s_speed_reports_base_chain_comparisons_and_chain_rate():
    from rulest.common import _stage_s_speed_postfix

    metrics = _stage_s_speed_postfix(processed_chains=1_200, base_words=80_000, elapsed=2.0)

    # 1,200 chains × 80,000 BASE words / 2 seconds = 48M comparisons/s.
    assert "48.0M combos/s" in metrics["spd"]
    assert metrics["chains/s"] == "600 chains/s"


def test_process_engine_proxy_forwards_worker_progress_events():
    from rulest.gpu_worker import ProcessEngineProxy

    class FakeQueue:
        def __init__(self, items=()):
            self.items = list(items)
            self.put_items = []

        def put(self, item):
            self.put_items.append(item)

        def get(self, timeout=None):
            return self.items.pop(0)

    class FakeProcess:
        def is_alive(self):
            return True

    proxy = ProcessEngineProxy.__new__(ProcessEngineProxy)
    proxy.disabled = False
    proxy._proc = FakeProcess()
    proxy._cmd_q = FakeQueue()
    proxy._res_q = FakeQueue([
        ("__progress__", 125, "dates"),
        (1, "ok", Counter({"l $1": 3})),
    ])
    proxy._call_id = 0
    proxy._lock = threading.Lock()
    proxy._last_heartbeat = time.time()
    seen = []
    proxy._progress_callback = lambda count, phase: seen.append((count, phase))

    result = proxy._call("run_seed_extraction_pass", [])

    assert result == Counter({"l $1": 3})
    assert seen == [(125, "dates")]
    assert proxy._cmd_q.put_items[0][1] == "run_seed_extraction_pass"
