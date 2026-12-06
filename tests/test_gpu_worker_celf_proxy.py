"""Regression tests for CELF calls forwarded through a process-isolated GPU."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rulest.gpu_worker import ProcessEngineProxy


def test_process_proxy_exposes_celf_methods_and_workspace_metadata(monkeypatch):
    proxy = ProcessEngineProxy({"MAX_CHAIN_DEPTH": 4}, "0")
    calls = []

    def fake_call(method, *args, **kwargs):
        calls.append((method, args, kwargs))
        if method == "__getattr__":
            return {"_celf_seen_words": 17, "_celf_batch_capacity": 23}[args[0]]
        if method == "celf_score_chains_gpu":
            return ([5] * len(args[0]), [])
        if method == "celf_score_candidate_indices_gpu":
            return ([5] * len(args[0]), [])
        if method == "celf_seen_target_ids_for_candidate":
            return {1, 4}
        if method == "celf_capture_exact_winner_bitmap":
            return True
        if method == "celf_materialize_winner_target_ids":
            return {1, 4, 9}
        if method == "celf_target_ids_for_slots":
            return {2, 4}
        if method == "celf_profile_summary":
            return "profile-summary"
        if method == "celf_dispatch_counts":
            return {"total": 9, "score": 6, "winner_compaction": 1, "clear": 2}
        return None

    monkeypatch.setattr(proxy, "_call", fake_call)
    assert proxy._celf_seen_words == 17
    assert proxy._celf_batch_capacity == 23

    proxy.celf_initialize_target_table(["target"])
    proxy.celf_prepare_candidate_pool(["rule"])
    callback = lambda done, total: None
    assert proxy.celf_score_chains_gpu(["rule"], record_hits=True,
                                       progress_callback=callback) == ([5], [])
    assert proxy.celf_target_ids_for_slots([10, 11]) == {2, 4}
    proxy.celf_clear_target_ids({2, 4})
    proxy.celf_release_target_table()
    proxy.celf_report_profile()
    assert proxy.celf_profile_summary() == "profile-summary"
    assert proxy.celf_dispatch_counts() == {
        "total": 9, "score": 6, "winner_compaction": 1, "clear": 2
    }

    score_call = next(call for call in calls if call[0] == "celf_score_chains_gpu")
    assert score_call[1] == (["rule"],)
    assert score_call[2] == {"record_hits": True, "_raise_on_error": True}
    assert all("progress_callback" not in kwargs for _method, _args, kwargs in calls)

    assert proxy.celf_score_chains_gpu(["rule-a", "rule-b"], exact_counts=True) == ([5, 5], [])
    exact_call = [call for call in calls if call[0] == "celf_score_chains_gpu"][-1]
    assert exact_call[2] == {"record_hits": False, "_raise_on_error": True, "exact_counts": True}

    assert proxy.celf_score_candidate_indices_gpu([7, 3], exact_counts=True) == ([5, 5], [])
    assert proxy.celf_seen_target_ids_for_candidate(7) == {1, 4}
    assert proxy.celf_capture_exact_winner_bitmap(7) is True
    assert proxy.celf_materialize_winner_target_ids() == {1, 4, 9}
    index_call = [call for call in calls if call[0] == "celf_score_candidate_indices_gpu"][-1]
    assert index_call[1] == ([7, 3],)
    assert index_call[2] == {"record_hits": False, "_raise_on_error": True, "exact_counts": True}


def test_strict_rpc_surfaces_worker_errors_instead_of_swallowing_them():
    import pytest

    proxy = ProcessEngineProxy({}, "0")

    class FakeQueue:
        def put(self, item):
            self.sent = item

        def get(self, timeout):
            call_id = proxy._call_id
            return (call_id, "err", "simulated CELF setup failure")

    class FakeProcess:
        def is_alive(self):
            return True

    proxy._proc = FakeProcess()
    proxy._cmd_q = FakeQueue()
    proxy._res_q = FakeQueue()
    proxy._last_heartbeat = 1e20  # prevent heartbeat timeout during this unit test
    with pytest.raises(RuntimeError, match="simulated CELF setup failure"):
        proxy._call("celf_initialize_target_table", [], _raise_on_error=True)


def test_proxy_terminate_waits_for_graceful_worker_shutdown(monkeypatch):
    proxy = ProcessEngineProxy({}, "0")

    class FakeQueue:
        def __init__(self):
            self.items = []

        def put(self, item):
            self.items.append(item)

    class FakeProcess:
        def __init__(self):
            self.join_timeout = None

        def join(self, timeout=None):
            self.join_timeout = timeout

        def is_alive(self):
            return False

    proc = FakeProcess()
    cmd_q = FakeQueue()
    proxy._proc = proc
    proxy._cmd_q = cmd_q
    killed = []
    monkeypatch.setattr(proxy, "_kill", lambda: killed.append(True))

    proxy.terminate()

    assert cmd_q.items == [(None, "__shutdown__", (), {})]
    assert proc.join_timeout == 5.0
    assert killed == [True]


def test_gpu_worker_entry_releases_engine_references_on_shutdown(monkeypatch):
    from types import SimpleNamespace
    from rulest import gpu_worker

    events = []

    class FakeEngine:
        def __init__(self, _params):
            self.device = SimpleNamespace(name="test-gpu")

        def initialize_gpu(self, _device_spec):
            return True

        def release_run_references(self):
            events.append("release")

    class CommandQueue:
        def get(self):
            return (None, "__shutdown__", (), {})

    class ResultQueue:
        def __init__(self):
            self.items = []

        def put(self, item):
            self.items.append(item)

    class HeartbeatQueue:
        def put(self, _item):
            pass

    result_queue = ResultQueue()
    monkeypatch.setattr(gpu_worker, "GPUEngine", FakeEngine)
    gpu_worker._gpu_worker_entry(
        "0", {}, CommandQueue(), result_queue, HeartbeatQueue()
    )

    assert events == ["release"]
    assert result_queue.items[0] == ("__init__", "ok", "test-gpu")


def test_extractor_carries_runtime_validator_flags_to_spawn_workers(monkeypatch):
    from rulest import state
    from rulest import extractor as extractor_module

    monkeypatch.setattr(
        extractor_module,
        "calculate_dynamic_parameters",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(state, "ALLOW_REJECT_RULES", True)
    monkeypatch.setattr(state, "EXCLUDE_AGGRESSIVE_TRUNCATION", True)

    extractor = extractor_module.GPUExtractor(
        base_count=1, target_count=1, max_depth=2
    )

    assert extractor.params["ALLOW_REJECT_RULES"] is True
    assert extractor.params["EXCLUDE_AGGRESSIVE_TRUNCATION"] is True


def test_extractor_reapplies_runtime_flags_after_dynamic_params_rebuild(monkeypatch):
    from rulest import state
    from rulest.extractor import GPUExtractor

    extractor = GPUExtractor.__new__(GPUExtractor)
    extractor.params = {}  # models the fresh dict returned by calculate_dynamic_parameters
    extractor.rng_seed = 1234
    extractor.normalize_a_strings = True
    monkeypatch.setattr(state, "ALLOW_REJECT_RULES", True)
    monkeypatch.setattr(state, "EXCLUDE_AGGRESSIVE_TRUNCATION", True)

    extractor._apply_runtime_params()

    assert extractor.params["RNG_SEED"] == 1234
    assert extractor.params["ALLOW_REJECT_RULES"] is True
    assert extractor.params["EXCLUDE_AGGRESSIVE_TRUNCATION"] is True
    assert extractor.params["NORMALIZE_A_STRINGS"] is True
