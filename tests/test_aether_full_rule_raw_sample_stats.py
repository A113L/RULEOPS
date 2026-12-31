"""Regression tests for raw full-rule OpenCL event statistics."""
from __future__ import annotations

import ast
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _metrics_harness():
    source_path = ROOT / "programs" / "aether.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    original_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RulePerformanceTester")
    wanted = {
        "_bootstrap_grouped_median_ci",
        "calculate_performance_metrics",
        "_event_kernel_time_ns",
        "_event_kernel_time_seconds",
        "test_single_rule_performance",
    }
    methods = [node for node in original_class.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    harness_class = ast.ClassDef(name="MetricsHarness", bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), harness_class],
        type_ignores=[],
    )

    class FakeBuffer:
        def release(self):
            pass

    class FakeEvent:
        def __init__(self, elapsed_ns):
            self.profile = SimpleNamespace(start=10_000, end=10_000 + int(elapsed_ns))

        def release(self):
            pass

    class FakeQueue:
        def finish(self):
            pass

    class FakeKernel:
        def set_args(self, *args):
            pass

    class FakeCL:
        class mem_flags:
            WRITE_ONLY = 1
            READ_ONLY = 2
            COPY_HOST_PTR = 4

        def __init__(self):
            self.counter = 0

        def Buffer(self, context, flags, size):
            return FakeBuffer()

        def enqueue_nd_range_kernel(self, queue, kernel, global_size, local_size):
            # Include deterministic event-to-event variation and different run
            # temperatures. The test only asserts that all events are retained.
            self.counter += 1
            elapsed = 2_000 + (self.counter % 11) * 7 + (self.counter // 60) * 3
            return FakeEvent(elapsed)

    namespace = {
        "List": list,
        "Dict": dict,
        "Any": object,
        "Tuple": tuple,
        "np": np,
        "time": time,
        "cl": FakeCL(),
        "Colors": SimpleNamespace(RED="", END=""),
    }
    exec(compile(ast.fix_missing_locations(module), str(source_path), "exec"), namespace)
    harness = namespace["MetricsHarness"]
    namespace["RulePerformanceTester"] = harness
    return harness, namespace


def test_full_rule_statistics_use_all_150_raw_events_grouped_by_three_runs():
    harness, _namespace = _metrics_harness()
    tester = harness()
    tester.iterations = 50
    tester.max_result_len = 512
    tester.max_word_len = 65
    tester.max_rule_len = 256
    tester.context = object()
    tester.test_words = [b"sample"] * 1_000
    tester.queue = SimpleNamespace(finish=lambda: None)
    tester.kernel = SimpleNamespace(set_args=lambda *args: None)
    tester.prepare_word_buffers = lambda words: (object(), 1_000)
    tester.prepare_rule_buffers = lambda rules: (object(), 1)

    result = tester.test_single_rule_performance(b"u", test_runs=3)

    assert result["success"] is True
    assert result["raw_kernel_sample_count"] == 150
    assert [len(group) for group in result["raw_kernel_samples_ns_by_run"]] == [50, 50, 50]
    metrics = result["gpu_kernel_metrics"]
    assert metrics["sample_size"] == 150
    assert metrics["independent_run_count"] == 3
    assert metrics["all_raw_samples_retained"] is True
    assert metrics["outliers_removed"] == 0
    assert metrics["median_time"] == result["gpu_kernel_time_seconds"]
    assert metrics["ci95_low_time"] <= metrics["median_time"] <= metrics["ci95_high_time"]


def test_full_rule_statistics_retain_iqr_outliers_and_report_robust_spread():
    harness, _namespace = _metrics_harness()
    # Three run clusters, 50 raw events each, plus one deliberately slow event.
    groups = []
    for run_offset in (0.0, 0.000000004, 0.000000009):
        values = [0.000010 + run_offset + (index % 5) * 0.000000001 for index in range(50)]
        groups.append(values)
    groups[2][-1] = 0.000030
    raw = [value for group in groups for value in group]

    metrics = harness.calculate_performance_metrics(raw, sample_groups=groups)

    assert metrics["sample_size"] == 150
    assert metrics["outlier_count_iqr"] >= 1
    assert metrics["outliers_removed"] == 0
    assert metrics["iqr_time"] > 0
    assert metrics["cv_percent"] > 0
    assert metrics["independent_run_count"] == 3
    assert "hierarchical bootstrap" in metrics["ci_method"]
    assert metrics["all_raw_samples_retained"] is True


def test_grouped_median_bootstrap_is_deterministic_and_accounts_for_run_clusters():
    harness, _namespace = _metrics_harness()
    groups = [
        [1.0 + index * 0.01 for index in range(50)],
        [1.2 + index * 0.01 for index in range(50)],
        [1.5 + index * 0.01 for index in range(50)],
    ]
    first = harness._bootstrap_grouped_median_ci(groups, resamples=300, seed=7)
    second = harness._bootstrap_grouped_median_ci(groups, resamples=300, seed=7)
    assert first == second
    assert first[0] < first[1]
    assert first[0] < np.median([value for group in groups for value in group]) < first[1]
