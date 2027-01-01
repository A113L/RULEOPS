"""Regression coverage for Aether's adaptive isolated-operator profiler."""
from __future__ import annotations

import ast
import re
import textwrap
from pathlib import Path
from types import SimpleNamespace

from utilities.aether_validation import _parse_rule

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _method_harness(class_name: str, method_names: list[str], namespace: dict):
    source_path = ROOT / "programs" / "aether.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    original_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    methods = [
        node for node in original_class.body
        if isinstance(node, ast.FunctionDef) and node.name in method_names
    ]
    harness_class = ast.ClassDef(
        name="Harness", bases=[], keywords=[], body=methods, decorator_list=[]
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            harness_class,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(source_path), "exec"), namespace)
    return namespace["Harness"]


def _operator_benchmark_harness(parse_rule):
    return _method_harness(
        "RulePerformanceTester",
        ["benchmark_individual_operators", "_operator_output_length", "_format_operator_duration_ns"],
        {
            "List": list,
            "Dict": dict,
            "Any": object,
            "np": np,
            "_parse_rule": parse_rule,
            "Colors": SimpleNamespace(CYAN="", YELLOW="", END=""),
        },
    )


def _heatmap_harness():
    captured = {"matrices": [], "texts": [], "save_paths": []}

    class FakeAxis:
        transAxes = object()

        def imshow(self, data, **kwargs):
            captured["matrices"].append(np.array(data, copy=True))
            captured.setdefault("imshow_options", []).append(kwargs)
            return f"image-{len(captured['matrices'])}"

        def text(self, *args, **kwargs):
            captured["texts"].append(args[2] if len(args) > 2 else args[0])

        def set_title(self, title, **kwargs):
            captured.setdefault("titles", []).append(title)

        def set_xticks(self, ticks):
            pass

        def set_xticklabels(self, labels):
            captured.setdefault("xlabels", []).append(labels)

        def set_yticks(self, ticks):
            pass

        def set_yticklabels(self, labels, **kwargs):
            captured.setdefault("ylabels", []).append(labels)

        def set_xlabel(self, label):
            pass

        def set_ylabel(self, label):
            captured.setdefault("yaxis_labels", []).append(label)

    class FakeFigure:
        def colorbar(self, image, ax, label):
            captured.setdefault("colorbar_labels", []).append(label)

        def text(self, *args, **kwargs):
            captured.setdefault("notes", []).append(args[2] if len(args) > 2 else args[0])

        def subplots_adjust(self, **kwargs):
            captured["subplot_margins"] = kwargs

        def savefig(self, path, **kwargs):
            captured["save_paths"].append(str(path))

    class FakePlot:
        @staticmethod
        def subplots(**kwargs):
            captured.setdefault("figure_sizes", []).append(kwargs.get("figsize"))
            return FakeFigure(), FakeAxis()

        @staticmethod
        def close(fig=None):
            pass

    namespace = {
        "Dict": dict,
        "np": np,
        "plt": FakePlot,
        "os": __import__("os"),
        "Colors": SimpleNamespace(GREEN="", END=""),
        "_parse_rule": _parse_rule,
        "re": re,
        "textwrap": textwrap,
    }
    harness = _method_harness(
        "VisualizationEngine",
        ["_format_operator_duration_ns", "_describe_operator_signature", "_describe_hashcat_rule",
         "_wrap_chart_description", "_rule_base36", "_robust_color_limits", "_operator_row_is_unresolved",
         "_create_classic_operator_heatmap", "create_performance_heatmap"],
        namespace,
    )
    return harness, captured


def _parse_simple_rule(rule_text):
    parsed = [(rule_text[0], rule_text[1:])] if rule_text else []
    return "valid", None, len(parsed), parsed


def _measurement(raw_ns: float, delta_ns: float, status="measurable", work_items=25_000, word_length=16):
    return {
        "success": True,
        "work_items": work_items,
        "word_length_bytes": word_length,
        "operator": {"median_ns": raw_ns},
        "paired_delta": {
            "mean_ns": delta_ns,
            "median_ns": delta_ns,
            "ci95_low_ns": delta_ns - 1.0,
            "ci95_high_ns": delta_ns + 1.0,
            "cv_percent": 2.0,
        },
        "baseline": {"median_ns": raw_ns - delta_ns},
        "estimated_payload_gbps": 0.75,
        "estimated_payload_bytes_per_item": word_length + 8,
        "delta_ns_per_word": delta_ns / work_items,
        "delta_ns_per_input_byte": delta_ns / (work_items * word_length),
        "sample_count": 100,
        "measurement_status": status,
    }


def test_operator_benchmark_aggregates_four_lengths_and_keeps_raw_values():
    harness = _operator_benchmark_harness(_parse_simple_rule)
    tester = harness()
    tester._operator_workload_sizes = lambda: [1_000, 25_000, 100_000, 500_000, 1_000_000]
    tester.device = SimpleNamespace(profiling_timer_resolution=1)
    tester.operator_target_kernel_us = 200.0
    tester.operator_min_samples = 100
    tester.operator_max_samples = 1000

    def fake_profile(command, word_length):
        offset = 0 if command == b"u1" else 100
        raw = 500 + word_length * 2 + offset
        delta = 20 + word_length + offset
        return _measurement(raw, delta)

    tester._benchmark_operator_signature = fake_profile
    def fake_reference(command, word_length, num_words, **_kwargs):
        offset = 0 if command == b"u1" else 100
        return _measurement(500 + word_length * 2 + offset, 20 + word_length + offset,
                            work_items=num_words, word_length=word_length)
    tester._measure_operator_workload = fake_reference
    result = tester.benchmark_individual_operators([b"u1", b"u2"], test_runs=2)

    assert set(result["u"]["by_word_length"]) == {"8", "16", "32", "64"}
    assert len(result["u"]["sampled_commands"]) == 2
    # The representative u2 fixed-reference result is distinct from adaptive variants.
    assert result["u"]["by_word_length"]["16"]["mean_delta_ns"] == 136.0
    assert result["u"]["by_word_length"]["16"]["median_raw_kernel_ns"] == 632.0
    assert result["u"]["gpu_kernel_time_us"] == 0.136
    assert result["u"]["by_word_length"]["16"]["measurement_status"] == "measurable"
    assert result["u"]["by_word_length"]["16"]["fixed_reference_workload_words"] == 1_000
    assert result["u"]["by_word_length"]["16"]["mean_delta_ns_per_word"] > 0
    assert result["u"]["by_word_length"]["16"]["mean_delta_ns_per_input_byte"] > 0
    assert tester.operator_profile_config["word_lengths_bytes"] == [8, 16, 32, 64]
    assert tester.operator_profile_config["workload_tiers"] == [1_000, 25_000, 100_000, 500_000, 1_000_000]
    assert tester.operator_profile_config["reference_workload_words"] == 1_000


def test_operator_benchmark_retains_negative_deltas_and_marks_noise():
    harness = _operator_benchmark_harness(_parse_simple_rule)
    tester = harness()
    tester._operator_workload_sizes = lambda: [1_000, 25_000]
    tester.device = SimpleNamespace(profiling_timer_resolution=2)

    tester._benchmark_operator_signature = lambda command, word_length: _measurement(
        100.0, -4.0, status="below_timer_resolution"
    )
    tester._measure_operator_workload = lambda command, word_length, num_words, **_kwargs: _measurement(
        100.0, -4.0, status="not_significant", work_items=num_words, word_length=word_length
    )
    result = tester.benchmark_individual_operators([b"l"], test_runs=1)["l"]
    point = result["by_word_length"]["16"]
    assert point["mean_delta_ns"] == -4.0
    assert result["gpu_kernel_time_us"] == -0.004
    assert point["measurement_status"] == "not_significant"
    assert point["adaptive_measurement_status"] == "below_timer_resolution"
    assert point["noise_threshold_ns"] == 20


def test_operator_benchmark_aggregates_positive_and_negative_variants_as_mixed_sign():
    harness = _operator_benchmark_harness(_parse_simple_rule)
    tester = harness()
    tester._operator_workload_sizes = lambda: [1_000, 25_000]
    tester.device = SimpleNamespace(profiling_timer_resolution=1)

    def status_for(command):
        return "negative_delta" if command == b"u2" else "measurable"

    tester._benchmark_operator_signature = lambda command, word_length: _measurement(
        500.0, -30.0 if command == b"u2" else 30.0,
        status=status_for(command), word_length=word_length,
    )
    tester._measure_operator_workload = lambda command, word_length, num_words, **_kwargs: _measurement(
        500.0, -30.0 if command == b"u2" else 30.0,
        status=status_for(command), work_items=num_words, word_length=word_length,
    )
    point = tester.benchmark_individual_operators([b"u1", b"u2"], test_runs=2)["u"]["by_word_length"]["16"]
    assert point["adaptive_measurement_status"] == "mixed_sign"
    assert point["adaptive_status_counts"] == {"measurable": 1, "negative_delta": 1}


def test_operator_benchmark_samples_more_argument_variants_than_legacy_cap():
    harness = _operator_benchmark_harness(_parse_simple_rule)
    tester = harness()
    tester._operator_workload_sizes = lambda: [1_000, 25_000]
    tester.device = SimpleNamespace(profiling_timer_resolution=1)
    calls = []

    def fake_profile(command, word_length):
        calls.append((command, word_length))
        return _measurement(300.0, 20.0)

    tester._benchmark_operator_signature = fake_profile
    tester._measure_operator_workload = lambda command, word_length, num_words, **_kwargs: _measurement(
        300.0, 20.0, work_items=num_words, word_length=word_length
    )
    # 20 distinct suffixes are discovered; the sampler caps at 16, not 4.
    result = tester.benchmark_individual_operators([f"u{i}".encode() for i in range(20)])
    assert result["u"]["variant_count"] == 20
    assert result["u"]["sampled_variant_count"] == 16
    assert len(calls) == 16 * 4


def test_adaptive_sampler_uses_more_pairs_when_delta_ci_crosses_zero():
    class FakeBuffer:
        def __init__(self, _context=None, _flags=None, hostbuf=None, _size=None):
            self.label = "host" if hostbuf is not None else "buffer"

        def release(self):
            pass

    class FakeEvent:
        def __init__(self, duration_ns):
            self.profile = SimpleNamespace(start=0, end=duration_ns)

        def wait(self):
            pass

        def release(self):
            pass

    class FakeKernel:
        def set_args(self, *args):
            self.args = args

    class FakeCL:
        mem_flags = SimpleNamespace(READ_ONLY=1, WRITE_ONLY=2, COPY_HOST_PTR=4)
        Buffer = FakeBuffer

        def __init__(self):
            self.launch_count = 0

        def enqueue_nd_range_kernel(self, _queue, kernel, _global_size, _local_size):
            pair_index = self.launch_count // 2
            self.launch_count += 1
            rule_buffer = kernel.args[1]
            delta = 2 if pair_index % 2 == 0 else -2
            duration = 1_000 + delta if rule_buffer.label == "operator" else 1_000
            return FakeEvent(duration)

    harness = _method_harness(
        "RulePerformanceTester",
        ["_event_kernel_time_ns", "_operator_sample_summary", "_measure_operator_workload"],
        {"List": list, "Dict": dict, "Any": object, "np": np, "cl": FakeCL()},
    )
    tester = harness()
    tester.context = object()
    tester.queue = object()
    tester.kernel = FakeKernel()
    tester.max_word_len = 65
    tester.max_rule_len = 256
    tester.max_result_len = 512
    tester.device = SimpleNamespace(profiling_timer_resolution=1)

    def prepare_rule_buffers(rules):
        buffer = FakeBuffer()
        buffer.label = "baseline" if rules == [b":"] else "operator"
        return buffer, len(rules)

    tester.prepare_rule_buffers = prepare_rule_buffers
    measured = tester._measure_operator_workload(
        b"u1", 16, 2,
        warmup_count=0,
        initial_samples=100,
        max_samples=1_000,
        adaptive=True,
    )

    assert measured["sample_count"] == 1_000
    assert measured["measurement_status"] == "not_significant"
    assert measured["paired_delta"]["mean_ns"] == 0.0


def test_adaptive_sampler_distinguishes_timer_resolution_from_statistical_overlap():
    class FakeBuffer:
        def __init__(self, _context=None, _flags=None, hostbuf=None, _size=None):
            self.label = "host" if hostbuf is not None else "buffer"

        def release(self):
            pass

    class FakeEvent:
        def __init__(self, duration_ns):
            self.profile = SimpleNamespace(start=0, end=duration_ns)

        def wait(self):
            pass

        def release(self):
            pass

    class FakeKernel:
        def set_args(self, *args):
            self.args = args

    class FakeCL:
        mem_flags = SimpleNamespace(READ_ONLY=1, WRITE_ONLY=2, COPY_HOST_PTR=4)
        Buffer = FakeBuffer

        def enqueue_nd_range_kernel(self, _queue, kernel, _global_size, _local_size):
            rule_buffer = kernel.args[1]
            duration = 1_004 if rule_buffer.label == "operator" else 1_000
            return FakeEvent(duration)

    harness = _method_harness(
        "RulePerformanceTester",
        ["_event_kernel_time_ns", "_operator_sample_summary", "_measure_operator_workload"],
        {"List": list, "Dict": dict, "Any": object, "np": np, "cl": FakeCL()},
    )
    tester = harness()
    tester.context = object()
    tester.queue = object()
    tester.kernel = FakeKernel()
    tester.max_word_len = 65
    tester.max_rule_len = 256
    tester.max_result_len = 512
    tester.device = SimpleNamespace(profiling_timer_resolution=1)

    def prepare_rule_buffers(rules):
        buffer = FakeBuffer()
        buffer.label = "baseline" if rules == [b":"] else "operator"
        return buffer, len(rules)

    tester.prepare_rule_buffers = prepare_rule_buffers
    measured = tester._measure_operator_workload(
        b"u1", 16, 2, warmup_count=0,
        initial_samples=100, max_samples=1_000, adaptive=True,
    )
    assert measured["measurement_status"] == "below_timer_resolution"
    assert measured["sample_count"] == 100
    assert measured["paired_delta"]["ci95_low_ns"] > 0


def test_adaptive_sampler_labels_significant_negative_delta_as_diagnostic_not_measurable_cost():
    class FakeBuffer:
        def __init__(self, _context=None, _flags=None, hostbuf=None, _size=None):
            self.label = "host" if hostbuf is not None else "buffer"

        def release(self):
            pass

    class FakeEvent:
        def __init__(self, duration_ns):
            self.profile = SimpleNamespace(start=0, end=duration_ns)

        def wait(self):
            pass

        def release(self):
            pass

    class FakeKernel:
        def set_args(self, *args):
            self.args = args

    class FakeCL:
        mem_flags = SimpleNamespace(READ_ONLY=1, WRITE_ONLY=2, COPY_HOST_PTR=4)
        Buffer = FakeBuffer

        def enqueue_nd_range_kernel(self, _queue, kernel, _global_size, _local_size):
            # The operator's event is consistently 50 ns faster than the paired no-op.
            rule_buffer = kernel.args[1]
            duration = 950 if rule_buffer.label == "operator" else 1_000
            return FakeEvent(duration)

    harness = _method_harness(
        "RulePerformanceTester",
        ["_event_kernel_time_ns", "_operator_sample_summary", "_measure_operator_workload"],
        {"List": list, "Dict": dict, "Any": object, "np": np, "cl": FakeCL()},
    )
    tester = harness()
    tester.context = object()
    tester.queue = object()
    tester.kernel = FakeKernel()
    tester.max_word_len = 65
    tester.max_rule_len = 256
    tester.max_result_len = 512
    tester.device = SimpleNamespace(profiling_timer_resolution=1)

    def prepare_rule_buffers(rules):
        buffer = FakeBuffer()
        buffer.label = "baseline" if rules == [b":"] else "operator"
        return buffer, len(rules)

    tester.prepare_rule_buffers = prepare_rule_buffers
    measured = tester._measure_operator_workload(
        b"u1", 16, 2, warmup_count=0,
        initial_samples=100, max_samples=1_000, adaptive=True,
    )
    assert measured["paired_delta"]["mean_ns"] == -50.0
    assert measured["paired_delta"]["ci95_high_ns"] < 0.0
    assert measured["measurement_status"] == "negative_delta"
    assert "not negative execution time" in measured["measurement_status_reason"]


def test_adaptive_workload_rechecks_and_advances_when_full_sample_misses_target():
    harness = _method_harness(
        "RulePerformanceTester",
        ["_operator_output_length", "_benchmark_operator_signature"],
        {"Any": object},
    )
    tester = harness()
    tester.max_result_len = 512
    tester.max_word_len = 65
    tester.operator_target_kernel_us = 200.0
    tester.operator_min_samples = 100
    tester.operator_max_samples = 100
    tester.operator_warmup_launches = 50
    tester._operator_workload_sizes = lambda: [1_000, 25_000, 100_000]
    calls = []

    def fake_measure(command, word_length, num_words, *, warmup_count, initial_samples, max_samples, adaptive):
        calls.append((num_words, adaptive, initial_samples, max_samples))
        if not adaptive:
            raw_ns = {1_000: 20_000.0, 25_000: 250_000.0, 100_000: 900_000.0}[num_words]
        else:
            raw_ns = {25_000: 100_000.0, 100_000: 350_000.0}[num_words]
        return _measurement(raw_ns, 40.0, work_items=num_words, word_length=word_length)

    tester._measure_operator_workload = fake_measure
    measured = tester._benchmark_operator_signature(b"u1", 16)
    assert measured["selected_workload_tier"] == 100_000
    assert measured["target_duration_met"] is True
    assert measured["workload_selection_reason"] == "advanced_to_larger_tier_after_full_sample_missed_target"
    assert [call[:2] for call in calls] == [
        (1_000, False), (25_000, False), (25_000, True), (100_000, True)
    ]
    assert measured["delta_ns_per_word"] == 40.0 / 100_000
    assert measured["delta_ns_per_input_byte"] == 40.0 / (100_000 * 16)


def test_operator_workload_tiers_keep_1000_word_baseline_and_respect_vram_caps():
    harness = _method_harness(
        "RulePerformanceTester",
        ["_operator_workload_sizes"],
        {},
    )
    tester = harness()
    tester.max_word_len = 65
    tester.max_result_len = 512
    tester.operator_max_words = 1_000_000
    tester.device = SimpleNamespace(
        global_mem_size=16 * 1024**3,
        max_mem_alloc_size=4 * 1024**3,
    )
    assert tester._operator_workload_sizes() == [1_000, 25_000, 100_000, 500_000, 1_000_000]

    tester.device = SimpleNamespace(
        global_mem_size=2 * 1024**3,
        max_mem_alloc_size=2 * 1024**3,
    )
    bounded = tester._operator_workload_sizes()
    assert bounded[0] == 1_000
    assert bounded[-1] < 1_000_000
    assert bounded == sorted(set(bounded))


def test_payload_length_estimator_covers_length_changing_rule_families():
    harness = _method_harness(
        "RulePerformanceTester",
        ["_operator_output_length"],
        {},
    )
    estimate = harness._operator_output_length
    assert estimate(b"p2", 8) == 24
    assert estimate(b"d", 8) == 16
    assert estimate(b"f", 8) == 16
    assert estimate(b"q", 8) == 16
    assert estimate(b"h", 8) == 16
    assert estimate(b"y9", 8) == 16
    assert estimate(b"Y9", 8) == 8  # Aether's YN path treats N > length as a no-op.
    assert estimate(b"z2", 8) == 10
    assert estimate(b"Z2", 8) == 10
    assert estimate(b"$!", 8) == 9
    assert estimate(b"^!", 8) == 9
    assert estimate(b"i3!", 8) == 9
    assert estimate(b"D3", 8) == 7
    assert estimate(b"'3", 8) == 3
    assert estimate(b"L3", 8) == 5
    assert estimate(b"R3", 8) == 4
    assert estimate(b"x13", 8) == 3
    assert estimate(b"O13", 8) == 5
    assert estimate(b"v2!", 8) == 12


def test_full_rule_benchmark_keeps_1000_words_as_default_baseline():
    source = (ROOT / "programs" / "aether.py").read_text(encoding="utf-8")
    assert "parser.add_argument('--max-words', type=int, default=1000" in source
    assert "reference_workload_words': 1_000" in source


def test_heatmaps_generate_latency_signed_delta_and_payload_throughput():
    harness, captured = _heatmap_harness()
    visualizer = harness()
    visualizer.output_dir = "/tmp"
    operators = {
        "p": {
            "by_word_length": {
                "8": {"median_raw_kernel_ns": 120.0, "mean_delta_ns": 60.0, "estimated_payload_gbps": 0.8, "measurement_status": "measurable"},
                "16": {"median_raw_kernel_ns": 140.0, "mean_delta_ns": 55.0, "estimated_payload_gbps": 1.1, "measurement_status": "measurable"},
                "32": {"median_raw_kernel_ns": 180.0, "mean_delta_ns": -3.0, "median_delta_ns_per_word": -0.003, "estimated_payload_gbps": 1.5, "work_items": 100_000, "adaptive_measurement_status": "negative_delta", "measurement_status": "negative_delta"},
                "64": {"median_raw_kernel_ns": 260.0, "mean_delta_ns": -5.0, "median_delta_ns_per_word": -0.005, "estimated_payload_gbps": 2.0, "work_items": 100_000, "adaptive_measurement_status": "not_significant", "measurement_status": "not_significant"},
            }
        },
        "l": {
            "by_word_length": {
                "8": {"median_raw_kernel_ns": 100.0, "mean_delta_ns": 10.0, "median_delta_ns_per_word": 0.01, "estimated_payload_gbps": 0.5, "work_items": 25_000, "adaptive_measurement_status": "measurable", "measurement_status": "measurable"},
                "16": {"median_raw_kernel_ns": 110.0, "mean_delta_ns": 11.0, "median_delta_ns_per_word": 0.011, "estimated_payload_gbps": 0.6, "work_items": 25_000, "adaptive_measurement_status": "measurable", "measurement_status": "measurable"},
                "32": {"median_raw_kernel_ns": 130.0, "mean_delta_ns": 12.0, "median_delta_ns_per_word": 0.012, "estimated_payload_gbps": 0.7, "work_items": 25_000, "adaptive_measurement_status": "measurable", "measurement_status": "measurable"},
                "64": {"median_raw_kernel_ns": 160.0, "mean_delta_ns": 13.0, "median_delta_ns_per_word": 0.013, "estimated_payload_gbps": 0.8, "work_items": 25_000, "adaptive_measurement_status": "measurable", "measurement_status": "measurable"},
            }
        },
    }

    visualizer.create_performance_heatmap(operators, "sample")

    assert len(captured["matrices"]) == 5
    assert captured["matrices"][0].shape == (1, 2)  # classic RULEOPS 2.9.2 compact grid
    assert captured["matrices"][1].shape == (2, 4)  # new operator × input-length matrix
    # Diagnostic rows sort by effect, and signed negative deltas are not clipped.
    incremental = captured["matrices"][2]
    assert -3.0 in incremental and -5.0 in incremental
    assert -0.003 in captured["matrices"][3]
    assert any("append N additional copies" in str(label) or "convert every character to lowercase" in str(label)
               for labels in captured.get("ylabels", []) for label in labels)
    assert len(captured["save_paths"]) == 5
    assert any(item.endswith("sample_heatmap.png") for item in captured["save_paths"])
    assert any("latency" in item for item in captured["save_paths"])
    assert any("incremental" in item for item in captured["save_paths"])
    assert any("normalized" in item for item in captured["save_paths"])
    assert any("throughput" in item for item in captured["save_paths"])
    assert any("NEG" in str(text) for text in captured["texts"])
    assert any("not negative work" in note for note in captured["notes"])
    assert any("2nd–98th percentile" in note for note in captured["notes"])
    assert any("not a physical VRAM/DRAM counter" in note for note in captured["notes"])
    assert any("OPCODE DESCRIPTIONS follow Hashcat rules.txt" in note for note in captured["notes"])
    assert any("Classic RULEOPS 2.9.2 grid layout" in text for text in captured["texts"])


def test_classic_heatmap_hides_statistical_status_labels_but_keeps_delta_and_raw_time():
    harness, captured = _heatmap_harness()
    visualizer = harness()
    visualizer.output_dir = "/tmp"
    visualizer._create_classic_operator_heatmap(
        {
            "p": {
                "by_word_length": {
                    "16": {
                        "mean_delta_ns": 443.5,
                        "median_raw_kernel_ns": 8_190.0,
                        "mean_baseline_kernel_ns": 7_746.5,
                        "measurement_status": "below_timer_resolution",
                    }
                }
            }
        },
        "classic_status_regression",
    )

    cell_labels = [str(value) for value in captured["texts"]]
    assert any("Δ 0.444 µs" in value for value in cell_labels)
    assert any("raw median 8.190 µs" in value for value in cell_labels)
    assert not any("below timer resolution" in value.lower() for value in cell_labels)
    assert any("Statistical confidence" in value for value in cell_labels)


def test_duration_formatter_scales_ns_us_and_ms_automatically():
    harness, _captured = _heatmap_harness()
    formatter = harness()
    assert formatter._format_operator_duration_ns(75.0) == "75.0 ns"
    assert formatter._format_operator_duration_ns(7_500.0) == "7.50 µs"
    assert formatter._format_operator_duration_ns(1_250_000.0) == "1.250 ms"


def test_legacy_heatmap_keeps_signed_incremental_cost():
    harness, captured = _heatmap_harness()
    visualizer = harness()
    visualizer.output_dir = "/tmp"
    visualizer.create_performance_heatmap(
        {"op": {"gpu_kernel_time_us": -0.004}}, "legacy"
    )
    values = captured["matrices"][0][~np.isnan(captured["matrices"][0])]
    assert values.tolist() == [-0.004]


def test_sidebar_navigation_uses_title_case_rulest_label():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    nav_start = html.index('id="nav-rulest"')
    nav_end = html.index("</button>", nav_start)
    nav_item = html[nav_start:nav_end]

    assert 'title="Rulest — rule generation engine"' in nav_item
    assert "<b>Rulest</b>" in nav_item
    assert "<b>RULEST</b>" not in nav_item


def test_operator_word_buffer_supports_exact_64_byte_words():
    source = (ROOT / "programs" / "aether.py").read_text(encoding="utf-8")
    assert "self.max_word_len = 65" in source
    assert "word_data[:, :word_length] = pattern" in source
    assert "'word_lengths_bytes': word_lengths" in source


def test_robust_heatmap_color_limits_clip_outliers_but_keep_signed_centered_scale():
    harness, _captured = _heatmap_harness()
    limits = harness._robust_color_limits(np.array([1.0, 2.0, 3.0, 4.0, 1000.0]))
    assert limits[0] >= 1.0
    assert limits[1] < 1000.0
    signed = harness._robust_color_limits(np.array([-2.0, -1.0, 0.0, 1.0, 100.0]), signed=True)
    assert signed[0] == -signed[1]
    assert signed[1] < 100.0


def test_operator_descriptions_cover_common_hashcat_commands_and_rule_chains():
    harness, _captured = _heatmap_harness()
    assert "overwrite byte position 7" in harness._describe_operator_signature("o", "7e")
    assert "append 1 additional" in harness._describe_operator_signature("p", "1")
    assert "duplicate each character next to itself" in harness._describe_operator_signature("q", "")
    assert "overwrite the byte at position N" in harness._describe_operator_signature("o", "")
    assert "extract M bytes starting at byte position N" in harness._describe_operator_signature("x", "")
    assert "append N additional copies of the entire word" in harness._describe_operator_signature("p", "")
    description = harness._describe_hashcat_rule("o7e$!")
    assert "overwrite byte position 7" in description and "append character" in description


def test_unresolved_operator_rows_are_detected_only_when_all_lengths_are_unresolved():
    harness, _captured = _heatmap_harness()
    unresolved = {"by_word_length": {str(length): {"measurement_status": "not_significant"} for length in (8, 16, 32, 64)}}
    mixed = {"by_word_length": {str(length): {"measurement_status": "not_significant"} for length in (8, 16, 32, 64)}}
    mixed["by_word_length"]["64"]["measurement_status"] = "measurable"
    assert harness._operator_row_is_unresolved(unresolved, [8, 16, 32, 64], "measurement_status")
    assert not harness._operator_row_is_unresolved(mixed, [8, 16, 32, 64], "measurement_status")


def test_operator_descriptions_match_hashcat_semantics_for_all_supported_families():
    harness, _captured = _heatmap_harness()
    describe = harness._describe_operator_signature
    expected = {
        ':': 'pass the input word through unchanged',
        'l': 'lowercase', 'u': 'uppercase', 'c': 'first character', 'C': 'first character',
        't': 'toggle the case', 'r': 'reverse', 'd': 'complete copy', 'f': 'reversed word',
        'h': 'lowercase hexadecimal', 'H': 'uppercase hexadecimal', 'S': 'shifted-case',
        'k': 'first two', 'K': 'last two', 'q': 'duplicate each character',
        'E': 'after a space', '{': 'rotate the word left', '}': 'rotate the word right',
        '[': 'delete the first', ']': 'delete the last',
        'p': 'additional copies', 'y': 'first N characters', 'Y': 'last N characters',
        'z': 'first character', 'Z': 'last character', 'T': 'toggle the case',
        'D': 'delete the character', 'L': 'left-shift', 'R': 'right-shift',
        '+': 'increase the byte', '-': 'decrease the byte',
        '.': 'next byte', ',': 'previous byte', "'": 'truncate the word',
        '$': 'specified character', '^': 'specified character', '@': 'specified character',
        'e': 'specified character as a separator', 's': 'one character with another',
        'x': 'M bytes', 'O': 'M bytes', '*': 'positions N and M',
        'i': 'specified character', 'o': 'specified character', 'v': 'specified character',
        'B': 'character byte value', '3': 'occurrence', 'N': 'zero-based Nth occurrence',
        'A': 'literal string',
    }
    for opcode, fragment in expected.items():
        description = describe(opcode, '')
        assert fragment.lower() in description.lower(), (opcode, description)

    assert 'left-shift the byte at position 10' in describe('L', 'A')
    assert 'right-shift the byte at position 35' in describe('R', 'Z')
    assert 'next byte at position 11' in describe('.', 'A')
    assert 'previous byte at position 9' in describe(',', 'A')
    assert '2nd occurrence' in describe('N', '1ab')
    assert "insert string 'xy' at byte position 2" == describe('A', '2"xy"')
    assert "append string 'xyz'" == describe('A', 'z/xyz/')


def test_chart_description_wrapping_preserves_full_text_without_ellipsis():
    harness, _captured = _heatmap_harness()
    long_description = harness._describe_operator_signature('B', '')
    wrapped = harness._wrap_chart_description(long_description, 20)
    assert ''.join(wrapped.split()) == ''.join(long_description.split())
    assert '…' not in wrapped
    assert '\n' in wrapped


def test_operator_heatmap_keeps_full_semantic_labels_instead_of_truncating():
    harness, captured = _heatmap_harness()
    visualizer = harness()
    visualizer.output_dir = '/tmp'
    point = {
        'median_raw_kernel_ns': 1000.0,
        'mean_delta_ns': 20.0,
        'median_delta_ns_per_word': 0.02,
        'estimated_payload_gbps': 0.5,
        'work_items': 1000,
        'measurement_status': 'measurable',
        'adaptive_measurement_status': 'measurable',
    }
    operators = {
        'B': {'by_word_length': {str(length): dict(point) for length in (8, 16, 32, 64)}},
        'e': {'by_word_length': {str(length): dict(point) for length in (8, 16, 32, 64)}},
    }
    visualizer.create_performance_heatmap(operators, 'full_labels')
    labels = [str(label) for group in captured.get('ylabels', []) for label in group]
    assert any(''.join(label.split()).find('addthespecifiedcharacterbytevaluetothebyteatpositionN(modulo256)') >= 0 for label in labels)
    assert any(''.join(label.split()).find('title-casethewordusingthespecifiedcharacterasaseparator') >= 0 for label in labels)
    assert not any('…' in label for label in labels)
