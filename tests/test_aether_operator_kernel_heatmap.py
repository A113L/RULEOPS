import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _operator_benchmark_harness(parse_rule):
    source_path = ROOT / "programs" / "aether.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    original_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "RulePerformanceTester"
    )
    method = next(
        node for node in original_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "benchmark_individual_operators"
    )
    harness_class = ast.ClassDef(
        name="OperatorBenchmarkHarness",
        bases=[],
        keywords=[],
        body=[method],
        decorator_list=[],
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            harness_class,
        ],
        type_ignores=[],
    )
    namespace = {
        "List": list,
        "Dict": dict,
        "Any": object,
        "np": np,
        "_parse_rule": parse_rule,
        "Colors": SimpleNamespace(CYAN="", YELLOW="", END=""),
    }
    exec(compile(ast.fix_missing_locations(module), str(source_path), "exec"), namespace)
    return namespace["OperatorBenchmarkHarness"]


def _heatmap_harness():
    source_path = ROOT / "programs" / "aether.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    original_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "VisualizationEngine"
    )
    method = next(
        node for node in original_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "create_performance_heatmap"
    )
    harness_class = ast.ClassDef(
        name="HeatmapHarness",
        bases=[],
        keywords=[],
        body=[method],
        decorator_list=[],
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            harness_class,
        ],
        type_ignores=[],
    )

    captured = {}

    class FakeAxis:
        transAxes = object()

        def imshow(self, data, **kwargs):
            captured["heatmap_data"] = np.array(data, copy=True)
            captured["imshow_options"] = kwargs
            return "image"

        def text(self, *args, **kwargs):
            captured.setdefault("texts", []).append(args[2] if len(args) > 2 else args[0])

        def set_title(self, title, **kwargs):
            captured["title"] = title

        def set_xticks(self, ticks):
            pass

        def set_yticks(self, ticks):
            pass

    class FakeFigure:
        def subplots_adjust(self, **kwargs):
            captured["subplot_margins"] = kwargs

    class FakePlot:
        @staticmethod
        def subplots(**kwargs):
            captured["figure_size"] = kwargs.get("figsize")
            return FakeFigure(), FakeAxis()

        @staticmethod
        def colorbar(image, ax, label):
            captured["colorbar_label"] = label

        @staticmethod
        def tight_layout():
            pass

        @staticmethod
        def savefig(path, **kwargs):
            captured["save_path"] = path

        @staticmethod
        def close(fig=None):
            pass

    namespace = {
        "Dict": dict,
        "np": np,
        "plt": FakePlot,
        "os": __import__("os"),
        "Colors": SimpleNamespace(GREEN="", END=""),
    }
    exec(compile(ast.fix_missing_locations(module), str(source_path), "exec"), namespace)
    return namespace["HeatmapHarness"], captured


def test_operator_benchmark_subtracts_noop_baseline_and_retains_raw_times():
    def parse_rule(rule_text):
        parsed = [(rule_text[0], rule_text[1:])] if rule_text else []
        return "valid", None, len(parsed), parsed

    harness = _operator_benchmark_harness(parse_rule)
    tester = harness()
    commands = []
    timings = {
        b":": 0.00005,
        b"l": 0.0005,
        b"u1": 0.0001,
        b"u2": 0.0003,
    }

    def fake_measure(command, test_runs):
        commands.append(command)
        return {
            "success": True,
            "gpu_kernel_time_seconds": timings[command],
        }

    tester.test_single_rule_performance = fake_measure
    result = tester.benchmark_individual_operators([b"u1", b"u2", b"l"], test_runs=2)

    assert commands == [b":", b"l", b"u1", b"u2"]
    assert np.isclose(result["u"]["gpu_kernel_time_us"], 150.0)
    assert np.isclose(result["u"]["baseline_adjusted_kernel_time_us"], 150.0)
    assert result["u"]["raw_single_operator_kernel_us"] == 200.0
    assert result["u"]["baseline_noop_kernel_us"] == 50.0
    assert np.isclose(result["u"]["incremental_cost_us"], 150.0)
    assert result["u"]["baseline_adjustment_applied"] is True
    assert np.isclose(result["l"]["gpu_kernel_time_us"], 450.0)
    assert result["l"]["raw_single_operator_kernel_us"] == 500.0
    assert result["l"]["baseline_noop_kernel_us"] == 50.0
    assert "max(0" in result["u"]["measurement"]
    assert result["u"]["raw_measurement"].startswith("mean(single_operator_gpu_kernel_time")


def test_operator_heatmap_subtracts_baseline_from_mean_raw_time_not_mean_of_clipped_variants():
    def parse_rule(rule_text):
        parsed = [(rule_text[0], rule_text[1:])] if rule_text else []
        return "valid", None, len(parsed), parsed

    harness = _operator_benchmark_harness(parse_rule)
    tester = harness()
    # The two sampled variants average to 6.841 µs. Their individual clipped
    # deltas would average to 0.293 µs, which does not match the chart formula
    # max(0, displayed raw mean - shared baseline).
    timings = {
        b":": 7.001e-6,
        b"'": 6.095e-6,
        b"'1": 7.587e-6,
    }
    tester.test_single_rule_performance = lambda command, test_runs: {
        "success": True, "gpu_kernel_time_seconds": timings[command]
    }

    result = tester.benchmark_individual_operators([b"'", b"'1"], test_runs=1)["'"]

    assert np.isclose(result["raw_single_operator_kernel_us"], 6.841)
    assert np.isclose(result["baseline_noop_kernel_us"], 7.001)
    assert np.isclose(result["raw_minus_baseline_us"], -0.160)
    assert result["baseline_adjusted_kernel_time_us"] == 0.0
    assert result["gpu_kernel_time_us"] == 0.0
    assert result["incremental_cost_us"] == 0.0
    assert result["baseline_clipped_variants"] == 1
    assert result["measurement"].startswith("max(0, mean(")


def test_operator_baseline_subtraction_clamps_negative_delta_to_zero():
    def parse_rule(rule_text):
        parsed = [(rule_text[0], rule_text[1:])] if rule_text else []
        return "valid", None, len(parsed), parsed

    harness = _operator_benchmark_harness(parse_rule)
    tester = harness()
    timings = {b":": 0.00005, b"l": 0.00004}
    tester.test_single_rule_performance = lambda command, test_runs: {
        "success": True, "gpu_kernel_time_seconds": timings[command]
    }

    result = tester.benchmark_individual_operators([b"l"], test_runs=1)["l"]
    assert result["gpu_kernel_time_us"] == 0.0
    assert result["raw_single_operator_kernel_us"] == 40.0
    assert result["raw_minus_baseline_us"] == -10.0
    assert result["baseline_clipped_variants"] == 1



def test_operator_benchmark_falls_back_to_raw_when_noop_measurement_fails():
    def parse_rule(rule_text):
        parsed = [(rule_text[0], rule_text[1:])] if rule_text else []
        return "valid", None, len(parsed), parsed

    harness = _operator_benchmark_harness(parse_rule)
    tester = harness()

    def fake_measure(command, test_runs):
        if command == b":":
            return {"success": False, "error": "no-op event profiling unavailable"}
        return {"success": True, "gpu_kernel_time_seconds": 0.0002}

    tester.test_single_rule_performance = fake_measure
    result = tester.benchmark_individual_operators([b"l"], test_runs=1)["l"]

    assert result["gpu_kernel_time_us"] == 200.0
    assert result["raw_single_operator_kernel_us"] == 200.0
    assert result["baseline_adjustment_applied"] is False
    assert result["baseline_noop_kernel_us"] is None
    assert result["baseline_adjusted_kernel_time_us"] is None

def test_heatmap_plots_baseline_adjusted_kernel_time_and_explains_formula():
    harness, captured = _heatmap_harness()
    visualizer = harness()
    visualizer.output_dir = "/tmp"

    visualizer.create_performance_heatmap(
        {
            "A": {
                "gpu_kernel_time_us": 1.0,
                "raw_single_operator_kernel_us": 8.0,
                "baseline_noop_kernel_us": 7.0,
                "baseline_adjustment_applied": True,
            },
            "B": {
                "gpu_kernel_time_us": 3.0,
                "raw_single_operator_kernel_us": 10.0,
                "baseline_noop_kernel_us": 7.0,
                "baseline_adjustment_applied": True,
            },
        },
        "sample",
    )

    values = captured["heatmap_data"][~np.isnan(captured["heatmap_data"])]
    assert sorted(values.tolist()) == [1.0, 3.0]
    assert captured["colorbar_label"] == "No-op-adjusted GPU Kernel Time (μs)"
    assert "no-op (:) baseline" in captured["title"]
    assert "lower = faster" in captured["title"]
    assert any("host/API launch overhead" in note for note in captured["texts"])
    assert any("Aggregation is performed before subtraction" in note for note in captured["texts"])


def test_sidebar_navigation_uses_title_case_rulest_label():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    nav_start = html.index('id="nav-rulest"')
    nav_end = html.index("</button>", nav_start)
    nav_item = html[nav_start:nav_end]

    assert "title=\"Rulest — rule generation engine\"" in nav_item
    assert "<b>Rulest</b>" in nav_item
    assert "<b>RULEST</b>" not in nav_item


def test_operator_heatmap_uses_wide_dynamic_grid_and_expands_export_canvas():
    harness, captured = _heatmap_harness()
    visualizer = harness()
    visualizer.output_dir = "/tmp"
    operators = {
        f"op{i:02d}": {
            "gpu_kernel_time_us": float(i + 1),
            "raw_single_operator_kernel_us": float(i + 8),
            "baseline_noop_kernel_us": 7.0,
            "baseline_adjustment_applied": True,
        }
        for i in range(20)
    }

    visualizer.create_performance_heatmap(operators, "layout")

    # 20 operators use an exact 5-column x 4-row grid, filling every cell
    # instead of leaving a blank final row/column in a square layout.
    assert captured["heatmap_data"].shape == (4, 5)
    assert np.count_nonzero(~np.isnan(captured["heatmap_data"])) == 20
    assert captured["imshow_options"]["aspect"] == "auto"
    assert captured["figure_size"][0] >= 5 * 1.8 + 1.2
    assert captured["figure_size"][1] >= 4 * 1.5 + 2.2
    assert captured["subplot_margins"] == {
        "left": 0.015, "right": 0.94, "top": 0.88, "bottom": 0.12
    }
