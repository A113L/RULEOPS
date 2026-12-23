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
        "Colors": SimpleNamespace(CYAN="", END=""),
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
        def imshow(self, data, **kwargs):
            captured["heatmap_data"] = np.array(data, copy=True)
            return "image"

        def text(self, *args, **kwargs):
            pass

        def set_title(self, title, **kwargs):
            captured["title"] = title

        def set_xticks(self, ticks):
            pass

        def set_yticks(self, ticks):
            pass

    class FakeFigure:
        pass

    class FakePlot:
        @staticmethod
        def subplots(**kwargs):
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


def test_operator_benchmark_keeps_noop_baseline_but_heatmap_metric_is_raw_kernel_time():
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
    assert result["u"]["gpu_kernel_time_us"] == 200.0
    assert result["u"]["raw_single_operator_kernel_us"] == 200.0
    assert result["u"]["baseline_noop_kernel_us"] == 50.0
    assert np.isclose(result["u"]["incremental_cost_us"], 150.0)
    assert result["l"]["gpu_kernel_time_us"] == 500.0
    assert result["l"]["baseline_noop_kernel_us"] == 50.0
    assert result["u"]["measurement"].startswith("mean(single_operator_gpu_kernel_time")
    assert result["u"]["diagnostic_measurement"].startswith("mean(single_operator_gpu_kernel_time - noop")


def test_heatmap_plots_kernel_time_not_legacy_incremental_cost():
    harness, captured = _heatmap_harness()
    visualizer = harness()
    visualizer.output_dir = "/tmp"

    visualizer.create_performance_heatmap(
        {
            "A": {"gpu_kernel_time_us": 8.0, "incremental_cost_us": 1.0},
            "B": {"gpu_kernel_time_us": 3.0, "incremental_cost_us": 100.0},
        },
        "sample",
    )

    values = captured["heatmap_data"][~np.isnan(captured["heatmap_data"])]
    assert sorted(values.tolist()) == [3.0, 8.0]
    assert captured["colorbar_label"] == "GPU Kernel Time (μs)"
    assert "OpenCL event START..END" in captured["title"]
    assert "no-op" not in captured["title"].lower()


def test_sidebar_navigation_uses_title_case_rulest_label():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    nav_start = html.index('id="nav-rulest"')
    nav_end = html.index("</button>", nav_start)
    nav_item = html[nav_start:nav_end]

    assert "title=\"Rulest — rule generation engine\"" in nav_item
    assert "<b>Rulest</b>" in nav_item
    assert "<b>RULEST</b>" not in nav_item
