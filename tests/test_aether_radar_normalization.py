import ast
import os
import textwrap
from pathlib import Path
from types import SimpleNamespace

from utilities.aether_validation import _parse_rule

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _visualization_harness():
    source_path = ROOT / "programs" / "aether.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    original_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "VisualizationEngine"
    )
    wanted = {"_literal_rule_command", "_rule_base36", "_describe_operator_signature", "_describe_hashcat_rule", "_wrap_chart_description", "create_performance_radar", "normalize_data"}
    methods = [
        node for node in original_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in wanted
    ]
    harness_class = ast.ClassDef(
        name="RadarHarness", bases=[], keywords=[], body=methods, decorator_list=[]
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            harness_class,
        ],
        type_ignores=[],
    )
    captured = {"plots": [], "filled": 0}

    class FakeLabel:
        def set_parse_math(self, value):
            pass

        def set_fontfamily(self, value):
            pass

        def set_fontsize(self, value):
            pass

    class FakeLegend:
        def get_texts(self):
            return [FakeLabel()]

    class FakeAxis:
        transAxes = object()

        def plot(self, angles, values, *args, **kwargs):
            captured["plots"].append({"values": list(values), "label": kwargs.get("label")})

        def fill(self, *args, **kwargs):
            captured["filled"] += 1

        def set_xticks(self, ticks):
            captured["xticks"] = list(ticks)

        def set_xticklabels(self, labels):
            captured["xticklabels"] = list(labels)

        def set_ylim(self, low, high):
            captured["ylim"] = (low, high)

        def set_yticks(self, ticks):
            captured["yticks"] = list(ticks)

        def set_yticklabels(self, labels):
            captured["yticklabels"] = list(labels)

        def grid(self, *args, **kwargs):
            pass

        def set_title(self, title, **kwargs):
            captured["title"] = title

        def text(self, *args, **kwargs):
            captured["note"] = args[2] if len(args) > 2 else args[0]

        def legend(self, *args, **kwargs):
            return FakeLegend()

    class FakeFigure:
        def subplots_adjust(self, **kwargs):
            pass

        def savefig(self, path, **kwargs):
            captured["save_path"] = path

    class FakePlot:
        @staticmethod
        def subplots(**kwargs):
            return FakeFigure(), FakeAxis()

        @staticmethod
        def savefig(path, **kwargs):
            captured["save_path"] = path

        @staticmethod
        def close(fig=None):
            pass

    namespace = {
        "List": list,
        "Tuple": tuple,
        "Dict": dict,
        "np": np,
        "plt": FakePlot,
        "os": os,
        "Colors": SimpleNamespace(GREEN="", END=""),
        "_parse_rule": _parse_rule,
        "textwrap": textwrap,
        "re": __import__("re"),
    }
    exec(compile(ast.fix_missing_locations(module), str(source_path), "exec"), namespace)
    return namespace["RadarHarness"], captured


def test_normalize_data_uses_0_to_100_and_correct_direction():
    harness, _ = _visualization_harness()
    visualizer = harness()

    assert visualizer.normalize_data([10, 20, 30]) == [0.0, 50.0, 100.0]
    assert visualizer.normalize_data([10, 20, 30], invert=True) == [100.0, 50.0, 0.0]


def test_normalize_data_ties_and_non_finite_measurements():
    harness, _ = _visualization_harness()
    visualizer = harness()

    assert visualizer.normalize_data([5, 5, 5]) == [100.0, 100.0, 100.0]
    assert visualizer.normalize_data([float("nan"), float("inf")]) == [0.0, 0.0]
    assert visualizer.normalize_data([5, float("nan")]) == [100.0, 0.0]


def test_radar_chart_uses_quality_scores_and_shows_equal_weight_mean(tmp_path):
    harness, captured = _visualization_harness()
    visualizer = harness()
    visualizer.output_dir = str(tmp_path)

    visualizer.create_performance_radar(
        [
            (
                "R9",
                {
                    "gpu_kernel_time_seconds": 10e-6,
                    "gpu_operations_per_sec": 1_000_000,
                    "metrics": {"cv_percent": 10.0},
                },
            ),
            (
                "*09",
                {
                    "gpu_kernel_time_seconds": 30e-6,
                    "gpu_operations_per_sec": 3_000_000,
                    "metrics": {"cv_percent": 30.0},
                },
            ),
        ],
        "sample",
    )

    # time and CV are lower-is-better; throughput is higher-is-better.
    assert captured["plots"][0]["values"] == [100.0, 0.0, 100.0, 100.0]
    assert captured["plots"][1]["values"] == [0.0, 100.0, 0.0, 0.0]
    assert "mean 67/100" in captured["plots"][0]["label"]
    assert "mean 33/100" in captured["plots"][1]["label"]
    assert captured["ylim"] == (0, 100)
    assert captured["yticks"] == [0, 20, 40, 60, 80, 100]
    assert "Relative Scores" in captured["title"]
    assert "compare legend mean scores, not polygon area" in captured["note"]


def test_radar_legend_keeps_complete_wrapped_rule_descriptions(tmp_path):
    harness, captured = _visualization_harness()
    visualizer = harness()
    visualizer.output_dir = str(tmp_path)
    rule = 'A2"a-long-inserted-string"$!'
    visualizer.create_performance_radar(
        [(rule, {"gpu_kernel_time_seconds": 10e-6, "gpu_operations_per_sec": 1_000_000, "metrics": {"cv_percent": 10.0}})],
        "full_description",
    )
    label = captured["plots"][0]["label"]
    assert 'insert string' in label
    assert 'a-long-inserted-string' in label
    assert 'append character' in label
    assert '…' not in label
