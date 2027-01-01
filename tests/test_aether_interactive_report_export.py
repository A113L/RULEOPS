import ast
import json
import os
import re
import sys
from datetime import datetime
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
    methods = [
        node for node in original_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in {"_relative_tier_specs", "_relative_performance_tiers", "_rule_base36", "_describe_operator_signature", "_describe_hashcat_rule", "create_interactive_report"}
    ]
    reduced_class = ast.ClassDef(
        name="VisualizationHarness",
        bases=[],
        keywords=[],
        body=methods,
        decorator_list=[],
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            reduced_class,
        ],
        type_ignores=[],
    )
    namespace = {
        "List": list,
        "Tuple": tuple,
        "Dict": dict,
        "Any": object,
        "np": np,
        "json": json,
        "datetime": datetime,
        "os": os,
        "Colors": SimpleNamespace(YELLOW="", GREEN="", END=""),
        "_parse_rule": _parse_rule,
    }
    exec(compile(ast.fix_missing_locations(module), str(source_path), "exec"), namespace)
    return namespace["VisualizationHarness"]


def test_interactive_report_exports_configured_number_of_fastest_rules(tmp_path):
    harness = _visualization_harness()
    visualizer = harness()
    visualizer.output_dir = str(tmp_path)
    performance = [
        ("u", {"gpu_kernel_time_seconds": 7e-6, "gpu_operations_per_sec": 100, "gpu_kernel_metrics": {"p95_time": 8e-6, "iqr_time": 1e-6, "sample_size": 150, "cv_percent": 2.0, "ci95_low_time": 6.8e-6, "ci95_high_time": 7.2e-6}}),
        ("l", {"gpu_kernel_time_seconds": 9e-6, "gpu_operations_per_sec": 300}),
        ("$1", {"gpu_kernel_time_seconds": 12e-6, "gpu_operations_per_sec": 200}),
    ]

    visualizer.create_interactive_report(
        performance,
        "sample_rules",
        default_export_rule_count=2,
    )

    report_path = tmp_path / "sample_rules_interactive.html"
    html = report_path.read_text(encoding="utf-8")
    match = re.search(
        r'<script id="report-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert match, "HTML report must contain its embedded report data"
    payload = json.loads(match.group(1))

    assert payload["meta"]["default_export_rule_count"] == 2
    assert 'id="export-count"' in html
    assert 'id="export-fastest"' in html
    assert "rankedRules.slice(0,count)" in html
    assert "fastest_${count}_rules" in html
    assert "Absolute GPU Kernel Latency Bands" in html
    assert "Relative GPU Performance Tiers" not in html
    assert "renderHistogram" in html and "renderPie" not in html
    assert payload["tiers"][0]["label"] == "≤10 µs"
    assert payload["tiers"][1]["label"] == ">10–15 µs"
    assert payload["tiers"][2]["label"] == ">15 µs"
    assert payload["tiers"][0]["count"] == 2
    assert payload["tiers"][1]["count"] == 1
    assert payload["tiers"][2]["count"] == 0
    assert "95% CI (median)" in html and "P95" in html and "IQR" in html and "Samples" in html
    fastest = payload["tiers"][0]["rules"][0]
    assert fastest["gpu_kernel_sample_count"] == 150
    assert fastest["p95_gpu_kernel_time_us"] == 8.0
    assert fastest["ci95_low_gpu_kernel_time_us"] == 6.8


def test_web_command_passes_custom_export_count_even_without_optimizer(tmp_path):
    source_path = ROOT / "programs" / "app.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "build_aether_command"
    )

    def int_option(options, key, default, minimum, maximum):
        value = int(options.get(key, default))
        if value < minimum or value > maximum:
            raise ValueError(key)
        return value

    namespace = {
        "Path": Path,
        "sys": sys,
        "ROOT": tmp_path,
        "UPLOADS_META": {"aether_files": []},
        "MAX_AETHER_FILES": 12,
        "_int_option": int_option,
        "_float_option": lambda options, key, default, minimum, maximum: float(options.get(key, default)),
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source_path), "exec"), namespace)

    rule_path = tmp_path / "source.rule"
    rule_path.write_text("u\n", encoding="utf-8")
    namespace["UPLOADS_META"]["aether_files"] = [{"path": str(rule_path), "name": "source.rule"}]

    command, _ = namespace["build_aether_command"](
        {"max_optimize_rules": 137, "visualize": True, "optimize": False},
        tmp_path / "run",
    )

    flag_index = command.index("--max-optimize-rules")
    assert command[flag_index + 1] == "137"
    assert "--optimize" not in command


def test_web_form_always_sends_manual_export_count():
    source = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    options_start = source.index("function utilityOptions(tool)")
    options_end = source.index("if (tool === 'rulestripper')", options_start)
    aether_options = source[options_start:options_end]
    count_assignment = "max_optimize_rules: readUtilityNumber('aether-max-optimize-rules', 'Max rules to optimize')"
    assert count_assignment in aether_options
    assert aether_options.index(count_assignment) < aether_options.index("if (options.optimize)")


def test_latency_bands_use_fixed_absolute_boundaries():
    visualizer = _visualization_harness()()
    counts, labels, _colors = visualizer._relative_performance_tiers([10.0, 10.1, 15.0, 15.1])
    assert labels == ["≤10 µs", ">10–15 µs", ">15 µs"]
    assert counts == [1, 2, 1]


def test_interactive_operator_table_keeps_semantics_ci_and_workload_reason(tmp_path):
    harness = _visualization_harness()
    visualizer = harness()
    visualizer.output_dir = str(tmp_path)
    visualizer.create_interactive_report(
        [("u", {"gpu_kernel_time_seconds": 7e-6, "gpu_operations_per_sec": 100})],
        "operator_details",
        operator_performance={
            "o": {
                "by_word_length": {
                    "16": {
                        "reference_command": "o7e",
                        "reference_measurement": {
                            "success": True,
                            "work_items": 1_000,
                            "operator": {"median_ns": 1_200.0},
                            "paired_delta": {
                                "mean_ns": 350.0,
                                "median_ns": 300.0,
                                "ci95_low_ns": 200.0,
                                "ci95_high_ns": 410.0,
                            },
                            "estimated_payload_gbps": 0.75,
                            "measurement_status": "measurable",
                            "sample_count": 100,
                            "workload_selection_reason": "fixed reference workload",
                        },
                    }
                }
            }
        },
    )
    html = (tmp_path / "operator_details_interactive.html").read_text(encoding="utf-8")
    payload_match = re.search(
        r'<script id="report-data" type="application/json">(.*?)</script>', html, re.DOTALL
    )
    assert payload_match
    payload = json.loads(payload_match.group(1))
    row = payload["operator_rows"][0]
    assert row["description"] == "overwrite byte position 7 with character 'e'"
    assert row["ci95_low_ns"] == 200.0 and row["ci95_high_ns"] == 410.0
    assert row["selection_reason"] == "fixed reference workload"
    assert "95% CI (Δ)" in html and "ns/input-byte" in html and "Workload selection" in html
    assert "row.delta_median_ns" in html
