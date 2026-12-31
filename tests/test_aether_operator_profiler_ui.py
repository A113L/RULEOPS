import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _build_command_harness(tmp_path):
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

    def float_option(options, key, default, minimum, maximum):
        value = float(options.get(key, default))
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
        "_float_option": float_option,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source_path), "exec"), namespace)
    source_rule = tmp_path / "sample.rule"
    source_rule.write_text("p1\n", encoding="utf-8")
    namespace["UPLOADS_META"]["aether_files"] = [{"path": str(source_rule), "name": "sample.rule"}]
    return namespace["build_aether_command"]


def test_aether_ui_exposes_adaptive_operator_profiler_settings_and_baseline():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert 'id="aether-profile-operators" type="checkbox"' in html
    assert 'id="aether-operator-profile-settings"' in html and 'hidden aria-hidden="true"' in html
    for element_id in (
        "aether-operator-target-us",
        "aether-operator-min-samples",
        "aether-operator-max-samples",
        "aether-operator-warmup",
        "aether-operator-max-words",
    ):
        assert f'id="{element_id}"' in html
    assert 'id="aether-max-words" type="number" min="1" max="1000000" value="1000"' in html
    assert 'id="aether-iterations" type="number" min="1" max="100000" value="50"' in html
    assert 'id="aether-raw-sample-count" aria-live="polite">150</output>' in html
    assert 'id="aether-raw-sample-plan"' in html
    assert '<span>Independent runs (groups)</span>' in html
    assert 'id="aether-test-runs" type="number" min="1" max="50" value="3"' in html
    assert '150 raw OpenCL event samples per rule' in html
    assert 'Enter 150 here conceptually as the total; do not enter it into Independent runs.' in html
    assert "8 / 16 / 32 / 64 bytes" in html or "8 / 16 / 32 / 64-byte inputs" in html
    assert "1k / 25k / 100k / 500k / 1M" in html
    assert "4 standard charts · optional operator profiler" in html
    assert "every operator/length keeps a 1,000-word paired measurement" in html
    assert "OFF by default" in html


def test_aether_ui_submits_profile_settings_and_gallery_knows_all_operator_heatmaps():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    for field in (
        "profile_operators: $('aether-profile-operators').checked",
        "options.operator_target_us = readUtilityFloat('aether-operator-target-us'",
        "options.operator_min_samples = readUtilityNumber('aether-operator-min-samples'",
        "options.operator_max_samples = readUtilityNumber('aether-operator-max-samples'",
        "options.operator_warmup_launches = readUtilityNumber('aether-operator-warmup'",
        "options.operator_max_words = readUtilityNumber('aether-operator-max-words'",
    ):
        assert field in js
    for suffix in (
        "_operator_latency_heatmap.png",
        "_operator_incremental_heatmap.png",
        "_operator_normalized_heatmap.png",
        "_operator_throughput_heatmap.png",
        "_heatmap.png",
    ):
        assert suffix in js
    # Gallery uses each image's native dimensions instead of forcing a shared 16:9 box.
    assert "description: kind ? kind.description : 'Open the full-resolution chart to inspect its data.'" in js
    assert "img.naturalWidth / img.naturalHeight" in js
    assert "aether-chart-thumb--wide" in js
    assert "aether-chart-description" in js
    assert "Classic operator heatmap (v2.9.2)" in js
    assert "function updateAetherOperatorProfileControls()" in js
    assert "function updateAetherRawSamplePlan()" in js
    assert "iterations × ${runs} independent run" in js
    assert "aether-raw-sample-count" in js
    assert "Raw samples per rule" in js or "raw OpenCL event samples per rule" in js
    assert "This is not the total raw sample count" in html
    assert "150 raw samples per rule" in js
    assert "change “Iterations per run”" in js


def test_aether_web_command_passes_profile_options_and_preserves_full_rule_1000_word_default(tmp_path):
    builder = _build_command_harness(tmp_path)
    command, _ = builder(
        {
            "profile_operators": True,
            "operator_target_us": 350.5,
            "operator_min_samples": 150,
            "operator_max_samples": 750,
            "operator_warmup_launches": 80,
            "operator_max_words": 500_000,
            "visualize": True,
        },
        tmp_path / "run",
    )
    assert "--profile-operators" in command
    expected = {
        "--max-words": "1000",
        "--operator-target-us": "350.5",
        "--operator-min-samples": "150",
        "--operator-max-samples": "750",
        "--operator-warmup-launches": "80",
        "--operator-max-words": "500000",
    }
    for flag, value in expected.items():
        index = command.index(flag)
        assert command[index + 1] == value


def test_aether_web_command_rejects_max_samples_below_minimum(tmp_path):
    builder = _build_command_harness(tmp_path)
    try:
        builder(
            {"profile_operators": True, "operator_min_samples": 500, "operator_max_samples": 100},
            tmp_path / "run",
        )
    except ValueError as exc:
        assert "Maximum paired samples" in str(exc)
    else:
        raise AssertionError("Expected invalid paired sample range to be rejected")


def test_aether_cli_accepts_configurable_warmup_launches():
    source = (ROOT / "programs" / "aether.py").read_text(encoding="utf-8")
    assert "--operator-warmup-launches" in source
    assert "operator_warmup_launches = max(10, min(1000, args.operator_warmup_launches))" in source
    assert "warmup_count = max(10, min(1000, int(getattr(self, 'operator_warmup_launches', 50))))" in source


def test_aether_web_command_skips_operator_profiling_unless_explicitly_enabled(tmp_path):
    builder = _build_command_harness(tmp_path)
    command, _ = builder({"visualize": True}, tmp_path / "run")
    assert "--max-words" in command and command[command.index("--max-words") + 1] == "1000"
    assert "--profile-operators" not in command
    assert not any(arg.startswith("--operator-") for arg in command)


def test_aether_ui_explains_150_raw_samples_and_rejects_150_as_independent_groups(tmp_path):
    builder = _build_command_harness(tmp_path)
    try:
        builder({"test_runs": 150, "visualize": True}, tmp_path / "run")
    except ValueError as exc:
        message = str(exc)
        assert "Independent runs (groups) must be 1–50" in message
        assert "150 raw samples per rule are 50 iterations × 3 independent runs" in message
    else:
        raise AssertionError("Expected 150 independent groups to be rejected with a semantic explanation")


def test_aether_default_command_produces_150_raw_samples_per_rule(tmp_path):
    builder = _build_command_harness(tmp_path)
    command, _ = builder({"visualize": True}, tmp_path / "run")
    iterations = int(command[command.index("--iterations") + 1])
    groups = int(command[command.index("--test-runs") + 1])
    assert iterations == 50
    assert groups == 3
    assert iterations * groups == 150
