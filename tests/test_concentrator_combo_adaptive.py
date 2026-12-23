from pathlib import Path

import pytest

from programs import concentrator as concentrator
from programs import app


def test_adaptive_pool_size_tracks_target_and_respects_cap():
    pool = concentrator.estimate_adaptive_combo_pool_size(
        target=100_000, min_len=1, max_len=3, max_pool_size=96, headroom=1.35
    )
    assert pool == 51
    assert pool <= 96
    assert concentrator.estimate_adaptive_combo_pool_size(
        target=2_000_000, min_len=1, max_len=3,
        max_pool_size=80, headroom=1.35,
    ) == 80
    assert concentrator.estimate_adaptive_combo_pool_size(
        target=1, min_len=1, max_len=3,
        max_pool_size=96, headroom=1.0,
    ) == 16


def test_operator_pool_can_blend_occurrence_and_per_line_presence(monkeypatch):
    monkeypatch.setenv("CONCENTRATOR_CELF_FEEDBACK", "")
    operators = [("$1", 3000), ("$2", 4), ("l", 1), ("u", 1), ("c", 1)]
    rules = {
        "$1$1$1$1$1$1$1$1$1$1": 1,
        "$2": 1,
        "$2l": 1,
        "$2u": 1,
    }

    occurrence_only = concentrator.build_weighted_combo_pool(
        operators, max_pool_size=1, full_rule_counts=rules, presence_mix=0.0
    )
    presence_only = concentrator.build_weighted_combo_pool(
        operators, max_pool_size=1, full_rule_counts=rules, presence_mix=1.0
    )

    assert occurrence_only == ["$1"]
    assert presence_only == ["$2"]




def test_presence_counts_are_gathered_during_the_existing_rule_parse(tmp_path):
    source = tmp_path / "presence.rule"
    source.write_text("$1$1$1\n$1$1$1\n$2\n", encoding="utf-8")
    occurrence, rules, comments, presence = concentrator.process_single_file(
        str(source), 255, include_presence=True
    )
    assert occurrence["$1"] == 6
    assert occurrence["$2"] == 1
    assert rules["$1$1$1"] == 2
    assert comments == 0
    assert presence["$1"] == 2
    assert presence["$2"] == 1


def test_exploration_reserves_budget_for_less_probable_combinations(monkeypatch):
    monkeypatch.setattr(concentrator, "memory_intensive_operation_warning", lambda *_args: True)
    monkeypatch.setattr(concentrator, "build_crack_synthetic_corpus", lambda: {})
    logs = []
    monkeypatch.setattr(concentrator, "print_info", logs.append)
    monkeypatch.setattr(concentrator, "print_success", logs.append)
    monkeypatch.setattr(concentrator, "print_warning", logs.append)

    operators = ["l", "u", "$1", "$2"]
    start_weights = {op: (0.97 if op == "l" else 0.01) for op in operators}
    trans_weights = {
        left: {right: (0.97 if right == "l" else 0.01) for right in operators}
        for left in operators
    }
    no_exploration = concentrator.generate_rules_weighted(
        operators, 2, 2, start_weights, trans_weights, 8, exploration_share=0.0
    )
    with_exploration = concentrator.generate_rules_weighted(
        operators, 2, 2, start_weights, trans_weights, 8, exploration_share=0.5
    )

    assert len(no_exploration) == 8
    assert len(with_exploration) == 8
    assert set(with_exploration) != set(no_exploration)
    assert any("exploration=" in line and "exploration=0," not in line for line in logs)


def test_combo_tuning_is_validated_and_defaults_are_stable():
    assert app._concentrator_combo_tuning({}) == {
        "auto_pool": False,
        "presence_mix": 0.0,
        "exploration_share": 0.0,
    }
    assert app._concentrator_combo_tuning({
        "combo_auto_pool": False,
        "combo_presence_mix": 0.5,
        "combo_exploration_share": 0.3,
    }) == {
        "auto_pool": False,
        "presence_mix": 0.5,
        "exploration_share": 0.3,
    }
    with pytest.raises(ValueError, match="boolean"):
        app._concentrator_combo_tuning({"combo_auto_pool": "false"})
    with pytest.raises(ValueError, match="0.5"):
        app._concentrator_combo_tuning({"combo_exploration_share": 0.75})


def test_combo_ui_exposes_new_adaptive_controls():
    root = app.ROOT
    html = (root / "web" / "index.html").read_text(encoding="utf-8")
    js = (root / "web" / "app.js").read_text(encoding="utf-8")
    assert 'id="conc_combo_auto_pool"' in html
    assert 'id="conc_combo_auto_pool" checked' not in html
    assert 'id="conc_combo_presence_mix"' in html
    assert 'id="conc_combo_exploration_share"' in html
    assert 'id="conc_combo_pool_limit_label">Operator pool ceiling</span>' in html
    assert 'id="conc-combo-pool-estimate"' in html
    assert "Maximum operator pool size" not in html + js
    assert "updateConcentratorComboPoolHint" in js
    assert "conc_combo_auto_pool" in js
    assert "combo_auto_pool" in js
    assert "combo_presence_mix" in js
    assert "combo_exploration_share" in js


def test_combo_mode_rejects_out_of_range_exploration_setting(tmp_path, monkeypatch):
    source = tmp_path / "input.rule"
    source.write_text(":\nl\n", encoding="utf-8")
    monkeypatch.setattr(
        app,
        "UPLOADS_META",
        {"concentrator_files": [{"path": source, "name": source.name, "size": source.stat().st_size}]},
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(ValueError, match="0.5"):
        app.build_concentrator_command(
            "combo", {"combo_exploration_share": 0.9}, run_dir
        )


def test_version_remains_292():
    assert (app.ROOT / "VERSION").read_text(encoding="utf-8").strip() == "2.9.2"


def test_legacy_defaults_keep_adaptive_options_opt_in(monkeypatch):
    monkeypatch.delenv("CONCENTRATOR_COMBO_AUTO_POOL", raising=False)
    monkeypatch.delenv("CONCENTRATOR_COMBO_PRESENCE_MIX", raising=False)
    monkeypatch.delenv("CONCENTRATOR_COMBO_EXPLORATION_SHARE", raising=False)
    assert app._concentrator_combo_tuning({}) == {
        "auto_pool": False,
        "presence_mix": 0.0,
        "exploration_share": 0.0,
    }
    assert concentrator.estimate_adaptive_combo_pool_size(
        100_000, 1, 3, 96, 1.35
    ) == 51  # still available when explicitly enabled


def test_operator_pool_limit_is_256_and_default_remains_160():
    assert app._int_option({"combo_pool_size": 256}, "combo_pool_size", 160, 16, 256) == 256
    assert app._int_option({}, "combo_pool_size", 160, 16, 256) == 160
    html = (app.ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (app.ROOT / "web" / "app.js").read_text(encoding="utf-8")
    workflow = (app.ROOT / "programs" / "cli" / "concentrator_celf_workflow.py").read_text(encoding="utf-8")
    concentrator_source = (app.ROOT / "programs" / "concentrator.py").read_text(encoding="utf-8")
    assert 'id="conc_combo_pool_size" type="number" min="16" max="256" value="160"' in html
    assert "cap > 256" in js
    assert "combo_pool_size > 256" in js
    assert "16 <= pool_size <= 256" in workflow
    assert "min(256, int(os.environ.get('CONCENTRATOR_POOL_SIZE', '160')))" in concentrator_source
