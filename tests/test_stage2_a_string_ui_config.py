from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_stage2_a_string_sampler_controls_are_exposed_in_ui():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    assert 'id="stage2_a_chain_atom_limit"' in html
    assert 'value="8192" id="stage2_a_chain_atom_limit"' in html
    assert 'id="stage2_a_chain_fraction"' in html
    assert 'id="stage2_a_chain_max_a_strings"' in html
    assert '<option value="1" selected>1 A-string</option><option value="2">2 A-strings</option>' in html
    assert 'value="0.15" id="stage2_a_chain_fraction"' in html
    assert "stage2_a_chain_atom_limit: 8192" in js
    assert "stage2_a_chain_fraction: 0.15" in js
    assert "stage2_a_chain_max_a_strings: 1" in js
    assert "['stage2_a_chain_atom_limit', 0, Infinity" in js
    assert "['stage2_a_chain_fraction', 0, 1" in js
    assert "Number.isSafeInteger(Number(config.stage2_a_chain_atom_limit))" in js


def test_build_command_passes_validated_stage2_a_string_options(tmp_path, monkeypatch):
    from programs import app

    base = tmp_path / "base.txt"
    target = tmp_path / "target.txt"
    base.write_text("base\n", encoding="utf-8")
    target.write_text("target\n", encoding="utf-8")
    monkeypatch.setattr(app, "UPLOADS_META", {
        "base": {"path": base}, "target": {"path": target},
        "seed": None, "a_string_payloads": None,
    })

    command, _ = app.build_command({
        "stage2_a_chain_atom_limit": "4096",
        "stage2_a_chain_fraction": "0.2",
        "stage2_a_chain_max_a_strings": "2",
    }, tmp_path / "run")

    assert command[command.index("--stage2-a-chain-atom-limit") + 1] == "4096"
    assert command[command.index("--stage2-a-chain-fraction") + 1] == "0.2"
    assert command[command.index("--stage2-a-chain-max-a-strings") + 1] == "2"


def test_build_command_rejects_invalid_stage2_a_string_options(tmp_path, monkeypatch):
    from programs import app

    base = tmp_path / "base.txt"
    target = tmp_path / "target.txt"
    base.write_text("base\n", encoding="utf-8")
    target.write_text("target\n", encoding="utf-8")
    monkeypatch.setattr(app, "UPLOADS_META", {
        "base": {"path": base}, "target": {"path": target},
        "seed": None, "a_string_payloads": None,
    })

    with pytest.raises(ValueError, match="stage2 a chain atom limit"):
        app.build_command({"stage2_a_chain_atom_limit": "-1"}, tmp_path / "run")
    with pytest.raises(ValueError, match="stage2 a chain fraction"):
        app.build_command({"stage2_a_chain_fraction": "1.01"}, tmp_path / "run")
    with pytest.raises(ValueError, match="stage2 a chain max a strings"):
        app.build_command({"stage2_a_chain_max_a_strings": "3"}, tmp_path / "run")


def test_cli_forwards_stage2_a_string_options_to_existing_environment_controls():
    cli = (ROOT / "rulest" / "cli.py").read_text(encoding="utf-8")
    assert "--stage2-a-chain-atom-limit" in cli
    assert "--stage2-a-chain-fraction" in cli
    assert "--stage2-a-chain-max-a-strings" in cli
    assert "os.environ['RULEST_STAGE2_A_CHAIN_ATOM_LIMIT']" in cli
    assert "os.environ['RULEST_STAGE2_A_CHAIN_FRACTION']" in cli
    assert "os.environ['RULEST_STAGE2_A_CHAIN_MAX_A_STRINGS']" in cli
