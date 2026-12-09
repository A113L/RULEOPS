from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_web_defaults_to_unbounded_greedy_celf_not_frequency():
    app_js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    index_html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "select_mode: 'greedy', select_budget: 0" in app_js
    start = index_html.index('id="select_mode"')
    end = index_html.index("</select>", start)
    select_markup = index_html[start:end]
    assert '<option value="greedy" selected>' in select_markup
    assert 'value="frequency"' in select_markup
    assert "Selection budget 0 = unlimited" in index_html
    assert "select-greedy-default=20261209a" in index_html


def test_cli_defaults_to_greedy_and_topn_cap_is_separate_from_celf():
    cli = (ROOT / "rulest" / "cli.py").read_text(encoding="utf-8")
    assert "choices=['frequency', 'greedy'], default='greedy'" in cli
    assert "'--select-budget', type=int, default=0" in cli
    assert "This limits seed injection only, not the final CELF-selected ruleset." in cli
    assert "Input candidate pool:" in cli
    assert "marginal-coverage saturation (no remaining positive exact gain)" in cli
