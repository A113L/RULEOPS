"""Regression tests for in-field rule counts in Aether and Ranker CELF."""
from pathlib import Path
import ast
import __future__
import csv

ROOT = Path(__file__).resolve().parents[1]


def _load_count_functions():
    source = (ROOT / "programs" / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    wanted = {"count_aether_rules", "count_ranker_candidate_rules", "count_ranker_csv_candidates"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {node.name for node in nodes} == wanted
    namespace = {"Path": Path, "csv": csv}
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, "programs/app.py", "exec", flags=__future__.annotations.compiler_flag), namespace)
    return namespace


def test_aether_rule_counter_counts_active_lines_and_ignores_comments(tmp_path):
    functions = _load_count_functions()
    source = tmp_path / "aether.rule"
    source.write_text("# comment\n\n$1\n:\nc @0 vD|\n", encoding="utf-8")
    assert functions["count_aether_rules"](source) == 3


def test_ranker_rule_counter_excludes_noop_and_comments(tmp_path):
    functions = _load_count_functions()
    source = tmp_path / "ranker.rule"
    source.write_text("# comment\n\n:\n$1\nc @0 vD|\n", encoding="utf-8")
    assert functions["count_ranker_candidate_rules"](source) == 2


def test_ranker_csv_counter_counts_nonempty_rule_data_rows(tmp_path):
    functions = _load_count_functions()
    source = tmp_path / "ranking.csv"
    source.write_text(
        'Rank,Combined_Score,Rule_Data\n'
        '1,100,"$1"\n'
        '2,50,""\n'
        '3,25,"c @0 vD|"\n',
        encoding="utf-8",
    )
    assert functions["count_ranker_csv_candidates"](source) == 2


def test_count_fields_are_rendered_inside_both_limit_inputs():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert 'id="aether-max-test-rules-count"' in html
    assert 'id="opt-candidates-count"' in html
    assert 'class="input-suffix rule-count-field"' in html
    assert "function updateAetherRuleCountHint()" in js
    assert "function updateCandidateLimitCount()" in js
    assert "file.rule_count" in js
    assert "file.candidate_count" in js
    assert "rule_count: result.rule_count, candidate_count: result.candidate_count" in js


def test_server_returns_rule_count_metadata_in_uploads_and_status_snapshots():
    app = (ROOT / "programs" / "app.py").read_text(encoding="utf-8")
    assert 'meta["rule_count"] = count_aether_rules(stored)' in app
    assert 'meta["candidate_count"] = count_ranker_candidate_rules(stored)' in app
    assert 'meta["candidate_count"] = count_ranker_csv_candidates(stored)' in app
    assert '"candidate_count"' in app
    assert '"rule_count", "candidate_count"' in app
