"""Regression checks for Aether's isolated pN direct-output fast path."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _kernel_source() -> str:
    tree = ast.parse((ROOT / "programs" / "aether.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "OPENCL_KERNEL_SOURCE"
            for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            assert isinstance(value, str)
            return value
    raise AssertionError("OPENCL_KERNEL_SOURCE assignment was not found")


def test_aether_has_direct_path_only_for_single_command_pn() -> None:
    source = _kernel_source()
    assert "rules[rule_offset] == (uchar)'p'" in source
    assert "rules[rule_offset + 2] == (uchar)0" in source
    assert "times > 0 && direct_word_len > 0" in source
    assert "direct_out_len < max_result_len" in source
    assert "uint total_work_items = num_words * num_rules" in source
    assert "results[output_pos * total_work_items + global_id]" in source
    assert "results[direct_out_len * total_work_items + global_id] = (uchar)0" in source
    assert "// Multi-command rules deliberately remain on the full interpreter path." in source


def test_aether_operator_report_keeps_sampled_pn_variants() -> None:
    source = (ROOT / "programs" / "aether.py").read_text(encoding="utf-8")
    assert "'sampled_commands': list(sampled_commands[operator])" in source
    assert "'variant_measurements': variant_measurements" in source
