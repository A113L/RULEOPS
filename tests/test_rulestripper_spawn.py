"""Regression coverage for Rulestripper's spawn-safe shared-memory workers."""
from __future__ import annotations

from rulest.token_strip import PackedWordBuffer
from rulest.rulestripper import build_parser, extract_stripper_rules_mp
from rulest.common import is_aggressive_truncation_rule
from rulest import state


def test_rulestripper_cli_aggressive_truncation_defaults_on_with_explicit_opt_out():
    parser = build_parser()
    defaults = parser.parse_args(["base.txt", "target.txt"])
    enabled = parser.parse_args(["base.txt", "target.txt", "--exclude-aggressive-truncation"])
    disabled = parser.parse_args(["base.txt", "target.txt", "--no-exclude-aggressive-truncation"])
    assert defaults.exclude_aggressive_truncation is True
    assert enabled.exclude_aggressive_truncation is True
    assert disabled.exclude_aggressive_truncation is False


def test_rulestripper_spawn_uses_shared_ranges_and_closes_cleanly(tmp_path):
    base_path = tmp_path / "base.txt"
    target_path = tmp_path / "target.txt"
    base_path.write_text("password\nadmin\nhello\n", encoding="utf-8")
    target_path.write_text("drowssap\nhello\n", encoding="utf-8")

    base = PackedWordBuffer.from_file(base_path, lowercase=True)
    target = PackedWordBuffer.from_file(target_path)
    try:
        rules = extract_stripper_rules_mp(
            target,
            base,
            max_depth=2,
            min_stem_len=4,
            max_leet_ambiguity=2,
            workers=2,
            chunk_size=1,
            enable_new_modes=True,
            start_method="spawn",
        )
        assert "r" in rules
    finally:
        target.close()
        base.close()


def test_rulestripper_spawn_skips_unused_postings_when_enhanced_modes_disabled(tmp_path):
    base_path = tmp_path / "base.txt"
    target_path = tmp_path / "target.txt"
    base_path.write_text("password\nadmin\n", encoding="utf-8")
    target_path.write_text("drowssap\n", encoding="utf-8")
    base = PackedWordBuffer.from_file(base_path, lowercase=True)
    target = PackedWordBuffer.from_file(target_path)
    try:
        rules = extract_stripper_rules_mp(
            target, base, max_depth=2, min_stem_len=4,
            workers=2, chunk_size=1, enable_new_modes=False,
            start_method="spawn",
        )
        assert "r" in rules
    finally:
        target.close()
        base.close()


def test_rulestripper_spawn_excludes_aggressive_truncation_by_default(tmp_path):
    """The library-level Rulestripper API uses the same enabled-by-default policy."""
    base_path = tmp_path / "base-default.txt"
    target_path = tmp_path / "target-default.txt"
    base_path.write_text("password\n", encoding="utf-8")
    target_path.write_text("sswor\npassd\npasswor\n", encoding="utf-8")

    base = PackedWordBuffer.from_file(base_path, lowercase=True)
    target = PackedWordBuffer.from_file(target_path)
    try:
        rules = extract_stripper_rules_mp(
            target,
            base,
            max_depth=2,
            min_stem_len=4,
            max_leet_ambiguity=2,
            workers=2,
            chunk_size=1,
            enable_new_modes=True,
            start_method="spawn",
        )
        assert rules
        assert not [rule for rule in rules if is_aggressive_truncation_rule(rule)]
    finally:
        state.set_exclude_aggressive_truncation(False)
        target.close()
        base.close()


def test_rulestripper_spawn_excludes_aggressive_truncation_from_generated_chains(tmp_path):
    """The standalone Rulestripper filter must reach Windows-style spawn workers."""
    base_path = tmp_path / "base.txt"
    target_path = tmp_path / "target.txt"
    base_path.write_text("password\n", encoding="utf-8")
    # These words produce position-parameterized range/truncation candidates
    # from password (for example O43/O71); the filter must remove every one.
    target_path.write_text("sswor\npassd\npasswor\n", encoding="utf-8")

    base = PackedWordBuffer.from_file(base_path, lowercase=True)
    target = PackedWordBuffer.from_file(target_path)
    try:
        unfiltered = extract_stripper_rules_mp(
            target,
            base,
            max_depth=2,
            min_stem_len=4,
            max_leet_ambiguity=2,
            workers=2,
            chunk_size=1,
            enable_new_modes=True,
            start_method="spawn",
            exclude_aggressive_truncation=False,
        )
        assert any(is_aggressive_truncation_rule(rule) for rule in unfiltered)

        rules = extract_stripper_rules_mp(
            target,
            base,
            max_depth=2,
            min_stem_len=4,
            max_leet_ambiguity=2,
            workers=2,
            chunk_size=1,
            enable_new_modes=True,
            start_method="spawn",
            exclude_aggressive_truncation=True,
        )
        assert rules
        assert not [rule for rule in rules if is_aggressive_truncation_rule(rule)]
    finally:
        state.set_exclude_aggressive_truncation(False)
        target.close()
        base.close()
