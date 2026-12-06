from utilities.hashcat_rule_format import expand_hashcat_rule, format_hashcat_rule


def test_expanded_format_splits_compact_hashcat_operators_without_changing_order():
    compact = "$7$5$5$0 i0ai1m ^to1oi2r $1"
    assert expand_hashcat_rule(compact) == "$7 $5 $5 $0 i0a i1m ^t o1o i2r $1"


def test_expanded_format_preserves_rulest_extended_operators():
    compact = "vT~ B76 vCc BWk hHS"
    assert expand_hashcat_rule(compact) == "vT~ B76 vCc BWk h H S"


def test_expanded_format_is_idempotent_and_line_format_is_unchanged():
    compact = "$1$2 csa@"
    expanded = "$1 $2 c sa@"
    assert expand_hashcat_rule(expanded) == expanded
    assert format_hashcat_rule(compact, "line") == compact
    assert format_hashcat_rule(compact, "expanded") == expanded


def test_concentrator_and_rulest_share_the_same_expansion():
    from programs import concentrator
    sample = "$7$5$5$0 i0ai1m ^to1oi2r $1 vT~ B76"
    assert concentrator.expand_rule(sample) == expand_hashcat_rule(sample)


def test_cli_and_ui_expose_expanded_output_format():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cli = (root / "rulest" / "cli.py").read_text(encoding="utf-8")
    ui = (root / "web" / "index.html").read_text(encoding="utf-8")
    js = (root / "web" / "app.js").read_text(encoding="utf-8")
    app_source = (root / "programs" / "app.py").read_text(encoding="utf-8")
    assert "--output-format" in cli and "'expanded'" in cli
    assert 'id="output_format"' in ui
    assert "output_format: 'line'" in js
    assert '"output_format": "--output-format"' in app_source
    assert 'Output format must be' in app_source


def test_nth_replace_expands_as_a_three_argument_operator() -> None:
    assert expand_hashcat_rule("N1eol") == "N1eo l"


def test_cli_output_policy_filters_aggressive_truncation_and_preserves_a_positions_when_off():
    from collections import Counter

    from rulest import state
    from rulest.cli import _apply_output_policy_to_counts

    state.set_exclude_aggressive_truncation(False)
    state.set_normalize_a_strings(False)
    source = Counter({
        'O03 A7"😎"': 1,
        'x35 A3"x"': 2,
        "'5 A2\"y\"": 3,
        'A2"xy" u': 4,
        'u A2"xy"': 5,
        '[': 6,
        ']': 7,
    })

    filtered, removed, normalized = _apply_output_policy_to_counts(
        source, exclude_aggressive_truncation=True, normalize_a_strings=False,
    )

    assert removed == 3
    assert normalized == 0
    assert 'A2"xy" u' in filtered
    assert 'u A2"xy"' in filtered
    assert '[' in filtered and ']' in filtered
    assert not any(token.startswith(('x', 'O', "'")) for rule in filtered for token in rule.split())


def test_cli_output_policy_normalizes_a_strings_only_when_explicitly_enabled():
    from collections import Counter

    from rulest import state
    from rulest.cli import _apply_output_policy_to_counts

    state.set_exclude_aggressive_truncation(False)
    state.set_normalize_a_strings(False)
    source = Counter({'A2"xy" u': 4, 'u A2"xy"': 5})

    unchanged, removed_off, normalized_off = _apply_output_policy_to_counts(
        source, exclude_aggressive_truncation=False, normalize_a_strings=False,
    )
    normalized, removed_on, normalized_on = _apply_output_policy_to_counts(
        source, exclude_aggressive_truncation=False, normalize_a_strings=True,
    )

    assert removed_off == removed_on == 0
    assert normalized_off == 0
    assert normalized_on == 1
    assert 'A2"xy" u' in unchanged
    assert 'u A2"xy"' in unchanged
    assert normalized == Counter({'u A2"xy"': 9})
