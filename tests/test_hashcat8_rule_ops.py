from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utilities.hashcat_rule_ops import apply_hashcat8_operator
from utilities.aether_validation import validate_rule_lines
from rulest.common import _py_apply_single_rule, _validate_rule_for_gpu_impl
from rulest.kernel_source import GPUCompatibleRulesGenerator, GPU_KERNEL_TEMPLATE
from rulest.rulestripper import HashcatRuleValidator as RulestripperValidator
from rulest.rulestripper import _py_apply_single_rule as rulestripper_apply
from programs.concentrator import is_valid_hashcat_rule, _min_apply_chain
from programs.minimizer import _apply_single, apply_chain


def test_hashcat_8_hex_operators_are_byte_exact() -> None:
    assert bytes(apply_hashcat8_operator("h", b"Az\x00")) == b"417a00"
    assert bytes(apply_hashcat8_operator("H", b"Az\x00")) == b"417A00"
    assert _py_apply_single_rule("h", "Az") == "417a"
    assert _py_apply_single_rule("H", "Az") == "417A"
    assert rulestripper_apply("h", "Az") == "417a"
    assert _min_apply_chain("H", "Az") == "417A"
    assert _apply_single("h", "Az") == "417a"
    assert apply_chain("H", "Az") == "417A"


def test_hashcat_8_shift_case_uses_keyboard_map_not_simple_toggle() -> None:
    source = b"abc123!@#[]{}"
    expected = b"ABC!@#123{}[]"
    assert bytes(apply_hashcat8_operator("S", source)) == expected
    assert _py_apply_single_rule("S", source.decode("ascii")) == expected.decode("ascii")
    assert rulestripper_apply("S", source.decode("ascii")) == expected.decode("ascii")
    assert _min_apply_chain("S", source.decode("ascii")) == expected.decode("ascii")
    assert _apply_single("S", source.decode("ascii")) == expected.decode("ascii")


def test_hashcat_8_insert_every_n_includes_terminal_insert_when_divisible() -> None:
    assert bytes(apply_hashcat8_operator("v", b"abcd", 2, ord("-"))) == b"ab-cd-"
    assert bytes(apply_hashcat8_operator("v", b"abcde", 2, ord("-"))) == b"ab-cd-e"
    assert _py_apply_single_rule("v2-", "abcd") == "ab-cd-"
    assert rulestripper_apply("v2-", "abcd") == "ab-cd-"
    assert _min_apply_chain("v2-", "abcd") == "ab-cd-"
    assert _apply_single("v2-", "abcd") == "ab-cd-"
    assert apply_chain("v2-", "abcde") == "ab-cd-e"


def test_rulest_vnx_kernel_places_separators_after_each_nth_byte() -> None:
    source = GPU_KERNEL_TEMPLATE
    v_branch_start = source.index("}} else if (cmd == 'v') {{")
    b_branch_start = source.index("}} else if (cmd == 'B') {{", v_branch_start)
    v_branch = source[v_branch_start:b_branch_start]
    separator_write = v_branch.index("if ((src + 1) % n == 0) out[dst--] = p2;")
    byte_write = v_branch.index("out[dst--] = out[src];")
    assert separator_write < byte_write, (
        "The RULEST reverse-fill loop must write the separator before the "
        "preceding source byte so it appears after each Nth byte in the result."
    )


def test_hashcat_8_byte_add_is_modulo_256_and_base36_indexed() -> None:
    assert bytes(apply_hashcat8_operator("B", b"AZ", 1, ord("!"))) == b"A{"
    assert bytes(apply_hashcat8_operator("B", b"A", 0, 0xFF)) == b"@"
    assert _py_apply_single_rule("B0!", "A") == "b"
    assert rulestripper_apply("B0!", "A") == "b"
    assert _min_apply_chain("B0!", "A") == "b"
    assert _apply_single("B0!", "A") == "b"
    # Base-36 B denotes position 11; out-of-range positions are a no-op.
    assert _py_apply_single_rule("BB!", "abc") == "abc"


def test_all_rule_validators_accept_hashcat_8_0_and_8_1_operators() -> None:
    rules = ("h", "H", "S", "v2-", "B1!", "N0sX", "N1eo", "N3aX", "NAaX")
    for rule in rules:
        assert _validate_rule_for_gpu_impl(rule), ("RULEST", rule)
        assert RulestripperValidator.validate_rule_for_gpu(rule), ("Rulestripper", rule)
        assert is_valid_hashcat_rule(rule), ("Concentrator", rule)
    report = validate_rule_lines([rule for rule in rules])
    assert report["summary"]["benchmarkable_rules"] == len(rules)
    assert report["summary"]["invalid_rules"] == 0
    assert report["summary"]["unsupported_rules"] == 0


def test_aether_validation_rejects_only_malformed_new_operator_arguments() -> None:
    report = validate_rule_lines(["h", "H", "S", "v2-", "B1!", "N1eo", "N0sX", "N1e", "v-!", "B?!"])
    statuses = [item["status"] for item in report["results"]]
    assert statuses == ["valid", "valid", "valid", "valid", "valid", "valid", "valid", "invalid", "invalid", "invalid"]


def test_rulest_gpu_kernel_and_generator_include_hashcat_8_operators() -> None:
    source = GPU_KERNEL_TEMPLATE
    for token in ("case 'h':", "case 'H':", "case 'S':", "cmd == 'v'", "cmd == 'B'", "shift_case_mask"):
        assert token in source, token

    generated = set(GPUCompatibleRulesGenerator().generate_gpu_compatible_rules())
    assert {"h", "H", "S", "v2-", "B1!", "N0sX", "N1eo", "NAaX"}.issubset(generated)


def test_hashcat_8_new_operators_compose_in_rule_chains() -> None:
    assert _py_apply_single_rule("h", "Az") == "417a"
    assert apply_chain("hB0!", "A") == "U1"


def test_rule_ranker_uses_the_shared_hashcat_8_validator() -> None:
    from rule_ranker import ranker

    for rule in ("h", "H", "S", "v2-", "B1!", "N0sX", "N1eo", "N3aX", "NAaX"):
        assert ranker.HashcatRuleValidator.validate_rule_for_gpu(rule), rule
        assert not ranker.should_exclude_rule(rule), rule
    for rule in ("v-!", "B?!", "hX"):
        assert not ranker.HashcatRuleValidator.validate_rule_for_gpu(rule), rule


def test_all_gpu_rule_engines_contain_hashcat_8_kernel_branches() -> None:
    aether = (ROOT / "programs" / "aether.py").read_text(encoding="utf-8")
    ranker = (ROOT / "rule_ranker" / "ranker.py").read_text(encoding="utf-8")
    celf = (ROOT / "rule_ranker" / "celf_recompute_gpu.py").read_text(encoding="utf-8")
    rulest = (ROOT / "rulest" / "kernel_source.py").read_text(encoding="utf-8")

    for label, source in (("Rule Ranker", ranker), ("CELF GPU", celf)):
        for marker in ("case 'h':", "case 'H':", "case 'S':", "case 'v'", "case 'B'", "cmd_len == 4 && cmd[0] == 'N'"):
            assert marker in source, f"{label} is missing {marker}"
    for label, source in (("Aether", aether), ("RULEST", rulest)):
        for marker in ("case 'h':", "case 'H':", "case 'S':"):
            assert marker in source, f"{label} is missing {marker}"
        if label == "Aether":
            for marker in ("case 'v':", "case 'B':", "cmd_len == 4 && cmd[0] == 'N'", "cmd_char == 'N'", "apply_hashcat_rule"):
                assert marker in source, f"{label} is missing {marker}"
        else:
            for marker in ("cmd == 'v'", "cmd == 'B'", "rl == 4 && cmd == 'N'"):
                assert marker in source, f"{label} is missing {marker}"


def test_nth_replace_is_supported_by_both_standalone_cpu_minimizers() -> None:
    assert _apply_single("N1eo", "seeds") == "seods"
    assert _apply_single("N3aX", "banana") == "banana"
    assert _apply_single("NAaX", "a" * 11) == "a" * 10 + "X"
    assert _apply_single(r"N0\x61\x58", "banana") == "bXnana"
    assert apply_chain("N0sX l", "mississippi") == "mixsissippi"
    assert _min_apply_chain("N1eo", "seeds") == "seods"
    assert _min_apply_chain("N3aX", "banana") == "banana"
    assert _min_apply_chain("NAaX", "a" * 11) == "a" * 10 + "X"
    assert _min_apply_chain(r"N0\x61\x58", "banana") == "bXnana"


def test_nth_replace_is_preserved_in_expanded_concentrator_format() -> None:
    from utilities.hashcat_rule_format import expand_hashcat_rule

    assert expand_hashcat_rule("N1eol") == "N1eo l"


def test_aether_ranker_and_celf_opencl_sources_compile_with_clang() -> None:
    import ast
    import shutil
    import subprocess
    from pathlib import Path

    clang = shutil.which("clang")
    if not clang:
        pytest.skip("clang is not installed; GPU CI compiles these kernels on device")

    project_root = ROOT

    def literal_assignment(path: Path, name: str) -> str:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in node.targets
            ):
                value = ast.literal_eval(node.value)
                if isinstance(value, str):
                    return value
        raise AssertionError(f"Could not extract {name} from {path}")

    def load_function(path: Path, name: str, namespace: dict) -> object:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        node = next(
            item for item in tree.body
            if isinstance(item, ast.FunctionDef) and item.name == name
        )
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        return namespace[name]

    aether_path = project_root / "programs" / "aether.py"
    ranker_path = project_root / "rule_ranker" / "ranker.py"
    celf_path = project_root / "rule_ranker" / "celf_recompute_gpu.py"
    sources = {
        "Aether": literal_assignment(aether_path, "OPENCL_KERNEL_SOURCE"),
        "Rule Ranker": load_function(
            ranker_path,
            "get_kernel_source",
            {"MAX_WORD_LEN": 256, "MAX_OUTPUT_LEN": 512, "MAX_RULE_LEN": 255, "LOCAL_WORK_SIZE": 256},
        )(10, 10),
        "CELF": load_function(
            celf_path,
            "get_recompute_kernel_source",
            {
                "MAX_WORD_LEN": 32,
                "MAX_OUTPUT_LEN": 512,
                "MAX_RULE_LEN": 255,
                "LOCAL_WORK_SIZE": 256,
                "_COMMON_KERNEL_BODY": literal_assignment(celf_path, "_COMMON_KERNEL_BODY"),
            },
        )(128, 256),
    }
    for name, source in sources.items():
        result = subprocess.run(
            [clang, "-x", "cl", "-cl-std=CL1.2", "-fsyntax-only", "-"],
            input=source,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, f"{name} OpenCL source failed to compile:\n{result.stderr}"


def test_hashcat_81_string_insert_is_supported_by_cpu_and_gpu_backends() -> None:
    from utilities.hashcat_rule_validation import parse_hashcat_rule, tokenize_hashcat_rule, validate_rule_for_gpu
    from rule_ranker import ranker

    rule = 'A2"hello world"'
    assert parse_hashcat_rule(rule).valid
    assert tokenize_hashcat_rule(rule) == (rule,)
    assert validate_rule_for_gpu(rule)
    assert _validate_rule_for_gpu_impl(rule)
    assert ranker.HashcatRuleValidator.validate_rule_for_gpu(rule)
    assert is_valid_hashcat_rule(rule)


def test_hashcat_81_string_insert_validation_supports_delimiters_escapes_utf8() -> None:
    from utilities.hashcat_rule_validation import parse_hashcat_rule, tokenize_hashcat_rule, validate_rule_for_gpu

    for rule in ('Az/xyz/', r'A2/\x22q/', 'A2"맕맕"', 'A2 x '):
        assert parse_hashcat_rule(rule).valid, rule
        assert validate_rule_for_gpu(rule), rule
    chain = 'A2"x y" u'
    assert tokenize_hashcat_rule(chain) == ('A2"x y"', 'u')


def test_aether_and_rule_ranker_report_a_string_as_benchmarkable() -> None:
    from utilities.hashcat_rule_validation import parse_hashcat_rule
    from rule_ranker import ranker

    rules = ['A2"hello world"', 'Az/xyz/', r'A2/\x22/']
    report = validate_rule_lines(rules)
    assert report['summary']['benchmarkable_rules'] == 3
    assert report['summary']['invalid_rules'] == 0
    assert report['summary']['unsupported_rules'] == 0
    for rule in rules:
        assert parse_hashcat_rule(rule).valid
        assert _validate_rule_for_gpu_impl(rule)
        assert ranker.HashcatRuleValidator.validate_rule_for_gpu(rule)
        assert is_valid_hashcat_rule(rule)


def test_opencl_rule_interpreters_include_a_string_execution_branches() -> None:
    sources = {
        'Aether': (ROOT / 'programs' / 'aether.py').read_text(encoding='utf-8'),
        'Rule Ranker': (ROOT / 'rule_ranker' / 'ranker.py').read_text(encoding='utf-8'),
        'CELF': (ROOT / 'rule_ranker' / 'celf_recompute_gpu.py').read_text(encoding='utf-8'),
        'RULEST': (ROOT / 'rulest' / 'kernel_source.py').read_text(encoding='utf-8'),
    }
    for label in ('Aether', 'Rule Ranker', 'CELF'):
        assert "cmd_char == 'A'" in sources[label], label
    assert "cmd == 'A'" in sources['RULEST']


def test_rulestripper_does_not_reverse_extract_string_insert() -> None:
    from rulest.rulestripper import _extract_hashcat8_mode
    assert not any(rule.startswith('A') for rule in _extract_hashcat8_mode('hexyllo', {'hello'}, 1, 3))
    assert not any(rule.startswith('A') for rule in _extract_hashcat8_mode('helloxy', {'hello'}, 1, 3))
