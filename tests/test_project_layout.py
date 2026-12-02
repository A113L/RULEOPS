from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_root_contains_only_project_metadata_and_configuration():
    runtime_state_files = {
        "auth.json",
        "security.sqlite3",
        "security.sqlite3-shm",
        "security.sqlite3-wal",
        "security.sqlite3-journal",
    }
    root_files = {
        path.name for path in ROOT.iterdir()
        if path.is_file() and path.name not in runtime_state_files
    }
    assert root_files == {
        ".gitignore",
        "LICENSE",
        "README.md",
        "VERSION",
        "pytest.ini",
        "requirements.txt",
        "requirements-dev.txt",
    }


def test_programs_and_cli_entrypoints_are_grouped_by_role():
    expected = (
        "programs/app.py",
        "programs/aether.py",
        "programs/concentrator.py",
        "programs/minimizer.py",
        "programs/cli/run_pcfg_profile.py",
        "programs/cli/run_ranker.py",
        "programs/cli/run_rulest.py",
        "programs/cli/run_rulestripper.py",
        "programs/cli/run_topn_seedgen.py",
    )
    assert all((ROOT / path).is_file() for path in expected)


def test_shared_helpers_are_in_utilities_package():
    expected = (
        "utilities/aether_validation.py",
        "utilities/gpu_diagnostics.py",
        "utilities/hashcat_rule_format.py",
        "utilities/hashcat_rule_ops.py",
        "utilities/hashcat_rule_validation.py",
    )
    assert all((ROOT / path).is_file() for path in expected)


def test_launchers_and_service_template_are_grouped_separately():
    expected = (
        "scripts/start_gui.sh",
        "scripts/start_gui.bat",
        "scripts/check_gpu.sh",
        "scripts/check_gpu.bat",
        "deployment/ruleops.service",
    )
    assert all((ROOT / path).is_file() for path in expected)


def test_service_and_launchers_point_to_relocated_application():
    service = (ROOT / "deployment" / "ruleops.service").read_text(encoding="utf-8")
    shell_launcher = (ROOT / "scripts" / "start_gui.sh").read_text(encoding="utf-8")
    batch_launcher = (ROOT / "scripts" / "start_gui.bat").read_text(encoding="utf-8")
    assert "@RULEOPS_DIR@/programs/app.py" in service
    assert "python3 programs/app.py" in shell_launcher
    assert "python programs\\app.py" in batch_launcher
