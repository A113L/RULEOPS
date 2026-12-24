from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from programs import app
def reset_stage_state():
    with app.LOCK:
        app.STATE.update({
            "status": "running",
            "stage": "Starting engine",
            "stage_detail": "Launching the engine process…",
            "stage_started_at": None,
            "progress": None,
            "progress_completed": None,
            "progress_total": None,
            "progress_rate": None,
            "progress_rules": None,
            "paused": False,
            "pause_requested": False,
        })


def test_startup_enabled_disabled_summary_does_not_claim_active_phase():
    assert app.detect_active_stage("STAGE 0 : enabled — CPU exact-match") is None
    assert app.detect_active_stage("STAGE 1 : enabled — single-rule GPU sweep") is None


def test_real_phase_section_headings_are_detected():
    assert app.detect_active_stage("│ STAGE 0 — TOKEN-STRIP RULE EXTRACTION") == "Stage 0 · Token Strip"
    assert app.detect_active_stage("│ STAGE S — SEED EXTRACTION") == "Stage S · Built-in Seeds"
    assert app.detect_active_stage("│ STAGE 1 — SINGLE RULE SEARCH") == "Stage 1 · Single-rule GPU sweep"
    assert app.detect_active_stage("│ STAGE 2 — RULE CHAIN SEARCH") == "Stage 2 · Rule-chain search"


def test_live_subphase_markers_are_detected():
    assert app.detect_active_stage("[GPU] Building bloom filter on GPU …") == "GPU Setup · Bloom Filter"
    assert app.detect_active_stage("[CELF] GPU recompute | recovered=2,000") == "Rule Selection · CELF"
    assert app.detect_active_stage("POST-PROCESSING — Signature-Based Functional Minimization") == "Minimization"
    assert app.detect_active_stage("[MINIMIZE] Candidates : 20,000") == "Minimization"


def test_pipeline_done_banner_is_not_misread_as_web_job_completion():
    assert app.detect_active_stage("[MINIMIZE] Done") == "Minimization"
    assert app.detect_active_stage("DONE  rulest finished in 32.1s") == "Finalizing run summary"
    assert app.classify_log_level("DONE  rulest finished in 32.1s") == "info"

    reset_stage_state()
    with app.LOCK:
        app.STATE["tool"] = "rulest"
    app.update_stage("DONE  rulest finished in 32.1s")
    assert app.STATE["status"] == "running"
    assert app.STATE["stage"] == "Finalizing run summary"
    assert app.STATE["progress"] is None


def test_progress_percent_updates_active_phase_and_detail():
    reset_stage_state()
    line = "  STAGE 2:  42%|██████████ | 42/100 [00:10<00:12, 4.2 batch/s]"
    app.update_stage(line)
    assert app.STATE["stage"] == "Stage 2 · Rule-chain search"
    assert app.STATE["progress"] == 42
    assert "42%" in app.STATE["stage_detail"]
    assert app.STATE["stage_started_at"] is not None


def test_celf_selection_heartbeat_updates_the_live_phase_detail():
    reset_stage_state()
    line = (
        "\x1b[96m[CELF] Greedy selection | selected=5/50 (10.0%) "
        "| recovered=2,000/12,000 (16.7%) | heap=40,000 "
        "| exact_scans=12 | elapsed=32s\x1b[0m"
    )
    app.update_stage(line)
    assert app.STATE["stage"] == "Rule Selection · CELF"
    assert app.STATE["stage_detail"].startswith("[CELF] Greedy selection")
    assert "selected=5/50" in app.STATE["stage_detail"]


def test_progress_count_can_be_used_when_percent_is_absent():
    reset_stage_state()
    app.update_stage("[CELF] GPU recompute | 25/100 [00:20<01:00]")
    assert app.STATE["stage"] == "Rule Selection · CELF"
    assert app.STATE["progress"] == 25


def test_celf_selected_count_is_exposed_as_stage_progress_for_eta():
    reset_stage_state()
    app.update_stage("[CELF] Greedy selection | selected=25/100 (25.0%) | recovered=2,000/12,000")
    assert app.STATE["stage"] == "Rule Selection · CELF"
    assert app.STATE["progress"] == 25
    assert app.STATE["progress_completed"] == 25
    assert app.STATE["progress_total"] == 100


def test_ranker_custom_progress_bar_reports_completed_batches_and_rate():
    reset_stage_state()
    with app.LOCK:
        app.STATE["tool"] = "ranker"
    line = (
        "MAB sampling [####--------------------] 20.0% 2/10 "
        "| 00:12 | ETA 00:48 | 0.5 sample/s"
    )
    app.update_stage(line)
    assert app.STATE["stage"] == "Rule Ranker · GPU scoring"
    assert app.STATE["progress"] == 20
    assert app.STATE["progress_completed"] == 2
    assert app.STATE["progress_total"] == 10
    assert app.STATE["progress_rate"] == "0.5 sample/s"


def test_ranker_output_progress_is_not_mislabeled_as_gpu_scoring():
    reset_stage_state()
    with app.LOCK:
        app.STATE["tool"] = "ranker"
    app.update_stage(
        "Write Writing clean rules [##########----------] 50.0% 5/10 "
        "| 00:01 | ETA 00:01 | 4.0 rules/s"
    )
    assert app.STATE["stage"] == "Rule Ranker · Saving outputs"
    assert app.STATE["progress"] == 50
    assert app.STATE["progress_completed"] == 5
    assert app.STATE["progress_total"] == 10


def test_concentrator_output_save_moves_monitor_to_finalization():
    reset_stage_state()
    with app.LOCK:
        app.STATE["tool"] = "concentrator"
    app.update_stage("Saved 150,000 rules (+1 ':' passthrough) -> output.rule")
    assert app.STATE["stage"] == "Concentrator · Finalizing outputs"


def test_output_written_marker_means_final_summary_not_active_file_write():
    assert app.detect_active_stage("[OUT] Writing output.rule") == "Writing output"
    assert app.detect_active_stage("[OUT] Written to: output.rule") == "Finalizing run summary"


def test_terminal_cleaner_preserves_full_long_line_and_removes_ansi():
    long_text = "Important counter: " + ("1234567890" * 80)
    raw = "\x1b[96m" + long_text + "\x1b[0m\x1b[K"
    assert app.clean_terminal_text(raw) == long_text


def test_gui_has_wrap_expand_and_live_phase_detail_controls():
    web = app.WEB
    html = (web / "index.html").read_text(encoding="utf-8")
    js = (web / "app.js").read_text(encoding="utf-8")
    css = (web / "styles.css").read_text(encoding="utf-8")
    assert 'id="current-stage-detail"' in html
    assert 'id="wrap-log"' in html
    assert 'id="expand-log"' in html
    assert 'id="terminal-window"' in html
    assert "current-stage-detail" in js
    assert "terminal-window').classList.toggle('expanded')" in js
    assert ".log-message" in css and ".terminal-window.expanded" in css


def test_celf_upper_bound_bar_updates_phase_progress_from_web_log():
    reset_stage_state()
    line = (
        "[CELF] Upper-bound pass | [██████████··············] 42% | "
        "scanned=420,000/1,000,000 | speed=12,500.00 rules/s | avg=11,800.00 rules/s"
    )
    app.update_stage(line)
    assert app.STATE["stage"] == "Rule Selection · CELF"
    assert app.STATE["progress"] == 42
    assert app.STATE["stage_detail"].startswith("[CELF] Upper-bound pass")


def test_windows_stage_zero_progress_parses_count_and_word_rate():
    reset_stage_state()
    line = (
        "[19:54:38] STAGE 0 :  23%|████████████████████████████▌                         "
        "| 234375/999997 [00:19<00:16] , rules=2293, spd=12.0K words/s"
    )
    app.update_stage("\x1b[96m" + line + "\x1b[0m\x1b[K")
    assert app.STATE["stage"] == "Stage 0 · Token Strip"
    assert app.STATE["progress"] == 23
    assert app.STATE["progress_completed"] == 234375
    assert app.STATE["progress_total"] == 999997
    assert app.STATE["progress_rate"] == "12.0K words/s"
    assert app.STATE["progress_rules"] == 2293


def test_windows_stage_one_progress_parses_combo_rate():
    reset_stage_state()
    line = (
        "[19:55:05] STAGE 1 :  11%|█████████████                         "
        "| 1,602,667/14,343,719 [00:12<01:36] , rules=1939, spd=791.5M combos/s"
    )
    app.update_stage(line)
    assert app.STATE["stage"] == "Stage 1 · Single-rule GPU sweep"
    assert app.STATE["progress"] == 11
    assert app.STATE["progress_completed"] == 1602667
    assert app.STATE["progress_total"] == 14343719
    assert app.STATE["progress_rate"] == "791.5M combos/s"
    assert app.STATE["progress_rules"] == 1939


def test_progress_counts_reset_when_stage_changes():
    reset_stage_state()
    app.update_stage("STAGE 0 : 100%|████| 999997/999997 [00:28<00:00] , spd=35.6K words/s")
    app.update_stage("│ STAGE 1 — SINGLE RULE SEARCH")
    assert app.STATE["stage"] == "Stage 1 · Single-rule GPU sweep"
    assert app.STATE["progress"] is None
    assert app.STATE["progress_completed"] is None
    assert app.STATE["progress_total"] is None
    assert app.STATE["progress_rate"] is None
    assert app.STATE["progress_rules"] is None


def test_aether_initialization_validation_and_output_phases_are_explicit():
    assert app.detect_aether_active_stage("Initializing OpenCL GPU device...") == "Aether · GPU initialization"
    assert app.detect_aether_active_stage("Preparing benchmark word corpus...") == "Aether · Preparing benchmark corpus"
    assert app.detect_aether_active_stage("Validating rule file: candidate.rule") == "Aether · Validating rule file"
    assert app.detect_aether_active_stage("Saving performance report: candidate_performance_report.json") == "Aether · Saving benchmark results"


def test_aether_completion_banner_is_not_mistaken_for_process_exit():
    assert app.detect_aether_active_stage("Rule performance testing completed!") == "Aether · Finalizing outputs"

    reset_stage_state()
    with app.LOCK:
        app.STATE["tool"] = "aether"
    app.update_stage("Rule performance testing completed!")
    assert app.STATE["status"] == "running"
    assert app.STATE["stage"] == "Aether · Finalizing outputs"
    assert app.STATE["progress"] is None


def test_aether_operator_and_rule_progress_counts_only_completed_work():
    reset_stage_state()
    with app.LOCK:
        app.STATE["tool"] = "aether"

    app.update_stage("Measuring no-op baseline (:) ...")
    assert app.STATE["stage"] == "Aether · Measuring no-op baseline"

    app.update_stage("Operator 'l': starting variant 3/8 ('l')")
    assert app.STATE["stage"] == "Aether · Profiling operator kernels"
    assert app.STATE["progress_completed"] == 2
    assert app.STATE["progress_total"] == 8
    assert app.STATE["progress"] == 25

    app.update_stage("Operator 'l': variant 3/8, GPU kernel time 12.5 µs")
    assert app.STATE["progress_completed"] == 3
    assert app.STATE["progress_total"] == 8
    assert app.STATE["progress"] == 38

    app.update_stage("Testing rule 4/10 (source line 14): l")
    assert app.STATE["stage"] == "Aether · Benchmarking rules"
    assert app.STATE["progress_completed"] == 3
    assert app.STATE["progress_total"] == 10
    assert app.STATE["progress"] == 30

    app.update_stage("Rule benchmark progress: 4/10 rules completed")
    assert app.STATE["progress_completed"] == 4
    assert app.STATE["progress_total"] == 10
    assert app.STATE["progress"] == 40


def test_terminal_log_delta_renders_without_a_slow_fixed_batch_queue():
    js = (app.WEB / "app.js").read_text(encoding="utf-8")
    assert "if (statusPollInFlight) return" in js
    assert "entryId <= lastLogId" in js
    assert "if (receivedNewLogEntries || pendingLogDropped) flushLogQueue()" in js
    assert "pendingLogEntries.splice(0)" in js
    assert "LOG_RENDER_INTERVAL_MS" not in js
    assert "LOG_LINES_PER_FLUSH" not in js
    assert "statusPollInFlight = false" in js
    assert "aether-stage-progress-bar" in js


def test_aether_live_monitor_shows_stage_progress_counter():
    html = (app.WEB / "index.html").read_text(encoding="utf-8")
    css = (app.WEB / "styles.css").read_text(encoding="utf-8")
    assert 'id="aether-stage-progress"' in html
    assert 'id="aether-stage-progress-label"' in html
    assert 'id="aether-stage-progress-value"' in html
    assert '.utility-tool-grid .aether-stage-progress-track span' in css


def test_shared_log_palette_classifies_severity_across_all_tools():
    cases = {
        "[ERROR] OpenCL kernel compilation failed": "error",
        "[WEB ERROR] Worker crashed": "error",
        "Traceback (most recent call last):": "error",
        "[WARN] Falling back to CPU": "warn",
        "WARNING: memory pressure is high": "warn",
        "[SECURITY] Storage quota reached": "warn",
        "[SUCCESS] Output saved": "success",
        "DONE rulest finished in 25.2s": "info",
        "[OUT] Written to output.rule": "success",
        "[WEB] Starting Rule Ranker workflow": "info",
        "[GPU] NVIDIA device initialized": "info",
        "[S2] GPU-native chain generation": "info",
        "[COMBO-CELF] Iteration 2/2": "info",
        "[LOAD] BASE wordlist": "info",
        "[MINIMIZE] Preparing candidates": "info",
        "[CELF PROFILE] upper-bound pass timing": "debug",
        "[DEBUG] internal diagnostic": "debug",
        "plain progress text 42/100": "",
    }
    for message, expected in cases.items():
        assert app.classify_log_level(message) == expected, message


def test_add_log_persists_shared_severity_level(tmp_path):
    run_dir = tmp_path / "severity-run"
    run_dir.mkdir()
    with app.LOCK:
        previous = app.STATE.get("run_dir")
        previous_logs = list(app.STATE.get("logs", []))
        previous_seq = app.STATE.get("log_seq", 0)
        app.STATE["run_dir"] = str(run_dir)
        app.STATE["logs"] = []
        app.STATE["log_seq"] = 0
    try:
        app.add_log("[WARN] GPU fallback requested")
        assert app.STATE["logs"][-1]["level"] == "warn"
        assert "[WARN] GPU fallback requested" in (run_dir / "engine.log").read_text(encoding="utf-8")
    finally:
        with app.LOCK:
            app.STATE["run_dir"] = previous
            app.STATE["logs"] = previous_logs
            app.STATE["log_seq"] = previous_seq


def test_shared_log_palette_is_used_by_the_web_terminal():
    web = app.WEB
    js = (web / "app.js").read_text(encoding="utf-8")
    css = (web / "styles.css").read_text(encoding="utf-8")
    assert "entry && entry.level" in js
    assert "['error', 'warn', 'success', 'info', 'debug']" in js
    for level in ("error", "warn", "success", "info", "debug"):
        assert f".log-line.{level}" in css
