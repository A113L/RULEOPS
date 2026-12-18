from __future__ import annotations

from pathlib import Path

from programs import app


_GIB = 1024 ** 3


def _fake_diagnostics():
    return {
        "pyopencl_available": True,
        "devices": [{
            "index": 0,
            "name": "NVIDIA GeForce RTX 3060 Ti",
            "vendor": "NVIDIA",
            "type": "GPU",
            "global_memory_bytes": 8 * _GIB,
            "max_mem_alloc_bytes": 2 * _GIB,
            "compute_units": 38,
        }],
    }


def _options(**overrides):
    values = {
        "device": "",
        "select_mode": "greedy",
        "max_depth": 1,
        "target_hours": 0.000001,
        "no_builtin_seeds": True,
        "disable_builtin_a_strings": True,
        "topn_seeds": False,
        "token_strip": False,
        "minimize_rules": True,
        "stage_s_a_string_max_rules": 0,
    }
    values.update(overrides)
    return values


def test_ui_preflight_uses_loader_exact_word_counts_and_a_string_payload_stats(tmp_path, monkeypatch):
    base = tmp_path / "base.txt"
    target = tmp_path / "target.txt"
    payload = tmp_path / "a-payloads.txt"
    base.write_bytes(b" alpha \nbeta\n")
    target.write_bytes(b"target\n target \n")
    payload.write_text("foo\nfoo\nbar\n", encoding="utf-8")

    monkeypatch.setitem(app.UPLOADS_META, "base", {"path": str(base), "size": base.stat().st_size})
    monkeypatch.setitem(app.UPLOADS_META, "target", {"path": str(target), "size": target.stat().st_size})
    monkeypatch.setitem(app.UPLOADS_META, "seed", None)
    monkeypatch.setitem(app.UPLOADS_META, "a_string_payloads", {"path": str(payload), "size": payload.stat().st_size})
    monkeypatch.setattr(app, "collect_gpu_diagnostics", lambda **_kwargs: _fake_diagnostics())

    report = app._build_rulest_vram_estimate(_options())

    assert report["ok"] is True
    assert report["primary"]["base"]["count"] == 2
    assert report["primary"]["target"]["count"] == 2
    assert report["primary"]["a_string_payload_rule_count"] == 70
    assert report["primary"]["device"]["name"] == "NVIDIA GeForce RTX 3060 Ti"


def test_ui_preflight_blocks_a_string_file_over_configured_limit(tmp_path, monkeypatch):
    base = tmp_path / "base.txt"
    target = tmp_path / "target.txt"
    payload = tmp_path / "a-payloads.txt"
    base.write_text("alpha\n", encoding="utf-8")
    target.write_text("target\n", encoding="utf-8")
    payload.write_text("foo\n", encoding="utf-8")

    monkeypatch.setitem(app.UPLOADS_META, "base", {"path": str(base), "size": base.stat().st_size})
    monkeypatch.setitem(app.UPLOADS_META, "target", {"path": str(target), "size": target.stat().st_size})
    monkeypatch.setitem(app.UPLOADS_META, "a_string_payloads", {"path": str(payload), "size": payload.stat().st_size})

    report = app._build_rulest_vram_estimate(_options(stage_s_a_string_max_rules=10))

    assert report["ok"] is False
    assert report["state"] == "invalid_inputs"
    assert "exceeding the Stage S limit of 10" in report["message"]


def test_ui_preflight_rejects_empty_base_or_target(tmp_path, monkeypatch):
    base = tmp_path / "base.txt"
    target = tmp_path / "target.txt"
    base.write_text("\n   \n", encoding="utf-8")
    target.write_text("target\n", encoding="utf-8")
    monkeypatch.setitem(app.UPLOADS_META, "base", {"path": str(base), "size": base.stat().st_size})
    monkeypatch.setitem(app.UPLOADS_META, "target", {"path": str(target), "size": target.stat().st_size})

    report = app._build_rulest_vram_estimate(_options())

    assert report["ok"] is False
    assert report["state"] == "invalid_inputs"
    assert "BASE has no accepted entries" in report["message"]


def test_ui_preflight_reads_stage_s_and_celf_seed_sizes_separately(tmp_path, monkeypatch):
    base = tmp_path / "base.txt"
    target = tmp_path / "target.txt"
    stage_s = tmp_path / "stage-s.rule"
    celf = tmp_path / "celf.rule"
    base.write_text("alpha\n", encoding="utf-8")
    target.write_text("target\n", encoding="utf-8")
    stage_s.write_text("l\n" * 1200, encoding="ascii")
    celf.write_text("u\n" * 600, encoding="ascii")

    monkeypatch.setitem(app.UPLOADS_META, "base", {"path": str(base), "size": base.stat().st_size})
    monkeypatch.setitem(app.UPLOADS_META, "target", {"path": str(target), "size": target.stat().st_size})
    monkeypatch.setitem(app.UPLOADS_META, "seed", {"path": str(stage_s), "size": stage_s.stat().st_size})
    monkeypatch.setitem(app.UPLOADS_META, "celf_seed", {"path": str(celf), "size": celf.stat().st_size})
    monkeypatch.setattr(app, "collect_gpu_diagnostics", lambda **_kwargs: _fake_diagnostics())

    report = app._build_rulest_vram_estimate(_options(
        celf_seed_into_celf=True,
        celf_seed_max_rules=10,
    ))

    assert report["ok"] is True
    # Stage-S candidates reserve by its file size, while the independent CELF
    # source is limited by the configured import cap.
    assert report["primary"]["candidate_pool_upper_estimate"] >= 210
