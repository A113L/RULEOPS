from __future__ import annotations

from types import SimpleNamespace


def test_rulest_vram_budget_uses_85_percent_of_reported_global_memory(monkeypatch):
    from rulest import devices

    global_mem_key = object()
    monkeypatch.setattr(
        devices.cl,
        "device_info",
        SimpleNamespace(GLOBAL_MEM_SIZE=global_mem_key),
        raising=False,
    )

    class FakeDevice:
        def get_info(self, key):
            assert key is global_mem_key
            return 8 * 1024**3

    assert devices.VRAM_USAGE_FACTOR == 0.85
    assert devices.estimate_free_vram(FakeDevice()) == int(8 * 1024**3 * 0.85)


def test_rule_ranker_resident_wordlist_uses_same_85_percent_budget():
    from rule_ranker.celf_recompute_gpu import _ResidentWordlistMixin

    assert _ResidentWordlistMixin._GPU_RESIDENT_WORDLIST_FRACTION == 0.85
