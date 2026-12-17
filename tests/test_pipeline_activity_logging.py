"""Regression guards for always-visible extraction pipeline handoffs."""
import inspect

from rulest import extractor as extractor_module
from rulest import gpu_engine as gpu_engine_module


def test_extractor_emits_handoff_logs_between_major_stages():
    source = inspect.getsource(extractor_module.GPUExtractor.extract_rules)
    expected = (
        "[PIPELINE] STAGE 0 complete",
        "[PIPELINE] Preparing OpenCL device context(s)",
        "[PIPELINE] TARGET Bloom filter is resident",
        "[PIPELINE] STAGE 1 complete",
        "[PIPELINE] A-string phase finished",
        "[PIPELINE] STAGE S complete",
        "[PIPELINE] Preparing STAGE 2 GPU kernels",
        "[PIPELINE] STAGE 2 complete",
        "[PIPELINE] Extraction pipeline finished",
    )
    for marker in expected:
        assert marker in source


def test_long_stage_s_and_transition_phases_use_activity_heartbeats():
    extractor_source = inspect.getsource(extractor_module.GPUExtractor.extract_rules)
    stage_s_source = inspect.getsource(gpu_engine_module.GPUEngine._run_stage_s_gpu_native)
    assert "[TOPN] Analysing" in extractor_source
    assert "[STAGE S] Preparing external seed stream" in extractor_source
    assert "[GPU] Compiling extraction kernels and building TARGET Bloom filter" in extractor_source
    assert "[STAGE 2] Recompiling OpenCL kernels" in extractor_source
    assert "[STAGE S] Building compact GPU-native family manifest" in stage_s_source
    assert "[STAGE S] Preparing GPU atom and BASE buffers" in stage_s_source
