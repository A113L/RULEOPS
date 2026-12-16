"""Source-level regression checks for GPU-resident CELF TARGET indexing."""

from rulest.kernel_source import GPU_KERNEL_TEMPLATE


def test_gpu_target_table_builder_uses_atomic_claims_and_device_bitmaps():
    assert "__kernel void celf_build_target_hash_table(" in GPU_KERNEL_TEMPLATE
    assert "atomic_cmpxchg(" in GPU_KERNEL_TEMPLATE
    assert "__kernel void celf_build_occupied_bitmap(" in GPU_KERNEL_TEMPLATE
    assert "__kernel void celf_gather_target_ids(" in GPU_KERNEL_TEMPLATE
    assert "__kernel void celf_clear_active_target_ids(" in GPU_KERNEL_TEMPLATE


def test_gpu_target_table_uses_the_same_fnv_and_splitmix_constants_as_lookup():
    # The build kernel and lookup path must fingerprint TARGET bytes identically.
    assert "14695981039346656037UL" in GPU_KERNEL_TEMPLATE
    assert "1099511628211UL" in GPU_KERNEL_TEMPLATE
    assert "celf_mix64(key)" in GPU_KERNEL_TEMPLATE
    assert "celf_find_target_slot" in GPU_KERNEL_TEMPLATE
