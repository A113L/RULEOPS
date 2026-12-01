"""Shared pytest setup for hardware-independent RULEOPS tests.

Most tests exercise parser, validation and data-management code without a GPU.
A minimal PyOpenCL stub keeps these tests runnable on machines where the
optional OpenCL Python package is absent.  Set RULEOPS_FORCE_PYOPENCL_STUB=1
for CPU-only CI; hardware jobs leave it unset and import the real package.
"""
from __future__ import annotations

import importlib
import os
import sys
import types


def _install_pyopencl_stub() -> None:
    if "pyopencl" in sys.modules:
        return

    force_stub = os.environ.get("RULEOPS_FORCE_PYOPENCL_STUB", "").strip() == "1"
    if not force_stub:
        try:
            importlib.import_module("pyopencl")
            return
        except Exception:
            # A missing package or unusable binary extension is equivalent to
            # no PyOpenCL for hardware-independent unit tests.
            sys.modules.pop("pyopencl", None)

    stub = types.ModuleType("pyopencl")

    class _DeviceType:
        GPU = object()
        CPU = object()
        ALL = object()

    class _MemFlags:
        READ_ONLY = 1
        WRITE_ONLY = 2
        READ_WRITE = 4
        COPY_HOST_PTR = 8
        ALLOC_HOST_PTR = 16

    def _unavailable(*_args, **_kwargs):
        raise RuntimeError(
            "pyopencl is stubbed out for testing (no real OpenCL/GPU "
            "available in this environment); this call path requires an "
            "actual GPU and is out of scope for unit tests."
        )

    stub._RULE_RANKER_STUB = True
    stub.device_type = _DeviceType
    stub.mem_flags = _MemFlags
    stub.get_platforms = _unavailable
    stub.Context = _unavailable
    stub.CommandQueue = _unavailable
    stub.Program = _unavailable
    stub.Buffer = _unavailable
    stub.enqueue_copy = _unavailable
    stub.enqueue_fill_buffer = _unavailable
    sys.modules["pyopencl"] = stub


_install_pyopencl_stub()
