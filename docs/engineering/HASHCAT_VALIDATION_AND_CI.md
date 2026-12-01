# Hashcat rule validation and CI

## One grammar, separate backend profiles

`hashcat_rule_validation.py` is the canonical Hashcat 8 rule parser. It parses
rule-file operators, `-j`/`-k`-only operators, character-class commands, escaped
byte operands, UTF-8 operands, and expanded operation counts. Parsing answers
whether a command is syntactically valid; backend profiles answer whether a
specific interpreter implements its semantics.

The RULEST, Rulestripper and Rule Ranker validators now share the
`RULEST_GPU_OPERATORS` backend profile. Aether uses the same parser and applies
its own operator profile. Concentrator's `is_valid_hashcat_rule()` is a
rule-file syntax check, not a promise that every operator is implemented by
its minimizer.

Hashcat's rule reference defines a maximum of 31 expanded operations. Position
arguments use `0`–`9` and `A`–`Z`; lower-case letters remain valid literal
character operands. Commands such as memory and reject operations are
`-j`/`-k`-only and are not legal in ordinary `-r` files. The parser keeps those
categories distinct so a valid transform such as `v0a` cannot be confused with
a reject operator based on its length.

## CPU semantic regression coverage

`tests/test_hashcat_rule_semantics.py` keeps one semantic vector per operator
implemented by RULEST. It compares three CPU interpreters and includes
regressions for byte wraparound, title separators, adjacent-byte replacement,
truncate boundaries, extract/omit bounds, and base-36 positions above 9.

`tests/test_opencl_rule_parity.py` compiles the actual RULEST OpenCL source and
executes the same operator vectors against the CPU reference. The test is
marked `opencl` and skips on developer machines without an OpenCL GPU. If
`RULEOPS_OPENCL_VENDOR` is set, a missing matching device is a hard failure.

## CI runners

`.github/workflows/ci.yml` runs hardware-independent tests on Python 3.11,
3.12 and 3.13. It sets `RULEOPS_FORCE_PYOPENCL_STUB=1` so GPU-dependent imports
remain testable without probing a host device. `.github/workflows/opencl-gpu.yml`
runs weekly and on demand on self-hosted GPU runners; that job does not set the
stub flag and therefore uses the real PyOpenCL package. Register runners with
these labels:

- `self-hosted`, `linux`, `x64`, `opencl`, `nvidia`
- `self-hosted`, `linux`, `x64`, `opencl`, `amd`
- `self-hosted`, `linux`, `x64`, `opencl`, `intel`

Each runner must have a working vendor driver, OpenCL ICD/loader and the
matching GPU visible to PyOpenCL. The vendor-specific job deliberately fails
rather than skips if the configured device is absent. This repository does not
claim physical NVIDIA/AMD/Intel validation until those jobs have actually run
on registered hardware.

## Local commands

```bash
# Hardware-independent suite
python -m pytest -q -m "not opencl" --tb=short

# OpenCL parity on any local GPU
python -m pytest -q -m opencl tests/test_opencl_rule_parity.py

# Require a specific vendor
RULEOPS_OPENCL_VENDOR=nvidia python -m pytest -q -m opencl tests/test_opencl_rule_parity.py
```
