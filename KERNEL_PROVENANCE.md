# RULEOPS OpenCL Kernel Provenance

**Project:** RULEOPS  
**Release snapshot:** v2.9.2  
**Statement type:** Project-maintainer provenance declaration  
**Scope:** OpenCL C kernel implementations shipped in this RULEOPS snapshot

## Provenance statement

The OpenCL kernel implementations included in RULEOPS v2.9.2 are maintained as RULEOPS code. They were written for the RULEOPS project and, according to the project maintainer's provenance declaration, were **not copied from Hashcat source code, vendored from the Hashcat repository, or mechanically ported from Hashcat's implementation**.

RULEOPS does implement selected Hashcat rule-command semantics so that it can read, validate, transform, rank, generate, and benchmark Hashcat-compatible rule files. Hashcat's public rule documentation and externally observable rule behavior serve as compatibility references. Matching command mnemonics, operand formats, and transformation results are required for interoperability; that functional compatibility is not a claim that Hashcat implementation code was reused.

## Kernel implementation locations in this snapshot

The OpenCL C source is embedded in the following project files rather than distributed as copied Hashcat kernel files:

| File | RULEOPS implementation scope |
|---|---|
| `rulest/kernel_source.py` | Core RULEST OpenCL template: rule application, rule search/generation, Bloom-filter work, chain generation, and CELF-related GPU operations. |
| `rulest/stage0_gpu.py` | Stage-0 OpenCL prefilter. |
| `rulest/stage0_gpu_native.py` | Native Stage-0 generation and Rulestripper target/generation kernels. |
| `programs/aether.py` | Aether's OpenCL rule-processing kernel used for performance measurements. |
| `programs/concentrator.py` | Concentrator's OpenCL batch-validation kernel. |
| `rule_ranker/ranker.py` | Rule Ranker's OpenCL scoring/application kernel. |
| `rule_ranker/celf_recompute_gpu.py` | Rule Ranker CELF GPU recomputation, target-table, and active-slot kernels. |

`rulest/gpu_engine.py` loads and builds the RULEST kernel template; it is an orchestration/build path, not a separate copied Hashcat kernel source.

## What is and is not being claimed

This declaration is specifically about the provenance of the **kernel implementation code**. It does not claim that RULEOPS invented the Hashcat rule language, its command names, or its documented transformation semantics. Those belong to Hashcat's format and are implemented here for compatibility.

It also does not claim that every algorithmic idea used in RULEOPS is historically unprecedented. The claim is narrower: the OpenCL kernel source in this release was authored for RULEOPS and was not copied or directly ported from Hashcat source files.

## Compatibility references and validation

RULEOPS maintains its own rule parsing, validation, CPU-side semantics, and OpenCL implementations. Relevant project tests include:

- `tests/test_opencl_rule_parity.py`
- `tests/test_kernel_apply_parity.py`
- `tests/test_hashcat8_rule_ops.py`
- `tests/test_hashcat_rule_semantics.py`
- `tests/test_hashcat_rule_validation.py`

These tests concern parsing, supported semantics, CPU/OpenCL parity, and compilation/behavior. They are compatibility and correctness checks; they are not, by themselves, proof of authorship.

The project refers to Hashcat's public rule documentation as a behavioral specification. No Hashcat kernel source file is listed as a RULEOPS runtime source dependency in this snapshot.

## Snapshot integrity

The following SHA-256 hashes identify the reviewed source files in the accompanying v2.9.2 snapshot. They allow a reviewer to confirm that the files being examined are the same files covered by this declaration.

| File | SHA-256 |
|---|---|
| `programs/aether.py` | `011420432ff7503705b20a6b7450f6a28791c124e688c826adb2c03726d9fe86` |
| `programs/concentrator.py` | `a798fa23c56bd7b44aaa162e5443592c6597068a1d8280755674694ae9293165` |
| `rulest/kernel_source.py` | `eae180e0f0d1b4c70b808542062911f30cc5fc2190bb2d73c00e65e8adf54149` |
| `rulest/stage0_gpu.py` | `bdd4941303d8d3212768310da08374706bec7c506c2e406be053040c5c27c95d` |
| `rulest/stage0_gpu_native.py` | `fb2ba410fcd4c922f8b60b818644baef37fc7d769a09ec70c3e0d97915bae921` |
| `rule_ranker/ranker.py` | `c50b2847e6f6900af3aee1e7ac28cb9c16f36ea13344ce6af197118ede8fd4a7` |
| `rule_ranker/celf_recompute_gpu.py` | `11421f5f752d25e0db9166712679db3c148d36fc6f231cfc68a81d8ea0d5e31c` |

## Scope and verification limitation

This document records the project maintainer's statement and a source-tree review of the named release snapshot. It is **not** an independent forensic code-similarity audit, legal opinion, or certification by a third party. A reviewer requiring formal assurance should also retain the repository's full Git history, contributor records, design notes, and any contemporaneous development artifacts.

The repository's `LICENSE` file governs RULEOPS code as stated there. This provenance note does not modify or interpret the licenses of Hashcat, other third-party software, or external dependencies.

---

**Project:** RULEOPS  
**Repository:** <https://github.com/A113L/RULEOPS>  
**Release:** `2.9.2`
