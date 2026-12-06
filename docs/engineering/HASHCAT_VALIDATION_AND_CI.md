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

## CI status and hardware validation

The repository currently does not include GitHub Actions workflow files. The
previous `.github/workflows/ci.yml` and
`.github/workflows/opencl-gpu.yml` definitions were removed; therefore pushes
to this repository do not automatically run the commands below.

Until CI is reintroduced, run the hardware-independent suite locally and
retain its output with the release candidate. OpenCL parity must be run on a
machine with a working OpenCL runtime and the target vendor's GPU driver.
Setting `RULEOPS_OPENCL_VENDOR` makes a missing matching device a hard failure
rather than a skip. Do not describe a vendor as validated until the test has
actually passed on that vendor's hardware.

## Local commands

```bash
# Hardware-independent suite
python -m pytest -q -m "not opencl" --tb=short

# OpenCL parity on any local GPU
python -m pytest -q -m opencl tests/test_opencl_rule_parity.py

# Require a specific vendor
RULEOPS_OPENCL_VENDOR=nvidia python -m pytest -q -m opencl tests/test_opencl_rule_parity.py
```

## Hashcat 8.1 A-string support

`AN<delimiter>STR<delimiter>` is supported by the shared parser, CPU
interpreters, Rule Helper preview and the RULEST, Rule Ranker, CELF and Aether
OpenCL paths. The tokenizer consumes the complete delimited operand, so spaces
inside the payload do not split the rule chain. This operator requires Hashcat
8.1.0 or newer; earlier versions do not recognize A-string rules. Literal UTF-8 and `\xHH` byte
escapes are handled as byte strings and each payload byte counts against
Hashcat's 31-operation rule limit.

RULEST generates A-string candidates only in its dedicated Stage-S family;
Stage 0 / Token-Strip and Stage 1 do not generate or receive automatic A atoms.
The independent `--stage-s-a-string-max-rules` cap defaults to the complete inventory of 5,775 curated UTF-8 payloads / 196,810 Hashcat-valid positional rules. The
inventory covers popular password phrases, years, common dates, emoji and
Unicode symbols; it never mines arbitrary TARGET fragments. `0` disables this
Stage-S family. `--token-strip-max-rules` applies only to ordinary Stage-0
rules and defaults to `0` (unlimited); positive values are optional early-stop
caps. `--disable-stage-s-a-strings` disables only the A-string family; the
Control Center exposes the enable switch and numeric cap. Stage S expands each payload across positions `0` through `36 − UTF-8 byte length`
plus append `z`, and streams rule batches to OpenCL. Positions are byte-oriented
and conform to Hashcat 8.1's maximum insertion-position boundary of 35. Multi-GPU execution shards payloads among devices and reuses BASE/Bloom
buffers. Only Stage-S A atoms that produce Bloom hits are promoted into
Stage-2 atomic/random-chain pools and Stage-3 GA mutation pools; the complete
curated inventory is not copied into those stages. A atoms remain excluded
from generation-zero GA seeds and initial-population construction, but are
available to later mutation/crossover. Stage 2, GA and CELF enforce the
aggregate 31-operation limit for each complete chain. Explicit A rules remain
supported by parser, validator, CPU and OpenCL interpreters.

The Concentrator's maximum input-line setting is a separate UTF-8 byte-length
bound (255 bytes by default), not Hashcat's operation limit. Keeping these
limits separate prevents long but valid `A` rule lines from being dropped
before syntax validation.
