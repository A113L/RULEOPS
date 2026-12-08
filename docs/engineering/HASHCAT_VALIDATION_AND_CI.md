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

Hashcat's rule reference defines a maximum of 31 expanded operations. For
byte-emitting operands, `$`, `^`, `i`, `o` and `v` consume one operation per
UTF-8 operand byte; `A` string insertion likewise consumes one operation per
payload byte. The operation budget is therefore not a source-character count.
Position arguments use `0`–`9` and `A`–`Z`; lower-case letters remain valid
literal character operands. Commands such as memory and reject operations are
`-j`/`-k`-only and are not legal in ordinary `-r` files. The parser keeps those
categories distinct so a valid transform such as `v0a` cannot be confused with
a reject operator based on its length. See the upstream
[Hashcat rule reference](https://github.com/hashcat/hashcat/blob/master/docs/rules.txt)
and [Hashcat limits](https://github.com/hashcat/hashcat/blob/master/docs/limits.txt).

## Unified RULEOPS rule-file contract

Every RULEOPS tool that imports, validates, transforms, ranks, minimizes, or
exports an ordinary Hashcat `-r` rule uses the same shared parser and these
limits:

- **31 operations maximum per complete rule/chain.** Hashcat 8.1 A-string
  payload bytes each count toward this operation budget.
- **255 UTF-8 bytes maximum per source line by default.** Count the original
  rule line after removing only its CR/LF terminator; do not count Unicode
  code points and do not silently truncate. Leading/trailing spaces that are
  part of the source line count toward this byte limit.
- Blank lines and full-line comments are file framing, not rules. CLI-only
  `-j`/`-k` commands are rejected by ordinary `-r` import/export paths.

The 31-operation cap is Hashcat's rule-engine limit. The 255-byte source-line
cap is RULEOPS' default input/output safety contract, not a claim that Hashcat
documentation defines a 255-byte on-disk line limit. `--max_length` in
Concentrator may lower the input cap (1–255 bytes); other tools use 255 bytes
by default. A caller may use the parser's explicit `max_line_bytes=None` only
for internal analysis of synthetic candidates, never to accept or write a
rule file.

Internal storage reserves one additional byte for a NUL terminator where the
backend requires it (256-byte CPU/GPU stride for a 255-byte source line).
Ranker's fixed-width GPU rows store 255 source bytes directly. All output
writers revalidate before serialization; overlong or over-operation rules are
rejected rather than truncated.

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
The built-in A-string inventory contains 5,775 curated UTF-8 payloads / 196,810
Hashcat-valid positional rules. The independent `--stage-s-a-string-max-rules`
control defaults to `0` (unlimited) across that inventory plus any user payload
file; positive values impose an optional shared cap, with user-file payloads
prioritized. `0` never disables generation. The inventory covers popular
password phrases, years, common dates, emoji and Unicode symbols; it never mines
arbitrary TARGET fragments. `--token-strip-max-rules` applies only to ordinary
Stage-0 rules and defaults to `0` (unlimited); positive values are optional
early-stop caps. `--disable-stage-s-a-strings` disables only the built-in
A-string inventory; the Control Center exposes the source switch and numeric cap. Stage S expands each payload across positions `0` through `36 − UTF-8 byte length`
plus append `z`, and streams rule batches to OpenCL. Positions are byte-oriented
and conform to Hashcat 8.1's maximum insertion-position boundary of 35. Multi-GPU execution shards payloads among devices and reuses BASE/Bloom
buffers. Only Stage-S A atoms that produce Bloom hits are promoted into
Stage-2 atomic/random-chain pools; the complete
curated inventory is not copied into later stages. Stage 2 and CELF enforce the
aggregate 31-operation limit for each complete chain. Explicit A rules remain
supported by parser, validator, CPU and OpenCL interpreters.

Concentrator exposes an optional lower `--max_length` byte cap; the hard RULEOPS default remains 255 UTF-8 bytes for every standard rule-file consumer.
