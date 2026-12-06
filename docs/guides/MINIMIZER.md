# Rule Minimizer guide

> [← Documentation index](../README.md) · [User Guide — CLI + UI](USER_GUIDE.md)

## 1. Purpose

Rule Minimizer reduces a Hashcat rule file by removing later rules that have the same behavior as an earlier rule on the active probe set. It preserves the first occurrence of each signature, so the input order—and any ranking encoded by that order—remains intact.

The tool is useful as a final cleanup step after rule generation, extraction, collection, or ranking. It is not a coverage optimizer: it does not score rules against a CRACKED set, select rules by marginal recovery, or benchmark GPU execution time.

Standalone entry point:

```bash
python programs/minimizer.py ruleset.rule --output minimized.rule
```

The same engine is available in the authenticated Control Center under **Rule Minimizer**.

## 2. How signature-based minimization works

For each input rule, the Minimizer applies the rule to every word in the active probe set and records the ordered outputs as that rule's signature.

- If two rules have identical signatures, the later rule is removed.
- If their signatures differ on at least one probe word, both rules are retained.
- The first rule in each matching-signature group is kept, preserving the original file order.

The implementation evaluates an initial diverse batch of probes first, then refines only groups that still collide. The complete active probe set is used to resolve remaining collisions; this staged execution changes the amount of work, not the signature comparison.

In the integrated RULEST pipeline, minimization uses an offset-indexed NumPy record array and progressively compacts unresolved signature collisions in place. The pipeline can use up to 12 worker processes, clamped to the available CPU capacity. It retains each candidate's parsed depth and hit count in the record so final collision resolution does not need to parse or look up every remaining rule again. This worker policy is separate from the standalone CLI's explicit `--workers` setting.

### In-memory storage and worker model

The integrated minimizer packs the rule corpus into one UTF-8 byte buffer with a `uint64` offset table. When multiprocessing is used, the buffer and offsets are placed in shared memory; workers attach to that segment by name and receive bounded integer index ranges rather than serialized rule strings. Rule lookup takes a `memoryview` slice, avoiding an intermediate `bytes` object. The Python rule interpreter still requires a `str`, so one decoded string is created at the evaluation boundary; the path avoids retaining a second corpus or sending millions of strings through worker queues.

Each candidate is represented by a fixed-width NumPy record containing its signature, kind, source index, parsed depth and hit count. Sorting and collision compaction happen in the active record buffer; later probe batches evaluate only unresolved collisions. The integrated bulk path also bypasses the common per-process LRU cache so one-off probe outputs do not accumulate as cached Python strings. The standalone CLI uses compact in-memory records and source indices as well, but its explicit `--workers` option controls its own worker pool.

**Important limitation:** matching signatures prove matching behavior only on the finite active probe set. They do not prove that two rules are equivalent for every possible input word. Add representative probe words or a probe wordlist when the intended input domain requires extra coverage.

## 3. Example: an input-specific `L` / `B` collision

`LN` and `BNX` can produce the same result for a particular input when they target the same byte position and the byte at that position equals operand `X`.

For example, the byte at zero-based position `1` in `password` is ASCII `a` (`0x61`):

```text
Input: password

L1   0x61 << 1       = 0xC2
B1a  0x61 + 0x61     = 0xC2  (modulo 256)

Both rules produce the same byte sequence:
70 C2 73 73 77 6F 72 64
```

In the default non-multibyte mode, that byte sequence is displayed using Latin-1 as `pÂssword`.

This is an **input-specific collision**, not global equivalence. The built-in probe set contains many words whose byte at position `1` is not `a`, so `L1` and `B1a` have different full signatures and the Minimizer correctly keeps both. `--extra-probes` and `--probe-file` add probes to the built-in set; they do not replace it.

The same distinction applies to other byte-level rules: identical output for one word is not sufficient for deduplication unless the outputs match across the complete active probe set.

## 4. Probe set

Every run includes the built-in probe set. It currently contains 50 deduplicated ASCII-oriented words selected to exercise:

- very short words and positional edge cases;
- common password-like words and mixed-case inputs;
- words with digits and punctuation;
- repeated characters;
- long inputs up to 36 characters, so position arguments `A`–`Z` (10–35) are exercised;
- the printable ASCII character range.

Additional probe sources are appended in this order, with duplicate words removed while preserving the first occurrence:

1. Built-in probes.
2. The extra Unicode probes, when `--multibyte` is enabled.
3. Words supplied through `--extra-probes`.
4. A sample from `--probe-file`, if supplied.

A probe file is read as Latin-1 text. If it contains more than `--probe-words`, the Minimizer selects a reproducible random sample using `--seed`; if it contains fewer words, all non-empty lines are used. The file is an additional source, not a replacement for the built-in probes.

Inspect the built-in lists with:

```bash
python programs/minimizer.py --list-probes
python programs/minimizer.py --multibyte --list-probes
```

### Multibyte / Unicode mode

By default, rule processing uses byte-oriented Latin-1 encoding, matching the Minimizer's default single-byte processing model. Enable `--multibyte` to encode words as UTF-8 byte sequences and activate additional probes for Polish, German, French, Russian, Chinese and Japanese text.

Hashcat rule operations still act on bytes, not Unicode code points. A structural operation can split a multi-byte UTF-8 character. In that case, the Minimizer preserves and compares the raw invalid UTF-8 bytes as a distinct result rather than treating every invalid sequence as the same output.

Use this mode when the rule inputs are expected to contain non-ASCII UTF-8 text. It does not convert byte-oriented Hashcat rules into Unicode-aware character operations.

## 5. Command-line usage

### Basic run

```bash
python programs/minimizer.py candidates.rule -o candidates.minimized.rule
```

If `-o/--output` is omitted, the output is named by inserting `.minimized` before the input extension. For example, `candidates.rule` produces `candidates.minimized.rule`.

### Add representative words

```bash
python programs/minimizer.py candidates.rule -o minimized.rule \
  --extra-probes password admin letmein root test
```

### Sample a probe wordlist

```bash
python programs/minimizer.py candidates.rule -o minimized.rule \
  --probe-file audit_words.txt --probe-words 200 --seed 42
```

The same seed and unchanged probe file produce the same sample. The built-in probe set remains active.

### Use multiple worker processes

```bash
python programs/minimizer.py candidates.rule -o minimized.rule --workers 8
```

The default is one process. Set `--workers 0` to use the CPU count detected by Python.

### Enable UTF-8 byte processing

```bash
python programs/minimizer.py candidates.rule -o minimized_utf8.rule --multibyte
```

### Inspect rule behavior

Trace one rule against the active probe set:

```bash
python programs/minimizer.py candidates.rule --debug-rule "l r $1"
```

Trace every rule in a separate file:

```bash
python programs/minimizer.py candidates.rule --debug-file dropped_rules.txt
```

`--debug-file` expects one rule per line in the file being traced. As with the other operations, the current CLI also requires the positional `rules_file` argument.

Enable verbose keep/remove diagnostics:

```bash
python programs/minimizer.py candidates.rule -o minimized.rule --debug
```

## 6. Command-line options

| Option | Default | Description |
|---|---:|---|
| `rules_file` | Required | Input Hashcat rule file. |
| `-o`, `--output` | Derived from input | Output file path. |
| `--extra-probes WORD ...` | None | Additional probe words appended to built-ins. |
| `--probe-file FILE` | None | Wordlist used as an additional probe source. |
| `--probe-words N` | `50` | Maximum number of words sampled from the probe file. |
| `--seed N` | `42` | Random seed for reproducible probe-file sampling. |
| `--list-probes` | Off | Print the probe lists and exit; does not require `rules_file`. |
| `--multibyte` | Off | Process inputs as UTF-8 byte sequences and activate Unicode probes. |
| `--workers N` | `1` | Worker processes; `0` selects the detected CPU count. |
| `--debug` | Off | Print detailed keep/remove diagnostics to stderr. |
| `--debug-rule RULE` | None | Trace one rule against the active probes and exit. |
| `--debug-file FILE` | None | Trace each rule in a file against the active probes and exit. |

Run `python programs/minimizer.py --help` for the CLI's current help text.

## 7. Rule-file handling and interpreter coverage

The input is read as one rule per line. Empty lines and lines beginning with `#` are skipped. A `#` inside a rule line is not treated as an inline comment because it can be a valid rule argument.

Every active input line must satisfy the shared RULEOPS Hashcat `-r` contract:
**at most 31 operations per complete rule and 255 UTF-8 bytes per source line**
(the CR/LF line terminator is excluded). The byte count includes expanded-format
spaces and any leading/trailing whitespace. Over-limit or CLI-only `-j`/`-k`
commands are skipped; the Minimizer never truncates a rule. The same contract
applies to `--debug-rule`, `--debug-file`, and the retained output.

Both concatenated Hashcat syntax (`lr$1`) and space-separated syntax (`l r $1`) are accepted, including mixed lines. The parser also recognizes `\xNN` escapes in argument positions.

The Python applicator implements the rule operations used by the current RULEOPS interpreter, including Hashcat 8 byte-level operations `h`, `H`, `S`, `vNX` and `BNX`, as well as `NnXY`. This is an implemented subset, not a claim that every Hashcat command is supported by this standalone interpreter.

If a rule contains an unsupported opcode, it receives a rule-specific unsupported signature. This prevents different unsupported rules from being incorrectly collapsed into one shared “no change” result. Such rules are therefore retained unless the exact same unsupported rule text occurs again.

## 8. Output and verification

The output file starts with comments recording the generation time, source filename, probe count, input rule count, number kept, and number removed. The retained rules follow, one per line, in their original relative order.

The terminal summary reports the input count, retained count, removed count and removal percentage. In current integrated RULEST builds, the minimizer emits a `[MINIMIZE] Phase timings:` line with setup, pool startup, initial signatures, refinement signatures, sorting/compaction, final collision resolution, survivor rebuild and worker cleanup. This internal phase line is separate from the global `--profile` table: `--profile` reports the total minimization-stage wall time and OpenCL event details for applicable GPU stages, not those internal CPU sub-phases. Activity heartbeats are shown during setup and other phases that do not have a determinate progress total; these distinguish active work from a stalled process. The tool also prints a Hashcat verification hint. You can independently inspect candidate counts with a command such as:

```bash
hashcat --stdout -r minimized.rule password.txt | sort -u | wc -l
```

That command checks output uniqueness for the chosen wordlist and is not a substitute for choosing representative probe inputs.

## 8.1 Historical pre-acceleration integrated RULEST run (2026-12-02)

One production `engine.log` run on an RTX 3060 Ti processed 1,029,737
minimization candidates with 50 probes in seven progressive groups
(`8+8+8+8+8+8+2`) and eight workers. The integrated path used an in-memory,
offset-indexed rule corpus. It completed from the minimizer start to
`[MINIMIZE] Done` in about 81 seconds, retained 792,940 rules and reported
236,797 removed (23.0%). This is a single workload observation, not a runtime
guarantee for the standalone CLI or a controlled before/after benchmark.

The supplied log does not contain the `[MINIMIZE] Phase timings:` line emitted
by current source builds, so it provides no per-subphase timing breakdown. It
also does not provide process/worker peak RSS. Its shared wordlist-buffer
reservations are documented separately in
[Memory optimization](../engineering/MEMORY_OPTIMIZATION.md). For a real
RULEST execution profile, add `--profile` to the `run_rulest.py` command; see
[Performance diagnostics](../engineering/PERFORMANCE_DIAGNOSTICS.md). Do not
confuse that switch with `--topn-profile`, which only supplies PCFG metadata to
Top-N seed generation.

## 8.2 Latest integrated RULEST profile (2026-12-05)

The newer user-supplied `engine(1).log` is the current post-acceleration
reference. It processed **1,612,586 candidates** using **50 probes** in seven
progressive groups (`8+8+8+8+8+8+2`) and **12 workers**. The log explicitly
reports `in-memory offsets (no temporary database)`. The integrated stage
completed in **65.04 seconds** at **24,792.6 rules/s**, retained **1,291,098**
rules and reported **321,488 removed (19.9%)** in the minimizer-local summary.

The internal timings were: setup 1.76 s, pool startup 0.56 s, initial
signatures 21.37 s, refinement signatures 30.94 s, sort/compact 5.58 s, final
resolution 2.58 s, survivor rebuild 1.40 s and pool cleanup 0.20 s (64.40 s
combined). The global RULEST profile assigns minimization **1:05 / 3.6%** of
the 30:00 run, so it is no longer the main end-to-end bottleneck in this
workload; CELF selection dominates at 12:07 / 40.4%.

Against the 2026-12-02 pre-acceleration observation (1,029,737 candidates,
8 workers, about 81 s / roughly 12.7k candidates/s), this run processed 56.6%
more candidates in less time and reports approximately 1.95× the observed
throughput. This is not a controlled A/B test: worker count and candidate
corpus differ. Treat it as a useful run-to-run observation, not a universal
speedup guarantee. Neither log measures peak parent or worker RSS.

The minimizer-local accounting is internally consistent:
1,612,586 − 1,291,098 = 321,488 removed. The final top-level summary reports
321,487, a one-rule discrepancy that should be kept visible in downstream
accounting. See [Performance diagnostics](../engineering/PERFORMANCE_DIAGNOSTICS.md)
for the full stage, CELF, GA and memory profile.

## 9. Control Center workflow

1. Open **Rule Minimizer** in the authenticated Control Center.
2. Upload an input rule file or select a saved rule file from the reusable library.
3. Optionally upload a probe wordlist or select one from the library.
4. Configure the number of sampled probe words, worker processes and random seed.
5. Add any extra probe words in the whitespace-separated text area.
6. Enable **Multibyte / Unicode mode** when the input corpus should be processed as UTF-8 bytes.
7. Set the output filename and select **Minimize rules**.
8. Follow the live stage/status panel and download the generated rule file from the output list.

## 10. Practical recommendations

- Keep an untouched copy of the input ruleset; minimization is a reduction step.
- Preserve the original order when it represents rule frequency or priority—the tool does this for retained rules.
- Add representative words from the intended input domain, especially when rules target uncommon characters, positions, or byte values.
- Use `--multibyte` for UTF-8 corpora containing non-ASCII characters.
- Treat a removed rule as redundant only with respect to the active probe set, not as a mathematical proof of universal equivalence.
- Use `--debug-rule` or `--debug-file` to understand transformations before interpreting a surprising reduction.
