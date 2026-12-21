# Rulestripper Fast Decomposition

> [← Documentation index](../README.md) · [User Guide — CLI + UI](../guides/USER_GUIDE.md)

## 1. Purpose

Rulestripper is a GPU-native OpenCL engine that empirically decomposes each TARGET entry into a candidate BASE stem plus a sequence of Hashcat rule operations. Candidate generation, exact TARGET verification and cross-batch rule-chain deduplication execute on the GPU; the host retains packed input arenas and serializes compact result records.

The central question is:

> Can a word in TARGET be reconstructed from a word in BASE by applying a supported Hashcat rule or rule chain?

Rulestripper is designed for fast candidate discovery over large wordlists. It is not a password cracker, a rule-performance benchmark, or a proof that every possible decomposition has been found. It does not calculate hash recovery or TARGET coverage scores.

The runtime uses two complementary GPU passes: inverse generation from TARGET (BASE membership lookup) and forward generation from BASE (GPU-resident TARGET lookup). Both passes use bounded batches and a persistent on-device exact rule-chain dedup table. There is no CPU extraction fallback; unsupported input sizes or GPU resource exhaustion stop the run with an explicit error.

## 2. Inputs and normalization

Rulestripper takes two newline-delimited wordlists:

- **BASE** — source words that may act as stems.
- **TARGET** — words to explain using a BASE stem and Hashcat transformations.

The loader skips empty lines and removes line terminators. BASE entries are converted to lowercase before being packed into shared memory. TARGET entries retain their original case because case differences can be part of the transformation to reconstruct.

The input files are read in two passes and packed as UTF-8 bytes plus a shared 64-bit offset table. This avoids building a large Python list containing millions of independent strings. The number of scanned TARGET entries is the number of non-empty input lines; duplicate TARGET lines are still scanned, while duplicate extracted rule chains are removed from the final result set.

Words longer than the current `MAX_WORD_LEN` limit (256 UTF-8 bytes) fail preflight; GPU Rulestripper does not silently skip them or fall back to CPU.

## 3. Decomposition model

For a given TARGET word, Rulestripper generates plausible source stems by reversing or removing transformations from the TARGET side, then checks whether a candidate stem is present in the BASE membership index.

A candidate chain is accepted only when the GPU-side conditions hold:

1. The candidate stem meets the configured minimum length.
2. The candidate is found in the compact BASE membership structure or the full-byte TARGET index.
3. The generated chain fits the configured depth and rule-byte limits.
4. The OpenCL Hashcat-compatible byte interpreter replays the chain and produces the original TARGET bytes exactly.

No Python validator or CPU rule-replay fallback is run over extracted results. The host only decodes compact records for serialization and writes the final rule file.

The engine collects a **set of unique rule chains across the whole TARGET file**. It does not produce a permanent one-to-one mapping from each TARGET line to its source BASE word, and it does not report which individual TARGET entries were explained by each chain.

## 4. Core decomposition workflow

For each TARGET word, the worker applies the following families of checks. The first five are the original extraction families; ten extended families are enabled by default.

### 4.1 Letter and boundary decomposition

The letter mode treats digits and selected punctuation characters as boundaries and scans possible prefixes, suffixes, and middle segments. The middle segment must be long enough to qualify as a stem candidate.

For a candidate middle segment, Rulestripper:

1. Generates possible leet-decoded forms.
2. Infers possible case operations.
3. Converts the decoded middle to lowercase and checks it against BASE.
4. Builds prefix operations using Hashcat `^` and suffix operations using `$`.
5. Tries a small set of plausible operation orderings.
6. Validates and replays every complete chain against the original TARGET word.

The boundary operations are generated in the required order: prefix characters are prepended in reverse traversal order so that the final word has the original prefix order; suffix characters are appended in forward order.

### 4.2 Leet decoding

The current built-in mapping table is:

| TARGET character | Possible BASE character | Rule |
|---|---|---|
| `@` | `a` | `sa@` |
| `3` | `e` | `se3` |
| `0` | `o` | `so0` |
| `1` | `i` or `l` | `si1` or `sl1` |
| `5` | `s` | `ss5` |
| `$` | `s` | `ss$` |
| `7` | `t` | `st7` |
| `4` | `a` | `sa4` |
| `!` | `i` | `si!` |

Rulestripper explores combinations for the recognized characters. The `--leet-amb` setting limits the number of **ambiguous positions**—positions with more than one decoding option—not the total number of leet characters. The default is 3. If a middle segment exceeds that ambiguity limit, that leet-decoding path is skipped.

### 4.3 Case inference

The case-inference helper checks whether the decoded stem can be reconstructed using one of these patterns:

- `u` — uppercase the whole word;
- `c` — capitalize the first character and lowercase the remainder;
- `C` — lowercase the first character and uppercase the remainder;
- `t` — toggle the case of every character;
- `E` — Hashcat title-case behavior;
- `Tn` — toggle individual uppercase positions when every required position is within 0–9.

When no recognized pattern is found, the current implementation can fall back to no case operation. It does not enumerate every possible ordering or every possible per-character case program.

### 4.4 Candidate chain orderings

The letter decomposition does not try every permutation of all operations. It tests a constrained set of orderings to keep the search bounded:

1. Case operations, then leet substitutions, then prefix and suffix operations.
2. Leet substitutions, then case operations, then prefix and suffix operations, when both case and leet operations are present.
3. Prefix operations, then case and leet operations, then suffix operations, when a boundary prefix and case/leet work are present.

Reverse and edge-delete modes can add a leading operation before these sequences. Every constructed chain must still pass the validator and exact replay check.

## 5. The 15 extraction families

The current implementation advertises 15 extraction modes: five original families and ten extended families.

### Original families

| Family | Hashcat operation(s) | What it detects |
|---|---|---|
| **Letter** | Case, leet, `^`, `$` | A letter-based BASE stem with recognized case/leet changes and boundary characters. |
| **Digit** | `^`, `$` | A pure numeric BASE stem surrounded by alphabetic or punctuation boundaries. The middle segment must consist only of digits. |
| **Reverse** | `r` plus letter decomposition | A reversed BASE middle segment, optionally with the same case/leet and boundary reconstruction. |
| **Delete edge** | `[`, `]` plus letter decomposition | A transformation where the first or last character is removed before the remaining target structure is explained. |
| **Duplicate / fold** | `d`, `f` | A target equal to a BASE stem duplicated end-to-end (`d`) or followed by its reverse (`f`). |

### Extended families (enabled by default)

| Family | Hashcat operation(s) | What it detects |
|---|---|---|
| **Hashcat 8 byte transforms** | `h`, `H`, `S`, `vNX` | Hex encoding in lower/upper case, the self-inverse keyboard-shift mapping, and periodic marker insertion. Matching is performed on UTF-8 bytes where required. |
| **Insert** | `iNX` | A target created by inserting one character, or a two-insertion chain, into a BASE stem. |
| **Swap** | `k`, `K`, `*MN` | Swapping the first two characters, the last two characters, or two indexed positions. |
| **Range** | `xNM`, `ONM` | Extracting a contiguous range from a BASE stem or omitting a contiguous range. |
| **Character duplicate** | `zN`, `ZN`, `q` | Repeating the first character, repeating the last character, or duplicating every character. |
| **ASCII / byte transform** | `+N`, `-N`, `LN`, `RN`, `.N`, `,N` | Per-position byte arithmetic and bit-shift transformations, including uniform increment/decrement chains across several positions. |
| **Truncate** | `'N` | A TARGET that is a prefix of a longer BASE word. |
| **Purge** | `@X` | Removing every occurrence of a character from a BASE stem. |
| **Repeat** | `pN` | Repeating the same BASE word multiple times; this is an alternative to the two-copy `d` case. |
| **Separator title-case** | `eX` | Title-casing after a supported separator: hyphen, underscore, space, or period. |

The extended modes are independent detectors. They do not imply that every TARGET is transformed by all 15 families, and the families do not cover every legal Hashcat rule command.

### Positional and mode-specific limits

Several detectors intentionally generate positions only in the first ten character positions (0–9), matching the current implementation's positional search loops. This applies to insertion, swap, range, ASCII-position and truncation detection. The Hashcat 8 `vNX` detector separately supports a base-36 interval value from 1 through 35.

The double-insertion detector considers positions in the first ten positions and requires a chain depth of at least 3. Single insertion requires a depth of at least 2. Other families have their own length and depth preconditions, so the same `--max-depth` value does not make every mode equally capable.

## 6. GPU execution and memory model

Rulestripper avoids testing every BASE word against every TARGET word for every possible rule family. The OpenCL backend splits the search into two complementary passes.

### 6.1 Inverse TARGET pass

Each GPU work-item processes one TARGET row. It generates possible source stems by reversing boundary, reverse, edge-delete, duplicate/fold, insertion and Hashcat 8 byte-level operations. Candidate BASE stems are checked against one compact byte-FNV membership table resident on the GPU. Every emitted record is replayed by the GPU Hashcat-compatible interpreter against the original TARGET bytes before it can enter the output stream.

### 6.2 Forward BASE pass

A second GPU kernel processes BASE rows and applies positional swap, character-duplicate, ASCII/bit-shift, repeat, separator-title, purge, range-extract, range-omit and truncate operations. It looks up each produced candidate in a GPU-resident TARGET hash table. Hash matches are confirmed by a full byte comparison, so collisions in the TARGET index cannot produce false matches. The same on-device replay validation and global rule-chain deduplication are used for records from both passes.

### 6.3 Packed inputs and bounded working memory

BASE and TARGET remain in packed UTF-8 shared-memory arenas with 64-bit row offsets. The host does not construct Python word lists, Python sets or per-worker copies of the input. The BASE membership structure is a compact 64-bit open-addressed table. TARGET bytes and offsets are uploaded once; a compact hash/row-index table is built directly on the GPU. Batch offsets are narrowed to 32-bit only for the current batch, after checking the byte range.

The GPU keeps the TARGET index, BASE membership table, a bounded output buffer and the persistent exact rule-dedup table. The host schedules batches, reads back only emitted records and writes the final rule file. Rules are not reparsed or deduplicated again on the CPU. If the device output or dedup arena is exhausted, Rulestripper stops rather than switching to CPU processing.

### 6.4 Two distinct verification paths

- **Inverse pass:** every candidate rule is replayed against the corresponding TARGET byte sequence before emission.
- **Forward pass:** the BASE stem is transformed, the candidate is found in the GPU TARGET index, and the same rule is replayed against the generated bytes before emission. The TARGET index verifies the full bytes after a hash match.

The compact BASE membership table uses 63-bit byte fingerprints with open addressing; as with the shared Rulest membership structure, the table is a compact probabilistic-fingerprint membership index rather than a byte-by-byte BASE store. TARGET lookup, by contrast, performs full byte comparison after a hash match.

### 6.5 Batch sizing

`--gpu-batch` controls TARGET rows per inverse batch. Extended BASE-to-TARGET work uses smaller internal batches so each work-item's bounded scratch area and output remain controlled. Increasing the TARGET batch may improve transfer/launch amortization but also increases temporary device memory and output pressure. It does not create CPU workers or duplicate the packed host wordlists.

## 7. Toggle-chain seeds are separate from empirical matches

Unless `--no-toggle-seeds` is set, Rulestripper appends a small, deterministic collection of toggle/leet seed chains to the GPU-extracted chains. These are static scaffolding rules, not empirical BASE/TARGET matches; their small combinatorial list is constructed and syntax-checked on the host. The 15 empirical extraction families remain GPU-native.

The generator includes:

- sequential position toggles (`T0 T1 …`);
- even-position toggle patterns;
- odd-position toggle patterns;
- combinations of toggle patterns with one or two entries from the built-in leet substitution list.

These are predefined seed candidates. They are syntax-validated, but they are **not proven to reconstruct a particular BASE/TARGET pair during the extraction pass**. The final output may therefore contain chains that were added as scaffolding rather than discovered from an observed decomposition.

For a result containing only chains derived from the BASE/TARGET extraction, use `--no-toggle-seeds`.

## 8. Settings and current limits

| Setting | CLI option | Current default / behavior |
|---|---|---|
| Maximum chain depth | `--max-depth N` | `0` becomes 31. Positive values limit operations in a chain. |
| Minimum stem length | `--min-stem N` | 4 bytes. |
| Leet ambiguity | `--leet-amb N` | 3 ambiguous positions in the original letter decomposition. |
| Toggle-chain seeds | `--no-toggle-seeds` | Included unless disabled; these are static host-generated scaffolding rules, not empirical matches. |
| Extended extraction modes | `--no-new-modes` | Enabled unless disabled; controls insertion, swap/range/ASCII/duplicate/purge/repeat/title and Hashcat 8 transform families. |
| Aggressive truncation | `--exclude-aggressive-truncation` | Enabled by default; excludes `x`, `O` and `'` candidates. |
| GPU batch size | `--gpu-batch N` | 1024 TARGET rows per inverse GPU batch. Forward BASE batches are capped separately. |
| ASCII offset range | `--ascii-range N` | Retained for compatibility; the current extractor searches its implemented ±1/bit-shift operators and does not use this value. |
| Worker count / chunk size | `--workers`, `--chunk-size` | Legacy flags accepted for old scripts but ignored; the empirical extraction path does not start CPU workers. |
| Debug output | `--debug` | Off by default. |

Additional implementation limits:

- BASE and TARGET words must be at most 256 UTF-8 bytes. Longer rows fail preflight; there is no CPU fallback.
- The default maximum chain depth is 31 operations.
- Several positional detectors intentionally search only positions 0–9.
- The TARGET GPU index uses a power-of-two open-addressed table and full byte comparison after a hash match.
- GPU output and exact dedup storage are bounded. Capacity exhaustion stops the run and reports an error instead of silently disabling GPU deduplication.
- The OpenCL device must support the 64-bit atomics used to construct the TARGET index.

