# Concentrator large-ruleset functional deduplication

> [← Documentation index](../README.md)

This page documents the large-ruleset signature-deduplication path inside
`programs/concentrator.py`. It is **not** the standalone Rule Minimizer
(`programs/minimizer.py`) and is **not** the integrated RULEST minimizer
(`rulest/minimize.py`). Do not transfer its storage model or progress messages
to either Rule Minimizer workflow.

## Large-ruleset path

Concentrator switches to a temporary on-disk SQLite signature map when the
input ruleset exceeds `_MIN_SQLITE_THRESHOLD` (currently 1,000,000 rules). The
smaller-input path remains in memory. The temporary file is named
`concentrator_minsig_<pid>.db` in the configured temporary directory and is
removed in a `finally` block when the operation completes or raises an error.

For supported rules, the implementation computes the rule signature, serializes
it, hashes the serialized signature to a key, and inserts that key with the rule
text and occurrence count. On a signature conflict, the upsert compares the
incoming count with the count currently stored for that signature, may replace
the representative rule, and adds the incoming count to the stored total.
Inserts are committed in batches of 10,000 rows. Rules with unsupported opcodes
are held separately and appended without being collapsed against other
unsupported rules.

## Progress reporting

The Python loop over the input list is wrapped in `tqdm` with the description
`Sig (SQLite)` and unit `rules`. The UI's log-phase classifier recognizes that
label as `Concentrator · Functional minimization`. This is ordinary rule-loop
progress; the implementation does **not** install a SQLite virtual-machine
progress handler or report SQLite VM instruction counts. The tqdm total comes
from the input list being processed.

## Scope boundary

The Rule Minimizer uses compact in-memory candidate records and offset-indexed
rule storage. It does not use this Concentrator database path. See the
[Rule Minimizer guide](../guides/MINIMIZER.md) and
[Performance diagnostics](PERFORMANCE_DIAGNOSTICS.md) for its algorithms and
measured RULEST runs.
