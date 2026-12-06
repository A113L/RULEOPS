"""
Mutable runtime flags shared across the whole package.

IMPORTANT: always access these as `state.VERBOSE` / `state.ALLOW_REJECT_RULES`
(i.e. `from . import state`) rather than `from .state import VERBOSE`. The
CLI (cli.main) sets these after argument parsing; other modules must see the
live value, and a `from .state import X` import would bind a stale copy at
import time instead of reading the module's current value.
"""
import os


VERBOSE = False
ALLOW_REJECT_RULES = False

# Optional filter: when True, drop rules whose chain contains an "aggressive
# truncation" command (x / O / '; see common.AGGRESSIVE_TRUNCATION_COMMANDS)
# wherever should_exclude_rule() is consulted, and at the earliest Stage 0/1
# atomic-rule generation point (kernel_source.GPUCompatibleRulesGenerator) and
# the CELF external seed-file loader (celf_seed_rules.load_celf_seed_rules).
# Off by default; set from --exclude-aggressive-truncation / the matching
# web UI toggle.
# Spawned processes import this module afresh, so mirror the CLI setting in
# the environment as well as in the module global. This covers worker pools
# whose initializer arguments predate the optional filter.
_EXCLUDE_AGGRESSIVE_TRUNCATION_ENV = "RULEST_EXCLUDE_AGGRESSIVE_TRUNCATION"
EXCLUDE_AGGRESSIVE_TRUNCATION = os.environ.get(
    _EXCLUDE_AGGRESSIVE_TRUNCATION_ENV, ""
).strip().lower() in {"1", "true", "yes", "on"}

# Optional A-string chain normalization. Off by default: A-string operations
# are kept exactly where they occur and remain eligible in Stage-2/GA chains,
# including non-terminal positions. When enabled, A-string operations are
# moved behind ordinary operations before candidate chains are accepted or
# evolved. The environment mirror also covers spawned workers that start
# outside the usual param path.
_NORMALIZE_A_STRINGS_ENV = "RULEST_NORMALIZE_A_STRINGS"
NORMALIZE_A_STRINGS = os.environ.get(
    _NORMALIZE_A_STRINGS_ENV, ""
).strip().lower() in {"1", "true", "yes", "on"}


def set_normalize_a_strings(enabled: bool) -> None:
    """Set A-string normalization in this process and future spawn workers."""
    global NORMALIZE_A_STRINGS
    NORMALIZE_A_STRINGS = bool(enabled)
    os.environ[_NORMALIZE_A_STRINGS_ENV] = "1" if NORMALIZE_A_STRINGS else "0"


def set_exclude_aggressive_truncation(enabled: bool) -> None:
    """Set the filter in this process and propagate it to future spawn workers."""
    global EXCLUDE_AGGRESSIVE_TRUNCATION
    EXCLUDE_AGGRESSIVE_TRUNCATION = bool(enabled)
    os.environ[_EXCLUDE_AGGRESSIVE_TRUNCATION_ENV] = (
        "1" if EXCLUDE_AGGRESSIVE_TRUNCATION else "0"
    )


def apply_worker_params(params) -> None:
    """Apply runtime options carried in GPU-worker parameter snapshots."""
    global ALLOW_REJECT_RULES
    if "ALLOW_REJECT_RULES" in params:
        ALLOW_REJECT_RULES = bool(params["ALLOW_REJECT_RULES"])
    if "EXCLUDE_AGGRESSIVE_TRUNCATION" in params:
        set_exclude_aggressive_truncation(
            params["EXCLUDE_AGGRESSIVE_TRUNCATION"]
        )
    if "NORMALIZE_A_STRINGS" in params:
        set_normalize_a_strings(params["NORMALIZE_A_STRINGS"])

# RNG seed for this run, set by cli.main() from --seed/-S (or left None for
# the old default of "different every run"). Read this rather than caching
# the value, for the same reason as the flags above. See common.set_global_seed().
RNG_SEED = None
