"""
Mutable runtime flags shared across the whole package.

IMPORTANT: always access these as `state.VERBOSE` / `state.ALLOW_REJECT_RULES`
(i.e. `from . import state`) rather than `from .state import VERBOSE`. The
CLI (cli.main) sets these after argument parsing; other modules must see the
live value, and a `from .state import X` import would bind a stale copy at
import time instead of reading the module's current value.
"""
VERBOSE = False
ALLOW_REJECT_RULES = False

# Optional filter: when True, drop rules whose chain contains an "aggressive
# truncation" command (x / O / '; see common.AGGRESSIVE_TRUNCATION_COMMANDS)
# wherever should_exclude_rule() is consulted, and at the earliest Stage 0/1
# atomic-rule generation point (kernel_source.GPUCompatibleRulesGenerator) and
# the CELF external seed-file loader (celf_seed_rules.load_celf_seed_rules).
# Off by default; set from --exclude-aggressive-truncation / the matching
# web UI toggle.
EXCLUDE_AGGRESSIVE_TRUNCATION = False

# RNG seed for this run, set by cli.main() from --seed/-S (or left None for
# the old default of "different every run"). Read this rather than caching
# the value, for the same reason as the flags above. See common.set_global_seed().
RNG_SEED = None
