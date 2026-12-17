"""
Shared low-level utilities: colors/logging, the pause/resume keyboard
controller, global constants, the hashcat rule validator, the pure-Python
(CPU) rule applicator used for verification, and FNV-1a hashing.

Everything in this module is safe to `from .common import *` — nothing here
depends on any other rulest module.
"""
# Postpone built-in generic annotations for Python 3.8 compatibility. Rule
# Helper imports this module lazily when the preview endpoint is called.
from __future__ import annotations

import os
import sys
import time
import string
import functools
import shutil
import threading
import random
import tempfile
from collections import defaultdict

from . import state
from utilities.hashcat_rule_ops import apply_hashcat8_operator, apply_hashcat_string_insert
from utilities.hashcat_rule_validation import (
    HASHCAT_MAX_RULE_OPERATIONS,
    HASHCAT_MAX_RULE_LINE_BYTES,
    RULEST_GPU_OPERATORS,
    parse_hashcat_rule,
    tokenize_hashcat_rule,
    should_exclude_rule as _shared_should_exclude_rule,
    validate_rule_for_gpu as _shared_validate_rule_for_gpu,
)

# One shared tqdm format for word/rule search and minimization.
STANDARD_PROGRESS_BAR_FORMAT = "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}"

os.environ.setdefault('PYOPENCL_COMPILER_OUTPUT', '0')


def set_global_seed(seed):
    """Seed every RNG this process touches directly, so that two runs given
    the same --seed/-S on the same base/target wordlists produce byte-identical
    output.

    This seeds the stdlib `random` module (used for
    the hot/valid chain sampling in gpu_engine.py) and numpy's global RNG
    (used wherever a module does `np.random...` instead of a local
    `Generator`). It is deliberately idempotent and side-effect-free when
    ``seed`` is None, so call sites don't need to special-case "no seed was
    requested".

    Note this only covers *our* randomness. It is not, by itself, a complete
    determinism guarantee:
      - Python's hash of str/bytes is randomized per-process (PYTHONHASHSEED),
        which changes the iteration order of plain `set()`s (dicts are
        insertion-ordered and unaffected). cli.main() re-execs itself with a
        fixed PYTHONHASHSEED derived from --seed before this function is ever
        called, so that part is handled upstream of here, not in this
        function.
      - Floating-point reduction order on the GPU (e.g. work-group-size or
        driver-dependent summation order) can in rare cases differ from one
        run to the next regardless of any seed; this is a property of the
        OpenCL driver/hardware, not of rulest's own RNG usage.
    """
    if seed is None:
        return
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed & 0xFFFFFFFF)
    except Exception:
        pass

_WIN_MAX_POOL_WORKERS = 60  # stay safely under the 63-handle ceiling

def safe_worker_count(n_workers):
    """Clamp a requested worker/process count to a value that Windows'
    multiprocessing.Pool can actually handle."""
    n_workers = max(1, int(n_workers))
    if os.name == 'nt':
        n_workers = min(n_workers, _WIN_MAX_POOL_WORKERS)
    return n_workers

try:
    import tty as _tty, termios as _termios, select as _select
    _HAS_TERMIOS = True
except ImportError:
    _HAS_TERMIOS = False
try:
    import msvcrt as _msvcrt
    _HAS_MSVCRT = True
except ImportError:
    _HAS_MSVCRT = False

class KeyboardController:
    """One pause/resume/early-quit state machine for every RULEST process.

    The parent process owns terminal input (or the web control file). A local
    CLI run creates a small control file when it has a TTY, then broadcasts
    keystrokes to child processes through that file. Spawned/forked workers
    attach their own read-only listener and observe the same p/r/q sequence.
    """

    def __init__(self):
        self._owner_pid = os.getpid()
        self._paused = False
        self._quit = False
        self._lock = threading.Lock()
        self._thread = None
        self._control_thread = None
        self._control_file = os.environ.get('RULEST_CONTROL_FILE')
        self._control_offset = 0
        self._active = False
        self._quiet = False
        self._owns_control_file = False

    def _reset_after_fork(self):
        """Discard inherited thread/lock state and start a fresh worker listener."""
        pid = os.getpid()
        if pid == self._owner_pid:
            return
        self._owner_pid = pid
        self._paused = False
        self._quit = False
        self._lock = threading.Lock()
        self._thread = None
        self._control_thread = None
        self._active = False
        # Replay the command stream in the child. This restores the current
        # paused/quit state even when the parent received p before forking.
        self._control_offset = 0
        self._quiet = True
        self._owns_control_file = False
        self._control_file = os.environ.get('RULEST_CONTROL_FILE') or self._control_file

    def start(self, *, terminal=True, quiet=False):
        self._reset_after_fork()
        if self._active:
            return
        # A controller can be reused by an embedded caller or a test runner.
        # Refresh the externally supplied path on every new run instead of
        # retaining the previous run's control file and read offset.
        env_control_file = os.environ.get('RULEST_CONTROL_FILE')
        if env_control_file != self._control_file:
            self._control_file = env_control_file
            self._control_offset = 0
        with self._lock:
            self._paused = False
            self._quit = False
        has_terminal = bool(terminal and sys.stdin.isatty() and (_HAS_TERMIOS or _HAS_MSVCRT))

        # A local terminal run still needs an IPC channel for GPU/CPU workers.
        # Only the parent reads the keyboard; workers read this file instead.
        if has_terminal and not self._control_file:
            fd, path = tempfile.mkstemp(prefix='rulest-control-', suffix='.txt')
            os.close(fd)
            self._control_file = path
            self._owns_control_file = True
            os.environ['RULEST_CONTROL_FILE'] = path

        has_control_file = bool(self._control_file)
        if not (has_control_file or has_terminal):
            return
        self._quiet = bool(quiet)
        self._active = True

        # In an interactive parent, commands are broadcast directly from the
        # keyboard reader. In web/headless mode this process reads the file.
        if has_control_file and not has_terminal:
            self._control_thread = threading.Thread(
                target=self._reader_control_file, daemon=True, name='control-file-listener'
            )
            self._control_thread.start()
        if has_terminal:
            self._thread = threading.Thread(target=self._reader, daemon=True, name='kb-listener')
            self._thread.start()

    def stop(self):
        self._reset_after_fork()
        self._active = False
        with self._lock:
            self._paused = False
        current = threading.current_thread()
        for thread in (self._thread, self._control_thread):
            if thread is not None and thread is not current and thread.is_alive():
                thread.join(timeout=0.5)
        self._thread = None
        self._control_thread = None
        with self._lock:
            self._paused = False
            self._quit = False
        if self._owns_control_file and self._control_file:
            path = self._control_file
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            if os.environ.get('RULEST_CONTROL_FILE') == path:
                os.environ.pop('RULEST_CONTROL_FILE', None)
            self._control_file = None
            self._owns_control_file = False

    def _broadcast(self, command):
        path = self._control_file
        if not path:
            return
        try:
            with open(path, 'a', encoding='ascii') as stream:
                stream.write(command + '\n')
        except OSError:
            pass

    def _reader_control_file(self):
        while self._active:
            try:
                with open(self._control_file, 'r', encoding='ascii') as stream:
                    stream.seek(self._control_offset)
                    incoming = stream.read()
                    self._control_offset = stream.tell()
                for command in incoming.splitlines():
                    command = command.strip().lower()
                    if command in ('p', 'r', 'q'):
                        self._handle(command, broadcast=False)
            except FileNotFoundError:
                pass
            except OSError:
                # A transient file-access issue should not kill the listener.
                pass
            time.sleep(0.1)

    def check_pause(self):
        """Block at a safe checkpoint while paused; quit always releases it."""
        while self._active:
            with self._lock:
                if not self._paused or self._quit:
                    return
            time.sleep(0.05)

    def poll(self):
        """Wait out pause and return True once early quit has been requested."""
        self.check_pause()
        return self.quit_requested

    @property
    def paused(self):
        with self._lock:
            return self._paused

    @property
    def quit_requested(self):
        with self._lock:
            return self._quit

    def request(self, action):
        """Apply an action through the same state machine used by keyboard/UI."""
        command = {'pause': 'p', 'resume': 'r', 'early_quit': 'q', 'quit': 'q', 'stop': 'q'}.get(action)
        if command is None:
            raise ValueError(f'Unsupported RULEST control action: {action!r}')
        self._handle(command, broadcast=True)

    def _handle(self, ch, *, broadcast=False):
        ch = ch.lower()
        if ch not in ('p', 'r', 'q'):
            return
        if broadcast:
            self._broadcast(ch)
        message = None
        with self._lock:
            if ch == 'p':
                if self._quit or self._paused:
                    return
                self._paused = True
                message = 'PAUSED'
            elif ch == 'r':
                if self._quit or not self._paused:
                    return
                self._paused = False
                message = 'RESUMED'
            else:
                already = self._quit
                self._quit = True
                self._paused = False
                if not already:
                    message = 'EARLY EXIT REQUESTED'
        if self._quiet or message is None:
            return
        w = shutil.get_terminal_size((80, 24)).columns
        if message == 'PAUSED':
            print(f"\n{yellow('─' * w)}")
            print(f"{yellow('│')} {bold('PAUSED')}  —  press {bold(green('r'))} resume  |  {bold(yellow('q'))} save & quit")
            print(f"{yellow('─' * w)}")
        elif message == 'RESUMED':
            print(f"\n{green('─' * w)}")
            print(f"{green('│')} {bold('RESUMED')}")
            print(f"{green('─' * w)}\n")
        else:
            print(f"\n{yellow('─' * w)}")
            print(f"{yellow('│')} {bold(yellow('EARLY EXIT REQUESTED'))}  —  finishing current safe batch then saving …")
            print(f"{yellow('─' * w)}\n")

    def _reader_termios(self):
        fd = sys.stdin.fileno()
        old = _termios.tcgetattr(fd)
        try:
            _tty.setcbreak(fd)
            while self._active:
                if _select.select([sys.stdin], [], [], 0.15)[0]:
                    self._handle(sys.stdin.read(1), broadcast=True)
        except Exception:
            pass
        finally:
            try:
                _termios.tcsetattr(fd, _termios.TCSADRAIN, old)
            except Exception:
                pass

    def _reader_msvcrt(self):
        while self._active:
            if _msvcrt.kbhit():
                self._handle(_msvcrt.getwch(), broadcast=True)
            else:
                time.sleep(0.05)

    def _reader(self):
        if _HAS_TERMIOS:
            self._reader_termios()
        elif _HAS_MSVCRT:
            self._reader_msvcrt()

class EarlyExitRequested(Exception):
    """Raised when early quit is requested during a phase with no results yet."""


_kb = KeyboardController()

class C:
    RED = '\033[91m'; GREEN = '\033[92m'; YELLOW = '\033[93m'
    BLUE = '\033[94m'; CYAN = '\033[96m'; MAGENTA= '\033[95m'
    BOLD = '\033[1m';  DIM = '\033[2m';   END = '\033[0m'

def red(t): return f"{C.RED}{t}{C.END}"
def green(t): return f"{C.GREEN}{t}{C.END}"
def yellow(t): return f"{C.YELLOW}{t}{C.END}"
def blue(t): return f"{C.BLUE}{t}{C.END}"
def cyan(t): return f"{C.CYAN}{t}{C.END}"
def bold(t): return f"{C.BOLD}{t}{C.END}"
def dim(t): return f"{C.DIM}{t}{C.END}"

def _fmt_speed(n, unit="combos"):
    if n >= 1_000_000_000: return f"{n/1_000_000_000:.1f}G {unit}/s"
    if n >= 1_000_000: return f"{n/1_000_000:.1f}M {unit}/s"
    if n >= 1_000: return f"{n/1_000:.1f}K {unit}/s"
    return f"{n:.0f} {unit}/s"

def _stage_s_speed_postfix(processed_chains, base_words, elapsed):
    """Return Stage-S candidate and BASE×candidate throughput fields.

    ``processed_chains`` counts fully completed candidate chains. Each chain
    is tested against every BASE word, so ``spd`` reports actual BASE×chain
    comparisons per second rather than Bloom-positive hits per second.
    """
    elapsed = max(float(elapsed), 1e-9)
    processed_chains = max(0, int(processed_chains))
    base_words = max(0, int(base_words))
    combos_per_second = (processed_chains * base_words) / elapsed
    chains_per_second = processed_chains / elapsed
    return {
        "spd": green(_fmt_speed(combos_per_second)),
        "chains/s": _fmt_speed(chains_per_second, "chains"),
    }

def log_info(msg): print(msg)
def log_debug(msg):
    if state.VERBOSE: print(f"{dim('[dbg]')} {msg}")
def log_warn(msg): print(yellow(f"[WARN] {msg}"))
def log_error(msg): print(red(f"[ERROR] {msg}"))

def log_section(title):
    w = shutil.get_terminal_size((80,24)).columns
    bar = '─' * w
    print(f"\n{cyan(bar)}")
    print(f"{cyan('│')} {bold(title.upper())}")
    print(f"{cyan(bar)}")

BANNER = f"""{green(bold('''
 ██████╗ ██╗   ██╗██╗     ███████╗███████╗████████╗
 ██╔══██╗██║   ██║██║     ██╔════╝██╔════╝╚══██╔══╝
 ██████╔╝██║   ██║██║     █████╗  ███████╗   ██║
 ██╔══██╗██║   ██║██║     ██═══╝  ╚════██║   ██║
 ██║  ██║╚██████╔╝███████╗███████╗███████║   ██║
 ╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚══════╝╚══════╝   ╚═╝'''))}{C.END}
  {dim('GPU-Compatible Hashcat Rules Engine')}
  {dim('github.com/A113L/rulest')}
"""

def print_banner():
    print(BANNER)

def _print_controls():
    if not (sys.stdin.isatty() and (_HAS_TERMIOS or _HAS_MSVCRT)):
        return
    w = shutil.get_terminal_size((80,24)).columns - 2
    sep = dim('─' * w)
    print(f"  {sep}")
    print(f"  {bold('Controls')}  "
          f"{cyan(bold('[p]'))} pause processing   "
          f"{green(bold('[r]'))} resume after pause   "
          f"{yellow(bold('[q]'))} save partial results & quit")
    print(f"  {sep}")
    print()

MAX_WORD_LEN = 256
MAX_RULE_LEN = HASHCAT_MAX_RULE_LINE_BYTES + 1  # 255 source bytes + NUL terminator.
MAX_OUTPUT_LEN = 512
MAX_CHAIN_STRING_LEN = HASHCAT_MAX_RULE_LINE_BYTES + 1  # 255 source bytes + NUL terminator.
MAX_HASHCAT_CHAIN = 31


@functools.lru_cache(maxsize=200_000)
def _split_rule_chain_cached(rule: str) -> tuple[str, ...]:
    """Tokenize a Hashcat rule chain without splitting AN"STR" payloads.

    A syntactically valid Hashcat rule is parsed into individual command atoms,
    including adjacent commands and A-string operands containing whitespace.
    Invalid/legacy custom strings retain the historical whitespace split.
    """
    atoms = tokenize_hashcat_rule(rule)
    return atoms if atoms is not None else tuple(rule.split())


def split_rule_chain(rule: str) -> list[str]:
    """Return command atoms for a rule/chain, preserving embedded A-string spaces."""
    if not isinstance(rule, str):
        return []
    return list(_split_rule_chain_cached(rule))


def count_rule_chain_depth(rule: str) -> int:
    """Count whitespace-separated chain groups, ignoring whitespace in A operands.

    This is intentionally distinct from the number of command atoms: a compact
    rule such as ``c$1`` is one chain group, and ``A2"hello world" u`` is two.
    Legacy/custom strings retain ordinary ``split()`` behavior.
    """
    if not isinstance(rule, str) or not rule.strip():
        return 0
    atoms = tokenize_hashcat_rule(rule)
    if atoms is None:
        return len(rule.split())
    masked = list(rule)
    cursor = 0
    for atom in atoms:
        start = rule.find(atom, cursor)
        if start < 0:
            return len(rule.split())
        end = start + len(atom)
        if atom.startswith("A"):
            for index in range(start, end):
                if masked[index].isspace():
                    masked[index] = "\x00"
        cursor = end
    return len("".join(masked).split())
# Global RULEST planning ceiling: size dynamic GPU workspaces against 98% of
# the OpenCL device's reported global memory and leave 2% nominal headroom. This
# is a planning cap, not a promise that 98% is currently free: OpenCL reports
# total device memory, not portable live free VRAM. Large/resident allocations
# must still pass per-allocation checks and retain their bounded-upload fallback.
VRAM_USAGE_FACTOR = 0.98
BLOOM_HASH_FUNCTIONS = 4
BASELINE_COMBOS_PER_SEC = 120_000_000
LOW_END_COMPUTE_UNITS_THRESHOLD = 20
LOW_END_COMBOS_PER_SEC = 40_000_000
POSSIBLE_WORK_GROUP_SIZES = [32,64,128,256,512,1024]
BASE_WORDS_PER_BATCH = 5000
BASE_CHAINS_PER_BATCH = 2000
BASE_WORD_SUB_BATCH = 20000
BASE_MAX_SAFE_RESULTS = 25000
# Hard ceiling on MAX_SAFE_RESULTS_PER_BATCH. Lowering this shrinks the GPU
# output buffer allocated every batch (faster alloc/free churn), and — unlike
# capping the buffer size alone — it lowers the kernel's compiled
# MAX_CHAINS_TO_FIND bound by the same amount, so the two can never diverge.
# Tradeoff: if a single batch finds more matches than this cap, the excess
# are silently skipped by the kernel's bounds check (lost, not corrupted).
MAX_SAFE_RESULTS_CAP = 5000
HOT_RULE_RATIO = 0.6
MAX_ATTEMPTS_MULTIPLIER = 5
TIME_SAFETY_FACTOR = 0.9
OPTIMAL_GLOBAL_MULTIPLIER_BASE = 16
FNV1A_PRIME = 16777619
FNV1A_OFFSET_BASIS = 2166136261
FNV1A_SEED1 = 0xDEADBEEF
FNV1A_SEED2 = 0xCAFEBABE
MAX_GPU_RULES = HASHCAT_MAX_RULE_OPERATIONS
# Hashcat position encoding: '0'-'9' -> 0-9, 'A'-'Z' -> 10-35 (base36). Used by all
# single-position rule functions (T,D,L,R,+,-,.,,,',z,Z,y,Y,p...) so words longer
# than 9 chars can still be targeted at any position.
POSITION_CHARS = string.digits + string.ascii_uppercase
_UNSUPPORTED_SENTINEL = object()
# Above this candidate count, the coverage matrix is too large to retain
# entirely in RAM, so selection.py streams it through CoverageStore.
SELECTION_DISK_THRESHOLD = 1_000_000
SPECIAL_CHARS_TOP = ['!','@','#','$','%','^','&','*','?','.','-','_','+','(',')']
SPECIAL_CHARS_CORE = ['!','@','#','$','%','*','?']
LEET_SUBS = [('a','@'),('e','3'),('o','0'),('i','1'),('l','1'),('s','5'),('s','$'),('t','7'),('a','4'),('i','!')]
LEET_OPS = [f's{orig}{rep}' for orig,rep in LEET_SUBS]
TOKEN_STRIP_LEET_TABLE = [
    ('@','a','sa@'),('3','e','se3'),('0','o','so0'),('1','i','si1'),
    ('1','l','sl1'),('5','s','ss5'),('$','s','ss$'),('7','t','st7'),
    ('4','a','sa4'),('!','i','si!')
]
_TOKEN_STRIP_LEET_BY_CHAR = defaultdict(list)
for enc,base,rule in TOKEN_STRIP_LEET_TABLE:
    _TOKEN_STRIP_LEET_BY_CHAR[enc].append((base,rule))
TOKEN_STRIP_LEET_CHARS = set(_TOKEN_STRIP_LEET_BY_CHAR.keys())
TOKEN_STRIP_BOUNDARY = set('0123456789!@#$%^&*?.-_+()')
TOKEN_STRIP_ALPHA_BOUNDARY = set(string.ascii_letters) | set('!@#$%^&*?.-_+()')

BUILTIN_PROBES = [
    "ab", "abc", "abcd", "pass", "root", "test", "admin", "login",
    "letmein", "welcome", "password", "sunshine", "football", "baseball",
    "princess", "dragon12", "qwertyuiop", "iloveyou12", "monkey12345",
    "superman123", "mustang2024", "administrator1", "iloveyouforever",
    "qwertyuiopasdfgh", "correcthorsebattery", "averylongpassword1234",
    "averylongpassword12345678", "averylongpassword1234567890ab",
    "averylongpassword1234567890abcdef", "averylongpassword1234567890abcdefghi",
    "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "!@#$%^&*()-_=+[]{}|;:,.<>?/~", "a`b", 'a"b', "a'b", "a\\b", "a b",
    "Password", "AdminUser", "MySecret", "HelloWorld", "pass123", "admin2024",
    "test1234", "user9999", "p@ssw0rd", "s3cur1ty", "aaaa", "bbbb",
]
BUILTIN_PROBES = list(dict.fromkeys(BUILTIN_PROBES))

# Commands considered "aggressive truncation" for the optional
# --exclude-aggressive-truncation / UI toggle: x (extract, xNM), O (omit,
# ONM) and ' (truncate-at-position, 'N). All three take numeric position
# arguments and expand combinatorially (position x position), so once
# enabled they tend to dominate a generated or imported candidate pool
# without raising per-rule quality. [ and ] (shift buffer left/right by
# exactly one character, no position argument) are deliberately NOT in this
# set -- they don't combinatorially expand and the user asked to keep them.
AGGRESSIVE_TRUNCATION_COMMANDS = frozenset(("x", "O", "'"))


def is_aggressive_truncation_rule(rule):
    """True if any command in ``rule`` is x / O / ' (see AGGRESSIVE_TRUNCATION_COMMANDS).

    Checked per chain token so a multi-command chain (e.g. ``'5x02``) is
    caught even when the aggressive command isn't first.
    """
    if not rule:
        return False
    for token in split_rule_chain(rule):
        if token and token[0] in AGGRESSIVE_TRUNCATION_COMMANDS:
            return True
    return False


def should_exclude_rule(rule):
    """Return True when a rule is invalid or outside RULEST's transform subset."""
    if state.EXCLUDE_AGGRESSIVE_TRUNCATION and is_aggressive_truncation_rule(rule):
        return True
    if state.ALLOW_REJECT_RULES:
        # Preserve the legacy query-level switch for callers that inspect the
        # filter independently.  The actual GPU validator still enforces the
        # kernel's supported operator set below.
        parsed = parse_hashcat_rule(rule)
        if parsed.valid and parsed.cli_only:
            return False
    return _shared_should_exclude_rule(rule, supported_operators=RULEST_GPU_OPERATORS)


def _is_digit_char(c): return '0' <= c <= '9'
def _is_pos_char(c): return ('0' <= c <= '9') or ('A' <= c <= 'Z')

@functools.lru_cache(maxsize=200000)
def _validate_rule_for_gpu_impl(rule_str):
    return _shared_validate_rule_for_gpu(
        rule_str,
        supported_operators=RULEST_GPU_OPERATORS,
        allow_empty=True,
    )

class HashcatRuleValidator:
    MAX_GPU_RULES = MAX_GPU_RULES

    @staticmethod
    def is_digit(c): return '0' <= c <= '9'

    @staticmethod
    def is_pos_char(c): return ('0' <= c <= '9') or ('A' <= c <= 'Z')

    @staticmethod
    def validate_rule_for_gpu(rule_str):
        # Single choke point used by every stage (Stage 0/1 atomic generation,
        # token_strip, rulestripper, topn_seedgen, celf_seed_rules).
        # Checked here, outside the lru_cache'd impl below, so the optional
        # --exclude-aggressive-truncation toggle takes effect everywhere a
        # rule is validated, with no per-call-site changes needed, and
        # without caching stale results against the flag (the flag itself is
        # only set once, at process start, from CLI args / GUI launch).
        if state.EXCLUDE_AGGRESSIVE_TRUNCATION and is_aggressive_truncation_rule(rule_str):
            return False
        return _validate_rule_for_gpu_impl(rule_str)

    @staticmethod
    def validate_rules_for_gpu(rules):
        valid = []
        for rule in rules:
            if not isinstance(rule, str):
                continue
            normalized = rule.strip('\n\r')
            if normalized and HashcatRuleValidator.validate_rule_for_gpu(normalized):
                valid.append(normalized)
        return valid

def fnv1a_32(data, seed=FNV1A_SEED1):
    h = seed ^ FNV1A_OFFSET_BASIS
    for b in data:
        h ^= b
        h = (h * FNV1A_PRIME) & 0xFFFFFFFF
    return h

@functools.lru_cache(maxsize=256)
def _dg(c):
    if '0' <= c <= '9': return ord(c) - 48
    if 'A' <= c <= 'Z': return ord(c) - 55
    return -1

@functools.lru_cache(maxsize=500_000)
def _py_apply_single_rule(rule, word):
    if not rule: return word
    w = list(word.encode('latin-1'))
    cmd = rule[0]
    # use module-level cached _dg
    try:
        if cmd == ':': pass
        elif cmd == 'l': w = [c|0x20 if 65<=c<=90 else c for c in w]
        elif cmd == 'u': w = [c&~0x20 if 97<=c<=122 else c for c in w]
        elif cmd == 'c':
            if w:
                w[0] = w[0]&~0x20 if 97<=w[0]<=122 else w[0]
                w[1:] = [c|0x20 if 65<=c<=90 else c for c in w[1:]]
        elif cmd == 'C':
            if w:
                w[0] = w[0]|0x20 if 65<=w[0]<=90 else w[0]
                w[1:] = [c&~0x20 if 97<=c<=122 else c for c in w[1:]]
        elif cmd == 't': w = [c|0x20 if 65<=c<=90 else (c&~0x20 if 97<=c<=122 else c) for c in w]
        elif cmd in ('h','H','S'): w = apply_hashcat8_operator(cmd, w)
        elif cmd == 'A': w = apply_hashcat_string_insert(w, rule)
        elif cmd == 'r': w = w[::-1]
        elif cmd == 'd': w = w + w
        elif cmd == 'f': w = w + w[::-1]
        elif cmd == '{':
            if len(w)>1: w = w[1:] + [w[0]]
        elif cmd == '}':
            if len(w)>1: w = [w[-1]] + w[:-1]
        elif cmd == '[':
            if w: w = w[1:]
        elif cmd == ']':
            if w: w = w[:-1]
        elif cmd == 'k':
            if len(w)>=2: w[0],w[1] = w[1],w[0]
        elif cmd == 'K':
            if len(w)>=2: w[-1],w[-2] = w[-2],w[-1]
        elif cmd == 'q':
            out = []
            for c in w: out += [c,c]
            w = out
        elif cmd == 'E':
            out = []; cap = True
            for c in w:
                if cap and 97 <= c <= 122:
                    out.append(c & ~0x20)
                elif not cap and 65 <= c <= 90:
                    out.append(c | 0x20)
                else:
                    out.append(c)
                cap = (c == 32)
            w = out
        elif cmd == '^' and len(rule)>=2: w = [ord(rule[1])] + w
        elif cmd == '$' and len(rule)>=2: w = w + [ord(rule[1])]
        elif cmd == '@' and len(rule)>=2:
            ch = ord(rule[1]); w = [c for c in w if c != ch]
        elif cmd == 'p' and len(rule)>=2:
            n = _dg(rule[1])
            if n>0:
                orig = w[:]
                for _ in range(n): w += orig
        elif cmd == 'T' and len(rule)>=2:
            p = _dg(rule[1])
            if 0<=p<len(w):
                c = w[p]; w[p] = c|0x20 if 65<=c<=90 else (c&~0x20 if 97<=c<=122 else c)
        elif cmd == 'D' and len(rule)>=2:
            p = _dg(rule[1])
            if 0<=p<len(w): w.pop(p)
        elif cmd == 'L' and len(rule)>=2:
            p = _dg(rule[1])
            if 0<=p<len(w): w[p] = (w[p]<<1)&0xFF
        elif cmd == 'R' and len(rule)>=2:
            p = _dg(rule[1])
            if 0<=p<len(w): w[p] = (w[p]>>1)&0xFF
        elif cmd == '+' and len(rule)>=2:
            p = _dg(rule[1])
            if 0<=p<len(w): w[p] = (w[p]+1)&0xFF
        elif cmd == '-' and len(rule)>=2:
            p = _dg(rule[1])
            if 0<=p<len(w): w[p] = (w[p]-1)&0xFF
        elif cmd == '.' and len(rule)>=2:
            p = _dg(rule[1])
            if 0 <= p < len(w) - 1: w[p] = w[p + 1]
        elif cmd == ',' and len(rule)>=2:
            p = _dg(rule[1])
            if 0 < p < len(w): w[p] = w[p - 1]
        elif cmd == "'" and len(rule)>=2:
            p = _dg(rule[1])
            if 0<=p: w = w[:p]
        elif cmd == 'z' and len(rule)>=2:
            n = _dg(rule[1])
            if n>0 and w: w = [w[0]]*n + w
        elif cmd == 'Z' and len(rule)>=2:
            n = _dg(rule[1])
            if n>0 and w: w = w + [w[-1]]*n
        elif cmd == 'y' and len(rule)>=2:
            n = _dg(rule[1])
            if n>0: w = w[:n] + w
        elif cmd == 'Y' and len(rule)>=2:
            n = _dg(rule[1])
            if n>0 and len(w)>=n: w = w + w[-n:]
        elif cmd == 's' and len(rule)>=3:
            a,b = ord(rule[1]), ord(rule[2])
            w = [b if c==a else c for c in w]
        elif cmd == 'i' and len(rule)>=3:
            p,ch = _dg(rule[1]), ord(rule[2])
            if 0<=p<=len(w): w.insert(p,ch)
        elif cmd == 'o' and len(rule)>=3:
            p,ch = _dg(rule[1]), ord(rule[2])
            if 0<=p<len(w): w[p] = ch
        elif cmd in ('v','B') and len(rule)>=3:
            p,ch = _dg(rule[1]), ord(rule[2])
            w = apply_hashcat8_operator(cmd, w, p, ch)
        elif cmd == 'e' and len(rule)>=2:
            # Hashcat's title-separator operator skips separator bytes, uppercases
            # the first byte and the byte after each separator, and lowercases
            # all other bytes. The final first-byte uppercase is intentional even
            # when the first byte itself equals the separator.
            sep = ord(rule[1]); out = []; upper_next = True
            for c in w:
                if c == sep:
                    out.append(c)
                    upper_next = True
                    continue
                if upper_next and 97 <= c <= 122:
                    out.append(c & ~0x20)
                elif not upper_next and 65 <= c <= 90:
                    out.append(c | 0x20)
                else:
                    out.append(c)
                upper_next = False
            if out and 97 <= out[0] <= 122:
                out[0] &= ~0x20
            w = out
        elif cmd == 'N' and len(rule) >= 4:
            # Hashcat NnXY: replace the zero-based nth occurrence of X with Y.
            # The index is decoded with the same base-36 helper as other positions.
            occurrence_index = _dg(rule[1])
            match_byte, replacement_byte = ord(rule[2]), ord(rule[3])
            if occurrence_index >= 0:
                seen = 0
                for index, value in enumerate(w):
                    if value == match_byte:
                        if seen == occurrence_index:
                            w[index] = replacement_byte
                            break
                        seen += 1
        elif cmd == 'x' and len(rule)>=3:
            n, m = _dg(rule[1]), _dg(rule[2])
            if n >= 0 and m >= 0 and n + m <= len(w): w = w[n:n + m]
        elif cmd == 'O' and len(rule)>=3:
            p,m = _dg(rule[1]), _dg(rule[2])
            if 0 <= p < len(w) and m > 0 and p + m <= len(w):
                w = w[:p] + w[p + m:]
        elif cmd == '*' and len(rule)>=3:
            a,b = _dg(rule[1]), _dg(rule[2])
            if 0<=a<len(w) and 0<=b<len(w) and a!=b: w[a],w[b]=w[b],w[a]
        elif cmd == '3' and len(rule)>=3:
            n,sep = _dg(rule[1]), ord(rule[2]); cnt=0
            for i,c in enumerate(w):
                if c==sep:
                    cnt+=1
                    if cnt==n+1 and i+1<len(w):
                        ci = w[i+1]
                        w[i+1] = ci|0x20 if 65<=ci<=90 else (ci&~0x20 if 97<=ci<=122 else ci)
                        break
        else: return None
    except: return None
    try: return bytes(w).decode('latin-1')
    except: return None

def py_apply_chain(chain, word):
    """Apply a complete CPU rule chain, preserving A-string operands.

    This applicator is also used by analysis/minimization paths that may
    inspect synthetic chains longer than Hashcat's 31-operation rule-file
    limit.  Real rule-file and GPU entry points enforce that limit through
    ``validate_rule_for_gpu``; the interpreter itself validates syntax while
    allowing the caller's complete chain to be evaluated.
    """
    cur = word
    if not isinstance(chain, str):
        return None
    # This interpreter is also used to compare synthetic composite chains;
    # file-ingestion limits (255 source bytes / 31 operations) are enforced at
    # the rule-file and GPU export boundaries, not in this analysis helper.
    # Four bytes per code point is a safe upper bound on A-string byte
    # operations; this avoids materializing a full UTF-8 copy just to set the
    # parser ceiling.
    parse_limit = max(HASHCAT_MAX_RULE_OPERATIONS, len(chain) * 4)
    parsed = parse_hashcat_rule(
        chain, max_operations=parse_limit, max_line_bytes=None
    )
    if not parsed.valid or parsed.cli_only:
        return None
    for operator, args in parsed.signatures:
        cur = _py_apply_single_rule(operator + args, cur)
        if cur is None:
            return None
    return cur

# Sentinel used by GPUEngine / the multi-GPU worker to mean "the bloom
# filter is already resident on this device, skip re-upload". Must be the
# *same* object across gpu_engine.py and gpu_worker.py, so it lives here.
_BLOOM_ALREADY_ON_GPU = object()
