"""Bounded, corpus-aware Hashcat 8.1 A-string candidate family generation.

This module deliberately generates *top strings* rather than reverse-extracting
all possible substrings from every BASE/TARGET pair.  Each selected payload is
expanded across Hashcat's 36 positional arguments and the append position,
subject to an explicit rule budget.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Optional

from utilities.hashcat_rule_ops import build_hashcat_string_insert_rule

A_STRING_POSITION_CODES = tuple("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ("z",)
A_STRING_POSITION_VALUES = tuple(range(36)) + (None,)
A_STRING_RULES_PER_PAYLOAD = len(A_STRING_POSITION_CODES)
A_STRING_MAX_PAYLOAD_BYTES = 31
DEFAULT_TOKEN_STRIP_MAX_RULES = 2_500_000
DEFAULT_A_STRING_RULE_FRACTION = 1.0
DEFAULT_STAGE_S_A_STRING_MAX_RULES = 500_000

# Broad baseline candidates: common passwords/tokens, names, seasons, months,
# weekdays, keyboard patterns, and common suffix fragments.  The corpus-derived
# candidates below are ranked alongside these; this is intentionally not a
# year-only or 2026-only family.
_COMMON_STRINGS = """
password Password PASSWORD pass Pass PASS admin Admin ADMIN administrator
root ROOT user User USER login Login LOGIN welcome Welcome WELCOME letmein
secret Secret SECRET qwerty QWERTY qwertyuiop abc123 abc12345 password1
password123 p@ssw0rd p@ssword passw0rd pass123 iloveyou trustno1 sunshine
shadow master dragon monkey football baseball princess michael jordan
charlie ashley daniel jessica thomas jennifer hunter soccer hockey batman
superman starwars pokemon matrix hello Hello HELLO world World WORLD
computer internet access freedom whatever cheese pepper cheese burger
summer Summer SUMMER winter Winter WINTER spring Spring autumn family
family123 flower flowers purple orange silver golden lucky angel angels
lovely sunshine sunshine1 welcome1 welcome123 changeme default test Test
TEST testing guest Guest GUEST server database oracle postgres support
security secure secret123 qwerty123 qazwsx zxcvbn asdfgh 1q2w3e4r
1qaz2wsx qazwsx123 letmein123 iloveyou1 monkey123 dragon123 master123
football1 baseball1 baseball123 soccer123 hockey123 sunshine123 princess1
starwars1 pokemon1 batman1 superman1 shadow1 killer123 computer123
pass pass1 pass123 pass1234 pass12345 password! Password! password!
password@ Password@ password@ admin123 Admin123 administrator123 root123
welcome! Welcome! welcome! secret! Secret! test123 test1234 test12345
qwerty1 qwerty12 qwerty1234 qwerty! 123qwe 123abc abcdef abcdefg
abcdef123 letmein! iloveyou! changeme1 default1 user123 user1 guest123
company company1 business marketing finance manager manager1 service
customer client employee masterkey access1 login123 login1 system system1
network network1 windows Windows WINDOWS linux Linux LINUX ubuntu Ubuntu
apple Apple APPLE google Google GOOGLE microsoft Microsoft amazon Amazon
facebook twitter instagram youtube tiktok netflix spotify minecraft
football basketball baseball soccer tennis golf cricket welcomehome
newyork london paris berlin tokyo sydney chicago dallas boston canada
america America USA canada1 mexico australia england ireland france germany
january february march april may june july august september october november december
jan feb mar apr jun jul aug sep oct nov dec monday tuesday wednesday thursday friday saturday sunday
mon tue wed thu fri sat sun weekday weekend holiday christmas halloween birthday
winter2025 summer2025 spring2025 autumn2025 newyear newyear1
password2024 password2025 password2026 admin2024 admin2025 admin2026
welcome2024 welcome2025 welcome2026 qwerty2024 qwerty2025 qwerty2026
""".split()

_KEYBOARD_AND_SEQUENCE_STRINGS = (
    "123456", "1234567", "12345678", "123456789", "1234567890",
    "012345", "0123456789", "987654321", "9876543210", "111111",
    "11111111", "000000", "00000000", "121212", "123123", "123321",
    "112233", "11223344", "654321", "54321", "543210", "666666",
    "7777777", "88888888", "999999", "0000", "1111", "2222", "3333",
    "4444", "5555", "6666", "7777", "8888", "9999", "qwertyuiop",
    "asdfghjkl", "zxcvbnm", "qweasd", "qazwsx", "1q2w3e4r", "1qaz2wsx",
    "qwerty123", "asdf1234", "abc123", "abc1234", "abc12345", "passw0rd",
    "P@ssw0rd", "P@ssword", "p@ssword", "p@ssw0rd", "!@#$%^", "!@#$%^&*",
    "!@#$", "!@#$%", "!!!", "!!", "@@@", "###", "123!", "1234!", "12345!",
)

_RUN_RE = re.compile(rb"[A-Za-z0-9]+|[^A-Za-z0-9\s]+")
_LONG_WINDOW_SIZES = (9, 10, 12, 16, 20, 24, 28, 31)


def _add_seed_payload(counter: Counter, value: str, encoding: str) -> None:
    try:
        raw = value.encode(encoding, errors="strict")
    except (UnicodeEncodeError, LookupError):
        return
    if 1 <= len(raw) <= A_STRING_MAX_PAYLOAD_BYTES and b"\x00" not in raw:
        # Seed strings start with a small prior weight; repeated corpus evidence
        # naturally outranks them.
        counter[raw] += 2


def _word_payloads(word: str, encoding: str) -> set[bytes]:
    """Extract a bounded set of plausible tokens/windows from one target word."""
    try:
        raw = word.encode(encoding, errors="strict")
    except (UnicodeEncodeError, LookupError):
        return set()
    if not raw or b"\x00" in raw:
        return set()

    candidates: set[bytes] = set()

    def add(piece: bytes) -> None:
        if 1 <= len(piece) <= A_STRING_MAX_PAYLOAD_BYTES and b"\x00" not in piece:
            candidates.add(piece)

    add(raw)

    # Also sample contiguous multi-word phrases. Token boundaries alone miss
    # useful A-string payloads such as "hello world" when a longer TARGET line
    # contains a prefix/suffix around the inserted phrase. Keep this bounded by
    # sampling only windows adjacent to whitespace boundaries.
    space_boundaries = [match.start() for match in re.finditer(rb"\s+", raw)]
    phrase_sizes = (2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 20, 24, 28, 31)
    for boundary in space_boundaries:
        for size in phrase_sizes:
            if size > len(raw):
                continue
            last_start = len(raw) - size
            for offset in {1, 2, max(1, size // 3), max(1, size // 2), size - 1}:
                start = max(0, min(last_start, boundary - offset))
                add(raw[start:start + size])

    for match in _RUN_RE.finditer(raw):
        run = match.group(0)
        run_len = len(run)
        if run_len == 0:
            continue
        add(run)

        # Small substrings are scanned exhaustively; this captures frequent
        # fragments such as "pass", "123", or "love" embedded in longer
        # target candidates without enumerating every possible long substring.
        for size in range(2, min(8, run_len) + 1):
            if run_len <= 24 or size <= 5:
                starts = range(0, run_len - size + 1)
            else:
                step = max(1, (run_len - size) // 24)
                starts = set(range(0, run_len - size + 1, step))
                starts.add(run_len - size)
            for start in starts:
                add(run[start:start + size])

        # Longer payloads are sampled at the beginning, center, and end, plus
        # quarter points for long runs.  This keeps per-word CPU work bounded.
        for size in _LONG_WINDOW_SIZES:
            if run_len < size:
                continue
            last = run_len - size
            starts = {0, last, last // 2, last // 4, (last * 3) // 4}
            for start in starts:
                add(run[start:start + size])

    return candidates


def _seed_payload_counter(encoding: str) -> Counter:
    counter: Counter = Counter()
    for value in _COMMON_STRINGS:
        _add_seed_payload(counter, value, encoding)
    for value in _KEYBOARD_AND_SEQUENCE_STRINGS:
        _add_seed_payload(counter, value, encoding)

    # Numeric family is intentionally broad: plain values, zero-padded values,
    # years, day/month combinations, and repeated digits.  No single year gets
    # special treatment.
    for number in range(10_000):
        _add_seed_payload(counter, str(number), encoding)
        _add_seed_payload(counter, f"{number:04d}", encoding)
    for year in range(1900, 2101):
        _add_seed_payload(counter, str(year), encoding)
    for month in range(1, 13):
        for day in range(1, 32):
            _add_seed_payload(counter, f"{month:02d}{day:02d}", encoding)
            _add_seed_payload(counter, f"{day:02d}{month:02d}", encoding)
    for digit in "0123456789":
        for length in range(2, 13):
            _add_seed_payload(counter, digit * length, encoding)
    return counter


def select_top_a_string_payloads(
    target_words: Iterable[str],
    *,
    max_rules: int = DEFAULT_STAGE_S_A_STRING_MAX_RULES,
    rule_fraction: float = DEFAULT_A_STRING_RULE_FRACTION,
    encoding: str = "utf-8",
    max_payloads: Optional[int] = None,
) -> list[bytes]:
    """Select a bounded, ranked set of A-string payloads for Stage S.

    The selection pool combines broad password/token priors with frequency
    evidence from TARGET.  It intentionally does not reverse-extract every
    possible BASE/TARGET substring pair.  The returned payload list is small
    relative to the expanded rule family: each payload later expands to at
    most 37 positions (0..Z plus append).
    """
    max_rules = max(0, int(max_rules))
    if max_rules < A_STRING_RULES_PER_PAYLOAD:
        return []
    fraction = min(1.0, max(0.0, float(rule_fraction)))
    a_budget = int(max_rules * fraction)
    a_budget -= a_budget % A_STRING_RULES_PER_PAYLOAD
    payload_budget = a_budget // A_STRING_RULES_PER_PAYLOAD
    if max_payloads is not None:
        payload_budget = min(payload_budget, max(0, int(max_payloads)))
    if payload_budget <= 0:
        return []

    # Keep prior knowledge separate from corpus evidence while scanning. If
    # priors and low-frequency corpus fragments share one counter, early pool
    # trimming can discard a fragment before repeated TARGET occurrences have
    # a chance to raise its rank.
    prior_counter = _seed_payload_counter(encoding)
    corpus_counter: Counter = Counter()
    # Keep temporary candidate RAM bounded even for very large TARGET lists.
    pool_cap = max(payload_budget, min(payload_budget * 2, 150_000))
    trim_at = max(pool_cap + 1, int(pool_cap * 1.25))
    for word in target_words:
        if not isinstance(word, str):
            continue
        for payload in _word_payloads(word, encoding):
            corpus_counter[payload] += 1
        if len(corpus_counter) >= trim_at:
            corpus_counter = Counter(dict(corpus_counter.most_common(pool_cap)))

    prior_counter.update(corpus_counter)
    ranked = sorted(prior_counter.items(), key=lambda item: (-item[1], item[0]))[:payload_budget]
    return [payload for payload, _frequency in ranked]


def iter_a_string_rule_batches(
    payloads: Iterable[bytes],
    *,
    max_rules: int = DEFAULT_STAGE_S_A_STRING_MAX_RULES,
    batch_size: int = 8_192,
):
    """Yield bounded batches of canonical A-string rules without materializing
    the expanded family.  This is the Stage-S GPU path and keeps VRAM, IPC and
    per-batch OpenCL rule buffers independent of the total family size.
    """
    rule_limit = max(0, int(max_rules))
    rule_limit -= rule_limit % A_STRING_RULES_PER_PAYLOAD
    batch_size = max(37, int(batch_size))
    batch: list[str] = []
    emitted = 0
    for payload in payloads:
        if emitted >= rule_limit:
            break
        for position in range(36):
            if emitted >= rule_limit:
                break
            batch.append(build_hashcat_string_insert_rule(position, payload))
            emitted += 1
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if emitted < rule_limit:
            batch.append(build_hashcat_string_insert_rule(None, payload))
            emitted += 1
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def generate_top_a_string_rules(
    target_words: Iterable[str],
    *,
    max_rules: int = DEFAULT_STAGE_S_A_STRING_MAX_RULES,
    rule_fraction: float = DEFAULT_A_STRING_RULE_FRACTION,
    encoding: str = "utf-8",
    max_payloads: Optional[int] = None,
) -> list[str]:
    """Compatibility/list wrapper; production Stage S streams rule batches."""
    payloads = select_top_a_string_payloads(
        target_words, max_rules=max_rules, rule_fraction=rule_fraction,
        encoding=encoding, max_payloads=max_payloads,
    )
    return [rule for batch in iter_a_string_rule_batches(
        payloads, max_rules=max_rules,
    ) for rule in batch]

