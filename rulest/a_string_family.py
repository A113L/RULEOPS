"""Deterministic, curated Hashcat 8.1 A-string candidate family.

The automatic family intentionally uses a fixed, bounded inventory of high-prior
strings and Unicode payloads. It does not scan TARGET words or mine arbitrary substrings.
Each UTF-8 payload expands only across Hashcat 8.1 positions that keep its final
byte at or before position 35, plus the append position, in bounded GPU batches.
"""
from __future__ import annotations

from typing import Iterable, Optional

from utilities.hashcat_rule_ops import (
    build_hashcat_string_insert_rule,
    parse_hashcat_string_insert,
)
from .a_string_unicode_data import (
    EMOJI_CODEPOINTS, SCRIPT_CODEPOINTS, SYMBOL_CODEPOINTS,
)

A_STRING_POSITION_CODES = tuple("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ("z",)
A_STRING_POSITION_VALUES = tuple(range(36)) + (None,)
A_STRING_MAX_RULES_PER_PAYLOAD = len(A_STRING_POSITION_CODES)
A_STRING_MAX_PAYLOAD_BYTES = 31
DEFAULT_A_STRING_RULE_FRACTION = 1.0

# High-prior password/token strings. Keep this inventory intentional and
# deterministic: no TARGET-derived words or arbitrary substring expansion.
_COMMON_STRINGS = """
password Password PASSWORD pass Pass PASS admin Admin ADMIN administrator
root ROOT user User USER login Login LOGIN welcome Welcome WELCOME letmein
secret Secret SECRET qwerty QWERTY qwertyuiop abc123 abc12345 password1
password123 p@ssw0rd p@ssword passw0rd pass123 iloveyou trustno1 sunshine
shadow master dragon monkey football baseball princess michael jordan
charlie ashley daniel jessica thomas jennifer hunter soccer hockey batman
superman starwars pokemon matrix hello Hello HELLO world World WORLD
computer internet access freedom whatever cheese pepper cheeseburger
summer Summer SUMMER winter Winter WINTER spring Spring autumn family
family123 flower flowers purple orange silver golden lucky angel angels
lovely sunshine1 welcome1 welcome123 changeme default test Test TEST testing
guest Guest GUEST server database oracle postgres support security secure
secret123 qwerty123 qazwsx zxcvbn asdfgh 1q2w3e4r 1qaz2wsx qazwsx123
letmein123 iloveyou1 monkey123 dragon123 master123 football1 baseball1
baseball123 soccer123 hockey123 sunshine123 princess1 starwars1 pokemon1
batman1 superman1 shadow1 killer123 computer123 pass1 pass1234 pass12345
password! Password! password! password@ Password@ admin123 Admin123
administrator123 root123 welcome! Welcome! welcome! secret! Secret!
test123 test1234 test12345 qwerty1 qwerty12 qwerty1234 qwerty! 123qwe
123abc abcdef abcdefg abcdef123 letmein! iloveyou! changeme1 default1
user123 user1 guest123 company company1 business marketing finance manager
manager1 service customer client employee masterkey access1 login123 login1
system system1 network network1 windows Windows WINDOWS linux Linux LINUX
ubuntu Ubuntu apple Apple APPLE google Google GOOGLE microsoft Microsoft
amazon Amazon facebook twitter instagram youtube tiktok netflix spotify
minecraft football basketball baseball soccer tennis golf cricket
newyork london paris berlin tokyo sydney chicago dallas boston canada
america America USA canada1 mexico australia england ireland france germany
january february march april may june july august september october november
december jan feb mar apr jun jul aug sep oct nov dec monday tuesday
wednesday thursday friday saturday sunday mon tue wed thu fri sat sun
weekday weekend holiday christmas halloween birthday winter2025 summer2025
spring2025 autumn2025 newyear newyear1 password2024 password2025 password2026
admin2024 admin2025 admin2026 welcome2024 welcome2025 welcome2026
qwerty2024 qwerty2025 qwerty2026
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

# Emoji are individual UTF-8 payloads (including commonly used composed
# sequences). Hashcat's A operator is byte-oriented, so they are inserted as
# their exact UTF-8 byte sequence by build_hashcat_string_insert_rule().
_EMOJI_STRINGS = (
    "😀", "😂", "🤣", "😊", "😍", "🥰", "😘", "😎", "😭", "😇",
    "😈", "🤔", "😴", "😜", "🤗", "🤩", "😡", "🥳", "😱", "💀",
    "❤️", "🧡", "💛", "💚", "💙", "💜", "🖤", "🤍", "🩷", "💕",
    "💖", "💗", "💘", "💝", "💯", "💪", "🙏", "👍", "👏", "🙌",
    "🔥", "✨", "⭐", "🌟", "⚡", "💥", "🎉", "🎂", "🎁", "🎄",
    "🌈", "☀️", "🌙", "🌹", "🍀", "🐱", "🐶", "🚀", "🌍", "☕",
    "✅", "❌", "❗", "❓", "👑", "💎", "🔒", "🔑", "💻", "📱",
    "❤️❤️", "😂😂", "🔥🔥", "😊😊", "💯💯", "✨✨", "👍👍", "🙏🙏",
)

# Popular typographic, currency, mathematical, card/suit, directional and
# status symbols. They remain separate payloads so each can be positioned.
_UNICODE_SYMBOLS = (
    "©", "®", "™", "€", "£", "¥", "$", "§", "¶", "•", "…", "—", "–",
    "·", "×", "÷", "±", "°", "µ", "∞", "≠", "≤", "≥", "≈", "√", "π",
    "Ω", "Δ", "✓", "✔", "✕", "✗", "★", "☆", "♥", "♡", "♦", "♣", "♠",
    "♪", "♫", "→", "←", "↑", "↓", "↔", "⇒", "⇧", "⌘", "⌥", "⚠", "☢",
    "☣", "☯", "☮", "✈", "✉", "☕", "※", "〒", "々", "・", "「", "」",
    "『", "』", "【", "】", "✓✓", "★★", "♥♥", "♡♡", "→→", "!!!",
)

# A bounded set of commonly reused calendar strings. Month/day pairs are
# generated only when they are valid calendar dates; longer year+date strings
# are deliberately limited to familiar milestone dates rather than a Cartesian
# product of every year and every day.
_COMMON_DATE_STRINGS = (
    "0101", "0102", "0115", "0214", "0229", "0308", "0317", "0401",
    "0501", "0525", "0601", "0701", "0704", "0714", "0808", "0901",
    "0911", "1001", "1031", "1101", "1111", "1125", "1224", "1225",
    "1230", "1231", "0101", "1402", "1703", "2501", "3110", "2412",
    "2512", "3112", "01011990", "01011995", "01011999", "01012000",
    "01012001", "01012010", "01012020", "01012021", "01012022",
    "01012023", "01012024", "01012025", "01012026", "12251990",
    "12252000", "12252024", "12311999", "12312000", "12312024",
    "19900101", "19991231", "20000101", "20100101", "20200101",
    "20210101", "20220101", "20230101", "20240101", "20250101", "20260101",
)

_COMMON_YEAR_STRINGS = tuple(str(year) for year in range(1900, 2037))

# Additional high-frequency phrases are kept as literal seeds. They are not
# mined from TARGET, and multiword phrases remain intact UTF-8 A operands.
_POPULAR_PHRASES = (
    "hello world", "i love you", "love you", "happy birthday",
    "happy new year", "merry christmas", "thank you", "good morning",
    "good night", "best friend", "welcome home", "open sesame", "let me in",
    "i love u", "iloveyouforever", "forever yours", "truly yours",
    "no password", "no entry", "live laugh love", "life is good",
    "lovely day", "beautiful day", "forever love", "justin bieber",
    "one direction", "starbucks coffee", "god bless", "in god we trust",
    "love forever", "my password", "my secret", "top secret",
    "welcome back", "see you later", "good luck", "have a nice day",
    "bonjour tout le monde", "buenos dias", "buenas noches", "te quiero",
    "passwort vergessen", "bienvenido a casa", "mot de passe",
    "привет мир", "я тебя люблю", "добро пожаловать",
    "你好世界", "我爱你", "欢迎回来", "こんにちは世界", "ありがとう",
    "안녕하세요", "사랑해", "환영합니다", "مرحبا بالعالم",
    "السلام عليكم", "كلمة السر", "नमस्ते दुनिया", "שלום עולם",
    "ברוך הבא", "გამარჯობა მსოფლიო",
    "iloveyou2", "iloveyou123", "loveyou", "forever123",
    "mypassword", "mypassword1", "changeme123", "defaultpassword",
    "adminadmin", "administrator1", "rootroot", "passw0rd123",
    "p@ssword123", "password!", "password@", "password#",
    "password123!", "welcomehome", "welcome2025", "welcome2026",
    "hello123", "hello1234", "world123", "freedom123", "freedom2024",
    "freedom2025", "sunshine2024", "sunshine2025", "football2024",
    "football2025", "baseball2024", "baseball2025", "soccer2024",
    "trustnoone", "masterkey1", "superuser", "sysadmin", "qwerty!@#",
    "qwerty2023", "monkey2024", "dragon2024", "princess2024",
    "shadow2024", "sunshine!", "letmein!1", "iloveyou!1",
    "bonjour", "hola", "gracias", "tequiero", "amor", "passwort",
    "contrasena", "bienvenido", "motdepasse", "senha", "benvenuto",
    "salut", "hola123", "gracias123", "привет", "здравствуйте",
    "любовь", "пароль", "пароль123", "你好", "密码", "欢迎",
    "さようなら", "パスワード", "비밀번호", "مرحبا", "नमस्ते",
    "שלום", "ברוך הבא", "გამარჯობა",
)

# Static Unicode 15.1 code-point selections live in a separate data module.
# Freezing them keeps the inventory count and UI/CLI limits deterministic across
# Python builds with different unicodedata versions.

# Common composed sequences supplement the broad single-codepoint emoji
# inventory (family, profession, flag and skin-tone forms).
_COMPOSED_EMOJI_STRINGS = (
    "🫶", "🫡", "🫠", "🥹", "🫶🏻", "🫶🏼", "🫶🏽", "🫶🏾", "🫶🏿",
    "👍🏻", "👍🏼", "👍🏽", "👍🏾", "👍🏿", "🙏🏻", "🙏🏼", "🙏🏽",
    "🙏🏾", "🙏🏿", "👋🏻", "👋🏼", "👋🏽", "👋🏾", "👋🏿",
    "👨‍👩‍👧‍👦", "👩‍👩‍👧‍👦", "👨‍👨‍👧‍👦", "👨‍👩‍👦", "👨‍👩‍👧",
    "👩‍💻", "👨‍💻", "🧑‍💻", "👩‍🚀", "👨‍🚀", "🧑‍🚀", "🏳️‍🌈",
    "🏴‍☠️", "🇺🇸", "🇬🇧", "🇩🇪", "🇫🇷", "🇳🇱", "🇵🇱", "🇪🇸",
    "🇮🇹", "🇯🇵", "🇨🇦", "🇦🇺", "🇧🇷", "🇮🇳", "🇺🇦", "🇺🇳",
    "❤️‍🔥", "❤️‍🩹", "👁️‍🗨️", "☝️", "✌️", "☝🏻", "✌🏻",
)


def _build_unicode_groups() -> tuple[list[str], list[str], list[str]]:
    emoji = (
        list(_EMOJI_STRINGS) + list(_COMPOSED_EMOJI_STRINGS)
        + [chr(value) for value in EMOJI_CODEPOINTS]
    )
    symbols = [chr(value) for value in SYMBOL_CODEPOINTS]
    scripts = [chr(value) for value in SCRIPT_CODEPOINTS]
    return emoji, symbols, scripts


def _encode_group(values: Iterable[str]) -> list[bytes]:
    encoded: list[bytes] = []
    seen: set[bytes] = set()
    for value in values:
        raw = value.encode("utf-8", errors="strict")
        if 1 <= len(raw) <= A_STRING_MAX_PAYLOAD_BYTES and b"\x00" not in raw and raw not in seen:
            seen.add(raw)
            encoded.append(raw)
    return encoded


def _build_curated_payloads() -> tuple[bytes, ...]:
    """Build a deterministic, category-balanced inventory independent of TARGET."""
    text_values = (
        list(_COMMON_STRINGS)
        + list(_KEYBOARD_AND_SEQUENCE_STRINGS)
        + list(_COMMON_YEAR_STRINGS)
        + list(_COMMON_DATE_STRINGS)
        + list(_POPULAR_PHRASES)
    )
    emoji_values, symbol_values, script_values = _build_unicode_groups()
    groups = {
        "text": _encode_group(text_values),
        "emoji": _encode_group(emoji_values),
        "symbols": _encode_group(symbol_values + list(_UNICODE_SYMBOLS)),
        "scripts": _encode_group(script_values),
    }

    # Three emoji turns for every text/symbol/script turn provide broad emoji
    # coverage at the default budget while retaining all major categories.
    schedule = ("text", "emoji", "emoji", "emoji", "symbols", "scripts")
    offsets = {name: 0 for name in groups}
    seen: set[bytes] = set()
    payloads: list[bytes] = []
    while True:
        progressed = False
        for name in schedule:
            index = offsets[name]
            values = groups[name]
            if index >= len(values):
                continue
            raw = values[index]
            offsets[name] += 1
            progressed = True
            if raw not in seen:
                seen.add(raw)
                payloads.append(raw)
        if not progressed:
            break
    return tuple(payloads)


CURATED_A_STRING_PAYLOADS = _build_curated_payloads()


def a_string_rule_count(payload: bytes) -> int:
    """Count valid positional A atoms for one UTF-8 byte payload.

    Hashcat 8.1 accepts positions 0..(36 - byte_length) plus ``z`` for
    append. This keeps the final inserted byte at or before position 35.
    """
    length = len(bytes(payload))
    if not 1 <= length <= A_STRING_MAX_PAYLOAD_BYTES:
        return 0
    return 38 - length


def count_a_string_rules(payloads: Iterable[bytes]) -> int:
    """Count all Hashcat-valid A atoms for a payload inventory."""
    return sum(a_string_rule_count(payload) for payload in payloads)


def load_a_string_payload_file(
    path, *, max_rules: Optional[int] = None,
) -> list[bytes]:
    """Load one UTF-8 payload per line, preserving payload whitespace.

    Empty lines are ignored and duplicate UTF-8 byte sequences are collapsed.
    The file is deliberately *not* interpreted as a Hashcat rule file: each
    accepted line is a literal payload that Stage S expands across all valid
    A-string positions plus append. A payload is limited to 31 UTF-8 bytes so
    at least one valid insertion position exists.
    """
    # None/0 means unlimited. The file is already bounded by the application's
    # upload/storage quota; do not cap user payloads to the built-in inventory.
    requested_budget = None if max_rules is None else int(max_rules)
    if requested_budget is not None and requested_budget < 0:
        raise ValueError("A-string rule limit must be 0 (unlimited) or a positive integer.")
    rule_budget = None if requested_budget in (None, 0) else requested_budget
    payloads: list[bytes] = []
    seen: set[bytes] = set()
    used_rules = 0
    try:
        stream = open(path, "r", encoding="utf-8-sig", errors="strict", newline="")
    except OSError:
        raise
    try:
        with stream:
            for line_number, line in enumerate(stream, 1):
                # Strip only line terminators. Leading/trailing spaces are data.
                text = line.rstrip("\r\n")
                if not text:
                    continue
                payload = text.encode("utf-8", errors="strict")
                if b"\x00" in payload:
                    raise ValueError(f"A-string payload file line {line_number} contains a NUL byte.")
                if not 1 <= len(payload) <= A_STRING_MAX_PAYLOAD_BYTES:
                    raise ValueError(
                        f"A-string payload file line {line_number} is {len(payload)} UTF-8 bytes; "
                        f"each non-empty line must be 1-{A_STRING_MAX_PAYLOAD_BYTES} bytes."
                    )
                if payload in seen:
                    continue
                cost = a_string_rule_count(payload)
                if rule_budget is not None and used_rules + cost > rule_budget:
                    raise ValueError(
                        f"A-string payload file exceeds the configured {rule_budget:,}-rule limit "
                        f"at line {line_number}. Reduce the number of unique lines or raise "
                        "the A-string rule limit (0 = unlimited)."
                    )
                seen.add(payload)
                payloads.append(payload)
                used_rules += cost
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"A-string payload file is not valid UTF-8 near byte {exc.start}. "
            "Save it as UTF-8 and try again."
        ) from exc
    if not payloads:
        raise ValueError("A-string payload file contains no non-empty payload lines.")
    return payloads


MAX_STAGE_S_A_STRING_RULES = count_a_string_rules(CURATED_A_STRING_PAYLOADS)
# 0 means unlimited. This applies to the combined user-file + built-in pool;
# the currently curated built-in inventory remains finite on its own.
DEFAULT_STAGE_S_A_STRING_MAX_RULES = 0


def limit_a_string_payloads(
    payloads: Iterable[bytes], max_rules: int,
) -> list[bytes]:
    """Return the longest priority prefix that fits a valid-rule budget.

    A payload is atomic for budgeting: all Hashcat-valid insertion positions
    for that payload (including append) are retained, or none are retained.
    """
    remaining = int(max_rules)
    if remaining < 0:
        raise ValueError("A-string rule limit must be 0 (unlimited) or a positive integer.")
    unlimited = remaining == 0
    selected: list[bytes] = []
    for value in payloads:
        payload = bytes(value)
        cost = a_string_rule_count(payload)
        if cost <= 0:
            continue
        if not unlimited and cost > remaining:
            break
        selected.append(payload)
        if not unlimited:
            remaining -= cost
    return selected


def select_top_a_string_payloads(
    target_words: Iterable[str] = (),
    *,
    max_rules: int = DEFAULT_STAGE_S_A_STRING_MAX_RULES,
    rule_fraction: float = DEFAULT_A_STRING_RULE_FRACTION,
    encoding: str = "utf-8",
    max_payloads: Optional[int] = None,
) -> list[bytes]:
    """Select a prefix of the fixed priority inventory, without TARGET mining.

    ``target_words`` and ``encoding`` remain accepted for API compatibility,
    but intentionally do not influence automatic candidates. Unicode seeds are
    always UTF-8 encoded even when a loaded TARGET wordlist uses another codec.
    """
    del target_words, encoding
    max_rules = int(max_rules)
    if max_rules < 0:
        raise ValueError("A-string rule limit must be 0 (unlimited) or a positive integer.")
    fraction = min(1.0, max(0.0, float(rule_fraction)))
    if fraction <= 0:
        return []
    # A configured 0 means no upper bound, not a disabled family.
    a_budget = 0 if max_rules == 0 else int(max_rules * fraction)
    if max_rules > 0 and a_budget <= 0:
        return []
    payload_budget = len(CURATED_A_STRING_PAYLOADS)
    if max_payloads is not None:
        payload_budget = min(payload_budget, max(0, int(max_payloads)))
    return limit_a_string_payloads(
        CURATED_A_STRING_PAYLOADS[:payload_budget], a_budget,
    )


def iter_a_string_rule_batches(
    payloads: Iterable[bytes],
    *,
    max_rules: int = DEFAULT_STAGE_S_A_STRING_MAX_RULES,
    batch_size: int = 8_192,
):
    """Yield bounded batches of canonical A-string rules without materializing
    the expanded family. This keeps VRAM, IPC and OpenCL buffers bounded.
    """
    # Zero means unlimited. Rule emission remains streamed in bounded batches.
    rule_limit = int(max_rules)
    if rule_limit < 0:
        raise ValueError("A-string rule limit must be 0 (unlimited) or a positive integer.")
    batch_size = max(1, int(batch_size))
    batch: list[str] = []
    emitted = 0
    for payload in payloads:
        payload = bytes(payload)
        payload_rule_count = a_string_rule_count(payload)
        if payload_rule_count <= 0:
            continue
        # Never emit a partial position set for a payload when the caller's
        # rule cap cannot fit the complete, Hashcat-valid set.
        if rule_limit > 0 and emitted + payload_rule_count > rule_limit:
            break
        max_position = 36 - len(payload)
        for position in range(max_position + 1):
            batch.append(build_hashcat_string_insert_rule(position, payload))
            emitted += 1
            if len(batch) >= batch_size:
                yield batch
                batch = []
        batch.append(build_hashcat_string_insert_rule(None, payload))
        emitted += 1
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def select_a_string_chain_atoms(
    payloads: Iterable[bytes],
    *,
    max_rules: int = 8_192,
) -> list[str]:
    """Select a deterministic, evenly spaced A-atom sample for chain search.

    The Stage-S Bloom sweep only identifies A rules that independently map a
    BASE word to TARGET. That is sufficient for terminal A operations, but it
    starves chains where A is an intermediate operation followed by another
    transform. This bounded sample makes non-terminal A placement genuinely
    available to Stage 2 without uploading the full 196k-rule inventory.

    Sampling spans the complete ordered payload/position inventory, so the
    resulting atoms cover different payloads and insertion positions.
    """
    if payloads is None:
        payloads = ()
    elif not isinstance(payloads, list):
        payloads = list(payloads)
    limit = max(0, int(max_rules))
    total = count_a_string_rules(payloads)
    if limit <= 0 or total <= 0:
        return []
    wanted = min(total, limit)
    if wanted == total:
        return [
            rule
            for batch in iter_a_string_rule_batches(payloads, max_rules=total)
            for rule in batch
        ]

    # Integer quantiles avoid RNG dependence and include both ends of the
    # ordered inventory. At most ``wanted`` target indices are materialized.
    targets = [((index * (total - 1)) // max(1, wanted - 1)) for index in range(wanted)]
    selected: list[str] = []
    target_index = 0
    source_index = 0
    for batch in iter_a_string_rule_batches(payloads, max_rules=total):
        for rule in batch:
            if target_index < wanted and source_index == targets[target_index]:
                selected.append(rule)
                target_index += 1
            source_index += 1
            if target_index >= wanted:
                return selected
    return selected


def pack_a_string_rule_batch(rules: Iterable[str]):
    """Pack generated A atoms into compact, pre-decoded GPU metadata.

    Payloads are deduplicated within the batch. Each payload contributes only
    the legal Hashcat positions (byte-length dependent) plus append. The hot
    A-string kernel then reads raw
    bytes and an insertion position directly instead of parsing escaped
    ``\\xHH`` rule text for every BASE×rule work-item.

    Returns ``(payload_bytes, payload_offsets, payload_lengths,
    rule_payload_indices, rule_positions)``. ``-1`` is the append position.
    """
    payload_to_index: dict[bytes, int] = {}
    payload_values: list[bytes] = []
    rule_payload_indices: list[int] = []
    rule_positions: list[int] = []
    for atom in rules:
        position, payload = parse_hashcat_string_insert(atom)
        payload_index = payload_to_index.get(payload)
        if payload_index is None:
            payload_index = len(payload_values)
            payload_to_index[payload] = payload_index
            payload_values.append(payload)
        rule_payload_indices.append(payload_index)
        rule_positions.append(-1 if position is None else int(position))

    payload_offsets: list[int] = []
    payload_lengths: list[int] = []
    packed = bytearray()
    for payload in payload_values:
        payload_offsets.append(len(packed))
        payload_lengths.append(len(payload))
        packed.extend(payload)
    return (
        bytes(packed), payload_offsets, payload_lengths,
        rule_payload_indices, rule_positions,
    )


def generate_top_a_string_rules(
    target_words: Iterable[str] = (),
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
