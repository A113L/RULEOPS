"""UTF-8-boundary-safe operations over raw UTF-8 bytes.

The rule-file syntax remains Hashcat's ASCII-safe ``\\xNN`` byte notation.
Internally each escaped operand is one raw byte.  This module does not perform
Unicode normalization, case folding, or code-point operand decoding.  It only
keeps existing UTF-8 characters atomic when a rule edits/reorders a word.

A rule chain may temporarily contain incomplete UTF-8 while a sequence such
as ``i0\\xe2 i1\\x80 i2\\x8b`` is being assembled.  Only byte-construction
operators may continue such an intermediate value, and the complete chain is
accepted only when its final output is strict UTF-8.
"""
from __future__ import annotations

from typing import List, Optional

from utilities.hashcat_rule_ops import apply_hashcat8_operator

_BUILD_OPS = frozenset("io^$")


def _units(raw: bytes) -> Optional[List[bytes]]:
    """Split strict UTF-8 into indivisible encoded-character byte slices."""
    try:
        text = raw.decode("utf-8", "strict")
    except UnicodeDecodeError:
        return None
    return [char.encode("utf-8") for char in text]


def is_valid_utf8(raw: bytes) -> bool:
    try:
        raw.decode("utf-8", "strict")
        return True
    except UnicodeDecodeError:
        return False


def _dpos(ch: str) -> int:
    if "0" <= ch <= "9":
        return ord(ch) - 48
    if "A" <= ch <= "Z":
        return ord(ch) - 55
    return -1


def _byte_offsets(units: List[bytes]) -> List[int]:
    offsets = [0]
    for unit in units:
        offsets.append(offsets[-1] + len(unit))
    return offsets


def _unit_at(units: List[bytes], byte_pos: int) -> int:
    """Return the unit containing a byte position, or len(units) at end."""
    offsets = _byte_offsets(units)
    if byte_pos >= offsets[-1]:
        return len(units)
    if byte_pos < 0:
        return -1
    lo, hi = 0, len(units)
    while lo < hi:
        mid = (lo + hi) // 2
        if offsets[mid + 1] <= byte_pos:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _toggle_ascii(unit: bytes) -> bytes:
    if len(unit) != 1:
        return unit
    b = unit[0]
    if 97 <= b <= 122:
        return bytes((b - 32,))
    if 65 <= b <= 90:
        return bytes((b + 32,))
    return unit


def apply_utf8_safe_atom(atom: str, raw: bytes) -> Optional[bytes]:
    """Apply one supported Hashcat atom without splitting UTF-8 characters.

    Position/count operands retain Hashcat base-36 parsing. Positions are byte
    offsets for compatibility with ASCII-safe rule files; when a destructive
    or structural operation touches a multibyte character, the entire encoded
    character is operated on. Raw-byte insertion/overwrite may temporarily
    create invalid UTF-8 so adjacent atoms can assemble a complete sequence.
    """
    if not atom:
        return raw
    cmd = atom[0]

    units = _units(raw)
    building = units is None
    if building:
        if cmd == ":":
            return raw
        if cmd not in _BUILD_OPS:
            return None
        w = bytearray(raw)
        try:
            if cmd == "i" and len(atom) == 3:
                pos, value = _dpos(atom[1]), ord(atom[2])
                if pos < 0 or pos > len(w) or value > 255:
                    return None
                w[pos:pos] = bytes((value,))
            elif cmd == "o" and len(atom) == 3:
                pos, value = _dpos(atom[1]), ord(atom[2])
                if pos < 0 or pos >= len(w) or value > 255:
                    return None
                w[pos] = value
            elif cmd == "^" and len(atom) == 2:
                value = ord(atom[1])
                if value > 255:
                    return None
                w[:0] = bytes((value,))
            elif cmd == "$" and len(atom) == 2:
                value = ord(atom[1])
                if value > 255:
                    return None
                w.append(value)
            else:
                return None
        except (IndexError, ValueError):
            return None
        return bytes(w)

    assert units is not None
    u = list(units)
    offsets = _byte_offsets(u)
    total = offsets[-1]

    def index(pos: int) -> int:
        return _unit_at(u, pos)

    def slice_intersecting(start: int, end: int) -> List[bytes]:
        if end <= start:
            return []
        return [u[i] for i in range(len(u)) if offsets[i] < end and offsets[i + 1] > start]

    try:
        if cmd == ":":
            pass
        elif cmd == "l":
            u = [bytes((b + 32,)) if len(x) == 1 and 65 <= (b := x[0]) <= 90 else x for x in u]
        elif cmd == "u":
            u = [bytes((b - 32,)) if len(x) == 1 and 97 <= (b := x[0]) <= 122 else x for x in u]
        elif cmd == "c":
            if u:
                u[0] = bytes((u[0][0] - 32,)) if len(u[0]) == 1 and 97 <= u[0][0] <= 122 else u[0]
                u[1:] = [bytes((x[0] + 32,)) if len(x) == 1 and 65 <= x[0] <= 90 else x for x in u[1:]]
        elif cmd == "C":
            if u:
                u[0] = bytes((u[0][0] + 32,)) if len(u[0]) == 1 and 65 <= u[0][0] <= 90 else u[0]
                u[1:] = [bytes((x[0] - 32,)) if len(x) == 1 and 97 <= x[0] <= 122 else x for x in u[1:]]
        elif cmd == "t":
            u = [_toggle_ascii(x) for x in u]
        elif cmd in ("h", "H"):
            hexed = raw.hex()
            return (hexed.upper() if cmd == "H" else hexed).encode("ascii")
        elif cmd == "S":
            # Hashcat shift-case is byte-defined. In this mode, preserve every
            # non-ASCII UTF-8 byte and apply the keyboard map only to ASCII.
            from utilities.hashcat_rule_ops import hashcat_shift_case_byte
            return bytes(hashcat_shift_case_byte(value) if value < 0x80 else value for value in raw)
        elif cmd == "r":
            u.reverse()
        elif cmd == "d":
            u += list(u)
        elif cmd == "f":
            u += list(reversed(u))
        elif cmd == "{":
            if len(u) > 1:
                u = u[1:] + u[:1]
        elif cmd == "}":
            if len(u) > 1:
                u = u[-1:] + u[:-1]
        elif cmd == "[":
            if u:
                u.pop(0)
        elif cmd == "]":
            if u:
                u.pop()
        elif cmd == "k":
            if len(u) >= 2:
                u[0], u[1] = u[1], u[0]
        elif cmd == "K":
            if len(u) >= 2:
                u[-1], u[-2] = u[-2], u[-1]
        elif cmd == "q":
            u = [part for x in u for part in (x, x)]
        elif cmd == "E":
            upper_next = True
            out = []
            for x in u:
                if len(x) == 1 and x == b" ":
                    out.append(x)
                    upper_next = True
                elif len(x) == 1 and upper_next and 97 <= x[0] <= 122:
                    out.append(bytes((x[0] - 32,)))
                    upper_next = False
                elif len(x) == 1 and not upper_next and 65 <= x[0] <= 90:
                    out.append(bytes((x[0] + 32,)))
                    upper_next = False
                else:
                    out.append(x)
                    upper_next = False
            u = out
            if u and len(u[0]) == 1 and 97 <= u[0][0] <= 122:
                u[0] = bytes((u[0][0] - 32,))
        elif cmd in "^$" and len(atom) == 2:
            value = ord(atom[1])
            if value > 255:
                return None
            if cmd == "^":
                u.insert(0, bytes((value,)))
            else:
                u.append(bytes((value,)))
        elif cmd == "@" and len(atom) == 2:
            value = ord(atom[1])
            if value < 128:
                u = [x for x in u if x != bytes((value,))]
        elif cmd == "e" and len(atom) == 2:
            sep = ord(atom[1])
            if sep < 128:
                upper_next = True
                out = []
                for x in u:
                    if x == bytes((sep,)):
                        out.append(x)
                        upper_next = True
                    elif len(x) == 1 and upper_next and 97 <= x[0] <= 122:
                        out.append(bytes((x[0] - 32,)))
                        upper_next = False
                    elif len(x) == 1 and not upper_next and 65 <= x[0] <= 90:
                        out.append(bytes((x[0] + 32,)))
                        upper_next = False
                    else:
                        out.append(x)
                        upper_next = False
                u = out
        elif cmd == "p" and len(atom) == 2:
            n = _dpos(atom[1])
            if n > 0:
                original = list(u)
                u += original * n
        elif cmd in ("T", "D", "L", "R", "+", "-", ".", ",", "'", "z", "Z", "y", "Y") and len(atom) >= 2:
            pos = _dpos(atom[1])
            if pos >= 0:
                n = pos
                idx = index(pos)
                if cmd == "T" and idx < len(u):
                    u[idx] = _toggle_ascii(u[idx])
                elif cmd == "D" and idx < len(u):
                    u.pop(idx)
                elif cmd in ("L", "R", "+", "-") and idx < len(u) and len(u[idx]) == 1 and u[idx][0] < 128:
                    b = u[idx][0]
                    if cmd == "L": b = (b << 1) & 0xFF
                    elif cmd == "R": b >>= 1
                    elif cmd == "+": b = (b + 1) & 0xFF
                    else: b = (b - 1) & 0xFF
                    # Arithmetic on an ASCII byte must not manufacture a
                    # stray UTF-8 lead/continuation byte in an otherwise valid
                    # word. Leave it unchanged when the result is non-ASCII.
                    if b < 0x80:
                        u[idx] = bytes((b,))
                elif cmd == "." and idx < len(u) - 1:
                    u[idx] = u[idx + 1]
                elif cmd == "," and 0 < idx < len(u):
                    u[idx] = u[idx - 1]
                elif cmd == "'":
                    u = [x for i, x in enumerate(u) if offsets[i + 1] <= pos]
                elif cmd == "z" and pos > 0:
                    if u:
                        u = [u[0]] * n + u
                elif cmd == "Z" and pos > 0:
                    if u:
                        u += [u[-1]] * n
                elif cmd == "y" and pos > 0:
                    prefix = slice_intersecting(0, min(n, total))
                    u = prefix + u
                elif cmd == "Y" and pos > 0 and n <= total:
                    suffix = slice_intersecting(total - n, total)
                    u += suffix
        elif cmd == "s" and len(atom) == 3:
            old, new = ord(atom[1]), ord(atom[2])
            if old < 128 and new < 128:
                u = [bytes((new,)) if x == bytes((old,)) else x for x in u]
        elif cmd == "i" and len(atom) == 3:
            pos, value = _dpos(atom[1]), ord(atom[2])
            if pos < 0 or pos > total or value > 255:
                return None
            if value < 128:
                idx = index(pos)
                u.insert(idx, bytes((value,)))
                return b"".join(u)
            if pos not in offsets:
                return None
            raw_out = bytearray(raw)
            raw_out[pos:pos] = bytes((value,))
            return bytes(raw_out)
        elif cmd == "o" and len(atom) == 3:
            pos, value = _dpos(atom[1]), ord(atom[2])
            if pos < 0 or pos >= total or value > 255:
                return None
            idx = index(pos)
            if value < 128:
                u[idx] = bytes((value,))
                return b"".join(u)
            raw_out = bytearray(raw)
            raw_out[pos] = value
            return bytes(raw_out)
        elif cmd == "v" and len(atom) == 3:
            n, sep = _dpos(atom[1]), ord(atom[2])
            if n > 0 and sep < 128:
                out = []
                used = 0
                for x in u:
                    out.append(x)
                    used += len(x)
                    if used % n == 0:
                        out.append(bytes((sep,)))
                u = out
        elif cmd == "B" and len(atom) == 3:
            pos, add = _dpos(atom[1]), ord(atom[2])
            idx = index(pos)
            if 0 <= pos < total and idx < len(u) and len(u[idx]) == 1 and u[idx][0] < 128:
                value = (u[idx][0] + add) & 0xFF
                if value < 0x80:
                    u[idx] = bytes((value,))
        elif cmd == "x" and len(atom) == 3:
            start, count = _dpos(atom[1]), _dpos(atom[2])
            if start >= 0 and count >= 0 and start < total and start + count <= total:
                u = slice_intersecting(start, start + count)
        elif cmd == "O" and len(atom) == 3:
            start, count = _dpos(atom[1]), _dpos(atom[2])
            if start >= 0 and count > 0 and start < total and start + count <= total:
                end = start + count
                u = [x for i, x in enumerate(u) if not (offsets[i] < end and offsets[i + 1] > start)]
        elif cmd == "*" and len(atom) == 3:
            a, b = _dpos(atom[1]), _dpos(atom[2])
            ia, ib = index(a), index(b)
            if 0 <= a < total and 0 <= b < total and ia < len(u) and ib < len(u) and ia != ib:
                u[ia], u[ib] = u[ib], u[ia]
        elif cmd == "3" and len(atom) == 3:
            n, sep = _dpos(atom[1]), ord(atom[2])
            if n >= 0 and sep < 128:
                seen = 0
                for i, x in enumerate(u):
                    if x == bytes((sep,)):
                        if seen == n:
                            if i + 1 < len(u):
                                u[i + 1] = _toggle_ascii(u[i + 1])
                            break
                        seen += 1
        elif cmd == "N" and len(atom) == 4:
            n, old, new = _dpos(atom[1]), ord(atom[2]), ord(atom[3])
            if n >= 0 and old < 128 and new < 128:
                seen = 0
                for i, x in enumerate(u):
                    if x == bytes((old,)):
                        if seen == n:
                            u[i] = bytes((new,))
                            break
                        seen += 1
        else:
            return None
    except (IndexError, ValueError, OverflowError):
        return None

    return b"".join(u)


def apply_utf8_safe_chain(chain: str, raw: bytes) -> Optional[bytes]:
    """Apply a space-separated atom chain and reject incomplete UTF-8 output."""
    current = raw
    for atom in chain.split():
        current = apply_utf8_safe_atom(atom, current)
        if current is None:
            return None
    return current if is_valid_utf8(current) else None
