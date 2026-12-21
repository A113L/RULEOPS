"""
Stage 0 (--token-strip): extracts exact BASE-to-TARGET rule chains.
The CPU backend uses bounded multiprocessing. The GPU backend generates,
byte-verifies and globally deduplicates candidate chains in OpenCL; CPU keeps
a final reference-interpreter parity check on unique emitted records.

Membership structure for the base wordlist can be either a plain set[str]
(exact, higher RAM) or a Bloom filter (compact, false-positive safe
because every hit is still verified by py_apply_chain).
"""
import os
import atexit
import codecs
import time
import shutil
import itertools
import math
import struct
import queue
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
from array import array
from collections import defaultdict


from tqdm import tqdm

from . import worker_state
from .common import (
    log_info, log_warn, bold, green, cyan, yellow, dim, _fmt_speed,
    STANDARD_PROGRESS_BAR_FORMAT,
    safe_worker_count, HashcatRuleValidator, py_apply_chain, _py_apply_single_rule,
    MAX_WORD_LEN, MAX_HASHCAT_CHAIN,
    _TOKEN_STRIP_LEET_BY_CHAR,
    TOKEN_STRIP_LEET_CHARS, TOKEN_STRIP_BOUNDARY, TOKEN_STRIP_ALPHA_BOUNDARY,
    _kb, split_rule_chain,
)
from .hashing import fast_fnv1a_hash_64
from .tokenstrip_hashset import FlatHashSet64

# 0 means no global rule-count cap; positive values remain optional user limits.
DEFAULT_TOKEN_STRIP_MAX_RULES = 0
_STAGE0_MAX_CHUNK_SIZE = 512


def _stage0_cgroup_cpu_limit():
    """Return the effective CPU quota from cgroup v2/v1, or None if unlimited."""
    # cgroup v2: "quota period" or "max period".
    try:
        with open("/sys/fs/cgroup/cpu.max", "r", encoding="ascii") as stream:
            fields = stream.read().strip().split()
        if len(fields) >= 2 and fields[0] != "max":
            quota, period = int(fields[0]), int(fields[1])
            if quota > 0 and period > 0:
                return max(1, int(math.ceil(float(quota) / period)))
    except (OSError, ValueError, IndexError):
        pass

    # cgroup v1 layouts vary between distributions and container runtimes.
    for quota_path, period_path in (
        ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
        ("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us"),
        ("/sys/fs/cgroup/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu.cfs_period_us"),
    ):
        try:
            with open(quota_path, "r", encoding="ascii") as stream:
                quota = int(stream.read().strip())
            with open(period_path, "r", encoding="ascii") as stream:
                period = int(stream.read().strip())
            if quota > 0 and period > 0:
                return max(1, int(math.ceil(float(quota) / period)))
        except (OSError, ValueError):
            continue
    return None


def _stage0_available_cpu_count():
    """Return CPUs available to this process, not the host-wide CPU total."""
    try:
        available = len(os.sched_getaffinity(0))
    except (AttributeError, OSError, TypeError):
        available = int(mp.cpu_count() or 1)
    available = max(1, int(available))
    quota = _stage0_cgroup_cpu_limit()
    if quota is not None:
        available = min(available, quota)
    return max(1, available)


def resolve_token_strip_workers(requested=0):
    """Use every CPU available through affinity/cgroup limits by default.

    The worker count is not reduced by a guessed RAM-per-process allowance:
    Stage 0 keeps its large inputs in shared memory and bounds work to one
    512-word task per worker. Explicit positive values remain honored.
    """
    requested = int(requested or 0)
    if requested > 0:
        return safe_worker_count(requested)
    return safe_worker_count(_stage0_available_cpu_count())


def resolve_token_strip_chunk_size(requested=0, workers=None):
    """Use 512 words per worker task by default, with a hard 512-word ceiling."""
    requested = int(requested or 0)
    if requested <= 0:
        return _STAGE0_MAX_CHUNK_SIZE
    return max(1, min(requested, _STAGE0_MAX_CHUNK_SIZE))


# ---------------------------------------------------------------------------
# Compact Bloom filter for base-wordlist membership (Stage 0 only)
# ---------------------------------------------------------------------------

class BloomFilter:
    """Compact Bloom filter optionally backed by shared memory."""
    __slots__ = ("n_bits", "n_hashes", "bits", "mask", "count", "_shm", "_owner")

    def __init__(self, n_bits: int, n_hashes: int = 5, *, shared=False):
        p = 64
        while p < max(64, int(n_bits)):
            p <<= 1
        self.n_bits = p
        self.mask = p - 1
        self.n_hashes = max(1, min(int(n_hashes), 16))
        self._owner = bool(shared)
        self._shm = SharedMemory(create=True, size=p // 8) if shared else None
        self.bits = self._shm.buf if shared else bytearray(p // 8)
        self.count = 0

    @classmethod
    def from_size_mb(cls, mb: float, n_hashes: int = 5, *, shared=False):
        n_bits = max(64, int(mb * 1024 * 1024 * 8))
        return cls(n_bits, n_hashes=n_hashes, shared=shared)

    @classmethod
    def for_capacity(cls, n_items: int, bits_per_item: float = 8.0,
                     n_hashes: int = 5, *, shared=False):
        return cls(max(64, int(n_items * bits_per_item)),
                   n_hashes=n_hashes, shared=shared)

    @classmethod
    def attach(cls, name, n_bits, n_hashes, count):
        instance = cls.__new__(cls)
        instance.n_bits = int(n_bits)
        instance.mask = instance.n_bits - 1
        instance.n_hashes = int(n_hashes)
        instance.count = int(count)
        instance._owner = False
        instance._shm = SharedMemory(name=name, create=False)
        instance.bits = instance._shm.buf
        return instance

    def descriptor(self):
        if self._shm is None:
            raise RuntimeError("Bloom filter is not backed by shared memory")
        return ("bloom", self._shm.name, self.n_bits, self.n_hashes, self.count)

    def _hashes(self, key: str):
        data = key.encode('utf-8', errors='ignore')
        h1 = fast_fnv1a_hash_64(data)
        h2 = h1 ^ (h1 >> 30)
        h2 = (h2 * 0xbf58476d1ce4e5b9) & ((1 << 64) - 1)
        h2 ^= (h2 >> 27)
        h2 = (h2 * 0x94d049bb133111eb) & ((1 << 64) - 1)
        h2 ^= (h2 >> 31)
        if h2 == 0:
            h2 = 0x9e3779b97f4a7c15
        for i in range(self.n_hashes):
            yield (h1 + i * h2) & self.mask

    def add(self, key: str) -> None:
        for h in self._hashes(key):
            self.bits[h >> 3] |= (1 << (h & 7))
        self.count += 1

    def __contains__(self, key: str) -> bool:
        for h in self._hashes(key):
            if not (self.bits[h >> 3] & (1 << (h & 7))):
                return False
        return True

    def __len__(self):
        return self.count

    @property
    def size_bytes(self) -> int:
        return self.n_bits // 8

    def estimated_fpr(self) -> float:
        if self.count <= 0 or self.n_bits <= 0:
            return 0.0
        kn_over_m = self.n_hashes * self.count / self.n_bits
        return (1.0 - (2.718281828459045 ** (-kn_over_m))) ** self.n_hashes

    def close(self, unlink=False):
        shm = self._shm
        if shm is None:
            return
        self._shm = None
        bits = self.bits
        self.bits = None
        try:
            bits.release()
        except (AttributeError, BufferError):
            pass
        try:
            shm.close()
        except BufferError:
            pass
        if unlink or self._owner:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass


def _build_membership(base_words, bloom_mb=0):
    """Build a compact, shared-memory membership index without ``set[str]``.

    The exact path stores one 63-bit fingerprint per open-addressed slot.  Its
    collision behavior is the same compact fingerprint model already used by
    the loader; memory use is roughly 9--12 bytes per input word, rather than
    hundreds of bytes per Python string plus the set table.
    """
    n = len(base_words)
    if bloom_mb == 0:
        membership = FlatHashSet64(base_words, expected_count=n, shared=True)
        return membership, f"shared exact hash table ({n:,} words, {membership.size_bytes / 1024 / 1024:.1f} MiB)"

    if bloom_mb < 0:
        if n < 400_000:
            membership = FlatHashSet64(base_words, expected_count=n, shared=True)
            return membership, f"shared exact hash table (auto, {n:,} words, {membership.size_bytes / 1024 / 1024:.1f} MiB)"
        bf = BloomFilter.for_capacity(n, bits_per_item=8.0, n_hashes=5, shared=True)
        mode = f"shared Bloom auto (~8 bits/item, {bf.size_bytes / 1024 / 1024:.1f} MiB)"
    else:
        bf = BloomFilter.from_size_mb(float(bloom_mb), n_hashes=5, shared=True)
        mode = f"shared Bloom {bloom_mb} MB ({bf.n_bits:,} bits, k={bf.n_hashes})"

    for word in base_words:
        if word:
            bf.add(word)
    return bf, mode + f"  inserted={bf.count:,}  est.FP≈{bf.estimated_fpr()*100:.3f}%"


def _hashcat_title_case(s):
    """Mirror hashcat's 'E' rule: capitalize the first letter of each space-separated word."""
    res = list(s); cap = True
    for i,c in enumerate(res):
        if cap and 'a'<=c<='z': res[i]=c.upper(); cap=False
        elif not cap and 'A'<=c<='Z': res[i]=c.lower()
        if c == ' ': cap=True
    return ''.join(res)

def _infer_case_rules(cased_stem):
    lower = cased_stem.lower()
    if cased_stem == lower: return [[]]
    cand = []
    if cased_stem == lower.upper(): cand.append(['u'])
    if len(cased_stem)>=1 and cased_stem[0].isupper() and cased_stem[1:].islower(): cand.append(['c'])
    if len(cased_stem)>=1 and cased_stem[0].islower() and cased_stem[1:].isupper(): cand.append(['C'])
    toggled = ''.join(c.lower() if c.isupper() else c.upper() for c in cased_stem)
    if cased_stem == toggled: cand.append(['t'])
    if cased_stem == _hashcat_title_case(lower): cand.append(['E'])
    if not cand:
        up = [i for i,c in enumerate(cased_stem) if c != lower[i]]
        if up and all(p<=9 for p in up): cand.append([f'T{p}' for p in up])
    return cand

def _leet_decode_variants(mid, max_amb=3):
    for ch in mid:
        if not ch.isalpha() and ch not in TOKEN_STRIP_LEET_CHARS: return
    leet = [(i,ch,_TOKEN_STRIP_LEET_BY_CHAR[ch]) for i,ch in enumerate(mid) if ch in TOKEN_STRIP_LEET_CHARS]
    if not leet:
        yield (mid, frozenset()); return
    if sum(1 for _,_,opts in leet if len(opts)>1) > max_amb: return
    for combo in itertools.product(*[opts for _,_,opts in leet]):
        dec = list(mid); rules = set()
        for (pos,_,_), (b,r) in zip(leet,combo):
            dec[pos]=b; rules.add(r)
        dstr = ''.join(dec)
        if all(ch.isalpha() for ch in dstr): yield (dstr, frozenset(rules))

def _decode_middle(mid, max_amb=3):
    for leet_dec, leet_rules in _leet_decode_variants(mid, max_amb):
        stem = leet_dec.lower()
        case_cand = _infer_case_rules(leet_dec)
        yield (stem, leet_rules, case_cand if case_cand else [[]])

def _rule_chain_orderings(case_ops, leet_ops, prepend_ops, append_ops, lead=None):
    lead = lead or []
    seen = set()
    def _add(ops):
        full = lead + ops
        key = tuple(full)
        if key not in seen:
            seen.add(key); yield full
    yield from _add(case_ops+leet_ops+prepend_ops+append_ops)
    if case_ops and leet_ops: yield from _add(leet_ops+case_ops+prepend_ops+append_ops)
    if prepend_ops and (case_ops or leet_ops): yield from _add(prepend_ops+case_ops+leet_ops+append_ops)

def _boundary_scan(word, bound, max_pre, max_suf, min_len):
    L = len(word)
    for p in range(min(max_pre+1, L+1)):
        if p>0 and word[p-1] not in bound: break
        for s in range(min(max_suf+1, L-p+1)):
            if s==0: mid = word[p:]; suf=''
            else: mid = word[p:L-s]; suf = word[L-s:]
            if s>0 and word[L-s] not in bound: break
            if len(mid) >= min_len:
                yield (word[:p], mid, suf)

def _chains_from_middle(mid, pre, suf, base_set, max_depth, min_len, max_leet_amb, lead=None):
    """Yield matching chains directly instead of retaining a per-middle set."""
    target = pre + mid + suf
    lead = lead or []
    lead_depth = len(lead)
    prepend = [f'^{c}' for c in reversed(pre)]
    append = [f'${c}' for c in suf]
    for stem, leet_rules, case_cand in _decode_middle(mid, max_leet_amb):
        if len(stem) < min_len or stem not in base_set:
            continue
        leet_ops = sorted(leet_rules)
        for case_ops in case_cand:
            if lead_depth + len(case_ops) + len(leet_ops) + len(prepend) + len(append) > max_depth:
                continue
            for ops in _rule_chain_orderings(case_ops, leet_ops, prepend, append, lead=lead):
                if not ops or len(ops) > max_depth:
                    continue
                chain = ' '.join(ops)
                if not HashcatRuleValidator.validate_rule_for_gpu(chain):
                    continue
                if py_apply_chain(chain, stem) == target:
                    yield chain


def _extract_letter_mode(word, base_set, max_depth, min_len, max_pre, max_suf, max_amb):
    for pre, mid, suf in _boundary_scan(word, TOKEN_STRIP_BOUNDARY, max_pre, max_suf, min_len):
        yield from _chains_from_middle(mid, pre, suf, base_set, max_depth, min_len, max_amb)


def _extract_digit_mode(word, base_set, max_depth, min_len, max_pre, max_suf):
    for pre, mid, suf in _boundary_scan(word, TOKEN_STRIP_ALPHA_BOUNDARY, max_pre, max_suf, min_len):
        if not mid.isdigit() or mid not in base_set:
            continue
        prepend = [f'^{c}' for c in reversed(pre)]
        append = [f'${c}' for c in suf]
        if len(prepend) + len(append) == 0 or len(prepend) + len(append) > max_depth:
            continue
        chain = ' '.join(prepend + append)
        if HashcatRuleValidator.validate_rule_for_gpu(chain) and py_apply_chain(chain, mid) == word:
            yield chain


def _extract_reverse_mode(word, base_set, max_depth, min_len, max_pre, max_suf, max_amb):
    if max_depth < 1:
        return
    for pre, mid, suf in _boundary_scan(word, TOKEN_STRIP_BOUNDARY, max_pre, max_suf, min_len):
        yield from _chains_from_middle(
            mid[::-1], pre, suf, base_set, max_depth, min_len, max_amb, lead=['r']
        )


def _extract_duplicate_mode(word, base_set, max_depth, min_len):
    length = len(word)
    for op, builder in (('d', lambda value: value + value), ('f', lambda value: value + value[::-1])):
        for stem_length in range(min_len, length // 2 + 1):
            stem = word[:stem_length]
            if builder(stem) == word and stem in base_set:
                if HashcatRuleValidator.validate_rule_for_gpu(op) and py_apply_chain(op, stem) == word:
                    yield op


def _extract_delete_edge_mode(word, base_set, max_depth, min_len, max_pre, max_suf, max_amb):
    if max_depth < 1 or len(word) < min_len + 1:
        return
    for op, trimmed in (('[', word[1:]), (']', word[:-1])):
        for pre, mid, suf in _boundary_scan(trimmed, TOKEN_STRIP_BOUNDARY, max_pre, max_suf, min_len):
            yield from _chains_from_middle(
                mid, pre, suf, base_set, max_depth, min_len, max_amb, lead=[op]
            )


def _extract_insert_mode(word, base_set, max_depth, min_len):
    if max_depth < 2:
        return
    length = len(word)
    if length - 1 >= min_len:
        for pos in range(min(length, 10)):
            candidate = word[:pos] + word[pos + 1:]
            if candidate in base_set:
                rule = f"i{pos}{word[pos]}"
                if HashcatRuleValidator.validate_rule_for_gpu(rule) and py_apply_chain(rule, candidate) == word:
                    yield rule
    if max_depth >= 3 and length - 2 >= min_len:
        for first in range(min(length, 10)):
            for second in range(first + 1, min(length, 10)):
                candidate = word[:first] + word[first + 1:second] + word[second + 1:]
                if len(candidate) < min_len or candidate not in base_set:
                    continue
                # After the first insertion the second position shifts by one.
                chain = f"i{first}{word[first]} i{second + 1}{word[second]}"
                if HashcatRuleValidator.validate_rule_for_gpu(chain) and py_apply_chain(chain, candidate) == word:
                    yield chain

class PackedWordRange:
    """Lazy view over a contiguous or strided range of packed words."""

    __slots__ = ("_buffer", "_indices")

    def __init__(self, buffer, indices):
        self._buffer = buffer
        self._indices = indices if isinstance(indices, range) else range(*indices)

    def __len__(self):
        return len(self._indices)

    def __iter__(self):
        for index in self._indices:
            yield self._buffer[index]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return PackedWordRange(self._buffer, self._indices[index])
        return self._buffer[self._indices[index]]


class PackedWordBuffer:
    """UTF-8 word storage backed by shared memory.

    Words are concatenated without separators.  A shared uint64 array with
    ``word_count + 1`` entries stores each word's start/end byte boundaries.
    Pool tasks therefore need only send integer ranges, never Python strings.

    The process that constructs the buffer owns and unlinks the segments;
    workers attach by name and only close their local handles.
    """

    __slots__ = (
        "word_count", "byte_length", "data_shm", "offsets_shm",
        "_offsets", "_owner", "_closed", "encoding",
    )

    def __init__(self, words):
        word_count = len(words)
        if array("Q").itemsize != 8:
            raise RuntimeError("PackedWordBuffer requires 64-bit unsigned offsets")

        # First pass sizes the exact segments. The previous implementation
        # built both a full Python bytearray and a full array('Q'), then copied
        # both into SharedMemory. That created a second corpus-sized transient
        # allocation in the parent immediately before workers started.
        byte_length = 0
        for index, word in enumerate(words):
            if not isinstance(word, str):
                raise TypeError(
                    f"target word at index {index} is {type(word).__name__}, expected str"
                )
            byte_length += len(word.encode("utf-8"))

        self.word_count = word_count
        self.byte_length = byte_length
        self.encoding = "utf-8"
        self._owner = True
        self._closed = False
        self.data_shm = SharedMemory(create=True, size=max(1, byte_length))
        self.offsets_shm = None
        self._offsets = None
        offsets_view = None
        data_view = None
        try:
            self.offsets_shm = SharedMemory(create=True, size=(word_count + 1) * 8)
            offsets_view = self.offsets_shm.buf.cast("Q")
            data_view = memoryview(self.data_shm.buf)
            position = 0
            offsets_view[0] = 0
            actual_count = 0
            for index, word in enumerate(words):
                if not isinstance(word, str):
                    raise TypeError(
                        f"target word at index {index} is {type(word).__name__}, expected str"
                    )
                encoded = word.encode("utf-8")
                end = position + len(encoded)
                if encoded:
                    data_view[position:end] = encoded
                position = end
                actual_count += 1
                offsets_view[actual_count] = position
            if actual_count != word_count or position != byte_length:
                raise RuntimeError("Target words changed while being packed into shared memory")
            self._offsets = offsets_view
            offsets_view = None  # retained by the instance until close()
        except Exception:
            if offsets_view is not None:
                try:
                    offsets_view.release()
                except Exception:
                    pass
            if self._offsets is not None:
                try:
                    self._offsets.release()
                except Exception:
                    pass
                self._offsets = None
            if self.offsets_shm is not None:
                self.offsets_shm.close()
                self.offsets_shm.unlink()
            self.data_shm.close()
            self.data_shm.unlink()
            raise
        finally:
            if data_view is not None:
                try:
                    data_view.release()
                except Exception:
                    pass

    @classmethod
    def from_file(cls, path, *, lowercase=False, encoding="utf-8"):
        """Load a newline-delimited wordlist directly into shared memory.

        The file is scanned twice so no Python list of millions of strings or
        intermediate packed bytearray is required.  Empty lines are skipped,
        matching the existing RULEST wordlist loader.
        """
        source = os.fspath(path)

        def iter_words():
            with open(source, "r", encoding=encoding, errors="replace", newline="") as stream:
                for line in stream:
                    word = line.rstrip("\r\n")
                    if not word:
                        continue
                    yield word.lower() if lowercase else word

        word_count = 0
        byte_length = 0
        for word in iter_words():
            encoded = word.encode("utf-8")
            word_count += 1
            byte_length += len(encoded)

        instance = cls.__new__(cls)
        instance.word_count = word_count
        instance.byte_length = byte_length
        instance.encoding = "utf-8"
        instance._owner = True
        instance._closed = False
        instance.data_shm = SharedMemory(create=True, size=max(1, byte_length))
        instance.offsets_shm = None
        instance._offsets = None
        try:
            instance.offsets_shm = SharedMemory(create=True, size=(word_count + 1) * 8)
            offsets = instance.offsets_shm.buf.cast("Q")
            data = instance.data_shm.buf
            position = 0
            offsets[0] = 0
            actual_count = 0
            for word in iter_words():
                encoded = word.encode("utf-8")
                end = position + len(encoded)
                if encoded:
                    data[position:end] = encoded
                position = end
                actual_count += 1
                offsets[actual_count] = position
            if actual_count != word_count or position != byte_length:
                raise RuntimeError("Wordlist changed while it was being packed into shared memory")
            instance._offsets = offsets
        except Exception:
            if instance._offsets is not None:
                try:
                    instance._offsets.release()
                except Exception:
                    pass
            if instance.offsets_shm is not None:
                instance.offsets_shm.close()
                instance.offsets_shm.unlink()
            instance.data_shm.close()
            instance.data_shm.unlink()
            raise
        return instance

    def descriptor(self):
        """Return the compact attachment descriptor used by spawn workers."""
        return (self.data_name, self.offsets_name, self.word_count, self.byte_length, self.encoding)

    @classmethod
    def attach(cls, data_name, offsets_name, word_count, byte_length, encoding="utf-8"):
        """Attach to a buffer created in another process."""
        instance = cls.__new__(cls)
        instance.word_count = int(word_count)
        instance.byte_length = int(byte_length)
        instance.encoding = str(encoding)
        instance._owner = False
        instance._closed = False
        instance.data_shm = SharedMemory(name=data_name, create=False)
        try:
            instance.offsets_shm = SharedMemory(name=offsets_name, create=False)
        except Exception:
            instance.data_shm.close()
            raise
        instance._offsets = instance.offsets_shm.buf.cast("Q")
        # SharedWordList may reserve a larger index up front using the source
        # line count; only the first word_count + 1 offsets are populated.
        if len(instance._offsets) < instance.word_count + 1:
            instance.close()
            raise ValueError("Shared word offset table is shorter than the word count")
        return instance

    @property
    def data_name(self):
        return self.data_shm.name

    @property
    def offsets_name(self):
        return self.offsets_shm.name

    def __len__(self):
        return self.word_count

    def _decode_word(self, index):
        if index < 0:
            index += self.word_count
        if index < 0 or index >= self.word_count:
            raise IndexError("packed word index out of range")
        start = self._offsets[index]
        end = self._offsets[index + 1]
        # Decode directly from the shared-memory view. Calling tobytes() first
        # made a second per-word byte object that lived alongside the decoded
        # Python string for the duration of rule extraction.
        return codecs.decode(self.data_shm.buf[start:end], self.encoding)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return PackedWordRange(self, range(*index.indices(self.word_count)))
        return self._decode_word(index)

    def range_view(self, start, stop):
        start = max(0, min(self.word_count, int(start)))
        stop = max(start, min(self.word_count, int(stop)))
        return PackedWordRange(self, range(start, stop))

    def close(self):
        """Release local handles and unlink every owned segment.

        A failed GPU batch may leave a temporary exported NumPy/memoryview
        alive until its exception frame is unwound.  Do not let one
        BufferError prevent cleanup of the other segment or leave shared
        memory registered with resource_tracker.
        """
        if self._closed:
            return
        self._closed = True
        offsets = self._offsets
        self._offsets = None
        if offsets is not None:
            try:
                offsets.release()
            except Exception:
                pass
        for shared in (self.offsets_shm, self.data_shm):
            if shared is None:
                continue
            try:
                shared.close()
            except BufferError:
                # The segment may still have an external exported view.  Its
                # name is nevertheless unlinked below; the mapping is released
                # when the outstanding view drops its final reference.
                pass
            finally:
                if self._owner:
                    try:
                        shared.unlink()
                    except FileNotFoundError:
                        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


_P0_WORD_BUFFER = None
_P0_WORKER_CONFIG = None
_P0_PREFILTER_SHM = None
_P0_PREFILTER_FLAGS = None


def _worker_init_p0(membership_spec, data_name, offsets_name, word_count, byte_length,
                    word_encoding, max_depth, min_len, max_amb, max_pre, max_suf,
                    prefilter_name=None, prefilter_word_count=0):
    """Attach workers to the shared membership index and packed target words."""
    global _P0_WORD_BUFFER, _P0_WORKER_CONFIG, _P0_PREFILTER_SHM, _P0_PREFILTER_FLAGS
    if isinstance(membership_spec, tuple) and membership_spec:
        kind = membership_spec[0]
        if kind == "flat64":
            _membership = FlatHashSet64.attach(*membership_spec[1:])
        elif kind == "bloom":
            _membership = BloomFilter.attach(*membership_spec[1:])
        else:
            raise ValueError(f"Unknown Stage-0 membership descriptor: {kind!r}")
    else:
        # Compatibility for direct/internal callers; the normal CLI path always
        # supplies a compact shared-memory descriptor.
        _membership = membership_spec
    worker_state.p0_worker_base_set = _membership
    _kb.start(terminal=False, quiet=True)
    atexit.register(_kb.stop)
    _P0_WORD_BUFFER = PackedWordBuffer.attach(
        data_name, offsets_name, word_count, byte_length, encoding=word_encoding
    )
    _P0_WORKER_CONFIG = (max_depth, min_len, max_amb, max_pre, max_suf, word_encoding)
    if prefilter_name:
        _P0_PREFILTER_SHM = SharedMemory(name=prefilter_name, create=False)
        _P0_PREFILTER_FLAGS = _P0_PREFILTER_SHM.buf.cast("I")
        if len(_P0_PREFILTER_FLAGS) < (int(prefilter_word_count) + 31) // 32:
            raise ValueError("Stage-0 GPU prefilter bitmap is shorter than the target word count")
    else:
        _P0_PREFILTER_SHM = None
        _P0_PREFILTER_FLAGS = None
    # Shared memory must be closed in every spawned worker.  The owner process
    # alone unlinks the segments after the Pool has shut down.
    atexit.register(_worker_close_p0)


def _worker_close_p0():
    """Close a worker's local shared-memory handles without unlinking owners."""
    global _P0_WORD_BUFFER, _P0_WORKER_CONFIG, _P0_PREFILTER_SHM, _P0_PREFILTER_FLAGS
    if _P0_WORD_BUFFER is not None:
        _P0_WORD_BUFFER.close()
        _P0_WORD_BUFFER = None
    _P0_WORKER_CONFIG = None
    if _P0_PREFILTER_FLAGS is not None:
        try:
            _P0_PREFILTER_FLAGS.release()
        except Exception:
            pass
        _P0_PREFILTER_FLAGS = None
    if _P0_PREFILTER_SHM is not None:
        try:
            _P0_PREFILTER_SHM.close()
        except Exception:
            pass
        _P0_PREFILTER_SHM = None
    membership = worker_state.p0_worker_base_set
    if hasattr(membership, "close"):
        try:
            membership.close()
        except Exception:
            pass
    worker_state.p0_worker_base_set = set()


def _process_one_word_p0(word, base_set, max_depth, min_len, max_amb, max_pre, max_suf,
                         word_encoding="utf-8"):
    """Yield candidate rules; exact deduplication happens in the range buffer."""
    if not word:
        return
    try:
        word_byte_length = len(word.encode(word_encoding, errors="strict"))
    except (UnicodeEncodeError, LookupError):
        return
    if word_byte_length > MAX_WORD_LEN:
        return

    digit_count = sum(1 for char in word if char.isdigit())
    alpha_count = sum(1 for char in word if char.isalpha())
    if digit_count > alpha_count:
        yield from _extract_digit_mode(word, base_set, max_depth, min_len, max_pre, max_suf)
        if alpha_count >= min_len:
            yield from _extract_letter_mode(word, base_set, max_depth, min_len, max_pre, max_suf, max_amb)
    else:
        yield from _extract_letter_mode(word, base_set, max_depth, min_len, max_pre, max_suf, max_amb)
        if digit_count > 0:
            yield from _extract_digit_mode(word, base_set, max_depth, min_len, max_pre, max_suf)
    if max_depth >= 2:
        yield from _extract_reverse_mode(word, base_set, max_depth, min_len, max_pre, max_suf, max_amb)
        yield from _extract_delete_edge_mode(word, base_set, max_depth, min_len, max_pre, max_suf, max_amb)
    if len(word) >= 2 * min_len:
        yield from _extract_duplicate_mode(word, base_set, max_depth, min_len)
    if max_depth >= 2:
        yield from _extract_insert_mode(word, base_set, max_depth, min_len)


class _OffsetRuleBuffer:
    """Compact exact set of rule strings backed by a byte arena and offsets.

    This can be used worker-locally for completed ranges or in the parent as
    a long-lived compact membership index. It replaces a large ``set[str]`` with:
      * one packed byte arena containing ``hash, length, UTF-8 bytes`` records;
      * one compact uint64 open-addressing index holding record offsets.

    No files or disk-backed structures are used.  Hash collisions are checked
    against the stored bytes, so de-duplication remains exact.
    """
    _HEADER = struct.Struct("<QH")
    _MASK64 = (1 << 64) - 1

    def __init__(self, initial_capacity=256):
        capacity = 16
        while capacity < max(16, int(initial_capacity)):
            capacity <<= 1
        self._slots = array("Q", bytes(capacity * 8))
        self._mask = capacity - 1
        self._arena = bytearray()
        self._count = 0

    @classmethod
    def for_expected_count(cls, expected_items, max_load=0.70):
        """Allocate the final hash-index capacity up front when cardinality is known.

        ``initial_capacity`` remains a slot-count API for compatibility; this
        factory accepts an item estimate and converts it to the required slots.
        """
        expected_items = max(0, int(expected_items))
        load = min(0.85, max(0.50, float(max_load)))
        return cls(max(16, int(math.ceil(expected_items / load))))

    def __len__(self):
        return self._count

    def __iter__(self):
        """Iterate unique rules without allocating a Python object per slot."""
        offset = 0
        arena = self._arena
        header = self._HEADER
        header_size = header.size
        total = len(arena)
        while offset < total:
            if offset + header_size > total:
                raise ValueError("Truncated Stage-0 offset arena header")
            _fingerprint, length = header.unpack_from(arena, offset)
            offset += header_size
            end = offset + length
            if end > total:
                raise ValueError("Truncated Stage-0 offset arena record")
            yield codecs.decode(memoryview(arena)[offset:end], "utf-8")
            offset = end

    def __contains__(self, rule):
        """Exact membership lookup using the compact offset index."""
        raw = rule.encode("utf-8") if isinstance(rule, str) else bytes(rule)
        fingerprint = self._hash(raw)
        slot = fingerprint & self._mask
        while True:
            record_ref = self._slots[slot]
            if record_ref == 0:
                return False
            if self._record_matches(record_ref - 1, fingerprint, raw):
                return True
            slot = (slot + 1) & self._mask

    def clear(self):
        """Release the compact membership arena and its index promptly."""
        self._arena = bytearray()
        self._slots = array("Q", bytes(16 * 8))
        self._mask = 15
        self._count = 0

    @staticmethod
    def _hash(raw):
        # bytes hashing is implemented in CPython C; the hash only needs to be
        # stable inside this worker-local table, not across processes.
        value = hash(raw) & _OffsetRuleBuffer._MASK64
        return value or 1

    def _record_matches(self, offset, fingerprint, raw):
        stored_hash, stored_len = self._HEADER.unpack_from(self._arena, offset)
        if stored_hash != fingerprint or stored_len != len(raw):
            return False
        start = offset + self._HEADER.size
        return memoryview(self._arena)[start:start + stored_len] == raw

    def _insert_without_resize(self, raw, fingerprint):
        slot = fingerprint & self._mask
        while True:
            record_ref = self._slots[slot]
            if record_ref == 0:
                offset = len(self._arena)
                self._arena.extend(self._HEADER.pack(fingerprint, len(raw)))
                self._arena.extend(raw)
                self._slots[slot] = offset + 1
                self._count += 1
                return True
            if self._record_matches(record_ref - 1, fingerprint, raw):
                return False
            slot = (slot + 1) & self._mask

    def _grow(self):
        old_arena = self._arena
        old_slots = self._slots
        capacity = len(old_slots) * 2
        self._slots = array("Q", bytes(capacity * 8))
        self._mask = capacity - 1
        # Re-index offsets without copying any stored record bytes.
        slot_mask = self._mask
        for record_ref in old_slots:
            if not record_ref:
                continue
            offset = record_ref - 1
            fingerprint, _length = self._HEADER.unpack_from(old_arena, offset)
            slot = fingerprint & slot_mask
            while self._slots[slot]:
                slot = (slot + 1) & slot_mask
            self._slots[slot] = record_ref

    def add(self, rule):
        raw = rule.encode("utf-8") if isinstance(rule, str) else bytes(rule)
        if len(raw) > 0xFFFF:
            raise ValueError("Stage-0 rule is too long for the offset buffer")
        fingerprint = self._hash(raw)
        if (self._count + 1) * 10 >= len(self._slots) * 7:
            self._grow()
        return self._insert_without_resize(raw, fingerprint)

    def to_bytes(self):
        """Return a compact immutable record stream (copying the arena)."""
        return bytes(self._arena)

    def take_payload(self):
        """Transfer the arena to the result path without making a second copy.

        The worker no longer needs its local hash index once the range is
        complete. Detaching the bytearray releases that index before the
        multiprocessing result queue serializes the payload.
        """
        payload = self._arena
        self._arena = bytearray()
        self._slots = array("Q", bytes(16 * 8))
        self._mask = 15
        self._count = 0
        return payload


def _iter_offset_rule_payload(payload):
    """Decode the compact worker payload one rule at a time."""
    view = memoryview(payload)
    offset = 0
    header = _OffsetRuleBuffer._HEADER
    size = header.size
    total = len(view)
    while offset < total:
        if offset + size > total:
            raise ValueError("Truncated Stage-0 worker result header")
        _fingerprint, length = header.unpack_from(view, offset)
        offset += size
        end = offset + length
        if end > total:
            raise ValueError("Truncated Stage-0 worker result record")
        yield codecs.decode(view[offset:end], "utf-8")
        offset = end


def _process_range_p0(word_range):
    """Process a range and return compact offset records, not a set of strings."""
    start, stop = word_range
    if _P0_WORD_BUFFER is None or _P0_WORKER_CONFIG is None:
        raise RuntimeError("Stage-0 worker was not initialized")
    (max_depth, min_len, max_amb, max_pre, max_suf, word_encoding) = _P0_WORKER_CONFIG
    base_set = worker_state.p0_worker_base_set
    found = _OffsetRuleBuffer()
    processed_stop = start
    prefilter_flags = _P0_PREFILTER_FLAGS
    for index in range(start, stop):
        if _kb.poll():
            break
        # GPU prefilter is only a conservative candidate sieve. A clear bit
        # proves no Stage-0 candidate can match; set bits still go through the
        # unchanged CPU rule extraction and exact chain validation.
        if prefilter_flags is not None:
            if not (prefilter_flags[index >> 5] & (1 << (index & 31))):
                processed_stop = index + 1
                continue
        word = _P0_WORD_BUFFER[index]
        # Candidate chains are yielded lazily. No per-word or per-range
        # Python set[str] is constructed; the compact index handles exact dedupe.
        for rule in _process_one_word_p0(
            word, base_set, max_depth, min_len, max_amb, max_pre, max_suf,
            word_encoding=word_encoding,
        ):
            found.add(rule)
        processed_stop = index + 1
    return start, processed_stop, found.take_payload()


def _iter_word_ranges(n_words, chunk_size):
    """Yield lightweight index-only tasks without materializing task lists."""
    for start in range(0, n_words, chunk_size):
        yield start, min(start + chunk_size, n_words)


class _UnorderedResultFeed:
    """Event-driven completion feed for Stage-0's unbounded (no-cap) path.

    ``Pool.apply_async``'s callback runs in the pool's own result-handler
    thread the instant a worker's payload is unpickled, so blocking on this
    queue wakes the parent immediately -- no polling interval, no idle gap
    between a worker finishing a range and the parent handing it the next
    one. Only the compact ``(start, stop, packed_bytes)`` payload crosses the
    queue; no per-word Python copies are introduced here.
    """

    __slots__ = ("_queue", "_outstanding")

    def __init__(self):
        self._queue = queue.SimpleQueue()
        self._outstanding = 0

    def submit(self, pool, task):
        self._outstanding += 1

        def _on_done(payload, _task=task):
            self._queue.put((_task, payload, None))

        def _on_error(exc, _task=task):
            self._queue.put((_task, None, exc))

        pool.apply_async(_process_range_p0, (task,), callback=_on_done, error_callback=_on_error)

    def __bool__(self):
        return self._outstanding > 0

    def next_ready(self):
        task, payload, exc = self._queue.get()
        self._outstanding -= 1
        if exc is not None:
            raise exc
        return task, payload

def _generate_toggle_chain_seeds(max_depth):
    leet_ops = ['sa@','se3','so0','si1','sl1','ss5','ss$','st7','sa4','si!']
    double_leet = [('se3','si1'),('se3','sl1'),('sa@','so0'),('ss5','so0'),
                   ('si1','so0'),('se3','so0'),('ss$','se3'),('sa4','sl1')]
    seeds = set()
    def _add(ops):
        if not ops or len(ops)>max_depth: return
        chain = ' '.join(ops)
        if HashcatRuleValidator.validate_rule_for_gpu(chain): seeds.add(chain)
    for n in range(min(10,max_depth)):
        togg = [f'T{i}' for i in range(n+1)]
        _add(togg)
        for l in leet_ops:
            _add(togg+[l])
            if n>=1: _add([l]+togg)
        for l1,l2 in double_leet:
            _add(togg+[l1,l2]); _add([l1]+togg+[l2])
    for n in range(1,min(5,max_depth)):
        togg = [f'T{i*2}' for i in range(n+1)]
        for l in leet_ops: _add(togg+[l]); _add([l]+togg)
        for l1,l2 in double_leet: _add(togg+[l1,l2])
    for n in range(1,min(5,max_depth)):
        togg = [f'T{i*2+1}' for i in range(n+1)]
        for l in leet_ops: _add(togg+[l]); _add([l]+togg)
        for l1,l2 in double_leet: _add(togg+[l1,l2])
    for l in leet_ops: _add(['T0',l]); _add([l,'T0'])
    return sorted(seeds)

def _extract_token_strip_rules_gpu_native(
    target_words, membership, device, *, max_depth, min_stem_len,
    max_prefix_len, max_suffix_len, max_leet_ambiguity, gpu_batch_size,
    workers, chunk_size, max_rules, return_set, on_rule,
    profile_path=None, local_size=32,
):
    """Consume unique GPU-verified Stage-0 rules without starting Python workers."""
    from .stage0_gpu_native import run_stage0_gpu_native

    n_words = len(target_words)
    stream_results = on_rule is not None and max_rules == 0
    found = None if stream_results else set()
    unique_count = 0
    words_done = 0
    progress_batches = 0
    started = time.time()
    ncols = shutil.get_terminal_size((80, 24)).columns

    record_profile = None
    if profile_path:
        record_profile = {
            "gpu_records_seen": 0, "cpu_records_received": 0, "gpu_records_semantically_valid": 0,
            "gpu_records_unique_accepted": 0, "gpu_records_duplicate": 0,
            "gpu_records_mode_rejected": 0, "gpu_records_hashcat_rejected": 0,
            "gpu_records_apply_mismatch": 0, "gpu_records_decode_or_lookup_error": 0,
            "gpu_record_decode_ms": 0.0, "gpu_record_target_lookup_ms": 0.0,
            "gpu_record_hashcat_validation_ms": 0.0, "gpu_record_apply_chain_ms": 0.0,
            "gpu_record_dedup_ms": 0.0, "cpu_fallback_rules_generated": 0,
            "cpu_fallback_rules_unique_accepted": 0,
        }

    def _accept(rule):
        nonlocal unique_count
        if stream_results:
            accepted = on_rule(rule)
            if accepted is not False:
                unique_count += 1
                return True
            return False
        before = len(found)
        found.add(rule)
        if len(found) != before:
            unique_count += 1
            return True
        return False

    def _handle_record(target_index, target_mode, stem_view, chain_view):
        # Records are already BASE-membership hits, byte-exactly replayed against
        # their (possibly trimmed) TARGET and globally deduplicated on-device.
        # CPU retains a final reference-interpreter parity check. Per-record
        # timers are enabled only in explicit profile mode.
        if record_profile is None:
            try:
                stem = codecs.decode(stem_view, "latin-1")
                chain = codecs.decode(chain_view, "latin-1")
                target = target_words[target_index]
                # Delete-edge generation intentionally searches a trimmed TARGET;
                # the leading '[' / trailing ']' operator is retained in the rule.
                if target_mode == 1:
                    target = target[1:]
                elif target_mode == 2:
                    target = target[:-1]
                elif target_mode != 0:
                    return
                if not HashcatRuleValidator.validate_rule_for_gpu(chain):
                    return
                if py_apply_chain(chain, stem) != target:
                    return
                _accept(chain)
            except (UnicodeError, IndexError, ValueError, TypeError):
                return
            return

        record_profile["gpu_records_seen"] += 1
        try:
            phase_started = time.perf_counter()
            stem = codecs.decode(stem_view, "latin-1")
            chain = codecs.decode(chain_view, "latin-1")
            record_profile["gpu_record_decode_ms"] += (time.perf_counter() - phase_started) * 1000.0

            phase_started = time.perf_counter()
            target = target_words[target_index]
            if target_mode == 1:
                target = target[1:]
            elif target_mode == 2:
                target = target[:-1]
            elif target_mode != 0:
                record_profile["gpu_records_mode_rejected"] += 1
                return
            record_profile["gpu_record_target_lookup_ms"] += (time.perf_counter() - phase_started) * 1000.0

            phase_started = time.perf_counter()
            valid_rule = HashcatRuleValidator.validate_rule_for_gpu(chain)
            record_profile["gpu_record_hashcat_validation_ms"] += (time.perf_counter() - phase_started) * 1000.0
            if not valid_rule:
                record_profile["gpu_records_hashcat_rejected"] += 1
                return

            phase_started = time.perf_counter()
            transformed = py_apply_chain(chain, stem)
            record_profile["gpu_record_apply_chain_ms"] += (time.perf_counter() - phase_started) * 1000.0
            if transformed != target:
                record_profile["gpu_records_apply_mismatch"] += 1
                return

            record_profile["gpu_records_semantically_valid"] += 1
            phase_started = time.perf_counter()
            accepted = _accept(chain)
            record_profile["gpu_record_dedup_ms"] += (time.perf_counter() - phase_started) * 1000.0
            if accepted:
                record_profile["gpu_records_unique_accepted"] += 1
            else:
                record_profile["gpu_records_duplicate"] += 1
        except (UnicodeError, IndexError, ValueError, TypeError):
            record_profile["gpu_records_decode_or_lookup_error"] += 1
            return

    def _handle_fallback(_target_index, word):
        # The kernel deliberately diverts non-ASCII and >64-byte words here:
        # Python/Unicode remains the exact reference for those rare entries.
        for rule in _process_one_word_p0(
            word, membership, max_depth, min_stem_len, max_leet_ambiguity,
            max_prefix_len, max_suffix_len, word_encoding="latin-1",
        ):
            if record_profile is not None:
                record_profile["cpu_fallback_rules_generated"] += 1
            accepted = _accept(rule)
            if accepted and record_profile is not None:
                record_profile["cpu_fallback_rules_unique_accepted"] += 1

    batch_size = max(1, min(65536, int(gpu_batch_size or 32768)))
    # The legacy capped mode consumes deterministic 512-word prefixes. Keep
    # that contract by committing one 512-word GPU batch at a time.
    if max_rules > 0:
        batch_size = resolve_token_strip_chunk_size(chunk_size, workers)

    log_info(
        f"[S0]    GPU native: full Token-Strip generation on-device  "
        f"batch={batch_size:,}  local-size={getattr(device, 'local_size', local_size)}  "
        f"CPU-workers=0  output=bounded  profile={'on' if profile_path else 'off'}"
    )
    with tqdm(
        total=n_words, desc=green("  STAGE 0 "), unit="word", ncols=ncols,
        bar_format=STANDARD_PROGRESS_BAR_FORMAT, mininterval=0.5,
    ) as pbar:
        def _progress(completed, output_bytes):
            nonlocal words_done, progress_batches
            progress_batches += 1
            words_done += int(completed)
            elapsed = max(1e-9, time.time() - started)
            current_count = unique_count if stream_results else len(found)
            pbar.set_postfix({
                "rules": cyan(str(current_count)),
                "spd": green(_fmt_speed(words_done / elapsed, "words")),
                "gpu-out": f"{int(output_bytes) / (1024 * 1024):.1f}MiB",
            }, refresh=False)
            pbar.update(int(completed))
            # Bound progress overhead and avoid clearing the LRU cache on
            # every GPU batch. This cache is not used by the native candidate
            # path; periodic eviction keeps its footprint bounded.
            if progress_batches % 16 == 0:
                _py_apply_single_rule.cache_clear()

        run_stage0_gpu_native(
            target_words, membership,
            min_stem_len=min_stem_len,
            max_prefix=max_prefix_len,
            max_suffix=max_suffix_len,
            max_ambiguous=max_leet_ambiguity,
            max_depth=max_depth,
            batch_size=batch_size,
            fallback_word_handler=_handle_fallback,
            record_handler=_handle_record,
            progress_handler=_progress,
            device=device,
            should_stop=lambda: max_rules > 0 and len(found) >= max_rules,
            profile_path=profile_path,
            host_profile=record_profile,
        )

    _py_apply_single_rule.cache_clear()
    if stream_results:
        return unique_count
    if max_rules > 0 and len(found) > max_rules:
        found = set(sorted(found)[:max_rules])
    if on_rule is not None:
        for rule in sorted(found):
            on_rule(rule)
        return len(found)
    return found if return_set else sorted(found)


def extract_token_strip_rules(target_words, base_set, max_depth=0, min_stem_len=4,
                              max_prefix_len=4, max_suffix_len=4, max_leet_ambiguity=3,
                              workers=0, chunk_size=0, bloom_mb=0, start_method=None,
                              max_rules=DEFAULT_TOKEN_STRIP_MAX_RULES, return_set=False,
                              on_rule=None, backend="gpu", gpu_device_spec=None,
                              gpu_batch_size=32768, profile_path=None,
                              local_size=32):
    """Extract Stage-0 rules using shared-memory inputs and CPU/GPU backends.

    The CPU backend uses bounded multiprocessing ranges. The GPU backend uses
    OpenCL to generate complete rule candidates in bounded batches; CPU code
    validates and deduplicates only emitted positive records. Both paths reuse
    the loader's packed Latin-1 TARGET corpus and compact BASE membership
    index. Hashcat 8.1 A-string insertions remain exclusive to Stage S.
    """
    if max_depth <= 0:
        max_depth = MAX_HASHCAT_CHAIN
    n_words = len(target_words)
    max_rules = max(0, int(max_rules))
    backend = str(backend or "gpu").strip().lower()
    if backend not in {"cpu", "auto", "gpu"}:
        raise ValueError("Stage-0 backend must be one of: cpu, auto, gpu")
    if n_words == 0:
        return 0 if on_rule is not None else (set() if return_set else [])
    if start_method is None:
        start_method = "fork" if hasattr(os, "fork") else "spawn"

    # GPU-native candidate generation requires the exact compact BASE index.
    # It intentionally does not build per-worker Python sets or Bloom-only
    # membership structures. The loader's existing shared index is reused.
    effective_bloom_mb = 0 if backend != "cpu" else bloom_mb
    if backend != "cpu" and bloom_mb != 0:
        log_warn("[S0] GPU-native requires exact BASE membership; ignoring the Stage-0 Bloom setting for this run")
    existing_shared = getattr(base_set, "membership_index", None) if effective_bloom_mb == 0 else None
    membership_from_base = existing_shared is not None
    membership_owned = False
    membership = None

    if (backend == "cpu" and effective_bloom_mb == 0 and start_method == "fork"
            and isinstance(base_set, (set, frozenset))):
        membership = base_set
        mode_str = f"Python exact set ({len(membership):,} words)"
    else:
        membership = existing_shared
        if membership is None and isinstance(base_set, FlatHashSet64) and effective_bloom_mb == 0:
            membership = base_set
        if membership is None:
            membership, mode_str = _build_membership(base_set, bloom_mb=effective_bloom_mb)
            membership_owned = True
        elif isinstance(membership, FlatHashSet64):
            mode_str = (
                f"shared exact hash table ({len(membership):,} words, "
                f"{membership.size_bytes / 1024 / 1024:.1f} MiB; no Python set expansion)"
            )
        elif isinstance(membership, BloomFilter):
            mode_str = f"shared Bloom filter ({membership.size_bytes / 1024 / 1024:.1f} MiB)"
        else:
            mode_str = f"Python exact set ({len(membership):,} words)"
    log_info(f"[S0]    Membership : {mode_str}")

    if backend != "cpu":
        gpu = None
        try:
            from .stage0_gpu_native import Stage0GPUNative
            gpu_spec = gpu_device_spec
            if gpu_spec == "all":
                gpu_spec = None
            elif isinstance(gpu_spec, str) and "," in gpu_spec:
                gpu_spec = gpu_spec.split(",", 1)[0].strip()
            gpu = Stage0GPUNative(
                gpu_spec, profiling=bool(profile_path), local_size=local_size,
            )
            # Force device compilation and BASE upload before any caller
            # callback is invoked. `auto` may safely fall back only here.
            gpu._ensure_base(membership)
            gpu._wordlist_parts(target_words)
        except Exception as exc:
            if gpu is not None:
                gpu.close()
            if backend == "gpu":
                if (membership_owned or membership_from_base) and hasattr(membership, "close"):
                    membership.close(unlink=True)
                    if membership_from_base:
                        base_set.membership_index = None
                raise RuntimeError(f"Stage-0 GPU-native backend could not initialize: {exc}") from exc
            log_warn(f"[S0] GPU-native unavailable; falling back to CPU: {exc}")
        else:
            worker_state.p0_worker_base_set = set()
            try:
                return _extract_token_strip_rules_gpu_native(
                    target_words, membership, gpu,
                    max_depth=max_depth,
                    min_stem_len=min_stem_len,
                    max_prefix_len=max_prefix_len,
                    max_suffix_len=max_suffix_len,
                    max_leet_ambiguity=max_leet_ambiguity,
                    gpu_batch_size=gpu_batch_size,
                    workers=workers,
                    chunk_size=chunk_size,
                    max_rules=max_rules,
                    return_set=return_set,
                    on_rule=on_rule,
                    profile_path=profile_path,
                    local_size=local_size,
                )
            finally:
                gpu.close()
                _py_apply_single_rule.cache_clear()
                if (membership_owned or membership_from_base) and hasattr(membership, "close"):
                    membership.close(unlink=True)
                    if membership_from_base:
                        base_set.membership_index = None
                worker_state.p0_worker_base_set = set()

    # CPU reference backend: multiprocessing uses only shared descriptors and
    # one bounded 512-word task per active worker.
    n_workers = min(resolve_token_strip_workers(workers), max(1, n_words))
    chunk_size = resolve_token_strip_chunk_size(chunk_size, n_workers)
    prefilter_shm = None
    prefilter_view = None
    prefilter_name = None

    worker_state.p0_worker_base_set = membership
    # Unlimited Stage 0 streams into the caller's final collections. This avoids
    # keeping a second, complete Python set alive while the extractor partitions
    # the rules into single rules and chains.
    stream_results = on_rule is not None and max_rules == 0
    found = None if stream_results else set()
    unique_count = 0
    ctx = mp.get_context(start_method)
    n_tasks = (n_words + chunk_size - 1) // chunk_size
    log_info(
        f"[S0]    Workers: {bold(str(n_workers))}  |  "
        f"ranges: {bold(f'{n_tasks:,}')} × up to {chunk_size:,} words/worker"
    )
    ncols = shutil.get_terminal_size((80, 24)).columns

    packed_words_owner = None
    word_encoding = "utf-8"
    if hasattr(target_words, "shared_descriptor"):
        data_name, offsets_name, word_count, byte_length = target_words.shared_descriptor()
        word_encoding = getattr(target_words, "word_encoding", "utf-8")
    else:
        packed_words_owner = PackedWordBuffer(target_words)
        data_name = packed_words_owner.data_name
        offsets_name = packed_words_owner.offsets_name
        word_count = packed_words_owner.word_count
        byte_length = packed_words_owner.byte_length

    if isinstance(membership, FlatHashSet64):
        membership_spec = ("flat64", *membership.descriptor())
    elif isinstance(membership, BloomFilter):
        membership_spec = membership.descriptor()
    else:
        # Compatibility only; the normal shared loader/CLI never takes this path.
        membership_spec = membership

    try:
        initargs = (
            membership_spec,
            data_name,
            offsets_name,
            word_count,
            byte_length,
            word_encoding,
            max_depth,
            min_stem_len,
            max_leet_ambiguity,
            max_prefix_len,
            max_suffix_len,
            prefilter_name,
            n_words if prefilter_name else 0,
        )
        with ctx.Pool(
            processes=n_workers,
            initializer=_worker_init_p0,
            initargs=initargs,
        ) as pool:
            with tqdm(
                total=n_words,
                desc=green("  STAGE 0 "),
                unit="word",
                ncols=ncols,
                bar_format=STANDARD_PROGRESS_BAR_FORMAT,
            ) as pbar:
                t0 = time.time()
                words_done = 0
                quit_draining = False
                task_iter = iter(_iter_word_ranges(n_words, chunk_size))
                # Keep at most one submitted range per worker. Pool.imap* eagerly
                # feeds its task handler and can retain completed packed payloads
                # while the parent is decoding/deduplicating. apply_async with a
                # bounded pending window provides explicit backpressure without
                # reducing the number of active CPU workers.
                #
                # Unordered mode (the default, uncapped path) is the one that
                # must keep every worker saturated, so it is driven off the
                # Pool's own completion callback via _UnorderedResultFeed
                # instead of a polling loop: the parent wakes the instant a
                # result lands and can resubmit immediately, with no idle gap
                # between a worker finishing a chunk and picking up the next
                # one. Ordered mode (``max_rules > 0``) must still drain
                # ranges in strict submission order for a reproducible
                # early-stop prefix, so it keeps the simple FIFO
                # ``AsyncResult.get()`` blocking wait -- that path already has
                # no polling interval, only head-of-line ordering.
                ordered = max_rules > 0
                pending = [] if ordered else _UnorderedResultFeed()

                def _submit_one():
                    try:
                        task = next(task_iter)
                    except StopIteration:
                        return False
                    if ordered:
                        pending.append((task, pool.apply_async(_process_range_p0, (task,))))
                    else:
                        pending.submit(pool, task)
                    return True

                for _ in range(max(1, n_workers)):
                    if not _submit_one():
                        break

                while pending:
                    if ordered:
                        task, result = pending.pop(0)
                        payload = result.get()
                    else:
                        task, payload = pending.next_ready()
                    start, stop = task
                    payload_start, processed_stop, packed_records = payload
                    if payload_start != start or processed_stop < start or processed_stop > stop:
                        raise ValueError("Stage-0 worker returned an invalid processed range")
                    # Payloads contain only packed rule bytes and offsets. Decode
                    # one record at a time; don't inflate an entire worker chunk
                    # into another large Python set in the parent process.
                    for rule in _iter_offset_rule_payload(packed_records):
                        if stream_results:
                            is_new = on_rule(rule)
                            if is_new is not False:
                                unique_count += 1
                        else:
                            before = len(found)
                            found.add(rule)
                            if len(found) != before:
                                unique_count += 1
                    completed_words = processed_stop - start
                    words_done += completed_words
                    elapsed = time.time() - t0
                    speed = _fmt_speed(words_done / elapsed if elapsed > 0 else 0, "words")
                    count_for_progress = unique_count if stream_results else len(found)
                    pbar.set_postfix(
                        {"rules": cyan(str(count_for_progress)), "spd": green(speed)},
                        refresh=False,
                    )
                    pbar.update(completed_words)
                    if max_rules > 0 and len(found) >= max_rules:
                        # Keep a deterministic prefix and stop scheduling more
                        # work. A-string candidates are generated only in Stage S.
                        found = set(sorted(found)[:max_rules])
                        pool.terminate()
                        log_info(f"[S0]    Token-Strip reached its {max_rules:,}-rule budget")
                        pending.clear()
                        break
                    if _kb.poll() and not quit_draining:
                        # Stop submitting work, but drain at most the one task
                        # already assigned to each worker. No unbounded result
                        # queue is allowed to accumulate behind the parent.
                        log_warn("[S0] Early exit — collecting active worker chunks")
                        quit_draining = True
                    if not quit_draining:
                        _submit_one()
    finally:
        if prefilter_view is not None:
            try:
                prefilter_view.release()
            except Exception:
                pass
        if prefilter_shm is not None:
            try:
                prefilter_shm.close()
            finally:
                try:
                    prefilter_shm.unlink()
                except FileNotFoundError:
                    pass
        if packed_words_owner is not None:
            packed_words_owner.close()
        if (membership_owned or membership_from_base) and hasattr(membership, "close"):
            membership.close(unlink=True)
            if membership_from_base:
                # Stage 0 is the only consumer of the base exact-membership
                # table.  Release it now instead of keeping hundreds of MiB
                # resident through GPU stages 1-3.
                base_set.membership_index = None
        worker_state.p0_worker_base_set = set()

    if stream_results:
        return unique_count
    if max_rules > 0 and len(found) > max_rules:
        found = set(sorted(found)[:max_rules])
    if on_rule is not None:
        for rule in sorted(found):
            on_rule(rule)
        return len(found)
    return found if return_set else sorted(found)

def _log_token_strip_stats(n_words, rules, inject_sbd):
    depth = defaultdict(int); mode = defaultdict(int)
    rule_count = 0
    for r in rules:
        rule_count += 1
        toks = split_rule_chain(r)
        depth[len(toks)] += 1
        first = toks[0] if toks else ''
        if first == 'r': mode['reverse']+=1
        elif first == 'd': mode['dup']+=1
        elif first == 'f': mode['fold']+=1
        elif first in ('[',']'): mode['del-edge']+=1
        elif first.startswith('T') and len(first)==2: mode['toggle']+=1
        elif first.startswith('i') and len(first)==3: mode['insert']+=1
        elif all(c.isdigit() or c in ('^','$',' ') for c in r) and any(c.isdigit() for c in r): mode['digit-bnd']+=1
        else: mode['letter']+=1
    if rule_count == 0:
        log_info(f"[S0]    {yellow('0')} rules extracted ({n_words:,} words)")
        return
    depth_sum = '  '.join(f"d{d}:{depth[d]:,}" for d in sorted(depth))
    inj = green('→ STAGE S sbd → STAGE 2') if inject_sbd else dim('STAGE S inactive')
    mod_str = '  '.join(f"{k}:{v}" for k,v in sorted(mode.items()) if v)
    log_info(f"[S0]    {bold(green(str(rule_count)))} rules extracted  ({depth_sum})  {inj}")
    if mod_str: log_info(f"[S0]    Mode breakdown : {dim(mod_str)}")
