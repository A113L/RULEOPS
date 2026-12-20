"""GPU prefilter for Stage 0 Token-Strip.

The OpenCL kernel is deliberately a *superset* filter: it marks a TARGET when
any possible Stage-0 base stem may be present in BASE. The existing Python
implementation remains the authority for rule construction and exact
validation. Consequently GPU false positives only cost CPU time; false
negatives are not permitted.

The prefilter consumes the loader's packed Latin-1 SharedWordList and its
compact FlatHashSet64/BloomFilter membership structure. It uploads only the
membership index plus bounded TARGET batches, and returns a compact uint32
bitmap (one bit per TARGET).
"""
from __future__ import annotations

import numpy as np

from .tokenstrip_hashset import FlatHashSet64


_STAGE0_PREFILTER_KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable

#define MAX_WORD_LEN 256
#define HASH63_MASK 0x7FFFFFFFFFFFFFFFUL

inline uchar lower_latin1(uchar c) {
    if (c >= (uchar)'A' && c <= (uchar)'Z') return (uchar)(c + 32);
    if ((c >= 0xC0 && c <= 0xD6) || (c >= 0xD8 && c <= 0xDE)) return (uchar)(c + 32);
    return c;
}

inline int is_alpha_latin1(uchar c) {
    return (c >= (uchar)'A' && c <= (uchar)'Z') ||
           (c >= (uchar)'a' && c <= (uchar)'z') ||
           c == 0xAA || c == 0xB5 || c == 0xBA ||
           (c >= 0xC0 && c <= 0xD6) ||
           (c >= 0xD8 && c <= 0xF6) ||
           (c >= 0xF8);
}

inline int is_leet(uchar c) {
    return c == '@' || c == '3' || c == '0' || c == '1' || c == '5' ||
           c == '$' || c == '7' || c == '4' || c == '!';
}

inline uchar decode_fixed_leet(uchar c) {
    if (c == '@' || c == '4') return 'a';
    if (c == '3') return 'e';
    if (c == '0') return 'o';
    if (c == '5' || c == '$') return 's';
    if (c == '7') return 't';
    if (c == '!') return 'i';
    return lower_latin1(c);
}

inline int boundary_char(uchar c) {
    return (c >= '0' && c <= '9') || c == '!' || c == '@' || c == '#' ||
           c == '$' || c == '%' || c == '^' || c == '&' || c == '*' ||
           c == '?' || c == '.' || c == '-' || c == '_' || c == '+' ||
           c == '(' || c == ')';
}

inline int alpha_boundary_char(uchar c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           c == '!' || c == '@' || c == '#' || c == '$' || c == '%' ||
           c == '^' || c == '&' || c == '*' || c == '?' || c == '.' ||
           c == '-' || c == '_' || c == '+' || c == '(' || c == ')';
}

inline int digit_char(uchar c) {
    return (c >= '0' && c <= '9') || c == 0xB2 || c == 0xB3 || c == 0xB9;
}

inline ulong fnv63_step(ulong h, uchar c) {
    h ^= (ulong)c;
    h *= 1099511628211UL;
    return h & HASH63_MASK;
}

inline ulong fnv64_step(ulong h, uchar c) {
    h ^= (ulong)c;
    h *= 1099511628211UL;
    return h;
}

inline int membership_contains(
    ulong h63, ulong h64,
    __global const ulong *exact_table, uint exact_mask,
    __global const uchar *bloom_bits, ulong bloom_mask, uint bloom_k,
    uint membership_mode
) {
    if (membership_mode == 0) {
        ulong wanted = h63 + 1UL;
        uint slot = (uint)(h63 & (ulong)exact_mask);
        for (uint probe = 0; probe <= exact_mask; ++probe) {
            ulong value = exact_table[slot];
            if (value == 0UL) return 0;
            if (value == wanted) return 1;
            slot = (slot + 1U) & exact_mask;
        }
        return 0;
    }

    ulong h2 = h64 ^ (h64 >> 30);
    h2 *= 0xbf58476d1ce4e5b9UL;
    h2 ^= h2 >> 27;
    h2 *= 0x94d049bb133111ebUL;
    h2 ^= h2 >> 31;
    if (h2 == 0UL) h2 = 0x9e3779b97f4a7c15UL;
    for (uint i = 0; i < bloom_k; ++i) {
        ulong bit = (h64 + (ulong)i * h2) & bloom_mask;
        if (!(bloom_bits[bit >> 3] & (uchar)(1U << (uint)(bit & 7UL)))) return 0;
    }
    return 1;
}

/* Returns 1 for a Bloom/exact hit, 0 for a miss, and 2 when the candidate
   exceeds the kernel's bounded ambiguity workspace. Return 2 is deliberately
   treated as a possible hit so the CPU remains authoritative. */
inline int decoded_candidate_contains(
    __global const uchar *bytes, int start, int end, int reverse_order,
    uint min_ambiguous, uint max_ambiguous,
    __global const ulong *exact_table, uint exact_mask,
    __global const uchar *bloom_bits, ulong bloom_mask, uint bloom_k,
    uint membership_mode
) {
    int length = end - start;
    if (length <= 0) return 0;
    uint ambiguous = 0;
    for (int i = 0; i < length; ++i) {
        int pos = reverse_order ? end - 1 - i : start + i;
        uchar c = bytes[pos];
        if (c == '1') {
            ++ambiguous;
        } else if (!is_alpha_latin1(c) && !is_leet(c)) {
            return 0;
        }
        /* BloomFilter hashes Python strings after UTF-8 encoding. A Latin-1
           byte >= 0x80 has a multi-byte UTF-8 representation, so conservatively
           keep it for CPU verification instead of risking a false negative. */
        if (membership_mode == 1U && c >= 0x80) return 2;
    }
    if (ambiguous > max_ambiguous) return 0;
    if (ambiguous > 10U) return 2;

    uint combinations = 1U << ambiguous;
    for (uint combination = 0; combination < combinations; ++combination) {
        ulong h63 = 1469598103934665603UL;
        ulong h64 = 14695981039346656037UL;
        uint ambiguous_index = 0;
        for (int i = 0; i < length; ++i) {
            int pos = reverse_order ? end - 1 - i : start + i;
            uchar c = bytes[pos];
            if (c == '1') {
                c = (combination & (1U << ambiguous_index)) ? (uchar)'l' : (uchar)'i';
                ++ambiguous_index;
            } else {
                c = decode_fixed_leet(c);
            }
            h63 = fnv63_step(h63, c);
            h64 = fnv64_step(h64, c);
        }
        if (membership_contains(h63, h64, exact_table, exact_mask,
                                bloom_bits, bloom_mask, bloom_k, membership_mode)) return 1;
    }
    return 0;
}

inline int raw_candidate_contains(
    __global const uchar *bytes, int start, int end, int skip_a, int skip_b,
    __global const ulong *exact_table, uint exact_mask,
    __global const uchar *bloom_bits, ulong bloom_mask, uint bloom_k,
    uint membership_mode
) {
    ulong h63 = 1469598103934665603UL;
    ulong h64 = 14695981039346656037UL;
    int length = 0;
    for (int p = start; p < end; ++p) {
        if (p == skip_a || p == skip_b) continue;
        if (membership_mode == 1U && bytes[p] >= 0x80) return 1;
        h63 = fnv63_step(h63, bytes[p]);
        h64 = fnv64_step(h64, bytes[p]);
        ++length;
    }
    if (length <= 0) return 0;
    return membership_contains(h63, h64, exact_table, exact_mask,
                               bloom_bits, bloom_mask, bloom_k, membership_mode);
}

inline int boundary_scan_candidate(
    __global const uchar *bytes, int start, int end, uint max_pre, uint max_suf,
    uint min_len, uint reverse_allowed,
    __global const ulong *exact_table, uint exact_mask,
    __global const uchar *bloom_bits, ulong bloom_mask, uint bloom_k,
    uint membership_mode, uint max_ambiguous
) {
    int length = end - start;
    for (uint pre = 0; pre <= max_pre && (int)pre < length; ++pre) {
        if (pre > 0 && !boundary_char(bytes[start + (int)pre - 1])) break;
        for (uint suf = 0; suf <= max_suf && (int)(pre + suf) < length; ++suf) {
            if (suf > 0 && !boundary_char(bytes[end - (int)suf])) break;
            int middle_start = start + (int)pre;
            int middle_end = end - (int)suf;
            if ((uint)(middle_end - middle_start) < min_len) continue;
            int hit = decoded_candidate_contains(
                bytes, middle_start, middle_end, 0, 0, max_ambiguous,
                exact_table, exact_mask, bloom_bits, bloom_mask, bloom_k, membership_mode
            );
            if (hit) return 1;
            if (reverse_allowed) {
                hit = decoded_candidate_contains(
                    bytes, middle_start, middle_end, 1, 0, max_ambiguous,
                    exact_table, exact_mask, bloom_bits, bloom_mask, bloom_k, membership_mode
                );
                if (hit) return 1;
            }
        }
    }
    return 0;
}

inline int digit_boundary_scan_candidate(
    __global const uchar *bytes, int start, int end, uint max_pre, uint max_suf,
    uint min_len,
    __global const ulong *exact_table, uint exact_mask,
    __global const uchar *bloom_bits, ulong bloom_mask, uint bloom_k,
    uint membership_mode
) {
    int length = end - start;
    for (uint pre = 0; pre <= max_pre && (int)pre < length; ++pre) {
        if (pre > 0 && !alpha_boundary_char(bytes[start + (int)pre - 1])) break;
        for (uint suf = 0; suf <= max_suf && (int)(pre + suf) < length; ++suf) {
            if (suf > 0 && !alpha_boundary_char(bytes[end - (int)suf])) break;
            int a = start + (int)pre;
            int b = end - (int)suf;
            if ((uint)(b - a) < min_len) continue;
            int all_digits = 1;
            for (int p = a; p < b; ++p) if (!digit_char(bytes[p])) { all_digits = 0; break; }
            if (all_digits && raw_candidate_contains(bytes, a, b, -1, -1,
                    exact_table, exact_mask, bloom_bits, bloom_mask, bloom_k, membership_mode)) return 1;
        }
    }
    return 0;
}

__kernel void stage0_prefilter(
    __global const uchar *word_bytes,
    __global const uint *word_offsets,
    uint batch_count,
    uint global_start,
    uint total_words,
    uint min_stem_len,
    uint max_prefix,
    uint max_suffix,
    uint max_ambiguous,
    uint max_depth,
    __global const ulong *exact_table,
    uint exact_mask,
    __global const uchar *bloom_bits,
    ulong bloom_mask,
    uint bloom_k,
    uint membership_mode,
    volatile __global uint *hit_bits
) {
    uint tid = get_global_id(0);
    if (tid >= batch_count) return;
    int start = (int)word_offsets[tid];
    int end = (int)word_offsets[tid + 1U];
    int length = end - start;
    if (length <= 0 || length > MAX_WORD_LEN) return;

    int found = boundary_scan_candidate(
        word_bytes, start, end, max_prefix, max_suffix, min_stem_len,
        max_depth >= 2U, exact_table, exact_mask, bloom_bits, bloom_mask,
        bloom_k, membership_mode, max_ambiguous
    );

    if (!found && max_depth >= 2U && length > 1) {
        found = boundary_scan_candidate(
            word_bytes, start + 1, end, max_prefix, max_suffix, min_stem_len,
            1U, exact_table, exact_mask, bloom_bits, bloom_mask,
            bloom_k, membership_mode, max_ambiguous
        );
        if (!found) {
            found = boundary_scan_candidate(
                word_bytes, start, end - 1, max_prefix, max_suffix, min_stem_len,
                1U, exact_table, exact_mask, bloom_bits, bloom_mask,
                bloom_k, membership_mode, max_ambiguous
            );
        }
    }

    if (!found) {
        found = digit_boundary_scan_candidate(
            word_bytes, start, end, max_prefix, max_suffix, min_stem_len,
            exact_table, exact_mask, bloom_bits, bloom_mask, bloom_k, membership_mode
        );
    }

    /* Duplicate/fold rules use a raw TARGET prefix as BASE stem. */
    if (!found && length >= (int)(2U * min_stem_len)) {
        for (int stem_len = (int)min_stem_len; stem_len <= length / 2; ++stem_len) {
            int duplicate = 1;
            int folded = 1;
            for (int p = 0; p < stem_len; ++p) {
                uchar a = word_bytes[start + p];
                if (a != word_bytes[start + stem_len + p]) duplicate = 0;
                if (a != word_bytes[end - 1 - p]) folded = 0;
            }
            if ((duplicate || folded) && raw_candidate_contains(
                    word_bytes, start, start + stem_len, -1, -1,
                    exact_table, exact_mask, bloom_bits, bloom_mask, bloom_k, membership_mode)) {
                found = 1;
                break;
            }
        }
    }

    /* Insert rules: remove one or two of the first ten positions. */
    if (!found && max_depth >= 2U && length - 1 >= (int)min_stem_len) {
        int limit = min(length, 10);
        for (int a = 0; a < limit && !found; ++a) {
            found = raw_candidate_contains(
                word_bytes, start, end, start + a, -1,
                exact_table, exact_mask, bloom_bits, bloom_mask, bloom_k, membership_mode
            );
        }
        if (!found && max_depth >= 3U && length - 2 >= (int)min_stem_len) {
            for (int a = 0; a < limit && !found; ++a) {
                for (int b = a + 1; b < limit && !found; ++b) {
                    found = raw_candidate_contains(
                        word_bytes, start, end, start + a, start + b,
                        exact_table, exact_mask, bloom_bits, bloom_mask, bloom_k, membership_mode
                    );
                }
            }
        }
    }

    if (found) {
        uint global_id = global_start + tid;
        atomic_or(&hit_bits[global_id >> 5], 1U << (global_id & 31U));
    }
}
"""


class Stage0GPUFilter:
    """One-device OpenCL prefilter with bounded host/device TARGET batches."""

    def __init__(self, device_spec=None):
        import pyopencl as cl
        self._cl = cl
        self.device = self.context = self.queue = self.program = self.kernel = None
        try:
            from .devices import get_device_by_spec
            self.device = get_device_by_spec(device_spec)
            self.context = cl.Context([self.device])
            self.queue = cl.CommandQueue(self.context)
            self.program = cl.Program(self.context, _STAGE0_PREFILTER_KERNEL).build(options=["-cl-std=CL1.2"])
            self.kernel = self.program.stage0_prefilter
        except Exception:
            self.close()
            raise

    def close(self):
        try:
            if self.queue is not None:
                self.queue.finish()
        except Exception:
            pass
        for name in ("kernel", "program", "queue", "context"):
            obj = getattr(self, name, None)
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
                setattr(self, name, None)

    @staticmethod
    def _shared_wordlist_parts(words):
        if not (hasattr(words, "_data_shm") and hasattr(words, "_offsets") and
                getattr(words, "word_encoding", None) == "latin-1"):
            raise TypeError("GPU Stage 0 currently requires the loader's Latin-1 SharedWordList")
        return words._data_shm.buf, words._offsets

    def prefilter(self, target_words, membership, *, min_stem_len=4,
                  max_prefix=4, max_suffix=4, max_ambiguous=3,
                  max_depth=11, batch_size=8192):
        if not isinstance(membership, (FlatHashSet64,)) and not hasattr(membership, "n_bits"):
            raise TypeError("GPU Stage 0 requires FlatHashSet64 or BloomFilter membership")
        if not hasattr(membership, "size_bytes"):
            raise TypeError("Unsupported Stage-0 membership index")

        n_words = len(target_words)
        bit_words = (n_words + 31) // 32
        hit_words = np.zeros(bit_words, dtype=np.uint32)
        if n_words == 0:
            return hit_words

        word_data, word_offsets = self._shared_wordlist_parts(target_words)
        cl = self._cl
        mf = cl.mem_flags
        membership_mode = 0 if isinstance(membership, FlatHashSet64) else 1
        exact_host = None
        bloom_host = None
        if membership_mode == 0:
            exact_host = np.frombuffer(membership.table, dtype=np.uint64)
            exact_mask = int(membership.mask)
            bloom_mask = 0
            bloom_k = 1
            bloom_host = np.zeros(1, dtype=np.uint8)
        else:
            exact_host = np.zeros(1, dtype=np.uint64)
            exact_mask = 0
            bloom_mask = int(membership.mask)
            bloom_k = int(membership.n_hashes)
            bloom_host = np.frombuffer(membership.bits, dtype=np.uint8)

        max_alloc = int(self.device.get_info(cl.device_info.MAX_MEM_ALLOC_SIZE))
        global_mem = int(self.device.get_info(cl.device_info.GLOBAL_MEM_SIZE))
        if exact_host.nbytes > max_alloc or bloom_host.nbytes > max_alloc:
            raise MemoryError("Stage-0 BASE membership index exceeds the device's maximum allocation size")
        estimated = exact_host.nbytes + bloom_host.nbytes + max(4, hit_words.nbytes)
        if estimated > int(global_mem * 0.75):
            raise MemoryError("Stage-0 membership index and result bitmap exceed the conservative VRAM budget")

        exact_buf = bloom_buf = hit_buf = None
        try:
            exact_buf = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=exact_host)
            bloom_buf = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=bloom_host)
            hit_buf = cl.Buffer(self.context, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=hit_words)

            batch_size = max(256, min(65536, int(batch_size)))
            for batch_start in range(0, n_words, batch_size):
                batch_end = min(n_words, batch_start + batch_size)
                byte_start = int(word_offsets[batch_start])
                byte_end = int(word_offsets[batch_end])
                byte_length = byte_end - byte_start
                if byte_length > 0xFFFFFFFF:
                    raise OverflowError("A Stage-0 GPU batch exceeds the 32-bit OpenCL offset range")
                host_bytes = memoryview(word_data)[byte_start:byte_end]
                local_offsets = np.fromiter(
                    (int(word_offsets[i]) - byte_start for i in range(batch_start, batch_end + 1)),
                    dtype=np.uint32, count=batch_end - batch_start + 1,
                )
                words_buf = offsets_buf = None
                try:
                    # Buffer creation copies only this bounded batch to device memory.
                    words_buf = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=host_bytes)
                    offsets_buf = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=local_offsets)
                    self.kernel.set_args(
                        words_buf, offsets_buf,
                        np.uint32(batch_end - batch_start), np.uint32(batch_start), np.uint32(n_words),
                        np.uint32(max(0, int(min_stem_len))),
                        np.uint32(max(0, int(max_prefix))),
                        np.uint32(max(0, int(max_suffix))),
                        np.uint32(max(0, int(max_ambiguous))),
                        np.uint32(max(0, int(max_depth))),
                        exact_buf, np.uint32(exact_mask), bloom_buf, np.uint64(bloom_mask),
                        np.uint32(bloom_k), np.uint32(membership_mode), hit_buf,
                    )
                    event = cl.enqueue_nd_range_kernel(
                        self.queue, self.kernel, (batch_end - batch_start,), None,
                    )
                    event.wait()
                finally:
                    if words_buf is not None:
                        words_buf.release()
                    if offsets_buf is not None:
                        offsets_buf.release()
                    host_bytes.release()

            cl.enqueue_copy(self.queue, hit_words, hit_buf).wait()
        finally:
            for buf in (hit_buf, bloom_buf, exact_buf):
                if buf is not None:
                    try:
                        buf.release()
                    except Exception:
                        pass
        return hit_words


def count_prefilter_hits(hit_words) -> int:
    """Count marked TARGETs without allocating a per-target Python object list."""
    return int(np.unpackbits(np.asarray(hit_words, dtype=np.uint32).view(np.uint8)).sum())
