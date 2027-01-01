"""GPU-native Stage-0 Token-Strip candidate generation.

The OpenCL kernels perform the Stage-0 inverse-transform search, replay each
candidate chain against its TARGET bytes, and globally deduplicate exact rule
bytes in a bounded VRAM arena before emitting compact records. Python performs
reference-interpreter parity checks only for unique device-verified records. A
tiny CPU fallback handles words outside the kernel's ASCII/length domain.
"""
from __future__ import annotations

import json
import os
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .tokenstrip_hashset import FlatHashSet64


_STAGE0_NATIVE_KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable
#ifndef MAX_WORD_LEN
#define MAX_WORD_LEN 64  /* Stage-0 default; standalone Rulestripper compiles with 256. */
#endif
#ifndef STAGE0_ALLOW_NON_ASCII
#define STAGE0_ALLOW_NON_ASCII 0
#endif
#ifndef STAGE0_EXTENDED_RULESTRIPPER
#define STAGE0_EXTENDED_RULESTRIPPER 0
#endif
#define MAX_TOKENS 32
#define MAX_CASE_TOKENS 10
#define MAX_LEET_TOKENS 10
/* A rule token is at most 3 bytes; 32 tokens plus 31 spaces need 127 bytes. */
#define MAX_RULE_BYTES 128
#define MAX_BOUNDARY_TOKENS 16
#define MAX_CASE_VARIANTS 5
#define HASH63_MASK 0x7FFFFFFFFFFFFFFFUL

inline uchar lower_ascii(uchar c) { return (c >= 'A' && c <= 'Z') ? (uchar)(c + 32) : c; }
inline uchar upper_ascii(uchar c) { return (c >= 'a' && c <= 'z') ? (uchar)(c - 32) : c; }
inline int alpha_ascii(uchar c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
inline int digit_ascii(uchar c) { return c >= '0' && c <= '9'; }
inline int leet_ascii(uchar c) {
    return c == '@' || c == '3' || c == '0' || c == '1' || c == '5' ||
           c == '$' || c == '7' || c == '4' || c == '!';
}
inline int boundary_char(uchar c) {
    return digit_ascii(c) || c == '!' || c == '@' || c == '#' || c == '$' ||
           c == '%' || c == '^' || c == '&' || c == '*' || c == '?' ||
           c == '.' || c == '-' || c == '_' || c == '+' || c == '(' || c == ')';
}
inline int alpha_boundary_char(uchar c) {
    return alpha_ascii(c) || c == '!' || c == '@' || c == '#' || c == '$' ||
           c == '%' || c == '^' || c == '&' || c == '*' || c == '?' ||
           c == '.' || c == '-' || c == '_' || c == '+' || c == '(' || c == ')';
}
inline ulong fnv63_word(__private const uchar *word, uint length) {
    ulong h = 1469598103934665603UL;
    for (uint i = 0; i < length; ++i) {
        h ^= (ulong)word[i];
        h = (h * 1099511628211UL) & HASH63_MASK;
    }
    return h;
}
inline int base_contains(__private const uchar *word, uint length,
                         __global const ulong *table, uint mask) {
    if (!length) return 0;
    ulong h = fnv63_word(word, length);
    ulong wanted = h + 1UL;
    uint slot = (uint)(h & (ulong)mask);
    for (uint probe = 0; probe <= mask; ++probe) {
        ulong value = table[slot];
        if (!value) return 0;
        if (value == wanted) return 1;
        slot = (slot + 1U) & mask;
    }
    return 0;
}
inline uint stage0_hash32(__private const uchar *bytes, uint length) {
    uint h = 2166136261U;
    for (uint i = 0; i < length; ++i) {
        h ^= (uint)bytes[i];
        h *= 16777619U;
    }
    /* Final avalanche makes the second fingerprint independent of the FNV-64
       table selector for practical candidate sets. */
    h ^= h >> 16; h *= 0x7feb352dU;
    h ^= h >> 15; h *= 0x846ca68bU;
    h ^= h >> 16;
    return h;
}
inline uint digit36_ascii(uchar c) {
    if (c >= '0' && c <= '9') return (uint)(c - '0');
    if (c >= 'A' && c <= 'Z') return (uint)(c - 'A' + 10);
    return 0xFFFFFFFFU;
}
inline uchar toggle_ascii(uchar c) {
    if (c >= 'a' && c <= 'z') return (uchar)(c - 32);
    if (c >= 'A' && c <= 'Z') return (uchar)(c + 32);
    return c;
}
inline uchar hashcat_shift_case_byte(uchar c) {
    uint mask = 0U;
    switch ((uint)c) {
        case 33: mask=16; break; case 34: mask=5; break; case 35: mask=16; break;
        case 36: mask=16; break; case 37: mask=16; break; case 38: mask=17; break;
        case 39: mask=5; break; case 40: mask=17; break; case 41: mask=25; break;
        case 42: mask=18; break; case 43: mask=22; break; case 44: mask=16; break;
        case 45: mask=114; break; case 46: mask=16; break; case 47: mask=16; break;
        case 48: mask=25; break; case 49: mask=16; break; case 50: mask=114; break;
        case 51: mask=16; break; case 52: mask=16; break; case 53: mask=16; break;
        case 54: mask=104; break; case 55: mask=17; break; case 56: mask=18; break;
        case 57: mask=17; break; case 58: mask=1; break; case 59: mask=1; break;
        case 60: mask=16; break; case 61: mask=22; break; case 62: mask=16; break;
        case 63: mask=16; break; case 64: mask=114; break; case 94: mask=104; break;
        case 95: mask=114; break; case 96: mask=30; break; case 126: mask=30; break;
        default:
            if ((c >= 65 && c <= 93) || (c >= 97 && c <= 125)) mask=32;
            break;
    }
    return (uchar)(c ^ (uchar)mask);
}

/* Exact byte interpreter for the restricted operator vocabulary emitted by
   Stage 0. A candidate is written to the output buffer only when this
   interpreter reproduces the original TARGET bytes. */
inline int stage0_chain_matches(__private const uchar *stem, uint stem_len,
                                __private const uchar *chain, uint chain_len,
                                __global const uchar *expected, uint expected_len) {
    #define STAGE0_APPLY_MAX (MAX_WORD_LEN * 2)
    if (stem_len > MAX_WORD_LEN || expected_len > MAX_WORD_LEN) return 0;
    uchar word[STAGE0_APPLY_MAX];
    uint length = stem_len;
    for (uint i = 0; i < length; ++i) word[i] = stem[i];
    uint pos = 0;
    uint op_count = 0;
    while (pos < chain_len) {
        uchar op = chain[pos++];
        if (op == ' ') continue;
        if (++op_count > 31U) return 0;
        if (op == 'l') {
            for (uint i = 0; i < length; ++i) word[i] = lower_ascii(word[i]);
        } else if (op == 'u') {
            for (uint i = 0; i < length; ++i) word[i] = upper_ascii(word[i]);
        } else if (op == 'c') {
            if (length) word[0] = upper_ascii(word[0]);
            for (uint i = 1; i < length; ++i) word[i] = lower_ascii(word[i]);
        } else if (op == 'C') {
            if (length) word[0] = lower_ascii(word[0]);
            for (uint i = 1; i < length; ++i) word[i] = upper_ascii(word[i]);
        } else if (op == 't') {
            for (uint i = 0; i < length; ++i) word[i] = toggle_ascii(word[i]);
        } else if (op == 'E') {
            int capitalize = 1;
            for (uint i = 0; i < length; ++i) {
                uchar c = word[i];
                if (capitalize) word[i] = upper_ascii(c);
                else word[i] = lower_ascii(c);
                capitalize = (c == (uchar)' ');
            }
        } else if (op == 'T') {
            if (pos >= chain_len) return 0;
            uint index = digit36_ascii(chain[pos++]);
            if (index < length) word[index] = toggle_ascii(word[index]);
        } else if (op == 'r') {
            for (uint i = 0; i < length / 2U; ++i) {
                uchar c = word[i]; word[i] = word[length - 1U - i]; word[length - 1U - i] = c;
            }
        } else if (op == '[') {
            if (length) {
                for (uint i = 1; i < length; ++i) word[i - 1U] = word[i];
                --length;
            }
        } else if (op == ']') {
            if (length) --length;
        } else if (op == 'd' || op == 'f') {
            if (length * 2U > STAGE0_APPLY_MAX) return 0;
            uint original = length;
            for (uint i = 0; i < original; ++i)
                word[original + i] = (op == 'd') ? word[i] : word[original - 1U - i];
            length = original * 2U;
        } else if (op == '^') {
            if (pos >= chain_len || length >= STAGE0_APPLY_MAX) return 0;
            uchar c = chain[pos++];
            for (uint i = length; i > 0; --i) word[i] = word[i - 1U];
            word[0] = c; ++length;
        } else if (op == '$') {
            if (pos >= chain_len || length >= STAGE0_APPLY_MAX) return 0;
            word[length++] = chain[pos++];
        } else if (op == 's') {
            if (pos + 1U >= chain_len) return 0;
            uchar from = chain[pos++], to = chain[pos++];
            for (uint i = 0; i < length; ++i) if (word[i] == from) word[i] = to;
        } else if (op == 'i') {
            if (pos + 1U >= chain_len) return 0;
            uint index = digit36_ascii(chain[pos++]);
            uchar c = chain[pos++];
            if (index <= length && length < STAGE0_APPLY_MAX) {
                for (uint i = length; i > index; --i) word[i] = word[i - 1U];
                word[index] = c; ++length;
            }
        } else if (op == 'h' || op == 'H') {
            if (length * 2U > STAGE0_APPLY_MAX) return 0;
            const uchar lower_hex[16] = {'0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f'};
            const uchar upper_hex[16] = {'0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F'};
            for (int i=(int)length-1; i>=0; --i) {
                uchar value = word[i];
                word[(uint)i*2U] = (op == 'h') ? lower_hex[value >> 4] : upper_hex[value >> 4];
                word[(uint)i*2U+1U] = (op == 'h') ? lower_hex[value & 15U] : upper_hex[value & 15U];
            }
            length *= 2U;
        } else if (op == 'S') {
            for (uint i=0; i<length; ++i) word[i] = hashcat_shift_case_byte(word[i]);
        } else if (op == 'v') {
            if (pos + 1U >= chain_len) return 0;
            uint interval = digit36_ascii(chain[pos++]);
            uchar marker = chain[pos++];
            if (interval > 0U) {
                uint insertions = length / interval;
                uint new_length = length + insertions;
                if (new_length > STAGE0_APPLY_MAX) return 0;
                uint write = new_length;
                for (int i=(int)length-1; i>=0; --i) {
                    if ((((uint)i + 1U) % interval) == 0U) word[--write] = marker;
                    word[--write] = word[i];
                }
                length = new_length;
            }
        } else if (op == 'k') {
            if (length >= 2U) { uchar c=word[0]; word[0]=word[1]; word[1]=c; }
        } else if (op == 'K') {
            if (length >= 2U) { uchar c=word[length-1U]; word[length-1U]=word[length-2U]; word[length-2U]=c; }
        } else if (op == '*') {
            if (pos + 1U >= chain_len) return 0;
            uint a=digit36_ascii(chain[pos++]), b=digit36_ascii(chain[pos++]);
            if (a<length && b<length && a!=b) { uchar c=word[a]; word[a]=word[b]; word[b]=c; }
        } else if (op == 'x') {
            if (pos + 1U >= chain_len) return 0;
            uint start=digit36_ascii(chain[pos++]), count=digit36_ascii(chain[pos++]);
            if (start<=length && count<=length-start) {
                for (uint i=0; i<count; ++i) word[i]=word[start+i];
                length=count;
            }
        } else if (op == 'O') {
            if (pos + 1U >= chain_len) return 0;
            uint start=digit36_ascii(chain[pos++]), count=digit36_ascii(chain[pos++]);
            if (count>0U && start<length && count<=length-start) {
                for (uint i=start; i+count<length; ++i) word[i]=word[i+count];
                length-=count;
            }
        } else if (op == 'q') {
            if (length * 2U > STAGE0_APPLY_MAX) return 0;
            for (int i=(int)length-1; i>=0; --i) { uchar c=word[i]; word[(uint)i*2U]=c; word[(uint)i*2U+1U]=c; }
            length*=2U;
        } else if (op == 'z') {
            if (pos >= chain_len) return 0;
            uint count=digit36_ascii(chain[pos++]);
            if (length && count>0U) {
                if (length+count > STAGE0_APPLY_MAX) return 0;
                uchar c=word[0];
                for (int i=(int)length-1; i>=0; --i) word[(uint)i+count]=word[i];
                for (uint i=0; i<count; ++i) word[i]=c;
                length+=count;
            }
        } else if (op == 'Z') {
            if (pos >= chain_len) return 0;
            uint count=digit36_ascii(chain[pos++]);
            if (length && count>0U) {
                if (length+count > STAGE0_APPLY_MAX) return 0;
                uchar c=word[length-1U];
                for (uint i=0; i<count; ++i) word[length+i]=c;
                length+=count;
            }
        } else if (op == '+' || op == '-' || op == 'L' || op == 'R') {
            if (pos >= chain_len) return 0;
            uint index=digit36_ascii(chain[pos++]);
            if (index<length) {
                if (op=='+') word[index]=(uchar)(word[index]+1U);
                else if (op=='-') word[index]=(uchar)(word[index]-1U);
                else if (op=='L') word[index]=(uchar)(word[index]<<1U);
                else word[index]=(uchar)(word[index]>>1U);
            }
        } else if (op == '.' || op == ',') {
            if (pos >= chain_len) return 0;
            uint index=digit36_ascii(chain[pos++]);
            if (op=='.' && index+1U<length) word[index]=word[index+1U];
            else if (op==',' && index>0U && index<length) word[index]=word[index-1U];
        } else if (op == '\'') {
            if (pos >= chain_len) return 0;
            uint count=digit36_ascii(chain[pos++]);
            if (count<length) length=count;
        } else if (op == '@') {
            if (pos >= chain_len) return 0;
            uchar remove=chain[pos++]; uint write=0;
            for (uint i=0; i<length; ++i) if (word[i]!=remove) word[write++]=word[i];
            length=write;
        } else if (op == 'p') {
            if (pos >= chain_len) return 0;
            uint repeats=digit36_ascii(chain[pos++]);
            uint original=length, new_length=length*(repeats+1U);
            if (new_length>STAGE0_APPLY_MAX) return 0;
            for (uint repeat=1U; repeat<=repeats; ++repeat)
                for (uint i=0; i<original; ++i) word[repeat*original+i]=word[i];
            length=new_length;
        } else if (op == 'e') {
            if (pos >= chain_len) return 0;
            uchar separator=chain[pos++]; int upper_next=1;
            for (uint i=0; i<length; ++i) {
                uchar c=word[i];
                if (c==separator) { upper_next=1; continue; }
                word[i]=upper_next ? upper_ascii(c) : lower_ascii(c);
                upper_next=0;
            }
            if (length>0U) word[0]=upper_ascii(word[0]);
        } else {
            return 0;
        }
    }
    if (length != expected_len) return 0;
    for (uint i = 0; i < length; ++i) if (word[i] != expected[i]) return 0;
    return 1;
    #undef STAGE0_APPLY_MAX
}

inline void write_stage0_record(__global uchar *output, uint offset,
                                uint target_index, uchar target_mode,
                                __private const uchar *stem, uint stem_len,
                                __private const uchar *chain, uint chain_len) {
    output[offset + 0] = (uchar)(target_index & 255U);
    output[offset + 1] = (uchar)((target_index >> 8) & 255U);
    output[offset + 2] = (uchar)((target_index >> 16) & 255U);
    output[offset + 3] = (uchar)((target_index >> 24) & 255U);
    output[offset + 4] = target_mode;
    output[offset + 5] = (uchar)(stem_len & 255U);
    output[offset + 6] = (uchar)((stem_len >> 8) & 255U);
    output[offset + 7] = (uchar)(chain_len & 255U);
    output[offset + 8] = (uchar)((chain_len >> 8) & 255U);
    output[offset + 9] = 0;
    for (uint i = 0; i < stem_len; ++i) output[offset + 10U + i] = stem[i];
    for (uint i = 0; i < chain_len; ++i) output[offset + 10U + stem_len + i] = chain[i];
}

inline void stage0_stat_inc(volatile __global uint *stats, uint index) {
    if (stats[8]) atomic_inc(&stats[index]);
}

inline void emit_record(
    volatile __global uint *cursor, volatile __global uint *overflow,
    __global uchar *output, uint output_capacity,
    uint target_index, uchar target_mode,
    __private const uchar *stem, uint stem_len,
    __private const uchar *chain, uint chain_len,
    __global const uchar *expected, uint expected_len,
    volatile __global uint *dedup_tags, __global uchar *dedup_arena,
    uint dedup_arena_capacity, volatile __global uint *dedup_arena_cursor,
    uint dedup_mask, volatile __global uint *dedup_disabled,
    volatile __global uint *stats) {
    stage0_stat_inc(stats, 0); /* candidate records presented for exact checking */
    if (!stage0_chain_matches(stem, stem_len, chain, chain_len, expected, expected_len)) {
        stage0_stat_inc(stats, 1);
        return;
    }
    stage0_stat_inc(stats, 2); /* exact GPU verification succeeded */
    uint need = 10U + stem_len + chain_len;
    uint dedup_off = atomic_add(dedup_disabled, 0U);
    if (!dedup_off) {
        uint h = stage0_hash32(chain, chain_len);
        uint slot = h & dedup_mask;
        int use_raw = 0;
        int table_saturated = 0;
        for (uint probe = 0; probe <= dedup_mask; ++probe) {
            stage0_stat_inc(stats, 6);
            uint value = atomic_add(&dedup_tags[slot], 0U);
            uint spins = 0U;
            while (value == 0xFFFFFFFFU && spins < 512U) {
                value = atomic_add(&dedup_tags[slot], 0U);
                ++spins;
            }
            if (value == 0xFFFFFFFFU) { use_raw = 1; break; }
            if (value == 0U) {
                uint prior = atomic_cmpxchg(&dedup_tags[slot], 0U, 0xFFFFFFFFU);
                if (prior == 0U) {
                    uint output_offset = atomic_add(cursor, need);
                    if (output_offset > output_capacity || need > output_capacity - output_offset) {
                        atomic_or(overflow, 1U);
                        stage0_stat_inc(stats, 7);
                        atomic_xchg(dedup_disabled, 1U);
                        atomic_xchg(&dedup_tags[slot], 0U);
                        return;
                    }
                    uint arena_need = chain_len + 1U;
                    uint arena_offset = atomic_add(dedup_arena_cursor, arena_need);
                    if (arena_offset > dedup_arena_capacity ||
                        arena_need > dedup_arena_capacity - arena_offset) {
                        /* Keep correctness if the run exceeds the bounded GPU
                           dedup arena: emit raw verified records for CPU set
                           deduplication from this point onward. */
                        atomic_xchg(dedup_disabled, 1U);
                        atomic_xchg(&dedup_tags[slot], 0U);
                        write_stage0_record(output, output_offset, target_index, target_mode,
                                            stem, stem_len, chain, chain_len);
                        stage0_stat_inc(stats, 5);
                        stage0_stat_inc(stats, 4);
                        return;
                    }
                    dedup_arena[arena_offset] = (uchar)chain_len;
                    for (uint i = 0; i < chain_len; ++i)
                        dedup_arena[arena_offset + 1U + i] = chain[i];
                    mem_fence(CLK_GLOBAL_MEM_FENCE);
                    write_stage0_record(output, output_offset, target_index, target_mode,
                                        stem, stem_len, chain, chain_len);
                    /* Publish only after the exact bytes are in the arena. */
                    atomic_xchg(&dedup_tags[slot], arena_offset + 1U);
                    stage0_stat_inc(stats, 4);
                    return;
                }
                value = prior;
                spins = 0U;
                while (value == 0xFFFFFFFFU && spins < 512U) {
                    value = atomic_add(&dedup_tags[slot], 0U);
                    ++spins;
                }
                if (value == 0xFFFFFFFFU) { use_raw = 1; break; }
            }
            if (value != 0U && value != 0xFFFFFFFFU) {
                mem_fence(CLK_GLOBAL_MEM_FENCE);
                uint arena_offset = value - 1U;
                uint stored_len = (uint)dedup_arena[arena_offset];
                int same = stored_len == chain_len;
                if (same) {
                    for (uint i = 0; i < chain_len; ++i) {
                        if (dedup_arena[arena_offset + 1U + i] != chain[i]) {
                            same = 0;
                            break;
                        }
                    }
                }
                if (same) {
                    stage0_stat_inc(stats, 3);
                    return;
                }
            }
            slot = (slot + 1U) & dedup_mask;
        }
        if (!use_raw) {
            table_saturated = 1;
            use_raw = 1;
        }
        if (use_raw) {
            if (table_saturated) atomic_xchg(dedup_disabled, 1U);
            stage0_stat_inc(stats, 5);
        }
    } else {
        stage0_stat_inc(stats, 5);
    }

    /* Dedup has been disabled (or saturated). Keep correctness by returning
       verified records to the host; its exact Python set handles duplicates. */
    uint output_offset = atomic_add(cursor, need);
    if (output_offset > output_capacity || need > output_capacity - output_offset) {
        atomic_or(overflow, 1U);
        stage0_stat_inc(stats, 7);
        return;
    }
    write_stage0_record(output, output_offset, target_index, target_mode,
                        stem, stem_len, chain, chain_len);
    stage0_stat_inc(stats, 4);
}

inline void append_token(__private uchar *out, __private uint *length,
                         uchar a, uchar b, uchar c, uint n) {
    if (*length && *length < MAX_RULE_BYTES) out[(*length)++] = (uchar)' ';
    if (n > 0 && *length < MAX_RULE_BYTES) out[(*length)++] = a;
    if (n > 1 && *length < MAX_RULE_BYTES) out[(*length)++] = b;
    if (n > 2 && *length < MAX_RULE_BYTES) out[(*length)++] = c;
}
inline void append_tokens(__private uchar *out, __private uint *length,
                          __private const uchar *tokens,
                          __private const uchar *token_lens, uint count) {
    for (uint i = 0; i < count; ++i) {
        uint n = token_lens[i];
        if (!n || *length + n + ((*length) ? 1U : 0U) > MAX_RULE_BYTES) return;
        if (*length) out[(*length)++] = (uchar)' ';
        for (uint j = 0; j < n; ++j) out[(*length)++] = tokens[i * 3U + j];
    }
}
inline int token_group_nonempty(__private const uchar *lens, uint count) {
    for (uint i = 0; i < count; ++i) if (lens[i]) return 1;
    return 0;
}
inline void emit_chain_orders(
    uint target_index, uchar target_mode,
    __private const uchar *stem, uint stem_len,
    __global const uchar *expected, uint expected_len,
    __private const uchar *lead, uint lead_len,
    __private const uchar *case_tokens, __private const uchar *case_lens, uint case_count,
    __private const uchar *leet_tokens, __private const uchar *leet_lens, uint leet_count,
    __private const uchar *pre_tokens, __private const uchar *pre_lens, uint pre_count,
    __private const uchar *suf_tokens, __private const uchar *suf_lens, uint suf_count,
    uint max_depth,
    volatile __global uint *cursor, volatile __global uint *overflow,
    __global uchar *output, uint output_capacity,
    volatile __global uint *dedup_tags, __global uchar *dedup_arena,
    uint dedup_arena_capacity, volatile __global uint *dedup_arena_cursor,
    uint dedup_mask, volatile __global uint *dedup_disabled,
    volatile __global uint *stats) {
    int has_case = token_group_nonempty(case_lens, case_count);
    int has_leet = token_group_nonempty(leet_lens, leet_count);
    int has_pre = token_group_nonempty(pre_lens, pre_count);
    uint depth = lead_len + case_count + leet_count + pre_count + suf_count;
    if (!depth || depth > max_depth || depth > MAX_TOKENS) return;

    /* A single chain workspace replaces chains[3][MAX_RULE_BYTES]. */
    uchar chain[MAX_RULE_BYTES];
    for (uint variant = 0; variant < 3; ++variant) {
        if (variant == 1 && !(has_case && has_leet)) continue;
        if (variant == 2 && !(has_pre && (has_case || has_leet))) continue;
        uint n = 0;
        for (uint i = 0; i < lead_len; ++i)
            append_token(chain, &n, lead[i], 0, 0, 1);
        if (variant == 2)
            append_tokens(chain, &n, pre_tokens, pre_lens, pre_count);
        if (variant == 1)
            append_tokens(chain, &n, leet_tokens, leet_lens, leet_count);
        if (variant != 1 && variant != 2)
            append_tokens(chain, &n, case_tokens, case_lens, case_count);
        if (variant == 1 || variant == 2)
            append_tokens(chain, &n, case_tokens, case_lens, case_count);
        if (variant != 1)
            append_tokens(chain, &n, leet_tokens, leet_lens, leet_count);
        if (variant != 2)
            append_tokens(chain, &n, pre_tokens, pre_lens, pre_count);
        append_tokens(chain, &n, suf_tokens, suf_lens, suf_count);
        if (!n || n > MAX_RULE_BYTES) continue;
        emit_record(cursor, overflow, output, output_capacity, target_index, target_mode,
                    stem, stem_len, chain, n, expected, expected_len,
                    dedup_tags, dedup_arena, dedup_arena_capacity, dedup_arena_cursor, dedup_mask,
                    dedup_disabled, stats);
    }
}

inline uint infer_case_variants(__private const uchar *cased, uint length,
                                __private uchar *tokens, __private uchar *lens,
                                __private uint *counts) {
    ulong changed_mask = 0UL;
    uint changed_count = 0;
    int all_lower = 1, all_upper = 1, all_toggled = 1;
    int first_upper_rest_lower = length > 0 && cased[0] >= 'A' && cased[0] <= 'Z';
    int first_lower_rest_upper = length > 0 && cased[0] >= 'a' && cased[0] <= 'z';
    int lower_seen_after_first = 0, upper_seen_after_first = 0;
    int title = 1;
    int cap = 1;
    for (uint i = 0; i < length; ++i) {
        uchar low = lower_ascii(cased[i]);
        uchar up = upper_ascii(low);
        if (cased[i] != low) {
            all_lower = 0;
            changed_mask |= (1UL << i);
            ++changed_count;
        }
        if (cased[i] != up) all_upper = 0;
        uchar tog = alpha_ascii(cased[i]) ? (cased[i] == low ? up : low) : cased[i];
        if (cased[i] != tog) all_toggled = 0;
        if (i > 0 && alpha_ascii(cased[i])) {
            if (cased[i] == low) lower_seen_after_first = 1;
            else upper_seen_after_first = 1;
            if (first_upper_rest_lower && cased[i] != low) first_upper_rest_lower = 0;
            if (first_lower_rest_upper && cased[i] != up) first_lower_rest_upper = 0;
        }
        uchar expected = cased[i];
        if (cap && cased[i] >= 'a' && cased[i] <= 'z') expected = up;
        else if (!cap && cased[i] >= 'A' && cased[i] <= 'Z') expected = low;
        if (expected != cased[i]) title = 0;
        cap = (cased[i] == ' ');
    }

    first_upper_rest_lower = first_upper_rest_lower && lower_seen_after_first;
    first_lower_rest_upper = first_lower_rest_upper && upper_seen_after_first;
    uint variants = 0;
    if (all_lower) {
        counts[0] = 0;
        return 1;
    }
    /* Keep every Python reference candidate: some shapes satisfy multiple
       Hashcat case transforms (for example c/E and u/E on one-letter stems). */
    if (all_upper && variants < MAX_CASE_VARIANTS) {
        tokens[variants * MAX_CASE_TOKENS * 3U] = 'u';
        lens[variants * MAX_CASE_TOKENS] = 1;
        counts[variants++] = 1;
    }
    if (first_upper_rest_lower && variants < MAX_CASE_VARIANTS) {
        tokens[variants * MAX_CASE_TOKENS * 3U] = 'c';
        lens[variants * MAX_CASE_TOKENS] = 1;
        counts[variants++] = 1;
    }
    if (first_lower_rest_upper && variants < MAX_CASE_VARIANTS) {
        tokens[variants * MAX_CASE_TOKENS * 3U] = 'C';
        lens[variants * MAX_CASE_TOKENS] = 1;
        counts[variants++] = 1;
    }
    if (all_toggled && variants < MAX_CASE_VARIANTS) {
        tokens[variants * MAX_CASE_TOKENS * 3U] = 't';
        lens[variants * MAX_CASE_TOKENS] = 1;
        counts[variants++] = 1;
    }
    if (title && variants < MAX_CASE_VARIANTS) {
        tokens[variants * MAX_CASE_TOKENS * 3U] = 'E';
        lens[variants * MAX_CASE_TOKENS] = 1;
        counts[variants++] = 1;
    }
    if (!variants) {
        int positions_supported = changed_count > 0;
        for (uint i = 10; i < length; ++i)
            if (changed_mask & (1UL << i)) positions_supported = 0;
        if (positions_supported) {
            uint v = variants++;
            counts[v] = 0U;
            for (uint i = 0; i < length; ++i) {
                if (!(changed_mask & (1UL << i))) continue;
                uint at = v * MAX_CASE_TOKENS * 3U + counts[v] * 3U;
                tokens[at] = 'T';
                tokens[at + 1U] = (uchar)('0' + i);
                lens[v * MAX_CASE_TOKENS + counts[v]] = 2;
                ++counts[v];
            }
        }
    }
    /* Python _decode_middle falls back to one empty case-op candidate when
       inference returns no supported rule (the later exact apply rejects it
       whenever it cannot reproduce the target). */
    if (!variants) counts[variants++] = 0;
    return variants;
}

inline uint make_leet_tokens(__private const uchar *mid, uint length, uint combo,
                             __private uchar *cased, __private uchar *stem,
                             __private uchar *tokens, __private uchar *lens,
                             uint max_ambiguous, __private int *valid) {
    uint ambiguous = 0;
    for (uint i = 0; i < length; ++i) {
        uchar c = mid[i];
        if (!alpha_ascii(c) && !leet_ascii(c)) { *valid = 0; return 0; }
        if (c == '1') ++ambiguous;
    }
    if (ambiguous > max_ambiguous || ambiguous > 8U) { *valid = 0; return 0; }
    uint amb_index = 0, token_count = 0;
    for (uint i = 0; i < length; ++i) {
        uchar c = mid[i], decoded = c;
        uchar token[3]; uint tlen = 0;
        if (c == '1') {
            if (combo & (1U << amb_index)) { decoded = 'l'; token[0]='s'; token[1]='l'; token[2]='1'; }
            else { decoded = 'i'; token[0]='s'; token[1]='i'; token[2]='1'; }
            tlen = 3; ++amb_index;
        } else if (c == '@') { decoded='a'; token[0]='s'; token[1]='a'; token[2]='@'; tlen=3; }
        else if (c == '3') { decoded='e'; token[0]='s'; token[1]='e'; token[2]='3'; tlen=3; }
        else if (c == '0') { decoded='o'; token[0]='s'; token[1]='o'; token[2]='0'; tlen=3; }
        else if (c == '5') { decoded='s'; token[0]='s'; token[1]='s'; token[2]='5'; tlen=3; }
        else if (c == '$') { decoded='s'; token[0]='s'; token[1]='s'; token[2]='$'; tlen=3; }
        else if (c == '7') { decoded='t'; token[0]='s'; token[1]='t'; token[2]='7'; tlen=3; }
        else if (c == '4') { decoded='a'; token[0]='s'; token[1]='a'; token[2]='4'; tlen=3; }
        else if (c == '!') { decoded='i'; token[0]='s'; token[1]='i'; token[2]='!'; tlen=3; }
        cased[i] = decoded; stem[i] = lower_ascii(decoded);
        if (tlen) {
            int exists = 0;
            for (uint j = 0; j < token_count; ++j)
                if (tokens[j*3U] == token[0] && tokens[j*3U+1U] == token[1] && tokens[j*3U+2U] == token[2]) { exists=1; break; }
            if (!exists) {
                uint at = token_count++;
                tokens[at*3U]=token[0]; tokens[at*3U+1U]=token[1]; tokens[at*3U+2U]=token[2]; lens[at]=3;
            }
        }
    }
    /* Python sorted(leet_rules): sort by the complete ASCII token. */
    for (uint i = 0; i < token_count; ++i) for (uint j = i + 1; j < token_count; ++j) {
        int swap = 0;
        for (uint k = 0; k < 3; ++k) {
            if (tokens[i*3U+k] < tokens[j*3U+k]) break;
            if (tokens[i*3U+k] > tokens[j*3U+k]) { swap=1; break; }
        }
        if (swap) {
            for (uint k = 0; k < 3; ++k) { uchar t=tokens[i*3U+k]; tokens[i*3U+k]=tokens[j*3U+k]; tokens[j*3U+k]=t; }
        }
    }
    *valid = 1;
    return token_count;
}

inline void decode_and_emit(__global const uchar *bytes, int mid_start, int mid_end,
                            int reverse_mid, int target_mode, uint target_index,
                            __global const uchar *expected, uint expected_len,
                            __private const uchar *pre_chars, uint pre_count,
                            __private const uchar *suf_chars, uint suf_count,
                            __private const uchar *lead, uint lead_len,
                            uint min_stem_len, uint max_ambiguous, uint max_depth,
                            __global const ulong *base_table, uint base_mask,
                            volatile __global uint *cursor, volatile __global uint *overflow,
                            __global uchar *output, uint output_capacity,
                            volatile __global uint *dedup_tags, __global uchar *dedup_arena,
                            uint dedup_arena_capacity, volatile __global uint *dedup_arena_cursor,
                            uint dedup_mask, volatile __global uint *dedup_disabled,
                            volatile __global uint *stats) {
    uint length = (uint)(mid_end - mid_start);
    if (length < min_stem_len || length > MAX_WORD_LEN) return;
    uchar mid[MAX_WORD_LEN];
    for (uint i=0; i<length; ++i) mid[i] = bytes[reverse_mid ? (mid_end-1-(int)i) : (mid_start+(int)i)];
    uint ambiguous = 0;
    for (uint i=0; i<length; ++i) if (mid[i] == '1') ++ambiguous;
    if (ambiguous > max_ambiguous || ambiguous > 8U) return;
    uint combinations = 1U << ambiguous;
    for (uint combo=0; combo<combinations; ++combo) {
        uchar cased[MAX_WORD_LEN], stem[MAX_WORD_LEN];
        uchar leet_tokens[MAX_LEET_TOKENS*3], leet_lens[MAX_LEET_TOKENS];
        uchar case_tokens[MAX_CASE_VARIANTS * MAX_CASE_TOKENS * 3];
        uchar case_lens[MAX_CASE_VARIANTS * MAX_CASE_TOKENS];
        uint case_counts[MAX_CASE_VARIANTS];
        uchar pre_tokens[MAX_BOUNDARY_TOKENS*3], pre_lens[MAX_BOUNDARY_TOKENS];
        uchar suf_tokens[MAX_BOUNDARY_TOKENS*3], suf_lens[MAX_BOUNDARY_TOKENS];
        int valid=0;
        uint leet_count = make_leet_tokens(mid, length, combo, cased, stem,
                                           leet_tokens, leet_lens, max_ambiguous, &valid);
        if (!valid || !base_contains(stem, length, base_table, base_mask)) continue;
        uint case_variants = infer_case_variants(cased, length, case_tokens, case_lens, case_counts);
        for (uint i=0; i<pre_count; ++i) { pre_tokens[i*3U]='^'; pre_tokens[i*3U+1U]=pre_chars[pre_count-1U-i]; pre_lens[i]=2; }
        for (uint i=0; i<suf_count; ++i) { suf_tokens[i*3U]='$'; suf_tokens[i*3U+1U]=suf_chars[i]; suf_lens[i]=2; }
        for (uint case_variant=0; case_variant<case_variants; ++case_variant) {
            uint case_count = case_counts[case_variant];
            if (case_count + leet_count + pre_count + suf_count + lead_len > max_depth) continue;
            emit_chain_orders(target_index, (uchar)target_mode, stem, length,
                              expected, expected_len, lead, lead_len,
                              case_tokens + case_variant * MAX_CASE_TOKENS * 3U,
                              case_lens + case_variant * MAX_CASE_TOKENS, case_count,
                              leet_tokens, leet_lens, leet_count,
                              pre_tokens, pre_lens, pre_count,
                              suf_tokens, suf_lens, suf_count, max_depth,
                              cursor, overflow, output, output_capacity,
                              dedup_tags, dedup_arena, dedup_arena_capacity, dedup_arena_cursor, dedup_mask,
                              dedup_disabled, stats);
        }
    }
}

inline void scan_boundaries(__global const uchar *bytes, int start, int end,
                            int target_mode, uint target_index, uint max_pre, uint max_suf,
                            uint min_stem_len, uint max_ambiguous, uint max_depth,
                            int reverse_mid, __private const uchar *lead, uint lead_len,
                            __global const ulong *base_table, uint base_mask,
                            volatile __global uint *cursor, volatile __global uint *overflow,
                            __global uchar *output, uint output_capacity,
                            volatile __global uint *dedup_tags, __global uchar *dedup_arena,
                            uint dedup_arena_capacity, volatile __global uint *dedup_arena_cursor,
                            uint dedup_mask, volatile __global uint *dedup_disabled,
                            volatile __global uint *stats,
                            int alpha_bounds, uint lane, uint lanes) {
    int length = end - start;
    uint suffix_span = max_suf + 1U;
    uint candidate_count = (max_pre + 1U) * suffix_span;
    for (uint candidate = lane; candidate < candidate_count; candidate += lanes) {
        uint pre = candidate / suffix_span;
        uint suf = candidate - pre * suffix_span;
        if ((int)(pre + suf) >= length) continue;
        int valid = 1;
        for (uint i = 0; i < pre; ++i) {
            uchar c = bytes[start + (int)i];
            if (!(alpha_bounds ? alpha_boundary_char(c) : boundary_char(c))) { valid = 0; break; }
        }
        if (!valid) continue;
        for (uint i = 0; i < suf; ++i) {
            uchar c = bytes[end - 1 - (int)i];
            if (!(alpha_bounds ? alpha_boundary_char(c) : boundary_char(c))) { valid = 0; break; }
        }
        if (!valid) continue;
        int a = start + (int)pre, b = end - (int)suf;
        if ((uint)(b - a) < min_stem_len) continue;
        uchar p[16], s[16];
        for (uint i = 0; i < pre; ++i) p[i] = bytes[start + (int)i];
        for (uint i = 0; i < suf; ++i) s[i] = bytes[end - (int)suf + (int)i];
        decode_and_emit(bytes, a, b, reverse_mid, target_mode,
                        target_index, bytes + start, (uint)length, p, pre, s, suf, lead, lead_len,
                        min_stem_len, max_ambiguous, max_depth,
                        base_table, base_mask, cursor, overflow, output,
                        output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity, dedup_arena_cursor,
                        dedup_mask, dedup_disabled, stats);
    }
}

inline void scan_numeric_boundaries(__global const uchar *bytes, int start, int end,
                                    uint target_index, uint max_pre, uint max_suf,
                                    uint min_stem_len, uint max_depth, int alpha_bounds,
                                    __global const ulong *base_table, uint base_mask,
                                    volatile __global uint *cursor, volatile __global uint *overflow,
                                    __global uchar *output, uint output_capacity,
                                    volatile __global uint *dedup_tags, __global uchar *dedup_arena,
                                    uint dedup_arena_capacity, volatile __global uint *dedup_arena_cursor,
                                    uint dedup_mask, volatile __global uint *dedup_disabled,
                                    volatile __global uint *stats,
                                    uint lane, uint lanes) {
    int length = end - start;
    uint suffix_span = max_suf + 1U;
    uint candidate_count = (max_pre + 1U) * suffix_span;
    for (uint candidate = lane; candidate < candidate_count; candidate += lanes) {
        uint pre = candidate / suffix_span;
        uint suf = candidate - pre * suffix_span;
        if ((int)(pre + suf) >= length) continue;
        int valid = 1;
        for (uint i = 0; i < pre; ++i) {
            uchar c = bytes[start + (int)i];
            if (!(alpha_bounds ? alpha_boundary_char(c) : boundary_char(c))) { valid = 0; break; }
        }
        if (!valid) continue;
        for (uint i = 0; i < suf; ++i) {
            uchar c = bytes[end - 1 - (int)i];
            if (!(alpha_bounds ? alpha_boundary_char(c) : boundary_char(c))) { valid = 0; break; }
        }
        if (!valid) continue;
        int a = start + (int)pre, b = end - (int)suf;
        uint n = (uint)(b - a);
        if (n < min_stem_len) continue;
        uchar stem[MAX_WORD_LEN];
        int all_digits = 1;
        for (uint i = 0; i < n; ++i) {
            stem[i] = bytes[a + (int)i];
            if (!digit_ascii(stem[i])) all_digits = 0;
        }
        if (all_digits && base_contains(stem, n, base_table, base_mask)) {
            uchar chain[MAX_RULE_BYTES];
            uint clen = 0;
            for (int i = (int)pre - 1; i >= 0; --i)
                append_token(chain, &clen, '^', bytes[start + i], 0, 2);
            for (uint i = 0; i < suf; ++i)
                append_token(chain, &clen, '$', bytes[end - (int)suf + (int)i], 0, 2);
            if (clen && (pre + suf) <= max_depth)
                emit_record(cursor, overflow, output, output_capacity,
                            target_index, 0, stem, n, chain, clen,
                            bytes + start, (uint)length,
                            dedup_tags, dedup_arena, dedup_arena_capacity, dedup_arena_cursor, dedup_mask,
                            dedup_disabled, stats);
        }
    }
}

inline void set_fallback(volatile __global uint *flags, uint target_index) {
    atomic_or(&flags[target_index >> 5U], 1U << (target_index & 31U));
}

inline void emit_simple(__private const uchar *stem, uint stem_len,
                        __private const uchar *chain, uint chain_len,
                        uint target_index, uchar target_mode,
                        __global const uchar *expected, uint expected_len,
                        volatile __global uint *cursor, volatile __global uint *overflow,
                        __global uchar *output, uint output_capacity,
                        volatile __global uint *dedup_tags, __global uchar *dedup_arena,
                        uint dedup_arena_capacity, volatile __global uint *dedup_arena_cursor,
                        uint dedup_mask, volatile __global uint *dedup_disabled,
                        volatile __global uint *stats) {
    emit_record(cursor, overflow, output, output_capacity, target_index, target_mode,
                stem, stem_len, chain, chain_len, expected, expected_len,
                dedup_tags, dedup_arena, dedup_arena_capacity, dedup_arena_cursor, dedup_mask,
                dedup_disabled, stats);
}

__kernel void stage0_native_generate(
    __global const uchar *word_bytes, __global const uint *word_offsets,
    uint batch_count, uint global_start, uint min_stem_len,
    uint max_prefix, uint max_suffix, uint max_ambiguous, uint max_depth,
    uint enable_insert, uint enable_extended,
    __global const ulong *base_table, uint base_mask,
    volatile __global uint *output_cursor, volatile __global uint *overflow,
    __global uchar *output, uint output_capacity,
    volatile __global uint *dedup_tags, __global uchar *dedup_arena,
    uint dedup_arena_capacity, volatile __global uint *dedup_arena_cursor,
    uint dedup_mask, volatile __global uint *dedup_disabled,
    volatile __global uint *stats,
    volatile __global uint *fallback_flags) {
    uint tid = get_global_id(0);
    if (tid >= batch_count) return;
    uint lane = get_local_id(1);
    uint lanes = get_local_size(1);
    uint target_index = global_start + tid;
    __local int shared_start, shared_end, shared_length;
    __local uint shared_digits, shared_alpha, shared_skip, shared_fallback;
    if (lane == 0) {
        shared_start = (int)word_offsets[tid];
        shared_end = (int)word_offsets[tid + 1U];
        shared_length = shared_end - shared_start;
        shared_digits = 0U;
        shared_alpha = 0U;
        shared_skip = 0U;
        shared_fallback = 0U;
        if (shared_length <= 0) {
            shared_skip = 1U;
        } else if (shared_length > MAX_WORD_LEN) {
            shared_skip = 1U;
            shared_fallback = 1U;
        } else {
            for (int p = shared_start; p < shared_end; ++p) {
                uchar c = word_bytes[p];
                if (c >= 0x80 && !STAGE0_ALLOW_NON_ASCII) { shared_skip = 1U; shared_fallback = 1U; break; }
                if (digit_ascii(c)) ++shared_digits;
                else if (alpha_ascii(c)) ++shared_alpha;
            }
        }
        if (shared_fallback) set_fallback(fallback_flags, tid);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (shared_skip) return;
    int start = shared_start, end = shared_end, length = shared_length;
    uint digits = shared_digits, alpha = shared_alpha;
    uchar no_lead[1];
    if (digits>alpha) {
        /* Numeric middle first, then letter mode only if enough letters. */
        scan_numeric_boundaries(word_bytes, start, end, target_index,
                                max_prefix, max_suffix, min_stem_len, max_depth,
                                1, base_table, base_mask, output_cursor, overflow,
                                output, output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity, dedup_arena_cursor,
                                dedup_mask, dedup_disabled, stats, lane, lanes);
        if (alpha>=min_stem_len)
            scan_boundaries(word_bytes,start,end,0,target_index,max_prefix,max_suffix,min_stem_len,max_ambiguous,max_depth,0,no_lead,0,base_table,base_mask,output_cursor,overflow,output,output_capacity,dedup_tags,dedup_arena,dedup_arena_capacity,dedup_arena_cursor,dedup_mask,dedup_disabled,stats,0,lane,lanes);
    } else {
        scan_boundaries(word_bytes,start,end,0,target_index,max_prefix,max_suffix,min_stem_len,max_ambiguous,max_depth,0,no_lead,0,base_table,base_mask,output_cursor,overflow,output,output_capacity,dedup_tags,dedup_arena,dedup_arena_capacity,dedup_arena_cursor,dedup_mask,dedup_disabled,stats,0,lane,lanes);
        if (digits>0) {
            scan_numeric_boundaries(word_bytes, start, end, target_index,
                                    max_prefix, max_suffix, min_stem_len, max_depth,
                                    1, base_table, base_mask, output_cursor, overflow,
                                    output, output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity, dedup_arena_cursor,
                                dedup_mask, dedup_disabled, stats, lane, lanes);
        }
    }

    if (max_depth>=2U) {
        /* Reverse mode: lead operator r, boundaries are taken from original. */
        uchar rlead[1]={'r'};
        scan_boundaries(word_bytes,start,end,0,target_index,max_prefix,max_suffix,min_stem_len,max_ambiguous,max_depth,1,rlead,1,base_table,base_mask,output_cursor,overflow,output,output_capacity,dedup_tags,dedup_arena,dedup_arena_capacity,dedup_arena_cursor,dedup_mask,dedup_disabled,stats,0,lane,lanes);

        /* Delete-first and delete-last modes search the trimmed TARGET. */
        if (length>1) {
            uchar leftlead[1]={'['}, rightlead[1]={']'};
            scan_boundaries(word_bytes,start+1,end,1,target_index,max_prefix,max_suffix,min_stem_len,max_ambiguous,max_depth,0,leftlead,1,base_table,base_mask,output_cursor,overflow,output,output_capacity,dedup_tags,dedup_arena,dedup_arena_capacity,dedup_arena_cursor,dedup_mask,dedup_disabled,stats,0,lane,lanes);
            scan_boundaries(word_bytes,start,end-1,2,target_index,max_prefix,max_suffix,min_stem_len,max_ambiguous,max_depth,0,rightlead,1,base_table,base_mask,output_cursor,overflow,output,output_capacity,dedup_tags,dedup_arena,dedup_arena_capacity,dedup_arena_cursor,dedup_mask,dedup_disabled,stats,0,lane,lanes);
        }
    }

    /* Duplicate and fold modes. */
    if (length >= (int)(2U*min_stem_len)) {
        for (int n=(int)min_stem_len + (int)lane; n<=length/2; n+=(int)lanes) {
            int dup=(length==2*n), fold=(length==2*n); uchar stem[MAX_WORD_LEN];
            for(int i=0;i<n;++i){stem[i]=word_bytes[start+i];if(word_bytes[start+i]!=word_bytes[start+n+i])dup=0;if(word_bytes[start+i]!=word_bytes[end-1-i])fold=0;}
            if ((dup||fold) && base_contains(stem,(uint)n,base_table,base_mask)) {
                uchar d[1]={'d'}, f[1]={'f'};
                if(dup)emit_simple(stem,(uint)n,d,1,target_index,0,word_bytes+start,(uint)length,
                    output_cursor,overflow,output,output_capacity,dedup_tags,dedup_arena,dedup_arena_capacity,dedup_arena_cursor,dedup_mask,dedup_disabled,stats);
                if(fold)emit_simple(stem,(uint)n,f,1,target_index,0,word_bytes+start,(uint)length,
                    output_cursor,overflow,output,output_capacity,dedup_tags,dedup_arena,dedup_arena_capacity,dedup_arena_cursor,dedup_mask,dedup_disabled,stats);
            }
        }
    }

    /* One- and two-character insertions. */
    if (enable_insert && max_depth>=2U && length-1 >= (int)min_stem_len) {
        int limit=min(length,10);
        for(int a=(int)lane;a<limit;a+=(int)lanes){
            uchar stem[MAX_WORD_LEN]; uint n=0;
            for(int p=start;p<end;++p)if(p!=start+a)stem[n++]=word_bytes[p];
            uchar inserted = word_bytes[start+a];
            if(inserted >= 33U && inserted != 127U && inserted != (uchar)'\\' &&
               base_contains(stem,n,base_table,base_mask)){
                uchar chain[4]={'i',(uchar)('0'+a),inserted};
                emit_simple(stem,n,chain,3,target_index,0,word_bytes+start,(uint)length,
                    output_cursor,overflow,output,output_capacity,dedup_tags,dedup_arena,dedup_arena_capacity,dedup_arena_cursor,dedup_mask,dedup_disabled,stats);
            }
        }
        if(max_depth>=3U && length-2 >= (int)min_stem_len){
            uint pair_count = (uint)(limit * (limit - 1) / 2);
            for(uint pair=(uint)lane; pair<pair_count; pair+=(uint)lanes){
                uint remainder=pair, a=0;
                while(a<(uint)(limit-1)){
                    uint row=(uint)(limit-(int)a-1);
                    if(remainder<row) break;
                    remainder-=row; ++a;
                }
                uint b=a+1U+remainder;
                uchar stem[MAX_WORD_LEN];uint n=0;
                for(int p=start;p<end;++p)if(p!=start+(int)a && p!=start+(int)b)stem[n++]=word_bytes[p];
                uchar first_insert = word_bytes[start+(int)a];
                uchar second_insert = word_bytes[start+(int)b];
                if(first_insert >= 33U && first_insert != 127U && first_insert != (uchar)'\\' &&
                   second_insert >= 33U && second_insert != 127U && second_insert != (uchar)'\\' &&
                   base_contains(stem,n,base_table,base_mask)){
                    uchar chain[8];uint clen=0;
                    append_token(chain,&clen,'i',(uchar)('0'+a),first_insert,3);
                    append_token(chain,&clen,'i',(uchar)('0'+b),second_insert,3);
                    emit_simple(stem,n,chain,clen,target_index,0,word_bytes+start,(uint)length,
                        output_cursor,overflow,output,output_capacity,dedup_tags,dedup_arena,dedup_arena_capacity,dedup_arena_cursor,dedup_mask,dedup_disabled,stats);
                }
            }
        }
    }

    /* Hashcat 8 byte-level inverse modes: h, H, S and vNX. */
    if (enable_extended && max_depth >= 1U && length > 0) {
        if ((length & 1) == 0) {
            uint half_len = (uint)length / 2U;
            if (half_len >= min_stem_len && half_len <= MAX_WORD_LEN) {
                for (uint variant = lane; variant < 2U; variant += lanes) {
                    int valid = 1;
                    uchar decoded[MAX_WORD_LEN];
                    for (uint i = 0; i < half_len; ++i) {
                        uchar a = word_bytes[start + i*2U];
                        uchar b = word_bytes[start + i*2U + 1U];
                        int va = (a >= '0' && a <= '9') ? (int)(a-'0') :
                                 (variant == 0U && a >= 'a' && a <= 'f') ? (int)(a-'a'+10) :
                                 (variant == 1U && a >= 'A' && a <= 'F') ? (int)(a-'A'+10) : -1;
                        int vb = (b >= '0' && b <= '9') ? (int)(b-'0') :
                                 (variant == 0U && b >= 'a' && b <= 'f') ? (int)(b-'a'+10) :
                                 (variant == 1U && b >= 'A' && b <= 'F') ? (int)(b-'A'+10) : -1;
                        if (va < 0 || vb < 0) { valid = 0; break; }
                        decoded[i] = (uchar)((va << 4) | vb);
                    }
                    if (valid && base_contains(decoded, half_len, base_table, base_mask)) {
                        uchar op = variant == 0U ? (uchar)'h' : (uchar)'H';
                        emit_simple(decoded, half_len, &op, 1U, target_index, 0,
                            word_bytes + start, (uint)length, output_cursor, overflow,
                            output, output_capacity, dedup_tags, dedup_arena,
                            dedup_arena_capacity, dedup_arena_cursor, dedup_mask,
                            dedup_disabled, stats);
                    }
                }
            }
        }

        if (lane == 0U) {
            uchar shifted[MAX_WORD_LEN];
            int shifted_changed = 0;
            for (int i = 0; i < length; ++i) {
                shifted[i] = hashcat_shift_case_byte(word_bytes[start + i]);
                if (shifted[i] != word_bytes[start + i]) shifted_changed = 1;
            }
            if (shifted_changed && base_contains(shifted, (uint)length, base_table, base_mask)) {
                uchar op = (uchar)'S';
                emit_simple(shifted, (uint)length, &op, 1U, target_index, 0,
                    word_bytes + start, (uint)length, output_cursor, overflow, output,
                    output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                    dedup_arena_cursor, dedup_mask, dedup_disabled, stats);
            }
        }

        uint max_interval = min(35U, (uint)length - 1U);
        for (uint interval = 1U + lane; interval <= max_interval; interval += lanes) {
            uchar stem[MAX_WORD_LEN];
            uint write = 0U;
            uchar marker = 0U;
            uint marker_count = 0U;
            int valid = 1;
            for (uint i = 0; i < (uint)length; ++i) {
                if (((i + 1U) % (interval + 1U)) == 0U) {
                    uchar value = word_bytes[start + (int)i];
                    if (!marker_count) marker = value;
                    else if (value != marker) { valid = 0; break; }
                    ++marker_count;
                } else {
                    stem[write++] = word_bytes[start + (int)i];
                }
            }
            if (valid && marker_count && write >= min_stem_len &&
                marker >= 33U && marker <= 126U && marker != (uchar)'\\' &&
                base_contains(stem, write, base_table, base_mask)) {
                uchar chain[3]; uint chain_len = 0U;
                append_token(chain, &chain_len, 'v',
                    interval < 10U ? (uchar)('0' + interval) : (uchar)('A' + interval - 10U),
                    marker, 3U);
                emit_simple(stem, write, chain, chain_len, target_index, 0,
                    word_bytes + start, (uint)length, output_cursor, overflow, output,
                    output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                    dedup_arena_cursor, dedup_mask, dedup_disabled, stats);
            }
        }
    }

}
"""

_RULESTRIPPER_NATIVE_KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#define RULESTRIP_TARGET_LOCK 0xFFFFFFFFFFFFFFFFUL

inline int rulestripper_target_equal(
    __private const uchar *candidate, uint candidate_len, uint target_index,
    __global const uchar *target_bytes, __global const ulong *target_offsets) {
    ulong start = target_offsets[target_index];
    ulong stop = target_offsets[target_index + 1U];
    if ((uint)(stop - start) != candidate_len) return 0;
    for (uint i = 0; i < candidate_len; ++i)
        if (target_bytes[start + i] != candidate[i]) return 0;
    return 1;
}

inline int rulestripper_target_find(
    __private const uchar *candidate, uint candidate_len,
    __global const ulong *target_hashes, __global const uint *target_ids,
    uint target_mask, __global const uchar *target_bytes,
    __global const ulong *target_offsets) {
    if (!candidate_len) return -1;
    ulong hash = fnv63_word(candidate, candidate_len);
    ulong wanted = hash + 1UL;
    uint slot = (uint)(hash & (ulong)target_mask);
    for (uint probe = 0; probe <= target_mask; ++probe) {
        ulong value = target_hashes[slot];
        if (value == 0UL) return -1;
        /* A lock is a transient occupied slot. The build pass has completed
           before lookups begin, but treating it as occupied also keeps this
           helper safe if the launch order is changed later. */
        if (value == RULESTRIP_TARGET_LOCK) {
            slot = (slot + 1U) & target_mask;
            continue;
        }
        if (value == wanted) {
            uint target_index = target_ids[slot];
            if (rulestripper_target_equal(candidate, candidate_len, target_index,
                                           target_bytes, target_offsets))
                return (int)target_index;
        }
        slot = (slot + 1U) & target_mask;
    }
    return -1;
}

__kernel void rulestripper_target_build(
    __global const uchar *target_bytes, __global const ulong *target_offsets,
    uint target_count, volatile __global ulong *target_hashes,
    volatile __global uint *target_ids, uint target_mask) {
    uint index = get_global_id(0);
    if (index >= target_count) return;
    ulong start = target_offsets[index];
    ulong stop = target_offsets[index + 1U];
    ulong length64 = stop - start;
    if (!length64 || length64 > MAX_WORD_LEN) return;
    uint length = (uint)length64;
    uchar word[MAX_WORD_LEN];
    for (uint i = 0; i < length; ++i) word[i] = target_bytes[start + i];
    ulong hash = fnv63_word(word, length);
    ulong wanted = hash + 1UL;
    uint slot = (uint)(hash & (ulong)target_mask);
    for (uint probe = 0; probe <= target_mask; ++probe) {
        ulong old = atom_cmpxchg(&target_hashes[slot], 0UL, RULESTRIP_TARGET_LOCK);
        if (old == 0UL) {
            target_ids[slot] = index;
            mem_fence(CLK_GLOBAL_MEM_FENCE);
            atom_xchg(&target_hashes[slot], wanted);
            return;
        }
        if (old == RULESTRIP_TARGET_LOCK) {
            /* Do not spin on another work-item: advance the probe sequence.
               Concurrent duplicates may occupy a second slot, which is safe
               because lookup resolves hash collisions with full byte equality. */
            slot = (slot + 1U) & target_mask;
            continue;
        }
        if (old == wanted) {
            uint existing = target_ids[slot];
            ulong existing_start = target_offsets[existing];
            ulong existing_stop = target_offsets[existing + 1U];
            if ((uint)(existing_stop - existing_start) == length) {
                uint equal = 1U;
                for (uint i = 0; i < length; ++i) {
                    if (target_bytes[existing_start + i] != word[i]) { equal = 0U; break; }
                }
                if (equal) return;
            }
        }
        slot = (slot + 1U) & target_mask;
    }
}

inline void rulestripper_try_emit(
    __private const uchar *stem, uint stem_len,
    __private const uchar *candidate, uint candidate_len,
    __private const uchar *chain, uint chain_len, uchar mode,
    uint base_index, uint min_stem_len, uint scratch_slot,
    __global const ulong *target_hashes, __global const uint *target_ids,
    uint target_mask, __global const uchar *target_bytes,
    __global const ulong *target_offsets, __global uchar *scratch,
    volatile __global uint *output_cursor, volatile __global uint *overflow,
    __global uchar *output, uint output_capacity,
    volatile __global uint *dedup_tags, __global uchar *dedup_arena,
    uint dedup_arena_capacity, volatile __global uint *dedup_arena_cursor,
    uint dedup_mask, volatile __global uint *dedup_disabled,
    volatile __global uint *stats) {
    if (candidate_len < min_stem_len || candidate_len > MAX_WORD_LEN ||
        !chain_len || chain_len > MAX_RULE_BYTES) return;
    int target_index = rulestripper_target_find(
        candidate, candidate_len, target_hashes, target_ids, target_mask,
        target_bytes, target_offsets
    );
    if (target_index < 0) return;
    __global uchar *expected = scratch + ((ulong)scratch_slot * (ulong)MAX_WORD_LEN);
    for (uint i = 0; i < candidate_len; ++i) expected[i] = candidate[i];
    emit_record(output_cursor, overflow, output, output_capacity,
                (uint)target_index, mode, stem, stem_len, chain, chain_len,
                expected, candidate_len, dedup_tags, dedup_arena,
                dedup_arena_capacity, dedup_arena_cursor, dedup_mask,
                dedup_disabled, stats);
}

inline uchar rulestripper_digit36(uint value) {
    return value < 10U ? (uchar)('0' + value) : (uchar)('A' + value - 10U);
}

inline int rulestripper_safe_argument(uchar value) {
    return value >= 33U && value <= 126U && value != (uchar)'\\';
}

__kernel void rulestripper_forward_generate(
    __global const uchar *base_bytes, __global const uint *base_offsets,
    uint batch_count, uint global_start, uint min_stem_len,
    uint max_depth, uint exclude_aggressive_truncation,
    __global const ulong *target_hashes, __global const uint *target_ids,
    uint target_mask, __global const uchar *target_bytes,
    __global const ulong *target_offsets, __global uchar *scratch,
    volatile __global uint *output_cursor, volatile __global uint *overflow,
    __global uchar *output, uint output_capacity,
    volatile __global uint *dedup_tags, __global uchar *dedup_arena,
    uint dedup_arena_capacity, volatile __global uint *dedup_arena_cursor,
    uint dedup_mask, volatile __global uint *dedup_disabled,
    volatile __global uint *stats) {
    uint tid = get_global_id(0);
    if (tid >= batch_count) return;
    uint start = base_offsets[tid];
    uint stop = base_offsets[tid + 1U];
    uint length = stop - start;
    if (length < min_stem_len || length > MAX_WORD_LEN) return;

    uchar stem[MAX_WORD_LEN];
    uchar candidate[MAX_WORD_LEN];
    uchar chain[MAX_RULE_BYTES];
    for (uint i = 0; i < length; ++i) stem[i] = base_bytes[start + i];
    uint base_index = global_start + tid;
    uint chain_len = 0U;
    uint candidate_len = 0U;

    if (max_depth >= 1U) {
        /* Swap: first pair, final pair and every indexed transposition in 0..9. */
        if (length >= 2U) {
            for (uint i = 0; i < length; ++i) candidate[i] = stem[i];
            uchar c = candidate[0]; candidate[0] = candidate[1]; candidate[1] = c;
            chain_len = 0U; append_token(chain, &chain_len, 'k', 0, 0, 1);
            rulestripper_try_emit(stem, length, candidate, length, chain, chain_len, 3,
                base_index, min_stem_len, tid, target_hashes, target_ids, target_mask,
                target_bytes, target_offsets, scratch, output_cursor, overflow, output,
                output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                dedup_arena_cursor, dedup_mask, dedup_disabled, stats);

            for (uint i = 0; i < length; ++i) candidate[i] = stem[i];
            c = candidate[length-1U]; candidate[length-1U] = candidate[length-2U]; candidate[length-2U] = c;
            chain_len = 0U; append_token(chain, &chain_len, 'K', 0, 0, 1);
            rulestripper_try_emit(stem, length, candidate, length, chain, chain_len, 4,
                base_index, min_stem_len, tid, target_hashes, target_ids, target_mask,
                target_bytes, target_offsets, scratch, output_cursor, overflow, output,
                output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                dedup_arena_cursor, dedup_mask, dedup_disabled, stats);
        }
        uint pos_limit = min(length, 10U);
        for (uint a = 0; a < pos_limit; ++a) {
            for (uint b = a + 1U; b < pos_limit; ++b) {
                for (uint i = 0; i < length; ++i) candidate[i] = stem[i];
                uchar c = candidate[a]; candidate[a] = candidate[b]; candidate[b] = c;
                chain_len = 0U;
                append_token(chain, &chain_len, '*', rulestripper_digit36(a), rulestripper_digit36(b), 3);
                rulestripper_try_emit(stem, length, candidate, length, chain, chain_len, 5,
                    base_index, min_stem_len, tid, target_hashes, target_ids, target_mask,
                    target_bytes, target_offsets, scratch, output_cursor, overflow, output,
                    output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                    dedup_arena_cursor, dedup_mask, dedup_disabled, stats);
            }
        }

        /* Character duplication: q, zN and ZN. */
        if (length * 2U <= MAX_WORD_LEN) {
            candidate_len = length * 2U;
            for (uint i = 0; i < length; ++i) {
                candidate[i*2U] = stem[i]; candidate[i*2U+1U] = stem[i];
            }
            chain_len = 0U; append_token(chain, &chain_len, 'q', 0, 0, 1);
            rulestripper_try_emit(stem, length, candidate, candidate_len, chain, chain_len, 6,
                base_index, min_stem_len, tid, target_hashes, target_ids, target_mask,
                target_bytes, target_offsets, scratch, output_cursor, overflow, output,
                output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                dedup_arena_cursor, dedup_mask, dedup_disabled, stats);
        }
        for (uint n = 1U; n <= 9U && length + n <= MAX_WORD_LEN; ++n) {
            candidate_len = length + n;
            for (uint i = 0; i < n; ++i) candidate[i] = stem[0];
            for (uint i = 0; i < length; ++i) candidate[n+i] = stem[i];
            chain_len = 0U; append_token(chain, &chain_len, 'z', rulestripper_digit36(n), 0, 2);
            rulestripper_try_emit(stem, length, candidate, candidate_len, chain, chain_len, 7,
                base_index, min_stem_len, tid, target_hashes, target_ids, target_mask,
                target_bytes, target_offsets, scratch, output_cursor, overflow, output,
                output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                dedup_arena_cursor, dedup_mask, dedup_disabled, stats);

            for (uint i = 0; i < length; ++i) candidate[i] = stem[i];
            for (uint i = 0; i < n; ++i) candidate[length+i] = stem[length-1U];
            chain_len = 0U; append_token(chain, &chain_len, 'Z', rulestripper_digit36(n), 0, 2);
            rulestripper_try_emit(stem, length, candidate, candidate_len, chain, chain_len, 8,
                base_index, min_stem_len, tid, target_hashes, target_ids, target_mask,
                target_bytes, target_offsets, scratch, output_cursor, overflow, output,
                output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                dedup_arena_cursor, dedup_mask, dedup_disabled, stats);
        }

        /* Per-position byte arithmetic and bit shifts. */
        for (uint pos = 0; pos < pos_limit; ++pos) {
            for (uint kind = 0; kind < 4U; ++kind) {
                for (uint i = 0; i < length; ++i) candidate[i] = stem[i];
                uchar op = kind == 0U ? (uchar)'+' : kind == 1U ? (uchar)'-' : kind == 2U ? (uchar)'L' : (uchar)'R';
                if (kind == 0U) candidate[pos] = (uchar)(candidate[pos] + 1U);
                else if (kind == 1U) candidate[pos] = (uchar)(candidate[pos] - 1U);
                else if (kind == 2U) candidate[pos] = (uchar)(candidate[pos] << 1U);
                else candidate[pos] = (uchar)(candidate[pos] >> 1U);
                chain_len = 0U; append_token(chain, &chain_len, op, rulestripper_digit36(pos), 0, 2);
                rulestripper_try_emit(stem, length, candidate, length, chain, chain_len, 9,
                    base_index, min_stem_len, tid, target_hashes, target_ids, target_mask,
                    target_bytes, target_offsets, scratch, output_cursor, overflow, output,
                    output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                    dedup_arena_cursor, dedup_mask, dedup_disabled, stats);
            }
        }

        /* Uniform multi-position +N / -N chains. */
        for (uint count = 1U; count <= pos_limit && count <= max_depth; ++count) {
            for (uint sign = 0; sign < 2U; ++sign) {
                for (uint i = 0; i < length; ++i) candidate[i] = stem[i];
                chain_len = 0U;
                for (uint pos = 0; pos < count; ++pos) {
                    candidate[pos] = sign == 0U ? (uchar)(candidate[pos] + 1U) : (uchar)(candidate[pos] - 1U);
                    append_token(chain, &chain_len, sign == 0U ? (uchar)'+' : (uchar)'-',
                                 rulestripper_digit36(pos), 0, 2);
                }
                rulestripper_try_emit(stem, length, candidate, length, chain, chain_len, 10,
                    base_index, min_stem_len, tid, target_hashes, target_ids, target_mask,
                    target_bytes, target_offsets, scratch, output_cursor, overflow, output,
                    output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                    dedup_arena_cursor, dedup_mask, dedup_disabled, stats);
            }
        }

        /* Repeat the complete BASE word pN times (N additional copies). */
        for (uint n = 1U; n <= 8U && length * (n + 1U) <= MAX_WORD_LEN; ++n) {
            candidate_len = length * (n + 1U);
            for (uint i = 0; i < candidate_len; ++i) candidate[i] = stem[i % length];
            chain_len = 0U; append_token(chain, &chain_len, 'p', rulestripper_digit36(n), 0, 2);
            rulestripper_try_emit(stem, length, candidate, candidate_len, chain, chain_len, 11,
                base_index, min_stem_len, tid, target_hashes, target_ids, target_mask,
                target_bytes, target_offsets, scratch, output_cursor, overflow, output,
                output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                dedup_arena_cursor, dedup_mask, dedup_disabled, stats);
        }

        /* Separator title case. */
        const uchar separators[4] = {'-', '_', ' ', '.'};
        for (uint sep_index = 0; sep_index < 4U; ++sep_index) {
            uchar separator = separators[sep_index];
            int upper_next = 1;
            for (uint i = 0; i < length; ++i) {
                uchar c = stem[i];
                if (c == separator) { candidate[i] = c; upper_next = 1; }
                else { candidate[i] = upper_next ? upper_ascii(c) : lower_ascii(c); upper_next = 0; }
            }
            chain_len = 0U; append_token(chain, &chain_len, 'e', separator, 0, 2);
            rulestripper_try_emit(stem, length, candidate, length, chain, chain_len, 12,
                base_index, min_stem_len, tid, target_hashes, target_ids, target_mask,
                target_bytes, target_offsets, scratch, output_cursor, overflow, output,
                output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                dedup_arena_cursor, dedup_mask, dedup_disabled, stats);
        }

        /* Purge every occurrence of each distinct printable BASE byte. */
        for (uint pos = 0; pos < length; ++pos) {
            uchar remove = stem[pos];
            if (!rulestripper_safe_argument(remove)) continue;
            uint seen_before = 0U;
            for (uint prior = 0; prior < pos; ++prior) if (stem[prior] == remove) { seen_before = 1U; break; }
            if (seen_before) continue;
            candidate_len = 0U;
            for (uint i = 0; i < length; ++i) if (stem[i] != remove) candidate[candidate_len++] = stem[i];
            chain_len = 0U; append_token(chain, &chain_len, '@', remove, 0, 2);
            rulestripper_try_emit(stem, length, candidate, candidate_len, chain, chain_len, 13,
                base_index, min_stem_len, tid, target_hashes, target_ids, target_mask,
                target_bytes, target_offsets, scratch, output_cursor, overflow, output,
                output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                dedup_arena_cursor, dedup_mask, dedup_disabled, stats);
        }
    }

    /* Range extract/omit and position truncation can be filtered by the same policy. */
    if (max_depth >= 1U) {
        if (!exclude_aggressive_truncation) {
            for (uint count = 1U; count <= 9U && count <= length; ++count) {
                if (count >= min_stem_len && count < length) {
                    candidate_len = count;
                    for (uint i = 0; i < candidate_len; ++i) candidate[i] = stem[i];
                    chain_len = 0U; append_token(chain, &chain_len, '\'', rulestripper_digit36(count), 0, 2);
                    rulestripper_try_emit(stem, length, candidate, candidate_len, chain, chain_len, 14,
                        base_index, min_stem_len, tid, target_hashes, target_ids, target_mask,
                        target_bytes, target_offsets, scratch, output_cursor, overflow, output,
                        output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                        dedup_arena_cursor, dedup_mask, dedup_disabled, stats);
                }
            }
        }

        if (!exclude_aggressive_truncation) {
            uint starts = min(length, 10U);
            for (uint start_pos = 0; start_pos < starts; ++start_pos) {
                uint max_count = min(9U, length - start_pos);
                for (uint count = min_stem_len; count <= max_count; ++count) {
                    candidate_len = count;
                    for (uint i = 0; i < count; ++i) candidate[i] = stem[start_pos+i];
                    chain_len = 0U; append_token(chain, &chain_len, 'x',
                        rulestripper_digit36(start_pos), rulestripper_digit36(count), 3);
                    rulestripper_try_emit(stem, length, candidate, candidate_len, chain, chain_len, 15,
                        base_index, min_stem_len, tid, target_hashes, target_ids, target_mask,
                        target_bytes, target_offsets, scratch, output_cursor, overflow, output,
                        output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                        dedup_arena_cursor, dedup_mask, dedup_disabled, stats);
                }
            }

            uint starts_omit = min(length, 10U);
            for (uint start_pos = 0; start_pos < starts_omit; ++start_pos) {
                uint max_omit = min(9U, length - start_pos);
                for (uint omit_count = 1U; omit_count <= max_omit; ++omit_count) {
                    candidate_len = length - omit_count;
                    if (candidate_len < min_stem_len || start_pos + omit_count > 10U) continue;
                    uint write = 0U;
                    for (uint i = 0; i < length; ++i)
                        if (i < start_pos || i >= start_pos + omit_count) candidate[write++] = stem[i];
                    chain_len = 0U; append_token(chain, &chain_len, 'O',
                        rulestripper_digit36(start_pos), rulestripper_digit36(omit_count), 3);
                    rulestripper_try_emit(stem, length, candidate, candidate_len, chain, chain_len, 16,
                        base_index, min_stem_len, tid, target_hashes, target_ids, target_mask,
                        target_bytes, target_offsets, scratch, output_cursor, overflow, output,
                        output_capacity, dedup_tags, dedup_arena, dedup_arena_capacity,
                        dedup_arena_cursor, dedup_mask, dedup_disabled, stats);
                }
            }
        }
    }
}
"""



class Stage0GPUNative:
    """One-device native Stage-0 generator with bounded host/device batches."""

    HEADER_SIZE = 10
    DEFAULT_OUTPUT_BYTES = 16 * 1024 * 1024
    MAX_OUTPUT_BYTES = 256 * 1024 * 1024
    MAX_KERNEL_DEPTH = 32
    DEFAULT_DEDUP_SLOTS = 1 << 22
    DEFAULT_DEDUP_ARENA_BYTES = 128 * 1024 * 1024
    MAX_DEDUP_VRAM_BYTES = 144 * 1024 * 1024
    DEDUP_STATS_COUNT = 9

    def __init__(self, device_spec=None, *, profiling=False, local_size=32,
                 max_word_len=64, allow_non_ascii=False, extended_rulestripper=False):
        import pyopencl as cl
        from .devices import get_device_by_spec
        self.cl = cl
        self.profiling = bool(profiling)
        self.max_word_len = int(max_word_len)
        if self.max_word_len < 64 or self.max_word_len > 256:
            raise ValueError("GPU-native max_word_len must be between 64 and 256 bytes")
        self.allow_non_ascii = bool(allow_non_ascii)
        self.extended_rulestripper = bool(extended_rulestripper)
        self.forward_kernel = None
        self.target_build_kernel = None
        self._target_buffers = {}
        self.context_create_ms = 0.0
        self.queue_create_ms = 0.0
        self.program_build_ms = 0.0
        self.base_upload_ms = 0.0
        self.base_upload_bytes = 0
        self.device = self.context = self.queue = self.program = self.kernel = None
        self._base_buf = None
        self._base_key = None
        self._batch_buffers = {}
        self._batch_buffer_sizes = {}
        self._batch_buffer_allocations = 0
        self._batch_buffer_reuses = 0
        self._dedup_tags_buf = None
        self._dedup_arena_buf = None
        self._dedup_arena_cursor_buf = None
        self._dedup_disabled_buf = None
        self._dedup_slots = 0
        self._dedup_arena_capacity = 0
        self._dedup_initialized = False
        self._dedup_disabled_host = False
        self.dedup_init_ms = 0.0
        self.requested_local_size = max(1, int(local_size or 32))
        self.local_size = self.requested_local_size
        try:
            self.device = get_device_by_spec(device_spec)
            _phase_started = time.perf_counter()
            self.context = cl.Context([self.device])
            self.context_create_ms = (time.perf_counter() - _phase_started) * 1000.0
            queue_props = (cl.command_queue_properties.PROFILING_ENABLE if self.profiling else 0)
            _phase_started = time.perf_counter()
            self.queue = cl.CommandQueue(self.context, properties=queue_props)
            self.queue_create_ms = (time.perf_counter() - _phase_started) * 1000.0
            # Some OpenCL drivers print informational build notes (for example,
            # "non-empty compiler output") through PyOpenCL's CompilerWarning.
            # Keep the run log quiet for this known-benign warning only; build
            # errors still propagate from Program.build() as exceptions.
            _phase_started = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter(
                    "ignore", category=getattr(cl, "CompilerWarning", UserWarning)
                )
                source = _STAGE0_NATIVE_KERNEL
                if self.extended_rulestripper:
                    source += "\n" + _RULESTRIPPER_NATIVE_KERNEL
                options = [
                    "-cl-std=CL1.2",
                    # Suppress the driver's benign compiler-warning banner
                    # (for example, "1 warning generated.") for this kernel
                    # build. OpenCL build failures still raise normally.
                    "-w",
                    f"-DMAX_WORD_LEN={self.max_word_len}",
                    f"-DSTAGE0_ALLOW_NON_ASCII={1 if self.allow_non_ascii else 0}",
                    f"-DSTAGE0_EXTENDED_RULESTRIPPER={1 if self.extended_rulestripper else 0}",
                ]
                self.program = cl.Program(self.context, source).build(options=options)
            self.program_build_ms = (time.perf_counter() - _phase_started) * 1000.0
            self.kernel = self.program.stage0_native_generate
            if self.extended_rulestripper:
                self.forward_kernel = self.program.rulestripper_forward_generate
                self.target_build_kernel = self.program.rulestripper_target_build
            self.max_alloc = int(self.device.get_info(cl.device_info.MAX_MEM_ALLOC_SIZE))
            self.global_mem = int(self.device.get_info(cl.device_info.GLOBAL_MEM_SIZE))
            try:
                kernel_limit = int(self.kernel.get_work_group_info(
                    cl.kernel_work_group_info.WORK_GROUP_SIZE, self.device,
                ))
            except Exception:
                kernel_limit = int(self.device.get_info(cl.device_info.MAX_WORK_GROUP_SIZE))
            try:
                work_item_limits = tuple(int(v) for v in self.device.get_info(
                    cl.device_info.MAX_WORK_ITEM_SIZES,
                ))
                dimension_limit = work_item_limits[1] if len(work_item_limits) > 1 else kernel_limit
            except Exception:
                dimension_limit = kernel_limit
            self.local_size = max(1, min(self.requested_local_size, kernel_limit, dimension_limit))
            try:
                self.preferred_work_group_multiple = int(self.kernel.get_work_group_info(
                    cl.kernel_work_group_info.PREFERRED_WORK_GROUP_SIZE_MULTIPLE, self.device,
                ))
            except Exception:
                self.preferred_work_group_multiple = 0
        except Exception:
            self.close()
            raise

    def close(self):
        try:
            if self.queue is not None:
                self.queue.finish()
        except Exception:
            pass
        if self._base_buf is not None:
            try: self._base_buf.release()
            except Exception: pass
            self._base_buf = None
        for name in ("_dedup_tags_buf", "_dedup_arena_buf",
                     "_dedup_arena_cursor_buf", "_dedup_disabled_buf"):
            obj = getattr(self, name, None)
            if obj is not None:
                try: obj.release()
                except Exception: pass
                setattr(self, name, None)
        self._dedup_initialized = False
        for obj in self._target_buffers.values():
            try: obj.release()
            except Exception: pass
        self._target_buffers.clear()
        for obj in self._batch_buffers.values():
            try: obj.release()
            except Exception: pass
        self._batch_buffers.clear()
        self._batch_buffer_sizes.clear()
        for name in ("kernel", "program", "queue", "context"):
            obj = getattr(self, name, None)
            if obj is not None:
                try: obj.release()
                except Exception: pass
                setattr(self, name, None)

    def _ensure_base(self, membership):
        if not all(hasattr(membership, field) for field in ("table", "capacity", "size", "mask")):
            raise TypeError("GPU-native Stage 0 requires a compact uint64 BASE membership table")
        key = (getattr(membership, "shared_name", None), id(membership.table),
               int(membership.capacity), int(membership.size))
        if key == self._base_key and self._base_buf is not None:
            return int(membership.mask)
        if self._base_buf is not None:
            self._base_buf.release()
            self._base_buf = None
        host = np.frombuffer(membership.table, dtype=np.uint64)
        if host.nbytes > self.max_alloc or host.nbytes > self.global_mem * 0.5:
            raise MemoryError("Stage-0 BASE exact index exceeds the conservative VRAM budget")
        mf = self.cl.mem_flags
        upload_started = time.perf_counter()
        self._base_buf = self.cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=host)
        self.base_upload_ms = (time.perf_counter() - upload_started) * 1000.0
        self.base_upload_bytes = int(host.nbytes)
        self._base_key = key
        return int(membership.mask)

    def _ensure_dedup_buffers(self):
        """Allocate exact byte-comparison GPU deduplication within a 144 MiB budget.

        The table stores a 32-bit arena offset (zero means empty); collisions
        are resolved by comparing the complete rule bytes in the arena. This
        is exact deduplication, not a probabilistic fingerprint. If allocation
        or capacity is exhausted, the kernel switches to raw verified records
        and the host set remains the lossless fallback.
        """
        if self._dedup_tags_buf is not None:
            return
        slots = self.DEFAULT_DEDUP_SLOTS
        budget = min(self.MAX_DEDUP_VRAM_BYTES, max(32 * 1024 * 1024, int(self.global_mem * 0.02)))
        min_arena = 8 * 1024 * 1024
        while slots > (1 << 18) and (slots * 4 + min_arena + 8) > budget:
            slots >>= 1
        table_bytes = slots * 4
        arena_capacity = min(
            self.DEFAULT_DEDUP_ARENA_BYTES,
            self.max_alloc,
            max(0, budget - table_bytes - 8),
        )
        arena_capacity = (arena_capacity // (1024 * 1024)) * (1024 * 1024)
        if arena_capacity < min_arena:
            raise MemoryError("Insufficient VRAM budget for exact Stage-0 deduplication")

        mf = self.cl.mem_flags
        # Driver allocation can fail due to fragmentation even when reported
        # global free memory is sufficient; progressively shrink the arena.
        while arena_capacity >= min_arena:
            allocated = []
            try:
                tags = self.cl.Buffer(self.context, mf.READ_WRITE, size=table_bytes)
                allocated.append(tags)
                arena = self.cl.Buffer(self.context, mf.READ_WRITE, size=arena_capacity)
                allocated.append(arena)
                arena_cursor = self.cl.Buffer(self.context, mf.READ_WRITE, size=4)
                allocated.append(arena_cursor)
                disabled = self.cl.Buffer(self.context, mf.READ_WRITE, size=4)
                allocated.append(disabled)
                self._dedup_tags_buf = tags
                self._dedup_arena_buf = arena
                self._dedup_arena_cursor_buf = arena_cursor
                self._dedup_disabled_buf = disabled
                self._dedup_slots = slots
                self._dedup_arena_capacity = arena_capacity
                self._dedup_initialized = False
                return
            except Exception:
                for obj in reversed(allocated):
                    try:
                        obj.release()
                    except Exception:
                        pass
                arena_capacity //= 2
                arena_capacity = (arena_capacity // (1024 * 1024)) * (1024 * 1024)
        raise MemoryError("Unable to allocate bounded Stage-0 exact dedup buffers")

    def _reset_dedup(self, *, disabled=False):
        """Clear the exact chain index and reset its arena cursor."""
        self._ensure_dedup_buffers()
        zero = np.uint32(0)
        one = np.uint32(1 if disabled else 0)
        events = [
            self.cl.enqueue_fill_buffer(self.queue, self._dedup_tags_buf, zero, 0, self._dedup_slots * 4),
            self.cl.enqueue_fill_buffer(self.queue, self._dedup_arena_cursor_buf, zero, 0, 4),
            self.cl.enqueue_fill_buffer(self.queue, self._dedup_disabled_buf, one, 0, 4),
        ]
        for event in events:
            event.wait()
        self._dedup_initialized = True
        self._dedup_disabled_host = bool(disabled)

    def begin_run(self):
        """Reset persistent GPU dedup state for one complete Stage-0 pass."""
        started = time.perf_counter()
        self._reset_dedup(disabled=False)
        self.dedup_init_ms = (time.perf_counter() - started) * 1000.0

    def disable_dedup_for_retry(self):
        """Disable persistent dedup after an output overflow, preserving results."""
        if not self._dedup_initialized:
            return
        self._reset_dedup(disabled=True)

    @staticmethod
    def _wordlist_parts(words):
        # SharedWordList is the legacy Latin-1 carrier used by Rulest;
        # PackedWordBuffer is the UTF-8 byte arena used by standalone tools.
        if (hasattr(words, "_data_shm") and hasattr(words, "_offsets") and
                getattr(words, "word_encoding", None) == "latin-1"):
            return words._data_shm.buf, words._offsets
        if (hasattr(words, "data_shm") and hasattr(words, "_offsets") and
                hasattr(words, "word_count")):
            return words.data_shm.buf, words._offsets
        raise TypeError("GPU-native Stage 0 requires a packed shared-memory wordlist")

    def _ensure_batch_buffer(self, name, flags, required_size, *, round_allocation=True):
        """Reuse a device batch buffer until the requested capacity grows.

        Stage 0 processes thousands of similarly-sized batches. Recreating
        OpenCL allocations per batch was unnecessary driver overhead; buffers
        are retained for the lifetime of this short-lived Stage-0 context.
        """
        required_size = max(4, int(required_size))
        current = self._batch_buffers.get(name)
        current_size = int(self._batch_buffer_sizes.get(name, 0))
        if current is not None and current_size >= required_size:
            self._batch_buffer_reuses += 1
            return current, False
        if current is not None:
            try:
                current.release()
            except Exception:
                pass
        allocation_size = required_size
        if round_allocation:
            allocation_size = 1 << (required_size - 1).bit_length()
            if allocation_size > self.max_alloc:
                allocation_size = required_size
        if allocation_size > self.max_alloc:
            raise MemoryError(
                f"Stage-0 {name} buffer ({allocation_size:,} bytes) exceeds OpenCL max allocation "
                f"({self.max_alloc:,} bytes)"
            )
        buffer = self.cl.Buffer(self.context, flags, size=allocation_size)
        self._batch_buffers[name] = buffer
        self._batch_buffer_sizes[name] = allocation_size
        self._batch_buffer_allocations += 1
        return buffer, True

    @staticmethod
    def _event_ms(event):
        """Return device-side event duration in milliseconds when profiling is enabled."""
        if event is None:
            return 0.0
        try:
            profile = event.profile
            return max(0.0, (int(profile.end) - int(profile.start)) / 1_000_000.0)
        except Exception:
            return 0.0

    def submit_batch(self, target_words, membership, start, stop, *, min_stem_len=4,
                     max_prefix=8, max_suffix=8, max_ambiguous=3, max_depth=8,
                     enable_insert=False, enable_extended=False, output_capacity=None):
        """Enqueue H2D transfers, the native kernel, and small control readbacks.

        The returned pending object owns every host/device buffer until
        collect_batch() finishes. This permits the caller to enqueue the next
        batch before doing Python-side validation of the previous batch.
        """
        cl = self.cl
        total_started = time.perf_counter()
        data, offsets = self._wordlist_parts(target_words)
        batch_count = int(stop - start)
        if batch_count <= 0:
            return {
                "empty": True, "start": int(start), "stop": int(stop),
                "profile": {"host_prepare_ms": 0.0, "buffer_alloc_ms": 0.0,
                            "enqueue_ms": 0.0, "h2d_word_bytes": 0,
                            "h2d_offsets_bytes": 0},
            }
        base_mask = self._ensure_base(membership)
        self._ensure_dedup_buffers()
        if not self._dedup_initialized:
            self.begin_run()
        prepare_started = time.perf_counter()
        byte_start = int(offsets[start])
        byte_end = int(offsets[stop])
        host_bytes = memoryview(data)[byte_start:byte_end]
        source_offsets = np.frombuffer(
            offsets, dtype=np.uint64, count=batch_count + 1, offset=start * 8,
        )
        local_offsets = np.empty(batch_count + 1, dtype=np.uint32)
        np.subtract(source_offsets, np.uint64(byte_start), out=local_offsets, casting="unsafe")
        if int(local_offsets[-1]) > 0xFFFFFFFF:
            host_bytes.release()
            raise OverflowError("Stage-0 GPU batch exceeds the 32-bit OpenCL offset range")

        capacity = int(output_capacity or self.DEFAULT_OUTPUT_BYTES)
        capacity = max(1024 * 1024, min(capacity, self.MAX_OUTPUT_BYTES, self.max_alloc))
        reserve = int(self.global_mem * 0.65)
        if len(host_bytes) + capacity + local_offsets.nbytes + 4096 > reserve:
            capacity = max(1024 * 1024, min(
                capacity, reserve - len(host_bytes) - local_offsets.nbytes - 4096
            ))
        fallback_words = np.empty((batch_count + 31) // 32, dtype=np.uint32)
        host_prepare_ms = (time.perf_counter() - prepare_started) * 1000.0
        profile = {
            "start": int(start), "stop": int(stop), "words": batch_count,
            "target_bytes": int(len(host_bytes)), "h2d_word_bytes": int(len(host_bytes)),
            "h2d_offsets_bytes": int(local_offsets.nbytes), "output_capacity_bytes": int(capacity),
            "host_prepare_ms": host_prepare_ms,
        }
        alloc_started = time.perf_counter()
        mf = cl.mem_flags
        allocations_before = self._batch_buffer_allocations
        reuses_before = self._batch_buffer_reuses
        try:
            word_buf, _ = self._ensure_batch_buffer(
                "word", mf.READ_ONLY, max(1, len(host_bytes)),
            )
            offsets_buf, _ = self._ensure_batch_buffer(
                "offsets", mf.READ_ONLY, local_offsets.nbytes,
            )
            cursor_buf, _ = self._ensure_batch_buffer("cursor", mf.READ_WRITE, 4, round_allocation=False)
            overflow_buf, _ = self._ensure_batch_buffer("overflow", mf.READ_WRITE, 4, round_allocation=False)
            output_buf, _ = self._ensure_batch_buffer(
                "output", mf.WRITE_ONLY, capacity, round_allocation=False,
            )
            fallback_buf, _ = self._ensure_batch_buffer(
                "fallback", mf.READ_WRITE, fallback_words.nbytes,
            )
            stats_host = np.zeros(self.DEDUP_STATS_COUNT, dtype=np.uint32)
            stats_host[8] = 1 if self.profiling else 0
            arena_cursor_host = np.empty(1, dtype=np.uint32) if self.profiling else None
            dedup_disabled_host = np.empty(1, dtype=np.uint32) if self.profiling else None
            stats_buf, _ = self._ensure_batch_buffer(
                "stats", mf.READ_WRITE, stats_host.nbytes, round_allocation=False,
            )
            profile["buffer_alloc_ms"] = (time.perf_counter() - alloc_started) * 1000.0
            profile["buffer_allocations_total"] = self._batch_buffer_allocations - allocations_before
            profile["buffer_reuses_total"] = self._batch_buffer_reuses - reuses_before
            profile["batch_buffer_bytes"] = int(sum(self._batch_buffer_sizes.values()))
            profile["dedup_table_bytes"] = int(self._dedup_slots * 4)
            profile["dedup_arena_capacity_bytes"] = int(self._dedup_arena_capacity)
            profile["dedup_control_bytes"] = 8
            profile["dedup_buffers_bytes"] = (
                profile["dedup_table_bytes"] + profile["dedup_arena_capacity_bytes"]
                + profile["dedup_control_bytes"]
            )
            profile["dedup_slots"] = int(self._dedup_slots)
            profile["base_buffer_bytes"] = int(self.base_upload_bytes)
            profile["device_buffer_bytes"] = (
                profile["batch_buffer_bytes"] + profile["dedup_buffers_bytes"]
                + profile["base_buffer_bytes"]
            )

            enqueue_started = time.perf_counter()
            word_upload = cl.enqueue_copy(
                self.queue, word_buf, host_bytes, is_blocking=False,
            )
            offsets_upload = cl.enqueue_copy(
                self.queue, offsets_buf, local_offsets, is_blocking=False,
            )
            zero_pattern = np.uint32(0)
            cursor_zero = cl.enqueue_fill_buffer(self.queue, cursor_buf, zero_pattern, 0, 4)
            overflow_zero = cl.enqueue_fill_buffer(self.queue, overflow_buf, zero_pattern, 0, 4)
            fallback_zero = cl.enqueue_fill_buffer(
                self.queue, fallback_buf, zero_pattern, 0, fallback_words.nbytes,
            )
            stats_upload = cl.enqueue_copy(
                self.queue, stats_buf, stats_host, is_blocking=False,
            )
            self.kernel.set_args(
                word_buf, offsets_buf, np.uint32(batch_count), np.uint32(start),
                np.uint32(min_stem_len), np.uint32(max_prefix), np.uint32(max_suffix),
                np.uint32(max_ambiguous), np.uint32(max_depth),
                np.uint32(1 if enable_insert else 0), np.uint32(1 if enable_extended else 0),
                self._base_buf, np.uint32(base_mask), cursor_buf, overflow_buf, output_buf,
                np.uint32(capacity), self._dedup_tags_buf, self._dedup_arena_buf,
                np.uint32(self._dedup_arena_capacity), self._dedup_arena_cursor_buf,
                np.uint32(self._dedup_slots - 1), self._dedup_disabled_buf, stats_buf, fallback_buf,
            )
            kernel_event = cl.enqueue_nd_range_kernel(
                self.queue, self.kernel,
                (batch_count, self.local_size), (1, self.local_size),
                wait_for=[word_upload, offsets_upload, cursor_zero, overflow_zero,
                          fallback_zero, stats_upload],
            )
            cursor = np.empty(1, dtype=np.uint32)
            overflow = np.empty(1, dtype=np.uint32)
            cursor_event = cl.enqueue_copy(
                self.queue, cursor, cursor_buf, is_blocking=False, wait_for=[kernel_event],
            )
            overflow_event = cl.enqueue_copy(
                self.queue, overflow, overflow_buf, is_blocking=False, wait_for=[kernel_event],
            )
            fallback_event = cl.enqueue_copy(
                self.queue, fallback_words, fallback_buf, is_blocking=False,
                wait_for=[kernel_event],
            )
            stats_event = None
            arena_cursor_event = None
            dedup_disabled_event = None
            if self.profiling:
                stats_event = cl.enqueue_copy(
                    self.queue, stats_host, stats_buf, is_blocking=False,
                    wait_for=[kernel_event],
                )
                arena_cursor_event = cl.enqueue_copy(
                    self.queue, arena_cursor_host, self._dedup_arena_cursor_buf,
                    is_blocking=False, wait_for=[kernel_event],
                )
                dedup_disabled_event = cl.enqueue_copy(
                    self.queue, dedup_disabled_host, self._dedup_disabled_buf,
                    is_blocking=False, wait_for=[kernel_event],
                )
            profile["enqueue_ms"] = (time.perf_counter() - enqueue_started) * 1000.0
            profile["submit_wall_ms"] = (time.perf_counter() - total_started) * 1000.0
            return {
                "empty": False, "start": int(start), "stop": int(stop),
                "host_bytes": host_bytes, "local_offsets": local_offsets,
                "fallback_words": fallback_words, "cursor": cursor,
                "overflow": overflow, "capacity": capacity,
                "word_buf": word_buf, "offsets_buf": offsets_buf,
                "cursor_buf": cursor_buf, "overflow_buf": overflow_buf,
                "output_buf": output_buf, "fallback_buf": fallback_buf,
                "stats_host": stats_host, "stats_buf": stats_buf,
                "word_upload": word_upload, "offsets_upload": offsets_upload,
                "kernel_event": kernel_event, "cursor_event": cursor_event,
                "overflow_event": overflow_event, "fallback_event": fallback_event,
                "stats_event": stats_event, "arena_cursor_host": arena_cursor_host,
                "arena_cursor_event": arena_cursor_event,
                "dedup_disabled_host": dedup_disabled_host,
                "dedup_disabled_event": dedup_disabled_event, "profile": profile,
            }
        except Exception:
            try: self.queue.finish()
            except Exception: pass
            host_bytes.release()
            raise

    def collect_batch(self, pending):
        """Wait for a submitted batch and copy back only its used output bytes."""
        if pending.get("empty"):
            return b"", np.zeros(0, dtype=np.uint32), 0, pending.get("profile", {})
        cl = self.cl
        profile = pending["profile"]
        collect_started = time.perf_counter()
        try:
            control_started = time.perf_counter()
            pending["fallback_event"].wait()
            if pending["stats_event"] is not None:
                pending["stats_event"].wait()
            if pending["arena_cursor_event"] is not None:
                pending["arena_cursor_event"].wait()
            if pending["dedup_disabled_event"] is not None:
                pending["dedup_disabled_event"].wait()
            profile["control_wait_wall_ms"] = (time.perf_counter() - control_started) * 1000.0
            used = int(pending["cursor"][0])
            overflowed = bool(pending["overflow"][0]) or used > int(pending["capacity"])
            if overflowed:
                # The failed batch output is discarded and retried. Clear the
                # cross-batch exact-rule index and disable device dedup so no
                # already-inserted chain can suppress a retry result.
                self.disable_dedup_for_retry()
                raise BufferError(
                    f"Stage-0 GPU output buffer overflow ({used:,} > {pending['capacity']:,} bytes)"
                )

            output = np.empty(used, dtype=np.uint8)
            output_event = None
            output_started = time.perf_counter()
            if used:
                output_event = cl.enqueue_copy(
                    self.queue, output, pending["output_buf"], is_blocking=False,
                    wait_for=[pending["kernel_event"]],
                )
                if output_event is not None:
                    output_event.wait()
            profile["output_readback_wall_ms"] = (time.perf_counter() - output_started) * 1000.0
            profile["h2d_word_ms"] = self._event_ms(pending["word_upload"])
            profile["h2d_offsets_ms"] = self._event_ms(pending["offsets_upload"])
            profile["h2d_ms"] = profile["h2d_word_ms"] + profile["h2d_offsets_ms"]
            profile["kernel_ms"] = self._event_ms(pending["kernel_event"])
            profile["cursor_readback_ms"] = self._event_ms(pending["cursor_event"])
            profile["overflow_readback_ms"] = self._event_ms(pending["overflow_event"])
            profile["fallback_readback_ms"] = self._event_ms(pending["fallback_event"])
            profile["stats_readback_ms"] = self._event_ms(pending["stats_event"])
            profile["dedup_arena_cursor_readback_ms"] = self._event_ms(pending["arena_cursor_event"])
            profile["dedup_disabled_readback_ms"] = self._event_ms(pending["dedup_disabled_event"])
            profile["dedup_arena_used_bytes"] = (
                int(pending["arena_cursor_host"][0])
                if pending["arena_cursor_host"] is not None else 0
            )
            profile["dedup_arena_capacity_bytes"] = int(self._dedup_arena_capacity)
            profile["control_readback_ms"] = max(
                profile["cursor_readback_ms"], profile["overflow_readback_ms"],
                profile["fallback_readback_ms"], profile["stats_readback_ms"],
                profile["dedup_arena_cursor_readback_ms"], profile["dedup_disabled_readback_ms"],
            )
            stats = pending["stats_host"]
            for i, name in enumerate((
                "gpu_candidates_seen", "gpu_verify_rejected", "gpu_verified_candidates",
                "gpu_dedup_duplicates", "gpu_records_emitted", "gpu_dedup_fallback",
                "gpu_dedup_probes", "gpu_output_overflows",
            )):
                profile[name] = int(stats[i])
            profile["dedup_disabled"] = bool(
                self._dedup_disabled_host
                or (pending["dedup_disabled_host"] is not None and pending["dedup_disabled_host"][0])
            )
            if self.profiling:
                self._dedup_disabled_host = profile["dedup_disabled"]
            profile["output_readback_ms"] = self._event_ms(output_event)
            profile["used_output_bytes"] = used
            profile["collect_wall_ms"] = (time.perf_counter() - collect_started) * 1000.0
            profile["batch_wall_ms"] = profile.get("submit_wall_ms", 0.0) + profile["collect_wall_ms"]
            return output, pending["fallback_words"], used, profile
        finally:
            try: pending["host_bytes"].release()
            except Exception: pass

    def discard_batch(self, pending):
        """Safely release a queued batch whose records will not be consumed."""
        if not pending or pending.get("empty"):
            return
        try:
            self.queue.finish()
        finally:
            try: pending["host_bytes"].release()
            except Exception: pass

    def generate_batch(self, target_words, membership, start, stop, *, min_stem_len=4,
                       max_prefix=8, max_suffix=8, max_ambiguous=3, max_depth=8,
                       enable_insert=False, enable_extended=False,
                       output_capacity=None, profile=None):
        """Synchronous compatibility wrapper around submit/collect."""
        pending = self.submit_batch(
            target_words, membership, start, stop,
            min_stem_len=min_stem_len, max_prefix=max_prefix,
            max_suffix=max_suffix, max_ambiguous=max_ambiguous,
            max_depth=max_depth, enable_insert=enable_insert,
            enable_extended=enable_extended, output_capacity=output_capacity,
        )
        try:
            payload, fallback, used, timings = self.collect_batch(pending)
        except Exception:
            raise
        if profile is not None:
            profile.update(timings)
        return payload, fallback, used

    @classmethod
    def iter_records(cls, payload):
        view = memoryview(payload)
        offset = 0
        total = len(view)
        while offset < total:
            if offset + cls.HEADER_SIZE > total:
                raise ValueError("Truncated GPU-native Stage-0 record header")
            target_index = int.from_bytes(view[offset:offset+4], "little")
            target_mode = int(view[offset+4])
            stem_len = int.from_bytes(view[offset+5:offset+7], "little")
            chain_len = int.from_bytes(view[offset+7:offset+9], "little")
            start = offset + cls.HEADER_SIZE
            stem_end = start + stem_len
            chain_end = stem_end + chain_len
            if chain_end > total:
                raise ValueError("Truncated GPU-native Stage-0 record body")
            yield target_index, target_mode, view[start:stem_end], view[stem_end:chain_end]
            offset = chain_end


def _stage0_profile_summary(batches, *, target_words, processed_words, total_wall_ms,
                            record_count, fallback_count, device, profile_path, host_profile=None):
    phase_fields = (
        "host_prepare_ms", "buffer_alloc_ms", "enqueue_ms", "h2d_word_ms",
        "h2d_offsets_ms", "h2d_ms", "kernel_ms", "control_wait_wall_ms",
        "cursor_readback_ms", "overflow_readback_ms", "fallback_readback_ms",
        "control_readback_ms", "output_readback_wall_ms", "output_readback_ms",
        "cpu_record_consume_ms", "cpu_fallback_ms", "fallback_bitmap_ms",
        "progress_callback_ms", "submit_wall_ms", "collect_wall_ms", "stats_readback_ms",
        "dedup_arena_cursor_readback_ms", "dedup_disabled_readback_ms",
    )
    totals = {
        key: round(sum(float(batch.get(key, 0.0)) for batch in batches), 4)
        for key in phase_fields
    }
    kernel_samples = [float(b.get("kernel_ms", 0.0)) for b in batches]
    h2d_samples = [float(b.get("h2d_ms", 0.0)) for b in batches]
    d2h_samples = [float(b.get("output_readback_ms", 0.0)) for b in batches]
    cpu_consume_samples = [float(b.get("cpu_record_consume_ms", 0.0)) for b in batches]
    submit_samples = [float(b.get("submit_wall_ms", 0.0)) for b in batches]
    prepare_samples = [float(b.get("host_prepare_ms", 0.0)) for b in batches]
    def percentile(values, q):
        if not values:
            return 0.0
        return round(float(np.percentile(np.asarray(values, dtype=np.float64), q)), 4)

    device_info = {}
    if device is not None and getattr(device, "device", None) is not None:
        dev = device.device
        for key, attr in (
            ("name", "name"), ("vendor", "vendor"), ("version", "version"),
            ("driver_version", "driver_version"), ("opencl_c_version", "opencl_c_version"),
        ):
            try:
                device_info[key] = str(getattr(dev, attr))
            except Exception:
                pass
        for key, attr in (("global_mem_bytes", "global_mem_size"),
                          ("max_alloc_bytes", "max_mem_alloc_size"),
                          ("compute_units", "max_compute_units"),
                          ("max_work_group_size", "max_work_group_size")):
            try:
                device_info[key] = int(getattr(dev, attr))
            except Exception:
                pass
        device_info["requested_local_size"] = int(getattr(device, "requested_local_size", 32))
        device_info["local_size"] = int(getattr(device, "local_size", 32))
        device_info["preferred_work_group_multiple"] = int(getattr(device, "preferred_work_group_multiple", 0))
        device_info["batch_buffer_allocations"] = int(getattr(device, "_batch_buffer_allocations", 0))
        device_info["batch_buffer_reuses"] = int(getattr(device, "_batch_buffer_reuses", 0))
        device_info["retained_batch_buffer_bytes"] = int(sum(getattr(device, "_batch_buffer_sizes", {}).values()))
        device_info["dedup_slots"] = int(getattr(device, "_dedup_slots", 0))
        device_info["dedup_table_bytes"] = int(getattr(device, "_dedup_slots", 0) * 4)
        device_info["dedup_arena_capacity_bytes"] = int(getattr(device, "_dedup_arena_capacity", 0))
        device_info["dedup_control_bytes"] = 8 if getattr(device, "_dedup_slots", 0) else 0
        device_info["dedup_buffers_bytes"] = (
            device_info["dedup_table_bytes"] + device_info["dedup_arena_capacity_bytes"]
            + device_info["dedup_control_bytes"]
        )
        device_info["base_device_bytes"] = int(getattr(device, "base_upload_bytes", 0))
        device_info["estimated_resident_buffers_bytes"] = (
            device_info["dedup_buffers_bytes"] + device_info["retained_batch_buffer_bytes"]
            + device_info["base_device_bytes"]
        )
        device_info["dedup_disabled"] = bool(getattr(device, "_dedup_disabled_host", False))

    wall_s = max(1e-9, total_wall_ms / 1000.0)
    report = {
        "schema": "ruleops.stage0-profile.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": device_info,
        "initialization": {
            "context_create_ms": round(float(getattr(device, "context_create_ms", 0.0)), 4),
            "queue_create_ms": round(float(getattr(device, "queue_create_ms", 0.0)), 4),
            "program_build_ms": round(float(getattr(device, "program_build_ms", 0.0)), 4),
            "base_upload_ms": round(float(getattr(device, "base_upload_ms", 0.0)), 4),
            "base_upload_bytes": int(getattr(device, "base_upload_bytes", 0)),
            "dedup_init_ms": round(float(getattr(device, "dedup_init_ms", 0.0)), 4),
        },
        "host_record_profile": dict(host_profile or {}),
        "measurement": {
            "opencl_event_profiling": bool(getattr(device, "profiling", False)),
            "timing_note": (
                "OpenCL event durations are device-side timings. Host wait durations and "
                "CPU callback durations are wall-clock timings. Phase sums can overlap "
                "because Stage-0 now submits the next GPU batch before consuming the prior batch."
            ),
        },
        "summary": {
            "target_words": int(target_words),
            "processed_words": int(processed_words),
            "record_count_from_gpu": int(record_count),
            "cpu_fallback_words": int(fallback_count),
            "batch_count": len(batches),
            "total_wall_ms": round(float(total_wall_ms), 4),
            "effective_words_per_second": round(float(processed_words) / wall_s, 2),
            "records_per_second": round(float(record_count) / wall_s, 2),
            "phase_totals_ms": totals,
            "kernel_ms_p50": percentile(kernel_samples, 50),
            "kernel_ms_p95": percentile(kernel_samples, 95),
            "h2d_ms_p50": percentile(h2d_samples, 50),
            "h2d_ms_p95": percentile(h2d_samples, 95),
            "d2h_ms_p50": percentile(d2h_samples, 50),
            "d2h_ms_p95": percentile(d2h_samples, 95),
            "cpu_record_consume_ms_p50": percentile(cpu_consume_samples, 50),
            "cpu_record_consume_ms_p95": percentile(cpu_consume_samples, 95),
            "submit_wall_ms_p50": percentile(submit_samples, 50),
            "submit_wall_ms_p95": percentile(submit_samples, 95),
            "host_prepare_ms_p50": percentile(prepare_samples, 50),
            "host_prepare_ms_p95": percentile(prepare_samples, 95),
            "gpu_candidates_seen": int(sum(int(b.get("gpu_candidates_seen", 0)) for b in batches)),
            "gpu_verify_rejected": int(sum(int(b.get("gpu_verify_rejected", 0)) for b in batches)),
            "gpu_verified_candidates": int(sum(int(b.get("gpu_verified_candidates", 0)) for b in batches)),
            "gpu_dedup_duplicates": int(sum(int(b.get("gpu_dedup_duplicates", 0)) for b in batches)),
            "gpu_records_emitted": int(sum(int(b.get("gpu_records_emitted", 0)) for b in batches)),
            "gpu_dedup_fallback": int(sum(int(b.get("gpu_dedup_fallback", 0)) for b in batches)),
            "gpu_dedup_probes": int(sum(int(b.get("gpu_dedup_probes", 0)) for b in batches)),
            "gpu_output_overflows": int(sum(int(b.get("gpu_output_overflows", 0)) for b in batches)),
            "dedup_arena_peak_used_bytes": max(
                (int(b.get("dedup_arena_used_bytes", 0)) for b in batches), default=0
            ),
            "dedup_arena_capacity_bytes": int(getattr(device, "_dedup_arena_capacity", 0)),
        },
        "batches": batches,
    }
    output_path = None
    if profile_path:
        if str(profile_path).lower() == "auto":
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            output_path = Path("reports") / f"stage0-profile-{stamp}.json"
        else:
            output_path = Path(profile_path).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report["report_path"] = str(output_path)
        temporary = output_path.with_name(output_path.name + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(str(temporary), str(output_path))
    return report


def run_stage0_gpu_native(target_words, membership, *, min_stem_len, max_prefix,
                          max_suffix, max_ambiguous, max_depth, batch_size,
                          output_capacity=None, fallback_word_handler=None,
                          record_handler=None, progress_handler=None, device=None,
                          should_stop=None, profile_path=None, host_profile=None):
    """Run native GPU extraction with one-batch lookahead and optional profiling.

    The next batch is submitted to the in-order OpenCL queue before the current
    batch's unique, GPU-verified records are checked by the Python reference
    interpreter. GPU-side exact chain verification and global byte-comparison
    dedup keep the host result stream compact. Every batch remains bounded by
    the output allocation and is retried at a smaller input range on overflow.
    """
    from .common import log_info
    owns_device = device is None
    profiling = bool(profile_path)
    if device is None:
        device = Stage0GPUNative(profiling=profiling)
    elif profiling and not getattr(device, "profiling", False):
        raise RuntimeError("Stage-0 profiling requires a profiling-enabled OpenCL command queue")

    count = len(target_words)
    batch = max(1, min(65536, int(batch_size or 32768)))
    position = 0
    processed_words = 0
    fallback_count = 0
    record_count = 0
    profile_batches = [] if profiling else None
    profile_started = time.perf_counter()
    pending = None
    pending_range = None
    try:
        device_name = getattr(device.device, "name", "OpenCL device")
        base_bytes = int(getattr(membership, "size_bytes", 0))
        log_info(
            f"[S0]    GPU native: generation + exact verification + global dedup on-device  "
            f"device={device_name}  BASE-VRAM={base_bytes / (1024 * 1024):.1f} MiB  "
            f"batch={batch:,}  local-size={getattr(device, 'local_size', 32)}  "
            f"output-buffer={int(output_capacity or Stage0GPUNative.DEFAULT_OUTPUT_BYTES)//(1024*1024)} MiB  "
            f"profile={'on' if profiling else 'off'}  pipeline=1-batch-lookahead"
        )

        unsupported_config = (
            max_prefix < 0 or max_suffix < 0 or max_ambiguous < 0 or min_stem_len < 0 or
            max_prefix > 15 or max_suffix > 15 or max_ambiguous > 8 or
            max_depth > Stage0GPUNative.MAX_KERNEL_DEPTH
        )

        while position < count or pending is not None:
            if pending is None:
                if unsupported_config:
                    stop = min(count, position + batch)
                    fallback_started = time.perf_counter()
                    for word_idx in range(position, stop):
                        if fallback_word_handler is not None:
                            fallback_word_handler(word_idx, target_words[word_idx])
                    fallback_ms = (time.perf_counter() - fallback_started) * 1000.0
                    fallback_count += stop - position
                    processed_words += stop - position
                    fallback_profile = {
                        "start": position, "stop": stop, "words": stop-position,
                        "cpu_fallback_words": stop-position, "cpu_fallback_ms": fallback_ms,
                        "kernel_ms": 0.0, "used_output_bytes": 0,
                    }
                    progress_started = time.perf_counter()
                    if progress_handler is not None:
                        progress_handler(stop - position, 0)
                    if profiling:
                        fallback_profile["progress_callback_ms"] = (time.perf_counter() - progress_started) * 1000.0
                        profile_batches.append(fallback_profile)
                    position = stop
                    if should_stop is not None and should_stop():
                        break
                    continue

                stop = min(count, position + batch)
                capacity = int(output_capacity or Stage0GPUNative.DEFAULT_OUTPUT_BYTES)
                pending_range = (position, stop, capacity)
                pending = device.submit_batch(
                    target_words, membership, position, stop,
                    min_stem_len=min_stem_len, max_prefix=max_prefix,
                    max_suffix=max_suffix, max_ambiguous=max_ambiguous,
                    max_depth=max_depth, output_capacity=capacity,
                )

            current_start, current_stop, current_capacity = pending_range
            single_fallback_done = False
            while True:
                try:
                    payload, fallback_flags, used, batch_profile = device.collect_batch(pending)
                    pending = None
                    break
                except BufferError:
                    # collect_batch releases the failed batch's buffers. Retry
                    # the same range in smaller pieces before advancing input.
                    pending = None
                    if current_stop - current_start > 1:
                        current_stop = current_start + max(1, (current_stop - current_start) // 2)
                        log_info(f"[S0]    GPU output overflow; retrying with batch={current_stop-current_start:,}")
                    elif current_capacity < Stage0GPUNative.MAX_OUTPUT_BYTES:
                        current_capacity = min(Stage0GPUNative.MAX_OUTPUT_BYTES, current_capacity * 2)
                    else:
                        fallback_started = time.perf_counter()
                        if fallback_word_handler is not None:
                            fallback_word_handler(current_start, target_words[current_start])
                        fallback_ms = (time.perf_counter() - fallback_started) * 1000.0
                        fallback_count += 1
                        processed_words += 1
                        overflow_profile = {
                            "start": current_start, "stop": current_start + 1, "words": 1,
                            "cpu_fallback_words": 1, "cpu_fallback_ms": fallback_ms,
                            "output_overflow_fallback": True,
                        }
                        if profiling:
                            profile_batches.append(overflow_profile)
                        position = current_start + 1
                        progress_started = time.perf_counter()
                        if progress_handler is not None:
                            progress_handler(1, 0)
                        if profiling:
                            overflow_profile["progress_callback_ms"] = (time.perf_counter() - progress_started) * 1000.0
                        single_fallback_done = True
                        break
                    pending_range = (current_start, current_stop, current_capacity)
                    pending = device.submit_batch(
                        target_words, membership, current_start, current_stop,
                        min_stem_len=min_stem_len, max_prefix=max_prefix,
                        max_suffix=max_suffix, max_ambiguous=max_ambiguous,
                        max_depth=max_depth, output_capacity=current_capacity,
                    )
                    continue

            # A successful batch has completed its GPU output readback. Enqueue
            # the following batch now; it can execute while Python validates
            # and deduplicates this batch's compact positive records.
            position = current_stop
            next_pending = None
            next_range = None
            if position < count and not (should_stop is not None and should_stop()):
                next_stop = min(count, position + batch)
                next_capacity = int(output_capacity or Stage0GPUNative.DEFAULT_OUTPUT_BYTES)
                next_pending = device.submit_batch(
                    target_words, membership, position, next_stop,
                    min_stem_len=min_stem_len, max_prefix=max_prefix,
                    max_suffix=max_suffix, max_ambiguous=max_ambiguous,
                    max_depth=max_depth, output_capacity=next_capacity,
                )
                next_range = (position, next_stop, next_capacity)

            batch_profile["record_count"] = 0
            batch_profile["cpu_record_consume_ms"] = 0.0
            records_started = time.perf_counter()
            for record in Stage0GPUNative.iter_records(payload):
                batch_profile["record_count"] += 1
                record_count += 1
                if record_handler is not None:
                    record_handler(*record)
            batch_profile["cpu_record_consume_ms"] = (time.perf_counter() - records_started) * 1000.0

            fallback_started = time.perf_counter()
            fallback_mask = np.unpackbits(
                fallback_flags.view(np.uint8), bitorder="little",
            )[:current_stop - current_start] if fallback_flags.size else np.zeros(0, dtype=np.uint8)
            fallback_scan_ms = (time.perf_counter() - fallback_started) * 1000.0
            fallback_started = time.perf_counter()
            local_fallbacks = np.flatnonzero(fallback_mask)
            for local in local_fallbacks:
                word_idx = current_start + int(local)
                if fallback_word_handler is not None:
                    fallback_word_handler(word_idx, target_words[word_idx])
                fallback_count += 1
            batch_profile["cpu_fallback_words"] = int(len(local_fallbacks))
            batch_profile["fallback_bitmap_ms"] = fallback_scan_ms
            batch_profile["cpu_fallback_ms"] = (time.perf_counter() - fallback_started) * 1000.0
            processed = current_stop - current_start
            processed_words += processed
            batch_profile["processed_words"] = processed
            progress_started = time.perf_counter()
            if progress_handler is not None:
                progress_handler(processed, used)
            batch_profile["progress_callback_ms"] = (time.perf_counter() - progress_started) * 1000.0
            if profiling:
                profile_batches.append(batch_profile)

            pending = next_pending
            pending_range = next_range
            if should_stop is not None and should_stop():
                break

        total_wall_ms = (time.perf_counter() - profile_started) * 1000.0
        log_info(f"[S0]    GPU-native CPU reference fallback: {fallback_count:,} TARGETs")
        if profiling:
            report = _stage0_profile_summary(
                profile_batches, target_words=count, processed_words=processed_words,
                total_wall_ms=total_wall_ms, record_count=record_count,
                fallback_count=fallback_count, device=device, profile_path=profile_path,
                host_profile=host_profile,
            )
            summary = report["summary"]
            log_info(
                "[S0-PROFILE] "
                f"words={summary['processed_words']:,}/{summary['target_words']:,}  "
                f"wall={summary['total_wall_ms']/1000.0:.3f}s  "
                f"rate={summary['effective_words_per_second']:,.0f} words/s  "
                f"H2D={summary['phase_totals_ms']['h2d_ms']:.1f}ms  "
                f"kernel={summary['phase_totals_ms']['kernel_ms']:.1f}ms  "
                f"D2H={summary['phase_totals_ms']['output_readback_ms']:.1f}ms  "
                f"CPU-records={summary['phase_totals_ms']['cpu_record_consume_ms']:.1f}ms  "
                f"CPU-fallback={summary['phase_totals_ms']['cpu_fallback_ms']:.1f}ms  "
                f"GPU-candidates={summary['gpu_candidates_seen']:,}  "
                f"verified={summary['gpu_verified_candidates']:,}  "
                f"dedup-drop={summary['gpu_dedup_duplicates']:,}  "
                f"emitted={summary['gpu_records_emitted']:,}  "
                f"buf-alloc/reuse={getattr(device, '_batch_buffer_allocations', 0)}/"
                f"{getattr(device, '_batch_buffer_reuses', 0)}"
            )
            if report.get("report_path"):
                log_info(f"[S0-PROFILE] JSON report: {report['report_path']}")
    finally:
        if pending is not None:
            try:
                device.discard_batch(pending)
            except Exception:
                pass
        if owns_device:
            device.close()

