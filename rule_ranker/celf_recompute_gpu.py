#!/usr/bin/env python3
"""
celf_recompute_gpu.py -- memory-light GPU greedy coverage selection
=====================================================================
The single recompute-then-select greedy strategy used by
ranker_postprocess.py.  No per-candidate coverage matrix is materialized.

WHY THIS EXISTS
----------------
The post-processing stage used to support large, materialized coverage stores.
That design imposed memory/disk growth proportional to candidates times the
cracked universe.  The recompute path avoids that entirely: it scores the
remaining candidates directly on the GPU against a shrinking active target set
and uses monotone upper bounds to skip candidates that cannot win the current
round.

This module implements that recompute + lazy-upper-bound strategy in
rule_ranker, reusing the same GPU rule-application transform as the
post-processing kernel so results match. Hash membership uses a GPU
open-addressing table rather than a per-hit binary search through the
sorted cracked array, substantially reducing random global-memory reads.
The only state kept between
rounds is:
  - `active` : a single (W,) uint32 bitmap of cracked hashes NOT YET
    covered (W = ceil(cracked_universe/32) words -- e.g. ~1.2 MB for a
    10M-entry universe, however many candidate rules there are).
  - `upper_bound` : (n_rules,) int32 -- each rule's static full-target
    popcount, computed ONCE in a single streaming pass, accumulating one
    atomic counter per rule instead of writing a coverage row.
  - `candidate_heap` : a heap of `(-priority, rule_index, raw_gain)`, where
    priority is raw_gain/cost(rule) (cost is 1.0 for every rule unless
    cost_alpha > 0 is passed, in which case this is cost-weighted CELF)
    entries for candidates with at least one hit. After a candidate is
    rescored, its exact marginal gain becomes a tighter heap bound. This
    keeps true lazy-greedy/CELF ordering without repeatedly scanning a
    fixed list whose initial bounds become stale as coverage shrinks.

Nothing shaped (n_rules x cracked_universe) is ever allocated, in RAM
or on disk. Peak extra memory beyond the rule pool is
O(n_rules) + O(cracked_universe bits) + O(wordlist), since the
wordlist itself is kept resident (GPU memory if it fits, host RAM
otherwise) rather than re-streamed from disk on every rescore.

Usage
-----
    python3 -m rule_ranker.celf_recompute_gpu \\
        --rules-file top_optimized.rule \\
        --wordlist rockyou.txt \\
        --cracked cracked.txt \\
        --budget 5000 \\
        --output celf_selected.rule

Or import celf_select_recompute_gpu() directly and feed it the same
`rules` list load_candidate_rules()/load_cracked_universe() from
ranker_postprocess.py already produce, to drop it into an existing
pipeline as the recompute-gpu CELF implementation.
"""

import argparse
import csv
import inspect
import math
import os
import sys
import time
import warnings

import numpy as np
import pyopencl as cl
from .progress import ProgressBar, RollingRate

from .hashing import build_open_addressing_table_uint64, table_size_for_count

from rulest.common import count_rule_chain_depth

from .ranker_postprocess import (
    MAX_WORD_LEN, MAX_OUTPUT_LEN, MAX_RULE_LEN, LOCAL_WORK_SIZE,
    DEFAULT_WORDS_PER_GPU_BATCH, MAX_DISPATCH_ITEMS,
    log, red, green, yellow, blue, cyan, bold, dim,
    optimized_wordlist_iterator, load_cracked_universe, load_candidate_rules,
    select_device, save_output, parse_budgets, save_output_multi,
)


def _build_opencl_program(context, source, **build_kwargs):
    """Build an OpenCL program without printing PyOpenCL's benign compiler notice.

    Some OpenCL drivers emit informational text (for example optimization or
    cache messages) during a successful build. PyOpenCL turns any non-empty
    build output into ``CompilerWarning``. Suppress only that notice for this
    build operation; real build failures and unrelated warnings remain visible.
    """
    compiler_warning = getattr(cl, "CompilerWarning", None)
    with warnings.catch_warnings():
        if compiler_warning is not None:
            warnings.simplefilter("ignore", category=compiler_warning)
        else:
            # Compatibility fallback for older/minimal PyOpenCL bindings.
            warnings.filterwarnings(
                "ignore", message=r"^Non-empty compiler output encountered\.",
            )
        return cl.Program(context, source).build(**build_kwargs)

# The full apply_hashcat_rule()/apply_single_command() C source is kept
# in this module rather than imported from another implementation. The two
# kernel entry points are specialized for scoring against the active target
# set and for clearing the winning rule's newly-covered targets. Keeping
# this source local makes each kernel independently readable/buildable.
_COMMON_KERNEL_BODY = r"""
int is_lower(unsigned char c) { return (c >= 'a' && c <= 'z'); }
int is_upper(unsigned char c) { return (c >= 'A' && c <= 'Z'); }
unsigned char to_lower(unsigned char c) { return is_upper(c) ? c + 32 : c; }
unsigned char to_upper(unsigned char c) { return is_lower(c) ? c - 32 : c; }
unsigned char toggle_case(unsigned char c) {
    if (is_lower(c)) return c - 32;
    if (is_upper(c)) return c + 32;
    return c;
}
uchar shift_case_mask(uchar c) {
    switch (c) {
        case '!': return 16; case '"': return 5; case '#': return 16;
        case '$': return 16; case '%': return 16; case '&': return 17;
        case 39: return 5; case '(': return 17; case ')': return 25;
        case '*': return 18; case '+': return 22; case ',': return 16;
        case '-': return 114; case '.': return 16; case '/': return 16;
        case '0': return 25; case '1': return 16; case '2': return 114;
        case '3': return 16; case '4': return 16; case '5': return 16;
        case '6': return 104; case '7': return 17; case '8': return 18;
        case '9': return 17; case ':': return 1; case ';': return 1;
        case '<': return 16; case '=': return 22; case '>': return 16;
        case '?': return 16; case '@': return 114;
        case '^': return 104; case '_': return 114; case '`': return 30;
        case '~': return 30;
        default: break;
    }
    if ((c >= 'A' && c <= ']') || (c >= 'a' && c <= '}')) return 32;
    return 0;
}
uchar shift_case(uchar c) { return c ^ shift_case_mask(c); }
unsigned int char_to_pos(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'Z') return c - 'A' + 10;
    if (c >= 'a' && c <= 'z') return c - 'a' + 10;
    return 0xFFFFFFFF;
}

int hex_value(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
ulong fnv1a_hash_64(const unsigned char* data, unsigned int len) {
    ulong hash = 14695981039346656037UL;
    for (unsigned int i = 0; i < len; i++) { hash ^= (ulong)data[i]; hash *= 1099511628211UL; }
    return hash;
}
// Return 1 when the word changes, 0 for a no-op, or -2 on output overflow.
static int duplicate_front(const unsigned char* in, int in_len,
                           unsigned char* out, int* out_len, int* changed, int n) {
    if (n > in_len) n = in_len;
    int new_len = in_len + n;
    if (new_len > MAX_OUTPUT_LEN) return -2;
    for (int i = 0; i < n; i++) out[i] = in[i];
    for (int i = 0; i < in_len; i++) out[n + i] = in[i];
    *out_len = new_len;
    *changed = (n > 0 && in_len > 0);
    return *changed;
}
static int duplicate_back(const unsigned char* in, int in_len,
                          unsigned char* out, int* out_len, int* changed, int n) {
    if (n > in_len) {
        *out_len = in_len;
        for (int i = 0; i < in_len; i++) out[i] = in[i];
        *changed = 0;
        return 0;
    }
    int new_len = in_len + n;
    if (new_len > MAX_OUTPUT_LEN) return -2;
    for (int i = 0; i < in_len; i++) out[i] = in[i];
    for (int i = 0; i < n; i++) out[in_len + i] = in[in_len - n + i];
    *out_len = new_len;
    *changed = (n > 0 && in_len > 0);
    return *changed;
}
static int duplicate_word(const unsigned char* in, int in_len,
                          unsigned char* out, int* out_len, int* changed, int times) {
    *out_len = in_len;
    if (times == 0 || in_len <= 0) { *changed = 0; return 0; }
    int new_len = in_len * (times + 1);
    if (new_len > MAX_OUTPUT_LEN) return -2;
    for (int rep = 0; rep <= times; rep++)
        for (int i = 0; i < in_len; i++) out[rep * in_len + i] = in[i];
    *out_len = new_len;
    *changed = (times > 0 && in_len > 0);
    return *changed;
}
static void rotate_left(const unsigned char* in, int in_len,
                        unsigned char* out, int* out_len, int* changed, int n) {
    if (in_len <= 0) { *out_len = 0; *changed = 0; return; }
    if (n <= 0) n = 1;
    n %= in_len;
    *out_len = in_len;
    if (n == 0) { for (int i = 0; i < in_len; i++) out[i] = in[i]; *changed = 0; return; }
    for (int i = 0; i < in_len; i++) out[i] = in[(i + n) % in_len];
    *changed = 1;
}
static void rotate_right(const unsigned char* in, int in_len,
                         unsigned char* out, int* out_len, int* changed, int n) {
    if (in_len <= 0) { *out_len = 0; *changed = 0; return; }
    if (n <= 0) n = 1;
    n %= in_len;
    *out_len = in_len;
    if (n == 0) { for (int i = 0; i < in_len; i++) out[i] = in[i]; *changed = 0; return; }
    for (int i = 0; i < in_len; i++) out[i] = in[(i - n + in_len) % in_len];
    *changed = 1;
}
static int apply_single_command(const unsigned char* in, int in_len,
                                unsigned char* out, int* out_len,
                                const unsigned char* cmd, int cmd_len) {
    int changed = 0;
    *out_len = in_len;
    if (cmd_len == 1) {
        switch (cmd[0]) {
            case 'l': *out_len = in_len; for (int i=0;i<in_len;i++) out[i]=to_lower(in[i]); changed=1; break;
            case 'u': *out_len = in_len; for (int i=0;i<in_len;i++) out[i]=to_upper(in[i]); changed=1; break;
            case 'c': *out_len = in_len; if (in_len>0) out[0]=to_upper(in[0]); for (int i=1;i<in_len;i++) out[i]=to_lower(in[i]); changed=1; break;
            case 'C': *out_len = in_len; if (in_len>0) out[0]=to_lower(in[0]); for (int i=1;i<in_len;i++) out[i]=to_upper(in[i]); changed=1; break;
            case 't': *out_len = in_len; for (int i=0;i<in_len;i++) out[i]=toggle_case(in[i]); changed=1; break;
            case 'h':
            case 'H': {
                const unsigned char hex_lower[16] = {'0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f'};
                const unsigned char hex_upper[16] = {'0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F'};
                if (in_len * 2 > MAX_OUTPUT_LEN) return -2;
                *out_len = in_len * 2;
                for (int i = 0; i < in_len; i++) {
                    out[i * 2] = (cmd[0] == 'h') ? hex_lower[in[i] >> 4] : hex_upper[in[i] >> 4];
                    out[i * 2 + 1] = (cmd[0] == 'h') ? hex_lower[in[i] & 15] : hex_upper[in[i] & 15];
                }
                changed = 1;
                break;
            }
            case 'S': *out_len = in_len; for (int i=0;i<in_len;i++) out[i]=shift_case(in[i]); changed=1; break;
            case 'r': *out_len = in_len; for (int i=0;i<in_len;i++) out[i]=in[in_len-1-i]; changed=1; break;
            case 'd': if (in_len*2>MAX_OUTPUT_LEN) return -2; *out_len=in_len*2; for(int i=0;i<in_len;i++){out[i]=in[i];out[in_len+i]=in[i];} changed=1; break;
            case 'f': if (in_len*2>MAX_OUTPUT_LEN) return -2; *out_len=in_len*2; for(int i=0;i<in_len;i++){out[i]=in[i];out[in_len+i]=in[in_len-1-i];} changed=1; break;
            case 'k': *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; if(in_len>=2){out[0]=in[1];out[1]=in[0];changed=1;} break;
            case 'K': *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; if(in_len>=2){out[in_len-2]=in[in_len-1];out[in_len-1]=in[in_len-2];changed=1;} break;
            case ':': *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; changed=0; break;
            case 'q': if (in_len*2>MAX_OUTPUT_LEN) return -2; int idx=0; for(int i=0;i<in_len;i++){out[idx++]=in[i];out[idx++]=in[i];} *out_len=in_len*2; changed=1; break;
            case 'E': { *out_len=in_len; int upper_next=1; for(int i=0;i<in_len;i++){ out[i]=upper_next?to_upper(in[i]):to_lower(in[i]); if(out[i]!=in[i]) changed=1; upper_next=(in[i]==' '); } } break;
            case '{': rotate_left(in,in_len,out,out_len,&changed,1); break;
            case '}': rotate_right(in,in_len,out,out_len,&changed,1); break;
            case '[': if (in_len>1) { *out_len=in_len-1; for(int i=1;i<in_len;i++) out[i-1]=in[i]; changed=1; } break;
            case ']': if (in_len>1) { *out_len=in_len-1; for(int i=0;i<in_len-1;i++) out[i]=in[i]; changed=1; } break;
            default: *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; changed=0; break;
        }
        return changed;
    }
    if (cmd_len == 2) {
        unsigned char cmd_char = cmd[0];
        unsigned char arg = cmd[1];
        int n = (int)char_to_pos(arg);
        if (n == 0xFFFFFFFF) n = -1;
        switch (cmd_char) {
            case 'T': if (n>=0&&n<in_len){ *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; out[n]=toggle_case(in[n]); changed=1; } break;
            case 'e': { *out_len=in_len; int upper_next=1; for(int i=0;i<in_len;i++){ if(in[i]==arg){ out[i]=in[i]; upper_next=1; } else { out[i]=upper_next?to_upper(in[i]):to_lower(in[i]); upper_next=0; } if(out[i]!=in[i]) changed=1; } if(in_len>0){ out[0]=to_upper(out[0]); if(out[0]!=in[0]) changed=1; } } break;
            case 'D': if (n>=0&&n<in_len){ *out_len=in_len-1; for(int i=0;i<n;i++) out[i]=in[i]; for(int i=n+1;i<in_len;i++) out[i-1]=in[i]; changed=1; } break;
            case 'L': if (n>=0&&n<in_len){ *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; out[n]=(unsigned char)(in[n]<<1); changed=1; } break;
            case 'R': if (n>=0&&n<in_len){ *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; out[n]=(unsigned char)(in[n]>>1); changed=1; } break;
            case '+': if (n>=0&&n<in_len){ *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; out[n]=in[n]+1; changed=1; } break;
            case '-': if (n>=0&&n<in_len){ *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; out[n]=in[n]-1; changed=1; } break;
            case '.': if (n>=0&&n+1<in_len){ *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; out[n]=in[n+1]; changed=1; } break;
            case ',': if (n>0&&n<in_len){ *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; out[n]=in[n-1]; changed=1; } break;
            case '\'': if (n>=0&&n<in_len){ *out_len=n; for(int i=0;i<n;i++) out[i]=in[i]; changed=1; } break;
            case '^': if (in_len+1>MAX_OUTPUT_LEN) return -2; out[0]=arg; for(int i=0;i<in_len;i++) out[i+1]=in[i]; *out_len=in_len+1; changed=1; break;
            case '$': if (in_len+1>MAX_OUTPUT_LEN) return -2; for(int i=0;i<in_len;i++) out[i]=in[i]; out[in_len]=arg; *out_len=in_len+1; changed=1; break;
            case '@': *out_len=0; for(int i=0;i<in_len;i++){ if(in[i]!=arg) out[(*out_len)++]=in[i]; else changed=1; } break;
            case '!': for(int i=0;i<in_len;i++) if(in[i]==arg) return -1; *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; return 0;
            case '/': for(int i=0;i<in_len;i++) if(in[i]==arg){ *out_len=in_len; for(int j=0;j<in_len;j++) out[j]=in[j]; return 0; } return -1;
            case '(': if (in_len>0&&in[0]==arg){ *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; return 0; } return -1;
            case ')': if (in_len>0&&in[in_len-1]==arg){ *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; return 0; } return -1;
            case 'y': if (n>=0) return duplicate_front(in,in_len,out,out_len,&changed,n); break;
            case 'Y': if (n>=0) return duplicate_back(in,in_len,out,out_len,&changed,n); break;
            case 'z': if (n>0 && in_len>0) { if (in_len+n>MAX_OUTPUT_LEN) return -2; out[0]=in[0]; for(int i=0;i<n;i++) out[i+1]=in[0]; for(int i=1;i<in_len;i++) out[n+i]=in[i]; *out_len=in_len+n; changed=1; } break;
            case 'Z': if (n>0 && in_len>0) { if (in_len+n>MAX_OUTPUT_LEN) return -2; for(int i=0;i<in_len;i++) out[i]=in[i]; for(int i=0;i<n;i++) out[in_len+i]=in[in_len-1]; *out_len=in_len+n; changed=1; } break;
            case 'p': if (n>=0) return duplicate_word(in,in_len,out,out_len,&changed,n); break;
            case '{': if (n>=0) rotate_left(in,in_len,out,out_len,&changed,n); break;
            case '}': if (n>=0) rotate_right(in,in_len,out,out_len,&changed,n); break;
            case '[': if (n>=0&&n<in_len){ *out_len=in_len-n; for(int i=n;i<in_len;i++) out[i-n]=in[i]; changed=1; } break;
            case ']': if (n>=0&&n<in_len){ *out_len=in_len-n; for(int i=0;i<*out_len;i++) out[i]=in[i]; changed=1; } break;
            default: *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; changed=0; break;
        }
        return changed;
    }
    if (cmd_len == 3) {
        unsigned char cmd_char = cmd[0];
        unsigned char a1 = cmd[1];
        unsigned char a2 = cmd[2];
        int n1 = (int)char_to_pos(a1);
        int n2 = (int)char_to_pos(a2);
        if (n1 == (int)0xFFFFFFFF) n1 = -1;
        if (n2 == (int)0xFFFFFFFF) n2 = -1;
        switch (cmd_char) {
            case 'x': if (n1>=0&&n2>0&&n1<in_len){ int end=n1+n2; if(end>in_len) end=in_len; *out_len=end-n1; for(int i=0;i<*out_len;i++) out[i]=in[n1+i]; changed=1; } break;
            case 'O': if (n1>=0&&n2>0&&n1<in_len){ int end=n1+n2; if(end>in_len) end=in_len; int rm=end-n1; *out_len=in_len-rm; for(int i=0;i<n1;i++) out[i]=in[i]; for(int i=end;i<in_len;i++) out[i-rm]=in[i]; changed=1; } break;
            case 'i': if (n1>=0) { if (in_len+1>MAX_OUTPUT_LEN) return -2; int p=n1; if(p>in_len) p=in_len; for(int i=0;i<p;i++) out[i]=in[i]; out[p]=a2; for(int i=p;i<in_len;i++) out[i+1]=in[i]; *out_len=in_len+1; changed=1; } break;
            case 's': *out_len=in_len; for(int i=0;i<in_len;i++){ out[i]=(in[i]==a1)?a2:in[i]; if(in[i]==a1) changed=1; } break;
            case 'o': if (n1>=0&&n1<in_len){ *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; out[n1]=a2; changed=1; } break;
            case '*': if (n1>=0&&n2>=0&&n1<in_len&&n2<in_len&&n1!=n2){ *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; unsigned char tmp=out[n1]; out[n1]=out[n2]; out[n2]=tmp; changed=1; } break;
            case '3': if (n1>=0){ int count=0; *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; for(int i=0;i<in_len;i++){ if(in[i]==a2) count++; if(count==n1+1 && i+1<in_len){ out[i+1]=toggle_case(in[i+1]); changed=1; break; } } } break;
            case 'v': {
                if (n1 > 0 && n1 < in_len + 1) {
                    int required_len = in_len + (in_len / n1);
                    if (required_len > MAX_OUTPUT_LEN) return -2;
                    *out_len = 0;
                    for (int i = 0; i < in_len; i++) {
                        out[(*out_len)++] = in[i];
                        if ((i + 1) % n1 == 0) out[(*out_len)++] = a2;
                    }
                    changed = 1;
                } else {
                    *out_len = in_len; for (int i=0;i<in_len;i++) out[i]=in[i];
                }
                break;
            }
            case 'B':
                *out_len = in_len; for (int i=0;i<in_len;i++) out[i]=in[i];
                if (n1 >= 0 && n1 < in_len) { out[n1] = (unsigned char)(in[n1] + a2); changed = 1; }
                break;
            case '%': if (n1>=0){ int cnt=0; for(int i=0;i<in_len;i++) if(in[i]==a2) cnt++; if(cnt<n1) return -1; } *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; return 0;
            case '=': if (n1>=0&&n1<in_len&&in[n1]!=a2) return -1; *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; return 0;
            default: *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; changed=0; break;
        }
        return changed;
    }
    if (cmd_len == 4 && cmd[0] == 'N') {
        unsigned int occurrence = char_to_pos(cmd[1]);
        *out_len = in_len;
        for (int i=0;i<in_len;i++) out[i]=in[i];
        if (occurrence != 0xFFFFFFFFU) {
            unsigned int seen = 0;
            for (int i=0;i<in_len;i++) {
                if (in[i] == cmd[2]) {
                    if (seen == occurrence) { out[i] = cmd[3]; changed = 1; break; }
                    seen++;
                }
            }
        }
        return changed;
    }
    if (cmd_len >= 4 && cmd[0] == 'A') {{
        int insert_pos = (cmd[1] == 'z') ? in_len : (int)char_to_pos(cmd[1]);
        if (insert_pos < 0) return 0;
        if (insert_pos > in_len) insert_pos = in_len;
        unsigned char payload[MAX_RULE_LEN];
        int payload_len = 0, closed = 0, i = 3;
        while (i < cmd_len) {{
            if (cmd[i] == '\\' && i + 3 < cmd_len && cmd[i + 1] == 'x' &&
                hex_value(cmd[i + 2]) >= 0 && hex_value(cmd[i + 3]) >= 0) {{
                int value = (hex_value(cmd[i + 2]) << 4) | hex_value(cmd[i + 3]);
                i += 4;
                if (cmd[2] < 0x80 && value == cmd[2]) {{ closed = 1; break; }}
                if (payload_len >= MAX_RULE_LEN) return 0;
                payload[payload_len++] = (unsigned char)value;
                continue;
            }}
            if (cmd[i] == cmd[2]) {{ i++; closed = 1; break; }}
            if (payload_len >= MAX_RULE_LEN) return 0;
            payload[payload_len++] = cmd[i++];
        }}
        if (!closed || i != cmd_len || payload_len == 0) return 0;
        if (in_len + payload_len >= MAX_OUTPUT_LEN) return -2;
        for (int i = 0; i < insert_pos; i++) out[i] = in[i];
        for (int i = 0; i < payload_len; i++) out[insert_pos + i] = payload[i];
        for (int i = insert_pos; i < in_len; i++) out[payload_len + i] = in[i];
        *out_len = in_len + payload_len;
        return 1;
    }}
    *out_len = in_len; for (int i=0;i<in_len;i++) out[i]=in[i]; return 0;
}
void apply_hashcat_rule(const unsigned char* word, int word_len,
                        const unsigned char* rule, int rule_len,
                        unsigned char* output, int* out_len, int* changed) {
    unsigned char buf0[MAX_OUTPUT_LEN];
    unsigned char buf1[MAX_OUTPUT_LEN];
    unsigned char* in_buf = (unsigned char*)word;
    unsigned char* out_buf = buf0;
    int in_len = word_len;
    int final_changed = 0;
    int pos = 0;
    while (pos < rule_len) {
        unsigned char cmd_char = rule[pos];
        if (cmd_char == ' ' || cmd_char == '\t' || cmd_char == '\r' || cmd_char == '\n') {
            pos++;
            continue;
        }
        int cmd_len = 1;
        if (cmd_char == 'A') {
            if (pos + 2 >= rule_len) break;
            unsigned char delimiter = rule[pos + 2];
            int end = pos + 3;
            int closed = 0;
            while (end < rule_len) {
                if (rule[end] == '\\' && end + 3 < rule_len && rule[end+1] == 'x' &&
                    hex_value(rule[end+2]) >= 0 && hex_value(rule[end+3]) >= 0) {
                    int escaped_byte = (hex_value(rule[end+2]) << 4) | hex_value(rule[end+3]);
                    end += 4;
                    if (delimiter < 0x80 && escaped_byte == delimiter) { closed = 1; break; }
                    continue;
                }
                if (rule[end] == delimiter) { end++; closed = 1; break; }
                end++;
            }
            if (!closed) break;
            cmd_len = end - pos;
        } else if (cmd_char == 'N') {
            cmd_len = 4;
        } else if (cmd_char=='s'||cmd_char=='x'||cmd_char=='O'||cmd_char=='i'||cmd_char=='o'||
            cmd_char=='*'||cmd_char=='3'||cmd_char=='v'||cmd_char=='B'||cmd_char=='%'||cmd_char=='=') {
            cmd_len = 3;
        } else if (pos+1 < rule_len && (cmd_char=='T'||cmd_char=='D'||cmd_char=='L'||cmd_char=='R'||
                    cmd_char=='+'||cmd_char=='-'||cmd_char=='.'||cmd_char==','||cmd_char=='\''||
                    cmd_char=='^'||cmd_char=='$'||cmd_char=='@'||cmd_char=='!'||cmd_char=='/'||
                    cmd_char=='('||cmd_char==')'||cmd_char=='y'||cmd_char=='Y'||cmd_char=='z'||
                    cmd_char=='Z'||cmd_char=='p'||cmd_char=='_'||cmd_char=='e'||cmd_char=='{'||cmd_char=='}')) {
            cmd_len = 2;
        }
        if (pos + cmd_len > rule_len) break;

        int out_len_local = in_len;
        int result = apply_single_command(in_buf, in_len, out_buf, &out_len_local, rule+pos, cmd_len);
        if (result < 0) {
            *out_len = 0;
            *changed = result;
            return;
        }
        // A no-op is an identity operation. Keep the existing input pointer and
        // avoid copying an unchanged word through the scratch buffers.
        if (result == 1) {
            final_changed = 1;
            in_buf = out_buf;
            in_len = out_len_local;
            out_buf = (out_buf == buf0) ? buf1 : buf0;
        }
        pos += cmd_len;
    }
    *out_len = in_len;
    for (int i = 0; i < in_len; i++) output[i] = in_buf[i];
    *changed = final_changed;
}
// Open-addressed lookup over 64-bit FNV-1a fingerprints. `occupied` is a
// bitset indexed by table slot, so fingerprint 0 remains a valid key.
ulong mix64(ulong x) {{
    x += 0x9E3779B97F4A7C15UL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
    return x ^ (x >> 31);
}}

int lookup_cracked_slot(__global const ulong* hash_table,
                        __global const unsigned int* occupied,
                        unsigned int table_mask, ulong key) {{
    unsigned int slot = (unsigned int)(mix64(key) & (ulong)table_mask);
    unsigned int word = slot >> 5;
    unsigned int bit = slot & 31U;
    for (unsigned int probe = 0; probe <= table_mask; probe++) {{
        if (occupied[word] & (1U << bit)) {{
            if (hash_table[slot] == key) return (int)slot;
        }} else {{
            return -1;
        }}
        slot = (slot + 1U) & table_mask;
        word = slot >> 5;
        bit = slot & 31U;
    }}
    return -1;
}}
"""


def _rule_cost(rule, cost_alpha):
    """Cost of a candidate rule used to normalize marginal gain into a
    gain-per-cost priority (gain / cost) for the CELF heap.

    cost_alpha <= 0 (default) means every rule costs 1.0 -- an ordinary
    equal-cost greedy, identical to this module's previous behavior.
    cost_alpha > 0 makes longer/more token-heavy rules progressively more
    expensive, so the greedy prefers a cheaper rule over a pricier one
    that covers the same (or only marginally more) of the active target
    set -- mirrors rulest's `_rule_cost`/cost-weighted CELF.
    """
    if cost_alpha <= 0:
        return 1.0
    depth = count_rule_chain_depth(rule)
    return max(1, depth) ** float(cost_alpha)


class _ConstantCosts:
    """costs[index] == value for any index, without allocating a
    len(rules) list -- used for the (default) cost_alpha<=0 case where
    every rule's cost is the same 1.0."""
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __getitem__(self, _index):
        return self.value


def get_recompute_kernel_source(num_cracked, hash_table_size):
    """Two kernels sharing the same rule-transform/hash plumbing as the
    scorer's common kernel body; neither kernel writes per-rule coverage rows:

    - score_against_active_kernel: for each (word, rule) pair in the
      current dispatch, if the transformed word hashes to a cracked
      entry that is STILL SET in `active` (not yet covered by an
      already-selected rule), atomic_add 1 into gains[rule_base_index + rule_idx]. Output
      is (num_rules_in_batch,) int32 -- O(rules), not O(rules x
      universe).
    - apply_and_clear_kernel: single-rule version that additionally
      atomic_and's the matched bit out of `active`, used once per
      greedy round for the round's chosen winner so the next round's
      scores already reflect reduced coverage.
    """
    return f"""
#define MAX_WORD_LEN {MAX_WORD_LEN}
#define MAX_OUTPUT_LEN {MAX_OUTPUT_LEN}
#define MAX_RULE_LEN {MAX_RULE_LEN}
#define NUM_CRACKED {num_cracked}
#define HASH_TABLE_SIZE {hash_table_size}
#define HASH_TABLE_MASK {hash_table_size - 1}

{_COMMON_KERNEL_BODY}

// active: ceil(NUM_CRACKED/32) words, bit=1 means "not yet covered".
// gains: one int32 accumulator per rule in this dispatch batch;
// the host zeroes it before each rule-batch.
__kernel __attribute__((reqd_work_group_size({LOCAL_WORK_SIZE}, 1, 1)))
void score_against_active_kernel(
    __global const unsigned char* base_words_in,
    __global const unsigned char* rules_in,
    __global const ulong* hash_table,
    __global const unsigned int* hash_table_occupied,
    __global const unsigned int* active,
    __global int* gains,
    const unsigned int num_words,
    const unsigned int num_rules_in_batch,
    const unsigned int rule_base_index,
    const unsigned int max_word_len,
    const unsigned int table_mask)
{{
    unsigned int global_id = get_global_id(0);
    unsigned int total = num_words * num_rules_in_batch;
    if (global_id >= total) return;

    unsigned int rule_idx = global_id / num_words;
    unsigned int word_idx = global_id % num_words;

    unsigned char word[MAX_WORD_LEN];
    unsigned int word_len = 0;
    for (unsigned int i = 0; i < max_word_len; i++) {{
        unsigned char c = base_words_in[word_idx * max_word_len + i];
        if (c == 0) break;
        word[i] = c; word_len++;
    }}

    // Index within the full rule/gain buffers. Passing the base index avoids
    // creating OpenCL sub-buffers at arbitrary byte offsets: clCreateSubBuffer
    // requires CL_DEVICE_MEM_BASE_ADDR_ALIGN alignment, while MAX_RULE_LEN
    // (255 bytes by default) does not preserve that alignment between chunks.
    unsigned int buffer_rule_idx = rule_base_index + rule_idx;
    unsigned int rule_start = buffer_rule_idx * MAX_RULE_LEN;
    unsigned char rule_str[MAX_RULE_LEN];
    unsigned int rule_len = 0;
    for (unsigned int i = 0; i < MAX_RULE_LEN; i++) {{
        unsigned char c = rules_in[rule_start + i];
        if (c == 0) break;
        rule_str[i] = c; rule_len++;
    }}

    unsigned char result_temp[MAX_OUTPUT_LEN];
    int out_len = 0, changed = 0;
    apply_hashcat_rule(word, word_len, rule_str, rule_len, result_temp, &out_len, &changed);
    if (changed <= 0 || out_len <= 0) return;

    ulong h = fnv1a_hash_64(result_temp, (unsigned int)out_len);
    int slot = lookup_cracked_slot(hash_table, hash_table_occupied, table_mask, h);
    if (slot < 0) return;

    unsigned int word_pos = (unsigned int)slot >> 5;
    unsigned int bit_pos = (unsigned int)slot & 31U;
    if ((active[word_pos] & (1U << bit_pos)) == 0) return;  // already covered

    atomic_add(&gains[buffer_rule_idx], 1);
}}

// Single-rule pass for the round's chosen winner: clears matched bits
// from `active` in place and counts how many were actually cleared
// (the round's true, current gain -- used to log/verify against the
// lazy-heap estimate that picked this rule).
__kernel __attribute__((reqd_work_group_size({LOCAL_WORK_SIZE}, 1, 1)))
void apply_and_clear_kernel(
    __global const unsigned char* base_words_in,
    __global const unsigned char* rule_in,
    __global const ulong* hash_table,
    __global const unsigned int* hash_table_occupied,
    __global unsigned int* active,
    __global int* cleared_count,
    const unsigned int num_words,
    const unsigned int rule_len,
    const unsigned int max_word_len,
    const unsigned int table_mask)
{{
    unsigned int word_idx = get_global_id(0);
    if (word_idx >= num_words) return;

    unsigned char word[MAX_WORD_LEN];
    unsigned int word_len = 0;
    for (unsigned int i = 0; i < max_word_len; i++) {{
        unsigned char c = base_words_in[word_idx * max_word_len + i];
        if (c == 0) break;
        word[i] = c; word_len++;
    }}

    unsigned char rule_str[MAX_RULE_LEN];
    for (unsigned int i = 0; i < rule_len; i++) rule_str[i] = rule_in[i];

    unsigned char result_temp[MAX_OUTPUT_LEN];
    int out_len = 0, changed = 0;
    apply_hashcat_rule(word, word_len, rule_str, (int)rule_len, result_temp, &out_len, &changed);
    if (changed <= 0 || out_len <= 0) return;

    ulong h = fnv1a_hash_64(result_temp, (unsigned int)out_len);
    int slot = lookup_cracked_slot(hash_table, hash_table_occupied, table_mask, h);
    if (slot < 0) return;

    unsigned int word_pos = (unsigned int)slot >> 5;
    unsigned int bit_pos = (unsigned int)slot & 31U;
    unsigned int mask = (1U << bit_pos);
    unsigned int old = atomic_and(&active[word_pos], ~mask);
    if (old & mask) atomic_add(cleared_count, 1);
}}

// Single-rule variant of score_against_active_kernel that, in addition
// to counting, RECORDS each hit's hash-table slot into `hit_slots`
// (does NOT clear `active` -- the candidate is still just being
// compared against the round's current best). If this candidate goes
// on to win its round, the caller can reuse this already-known slot
// list (clear_recorded_slots_kernel below) instead of re-deriving
// positions with a second full-wordlist pass (apply_and_clear_kernel).
// hit_slots must be sized for at least num_words entries (a word
// contributes at most one hit).
__kernel __attribute__((reqd_work_group_size({LOCAL_WORK_SIZE}, 1, 1)))
void score_single_and_record_kernel(
    __global const unsigned char* base_words_in,
    __global const unsigned char* rule_in,
    __global const ulong* hash_table,
    __global const unsigned int* hash_table_occupied,
    __global const unsigned int* active,
    __global unsigned int* hit_slots,
    __global int* hit_count,
    const unsigned int num_words,
    const unsigned int rule_len,
    const unsigned int max_word_len,
    const unsigned int table_mask)
{{
    unsigned int word_idx = get_global_id(0);
    if (word_idx >= num_words) return;

    unsigned char word[MAX_WORD_LEN];
    unsigned int word_len = 0;
    for (unsigned int i = 0; i < max_word_len; i++) {{
        unsigned char c = base_words_in[word_idx * max_word_len + i];
        if (c == 0) break;
        word[i] = c; word_len++;
    }}

    unsigned char rule_str[MAX_RULE_LEN];
    for (unsigned int i = 0; i < rule_len; i++) rule_str[i] = rule_in[i];

    unsigned char result_temp[MAX_OUTPUT_LEN];
    int out_len = 0, changed = 0;
    apply_hashcat_rule(word, word_len, rule_str, (int)rule_len, result_temp, &out_len, &changed);
    if (changed <= 0 || out_len <= 0) return;

    ulong h = fnv1a_hash_64(result_temp, (unsigned int)out_len);
    int slot = lookup_cracked_slot(hash_table, hash_table_occupied, table_mask, h);
    if (slot < 0) return;

    unsigned int word_pos = (unsigned int)slot >> 5;
    unsigned int bit_pos = (unsigned int)slot & 31U;
    if ((active[word_pos] & (1U << bit_pos)) == 0) return;  // already covered

    int pos = atomic_add(hit_count, 1);
    hit_slots[pos] = (unsigned int)slot;
}}

// Multi-rule exact scoring with per-rule append segments. Each rule owns
// `words_per_rule_cap` uint32 slots and one independent atomic hit counter.
// Since a rule can produce at most one hit per input word, its segment cannot
// overflow. There is deliberately no batch-wide atomic counter.
__kernel __attribute__((reqd_work_group_size({LOCAL_WORK_SIZE}, 1, 1)))
void score_exact_batch_kernel(
    __global const unsigned char* base_words_in,
    __global const unsigned char* rules_in,
    __global const ulong* hash_table,
    __global const unsigned int* hash_table_occupied,
    __global const unsigned int* active,
    __global unsigned int* hit_slots,
    __global int* rule_hit_counts,
    const unsigned int num_words,
    const unsigned int num_rules_in_batch,
    const unsigned int words_per_rule_cap,
    const unsigned int max_word_len,
    const unsigned int table_mask)
{{
    unsigned int global_id = get_global_id(0);
    unsigned int total = num_words * num_rules_in_batch;
    if (global_id >= total) return;

    unsigned int rule_idx = global_id / num_words;
    unsigned int word_idx = global_id % num_words;

    unsigned char word[MAX_WORD_LEN];
    unsigned int word_len = 0;
    for (unsigned int i = 0; i < max_word_len; i++) {{
        unsigned char c = base_words_in[word_idx * max_word_len + i];
        if (c == 0) break;
        word[i] = c; word_len++;
    }}

    unsigned int rule_start = rule_idx * MAX_RULE_LEN;
    unsigned char rule_str[MAX_RULE_LEN];
    unsigned int rule_len = 0;
    for (unsigned int i = 0; i < MAX_RULE_LEN; i++) {{
        unsigned char c = rules_in[rule_start + i];
        if (c == 0) break;
        rule_str[i] = c; rule_len++;
    }}

    unsigned char result_temp[MAX_OUTPUT_LEN];
    int out_len = 0, changed = 0;
    apply_hashcat_rule(word, word_len, rule_str, rule_len, result_temp, &out_len, &changed);
    if (changed <= 0 || out_len <= 0) return;

    ulong h = fnv1a_hash_64(result_temp, (unsigned int)out_len);
    int slot = lookup_cracked_slot(hash_table, hash_table_occupied, table_mask, h);
    if (slot < 0) return;

    unsigned int word_pos = (unsigned int)slot >> 5;
    unsigned int bit_pos = (unsigned int)slot & 31U;
    if ((active[word_pos] & (1U << bit_pos)) == 0) return;

    // Atomic contention is isolated to this rule's counter, not shared by
    // every work-item in the entire exact-scoring batch.
    int pos = atomic_add((volatile __global int*)&rule_hit_counts[rule_idx], 1);
    hit_slots[rule_idx * words_per_rule_cap + (unsigned int)pos] = (unsigned int)slot;
}}

// Exact per-rule deduplication for the common single-word-chunk case.
// Each rule owns a power-of-two open-addressing table with capacity >= 2x
// num_words, so there can never be more unique inserts than the table holds.
// Only the per-rule unique counters are copied back to the host; hit slots
// stay on the GPU and no CPU np.unique() is needed for this path.
__kernel __attribute__((reqd_work_group_size({LOCAL_WORK_SIZE}, 1, 1)))
void score_exact_gpu_unique_batch_kernel(
    __global const unsigned char* base_words_in,
    __global const unsigned char* rules_in,
    __global const ulong* hash_table,
    __global const unsigned int* hash_table_occupied,
    __global const unsigned int* active,
    __global int* unique_slots,
    __global unsigned int* unique_hit_list,
    __global int* rule_unique_counts,
    const unsigned int num_words,
    const unsigned int num_rules_in_batch,
    const unsigned int unique_table_capacity,
    const unsigned int words_per_rule_cap,
    const unsigned int max_word_len,
    const unsigned int table_mask)
{{
    unsigned int global_id = get_global_id(0);
    unsigned int total = num_words * num_rules_in_batch;
    if (global_id >= total) return;

    unsigned int rule_idx = global_id / num_words;
    unsigned int word_idx = global_id % num_words;

    unsigned char word[MAX_WORD_LEN];
    unsigned int word_len = 0;
    for (unsigned int i = 0; i < max_word_len; i++) {{
        unsigned char c = base_words_in[word_idx * max_word_len + i];
        if (c == 0) break;
        word[i] = c; word_len++;
    }}

    unsigned int rule_start = rule_idx * MAX_RULE_LEN;
    unsigned char rule_str[MAX_RULE_LEN];
    unsigned int rule_len = 0;
    for (unsigned int i = 0; i < MAX_RULE_LEN; i++) {{
        unsigned char c = rules_in[rule_start + i];
        if (c == 0) break;
        rule_str[i] = c; rule_len++;
    }}

    unsigned char result_temp[MAX_OUTPUT_LEN];
    int out_len = 0, changed = 0;
    apply_hashcat_rule(word, word_len, rule_str, rule_len, result_temp, &out_len, &changed);
    if (changed <= 0 || out_len <= 0) return;

    ulong h = fnv1a_hash_64(result_temp, (unsigned int)out_len);
    int slot = lookup_cracked_slot(hash_table, hash_table_occupied, table_mask, h);
    if (slot < 0) return;

    unsigned int word_pos = (unsigned int)slot >> 5;
    unsigned int bit_pos = (unsigned int)slot & 31U;
    if ((active[word_pos] & (1U << bit_pos)) == 0) return;

    unsigned int mask = unique_table_capacity - 1U;
    unsigned int base = rule_idx * unique_table_capacity;
    unsigned int pos = ((unsigned int)slot * 2654435761U) & mask;
    for (unsigned int probe = 0; probe < unique_table_capacity; probe++) {{
        int prior = atomic_cmpxchg(
            (volatile __global int*)&unique_slots[base + pos], -1, slot);
        if (prior == -1) {{
            int unique_pos = atomic_add(
                (volatile __global int*)&rule_unique_counts[rule_idx], 1);
            unique_hit_list[rule_idx * words_per_rule_cap + (unsigned int)unique_pos] =
                (unsigned int)slot;
            return;
        }}
        if (prior == slot) return;
        pos = (pos + 1U) & mask;
    }}
    // This is unreachable when capacity >= 2 * num_words. Keep a visible
    // negative count as a defensive signal rather than silently undercount.
    atomic_xchg((volatile __global int*)&rule_unique_counts[rule_idx], -1);
}}

// Compact only successful entries. rule_offsets is an exclusive prefix sum
// of per-rule hit counts (length num_rules + 1). One work-item handles one
// actual hit and binary-searches its source rule segment.
__kernel __attribute__((reqd_work_group_size({LOCAL_WORK_SIZE}, 1, 1)))
void compact_exact_hits_kernel(
    __global const unsigned int* segmented_hit_slots,
    __global const unsigned int* rule_offsets,
    __global unsigned int* compact_hit_slots,
    const unsigned int num_rules,
    const unsigned int words_per_rule_cap,
    const unsigned int total_hits)
{{
    unsigned int packed_idx = get_global_id(0);
    if (packed_idx >= total_hits) return;

    unsigned int lo = 0;
    unsigned int hi = num_rules;
    while (lo < hi) {{
        unsigned int mid = lo + ((hi - lo) >> 1);
        if (rule_offsets[mid + 1] <= packed_idx) lo = mid + 1;
        else hi = mid;
    }}
    unsigned int rule_idx = lo;
    unsigned int local_idx = packed_idx - rule_offsets[rule_idx];
    compact_hit_slots[packed_idx] =
        segmented_hit_slots[rule_idx * words_per_rule_cap + local_idx];
}}

// Clears a small, EXPLICIT list of previously-recorded hash-table
// slots from `active` -- the fast path for applying a round's winner
// when score_single_and_record_kernel already captured its exact hit
// positions earlier in the same round. Launched over just `n_hits`
// work-items (the candidate's gain) instead of the whole wordlist.
// Two recorded hits can still name the same slot (two different words
// both landing on the same cracked target), so this keeps the same
// atomic_and + old-bit check per entry that apply_and_clear_kernel
// uses, to get an exact cleared_count.
__kernel void clear_recorded_slots_kernel(
    __global unsigned int* active,
    __global const unsigned int* hit_slots,
    __global int* cleared_count,
    const unsigned int n_hits)
{{
    unsigned int i = get_global_id(0);
    if (i >= n_hits) return;
    unsigned int slot = hit_slots[i];
    unsigned int word_pos = slot >> 5;
    unsigned int bit_pos = slot & 31U;
    unsigned int mask = (1U << bit_pos);
    unsigned int old = atomic_and(&active[word_pos], ~mask);
    if (old & mask) atomic_add(cleared_count, 1);
}}
"""


class _ResidentWordlistMixin:
    """Parse-once, stay-resident wordlist handling, shared by every GPU
    backend in this package that needs to run MANY dispatches over the
    same wordlist across a run (the celf_recompute_gpu `_GpuScorer`).

    WHY THIS EXISTS
    ----------------
    Naively calling optimized_wordlist_iterator() fresh inside every
    per-rule/per-round GPU call means the same Python-level, line-by-
    line mmap parse re-runs every single time -- for a multi-million-
    line wordlist and many calls per run (CELF lazy-heap revalidation
    alone can call score_batch() far more times than rules actually
    get selected), that re-parse cost dwarfs the actual GPU kernel time
    by orders of magnitude. This was the root cause of an earlier
    ~35s/rule/revalidation slowdown in celf_recompute_gpu.py before
    this mixin was factored out.

    The wordlist is instead parsed and encoded exactly ONCE, in
    _preload_wordlist() below, into the same (words_buffer, count)
    chunk shape optimized_wordlist_iterator() used to yield on the fly.
    Those chunks are then pushed to the GPU as persistent buffers
    (self._word_chunks_gpu) so every later dispatch just iterates
    already-resident GPU buffers -- no disk I/O, no Python parsing, and
    no host->device copy of word data after startup. If the encoded
    wordlist doesn't fit in device memory (checked against the
    device's reported global memory size, with headroom for the
    caller's other buffers), this falls back to keeping the parsed
    chunks resident in HOST memory instead (self._word_chunks_host)
    and re-uploading each chunk into a single reusable device buffer
    on every pass. That fallback still eliminates the disk read +
    line-parsing cost (the dominant cost observed), at the price of
    repeated H2D copies, which are orders of magnitude cheaper than
    re-parsing the file.

    A subclass must, before calling _preload_wordlist(): set
    self.context / self.queue / self.device (a real pyopencl Context/
    CommandQueue/Device), self.words_per_gpu_batch, self.base_words_g
    (a READ_ONLY buffer sized for words_per_gpu_batch -- used as the
    reusable upload target for the disk-streaming fallback path, i.e.
    when _preload_wordlist() was never called at all), and initialize
    self._word_chunks_gpu = self._word_chunks_host =
    self._host_fallback_words_g = None.
    """

    # Global GPU memory budget is aligned with RULEST: at most 98% of the
    # reported device memory may be planned for GPU residency, leaving 2%
    # nominal headroom for the driver, display workload and other GPU processes.
    # OpenCL reports total rather than portable live-free memory. Actual allocations
    # still have to succeed; on failure the wordlist falls back to host uploads.
    _GPU_RESIDENT_WORDLIST_FRACTION = 0.98

    def _resident_chunk_words(self, total_words=None):
        """Choose a larger resident chunk without a preliminary wordlist pass.

        Four streaming batches per resident chunk reduce kernel-launch/sync
        overhead substantially while remaining conservative about host/GPU
        memory.  The chunk is additionally bounded by OpenCL's maximum single
        allocation and the global dispatch-item ceiling.
        """
        try:
            max_alloc_bytes = self.device.get_info(cl.device_info.MAX_MEM_ALLOC_SIZE)
        except Exception:
            max_alloc_bytes = 0
        if max_alloc_bytes:
            words_per_alloc_limit = max_alloc_bytes // MAX_WORD_LEN
        else:
            words_per_alloc_limit = max(1, int(self.words_per_gpu_batch) * 4)
        chunk_words = min(max(1, int(self.words_per_gpu_batch) * 4),
                          words_per_alloc_limit, MAX_DISPATCH_ITEMS)
        if total_words is not None:
            chunk_words = min(chunk_words, max(1, int(total_words)))
        return max(1, int(chunk_words))

    def _preload_wordlist(self, wordlist_path):
        """Parse + encode the wordlist ONCE and keep it resident (GPU
        if it fits, host RAM otherwise) so score_batch() and
        apply_winner_and_clear() never touch disk or re-parse text
        again for the rest of the run. See class docstring."""
        t0 = time.time()
        chunk_words = self._resident_chunk_words()

        # Single pass: choose a conservative resident chunk size from device
        # limits, then retain the parsed chunks while counting them.  The old
        # implementation ran the mmap parser once merely to count words and
        # immediately ran it a second time to build the resident chunks.
        host_chunks = []
        total_words = 0
        for words_np, num_words in optimized_wordlist_iterator(
                wordlist_path, MAX_WORD_LEN, chunk_words):
            # optimized_wordlist_iterator() reuses/mutates its buffer
            # across yields except on the final partial chunk, so copy
            # defensively before holding onto it long-term.
            host_chunks.append((words_np.copy(), num_words))
            total_words += num_words

        total_bytes = sum(len(w) for w, _ in host_chunks)
        try:
            device_mem = self.device.get_info(cl.device_info.GLOBAL_MEM_SIZE)
        except Exception:
            device_mem = 0
        budget_bytes = int(device_mem * self._GPU_RESIDENT_WORDLIST_FRACTION)

        fits_on_gpu = device_mem > 0 and total_bytes <= budget_bytes
        if fits_on_gpu:
            try:
                gpu_chunks = []
                mf = cl.mem_flags
                for words_np, num_words in host_chunks:
                    buf = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR,
                                     hostbuf=words_np)
                    gpu_chunks.append((buf, num_words))
                self._word_chunks_gpu = gpu_chunks
                log(f"{green('Wordlist preloaded to GPU:')} {cyan(f'{total_words:,}')} words, "
                    f"{cyan(f'{total_bytes / (1024**2):.0f} MB')} across "
                    f"{cyan(f'{len(gpu_chunks):,}')} chunk(s) of up to "
                    f"{cyan(f'{chunk_words:,}')} words each "
                    f"{dim(f'(VRAM budget {self._GPU_RESIDENT_WORDLIST_FRACTION:.0%}; {time.time() - t0:.1f}s, one-time parse+upload)')}")
                return
            except cl.MemoryError:
                log(f"{yellow('GPU allocation for resident wordlist failed')} -- "
                    f"falling back to host-resident chunks (still avoids re-reading disk).")
                self._word_chunks_gpu = None

        self._word_chunks_host = host_chunks
        # Reusable upload buffer sized for these (larger) resident
        # chunks -- __init__'s base_words_g was sized for the old
        # streaming batch size and is too small once chunk_words has
        # been enlarged, so allocate a dedicated one here instead of
        # reusing/resizing base_words_g (which the disk-streaming
        # fallback path in _iter_word_chunks still relies on at its
        # original size).
        max_chunk_words = max((n for _, n in host_chunks), default=chunk_words)
        self._host_fallback_words_g = cl.Buffer(
            self.context, cl.mem_flags.READ_ONLY,
            max(1, max_chunk_words) * MAX_WORD_LEN * np.uint8().itemsize)
        log(f"{blue('Wordlist preloaded to host RAM:')} {cyan(f'{total_words:,}')} words, "
            f"{cyan(f'{total_bytes / (1024**2):.0f} MB')} across "
            f"{cyan(f'{len(host_chunks):,}')} chunk(s) of up to "
            f"{cyan(f'{chunk_words:,}')} words each "
            f"{dim(f'(VRAM budget {self._GPU_RESIDENT_WORDLIST_FRACTION:.0%}; {time.time() - t0:.1f}s, one-time parse; ' + ('too large for GPU residency, ' if device_mem else '') + 'reused via H2D copy each pass)')}")

    def _iter_word_chunks(self, wordlist_path):
        """Yields (words_buffer_on_gpu, num_words) for every chunk of
        the wordlist, using whichever resident copy is available
        (GPU-resident buffers directly, or host-resident arrays copied
        into a reusable upload buffer sized for those chunks). Falls
        back to disk streaming only if preloading was never requested
        (wordlist_path was not passed to __init__ -- not used by
        celf_select_recompute_gpu(), kept only for standalone/testing
        use of this class)."""
        if self._word_chunks_gpu is not None:
            for buf, num_words in self._word_chunks_gpu:
                yield buf, num_words
        elif self._word_chunks_host is not None:
            for words_np, num_words in self._word_chunks_host:
                cl.enqueue_copy(self.queue, self._host_fallback_words_g, words_np)
                yield self._host_fallback_words_g, num_words
        else:
            for words_np, num_words in optimized_wordlist_iterator(
                    wordlist_path, MAX_WORD_LEN, self.words_per_gpu_batch):
                cl.enqueue_copy(self.queue, self.base_words_g, words_np)
                yield self.base_words_g, num_words


def _build_open_addressing_table(cracked_hashes_sorted, hash_table_size, hash_table_mask):
    """Build the uint64 cracked table plus compact active bitmap."""
    hash_table, states = build_open_addressing_table_uint64(
        np.asarray(cracked_hashes_sorted, dtype=np.uint64), int(hash_table_size))
    occupied_bool = states == 2
    occ_bytes = np.packbits(occupied_bool, bitorder='little')
    pad = (-len(occ_bytes)) % np.dtype(np.uint32).itemsize
    if pad:
        occ_bytes = np.concatenate([occ_bytes, np.zeros(pad, dtype=np.uint8)])
    occupied_words = occ_bytes.view(np.uint32).copy()
    return hash_table, occupied_words


def _requested_exact_batch_cap():
    """Configured fresh exact-score batch size (default tuned to 256)."""
    return max(1, int(os.environ.get("RANKER_EXACT_BATCH", "256")))


def _unique_exact_slots(parts):
    """Deduplicate per-rule hit segments without copying a single segment."""
    if not parts:
        return np.zeros(0, dtype=np.uint32)
    if len(parts) == 1:
        return np.unique(parts[0])
    return np.unique(np.concatenate(parts))


def _exact_gpu_unique_plan(num_words, batch_cap, device):
    """Return (capacity, bytes) if a per-rule GPU set safely fits, else (0, 0).

    The hash table is sized for at most one insertion per input word and a
    maximum 50% load factor. Budget the hash table, unique-hit output and
    winner cache together: at most 1/16 of reported global memory and never
    above 512 MiB. Also respect max_mem_alloc_size for the largest allocation.
    """
    num_words = max(0, int(num_words))
    batch_cap = max(1, int(batch_cap))
    if not num_words:
        return 0, 0
    capacity = 1 << max(1, (2 * num_words - 1).bit_length())
    item_bytes = np.dtype(np.int32).itemsize
    table_bytes = capacity * batch_cap * item_bytes
    # Include the unique-slot output and persistent winner cache in the
    # aggregate budget. They are separate allocations but consume the same
    # physical device memory as the per-rule hash tables.
    output_bytes = num_words * batch_cap * np.dtype(np.uint32).itemsize
    winner_bytes = num_words * np.dtype(np.uint32).itemsize
    total_required = table_bytes + output_bytes + winner_bytes
    try:
        global_mem = int(device.global_mem_size)
        max_alloc = int(device.max_mem_alloc_size)
    except (AttributeError, TypeError, ValueError):
        return 0, 0
    budget = min(global_mem // 16, 512 * 1024 * 1024)
    if table_bytes > max_alloc or total_required > budget:
        return 0, 0
    return capacity, table_bytes


class _GpuScorer(_ResidentWordlistMixin):
    """Owns the OpenCL context/buffers for one celf_select_recompute_gpu()
    run. `active` (the not-yet-covered bitmap) and `encoded` rules live
    on the GPU for the whole run; word batches stream or remain resident
    through _ResidentWordlistMixin. Exact scoring allocates temporary
    per-rule scratch only for one bounded batch: either a compact hit stream
    or (for a single resident word chunk, when memory permits) a bounded GPU
    hash set used to return exact unique counts without large D2H transfers.
    No per-candidate coverage matrix is retained."""

    def __init__(self, encoded_rules, num_cracked, cracked_hashes_sorted,
                 rule_batch_size, words_per_gpu_batch, device_id=None,
                 wordlist_path=None, rule_lens=None):
        self.n_rules = encoded_rules.shape[0]
        self.num_cracked = num_cracked
        # Exact per-rule byte length (encoded_rules is a zero-padded
        # uint8 matrix, so this can't be recovered from a trailing-zero
        # scan alone if a rule's bytes happen to be shorter than
        # another's prefix). Used by the single-rule record/clear fast
        # path (_score_single_recording / apply_winner_and_clear)
        # instead of re-deriving it from the padded row each call.
        if rule_lens is None:
            rule_lens = (encoded_rules != 0).argmin(axis=1)
            rule_lens[encoded_rules[:, -1] != 0] = encoded_rules.shape[1]
        self.rule_lens = np.asarray(rule_lens, dtype=np.uint32)
        # The GPU uses an open-addressed hash table instead of binary-searching
        # the sorted cracked array for every word/rule pair. Keep <=50% load so
        # lookups are short and predictable. The active bitmap is indexed by
        # hash-table slot; only occupied slots are initialized to 1.
        table_size = 1
        target_size = max(2, int(math.ceil(num_cracked * 2.0)))
        while table_size < target_size:
            table_size <<= 1
        self.hash_table_size = table_size
        self.hash_table_mask = table_size - 1
        self.W = max(1, (table_size + 31) // 32)
        self.rule_batch_size = rule_batch_size
        self.words_per_gpu_batch = words_per_gpu_batch
        self._max_chunk_words = max(1, int(words_per_gpu_batch))
        self.last_gpu_dispatches = 0
        self.encoded = encoded_rules

        platform, device = select_device(device_id)
        self.context = cl.Context([device])
        self.exact_profiling_enabled = os.environ.get("RANKER_GREEDY_PROFILE") == "1"
        queue_properties = (cl.command_queue_properties.PROFILING_ENABLE
                            if self.exact_profiling_enabled else 0)
        self.queue = cl.CommandQueue(self.context, properties=queue_properties)
        src = get_recompute_kernel_source(num_cracked, self.hash_table_size)
        prg = _build_opencl_program(self.context, src)
        self.score_kernel = prg.score_against_active_kernel
        self.clear_kernel = prg.apply_and_clear_kernel
        self.record_kernel = prg.score_single_and_record_kernel
        self.exact_batch_kernel = prg.score_exact_batch_kernel
        self.exact_gpu_unique_kernel = prg.score_exact_gpu_unique_batch_kernel
        self.exact_compact_kernel = prg.compact_exact_hits_kernel
        self.clear_recorded_kernel = prg.clear_recorded_slots_kernel

        mf = cl.mem_flags
        # Build a compact GPU open-addressing table.  `occupied` is a bitset
        # rather than a sentinel value so all 2^64 FNV-1a fingerprints remain valid.
        # Vectorized (NumPy, wave-based) rather than a per-key Python loop --
        # see _build_open_addressing_table()'s docstring; this is the
        # dominant startup cost at multi-million-entry cracked lists
        # (e.g. ~14M) if done with a plain Python loop.
        t_hash0 = time.time()
        hash_table, occupied = _build_open_addressing_table(
            cracked_hashes_sorted, self.hash_table_size, self.hash_table_mask)
        log(f"{dim(f'Hash table built for {num_cracked:,} cracked entries in {time.time() - t_hash0:.2f}s (vectorized)')}")
        self.hash_table_g = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR,
                                      hostbuf=hash_table)
        self.hash_table_occupied_g = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR,
                                               hostbuf=occupied)
        # active bitmap is indexed by hash-table slot.  Empty table slots stay
        # zero, occupied slots start active. This preserves exact remaining
        # counts without needing a sorted-index lookup on the GPU.
        active_init = occupied.copy()
        self.active_g = cl.Buffer(self.context, mf.READ_WRITE | mf.COPY_HOST_PTR,
                                   hostbuf=active_init)

        words_buffer_size = words_per_gpu_batch * MAX_WORD_LEN * np.uint8().itemsize
        self.base_words_g = cl.Buffer(self.context, mf.READ_ONLY, words_buffer_size)

        rules_buffer_size = rule_batch_size * MAX_RULE_LEN * np.uint8().itemsize
        self.rules_g = cl.Buffer(self.context, mf.READ_ONLY, rules_buffer_size)

        self.gains_g = cl.Buffer(self.context, mf.READ_WRITE,
                                  rule_batch_size * np.int32().itemsize)

        self.single_rule_g = cl.Buffer(self.context, mf.READ_ONLY, MAX_RULE_LEN)
        self.cleared_count_g = cl.Buffer(self.context, mf.READ_WRITE, np.int32().itemsize)

        self.device = device
        self._word_chunks_gpu = None   # list[(cl.Buffer, num_words)] if resident on GPU
        self._word_chunks_host = None  # list[(np.ndarray, num_words)] if resident on host only
        self._host_fallback_words_g = None  # reusable upload buffer, sized for host-resident chunks
        if wordlist_path is not None:
            self._preload_wordlist(wordlist_path)

        # Buffers for the single-rule record/clear fast path (see
        # score_single_and_record_kernel / clear_recorded_slots_kernel
        # above): sized to the largest word chunk this scorer will
        # ever dispatch, since a chunk of N words can record at most N
        # hits. Allocated after preload so the real (possibly
        # enlarged-for-residency) chunk size is known; falls back to
        # words_per_gpu_batch for the disk-streaming path.
        if self._word_chunks_gpu is not None:
            max_chunk_words = max((n for _, n in self._word_chunks_gpu), default=words_per_gpu_batch)
        elif self._word_chunks_host is not None:
            max_chunk_words = max((n for _, n in self._word_chunks_host), default=words_per_gpu_batch)
        else:
            max_chunk_words = words_per_gpu_batch
        self._max_chunk_words = max(1, int(max_chunk_words))
        self.hit_slots_g = cl.Buffer(self.context, mf.READ_WRITE,
                                      max(1, max_chunk_words) * np.uint32().itemsize)
        self.hit_count_g = cl.Buffer(self.context, mf.READ_WRITE, np.int32().itemsize)
        # Reused host-side scratch for the single-candidate count readback
        # (one per CELF round, 50k+ times for a typical run) -- avoids a
        # fresh np.zeros(1) allocation on every call.
        self._single_count_host = np.empty(1, dtype=np.int32)
        # Micro-opt: _score_single_recording's hit_slots_g sub-region
        # depends only on num_words, which is constant across calls in
        # the (default) GPU-resident wordlist case -- cache it by
        # num_words instead of calling get_sub_region() fresh on every
        # one of the 50k+ seed_exact calls per run. Pure host-side
        # object-creation overhead, not round-trip latency, so the
        # expected win here is small (low single-digit %), not another
        # big structural fix like the batching ones.
        self._single_slots_region_cache = {}
        # Exact batches use either per-rule GPU hash sets (single resident
        # chunk) or a separate append counter and bounded hit segments. The
        # latter are compacted before D2H and deduplicated per rule on CPU.
        requested_exact_batch_cap = _requested_exact_batch_cap()
        self._exact_words_per_rule_cap = max(1, max_chunk_words)
        # Each (rule, word) pair maps to one work-item. Keep the exact batch
        # within the kernel's launch and uint32 result-index limits.
        max_exact_rules_per_dispatch = max(
            1, MAX_DISPATCH_ITEMS // self._exact_words_per_rule_cap)
        self.exact_batch_cap = min(requested_exact_batch_cap, 256,
                                   max_exact_rules_per_dispatch)
        self.exact_batch_cap_was_clamped = self.exact_batch_cap != requested_exact_batch_cap
        exact_record_capacity = self._exact_words_per_rule_cap * self.exact_batch_cap
        if exact_record_capacity > np.iinfo(np.uint32).max:
            raise ValueError(
                'RANKER_EXACT_BATCH and word chunk size exceed the uint32 CELF '
                'result-index capacity; lower RANKER_EXACT_BATCH or --words-batch-size')
        # For one resident word chunk, exact duplicates can be removed on
        # the GPU with a per-rule open-addressed set. This replaces large
        # hit-result D2H streams + host np.unique() with only a small count
        # vector. Multi-chunk wordlists retain the cross-chunk-safe compact
        # stream path below.
        resident_chunks = (self._word_chunks_gpu if self._word_chunks_gpu is not None
                           else self._word_chunks_host)
        single_chunk_words = (int(resident_chunks[0][1])
                              if resident_chunks is not None and len(resident_chunks) == 1
                              else 0)
        self.exact_gpu_unique_capacity = 0
        self.exact_gpu_unique_bytes = 0
        self.exact_gpu_unique_total_bytes = 0
        self.exact_gpu_unique_enabled = False
        if os.environ.get("RANKER_EXACT_GPU_DEDUP", "1").strip().lower() not in ("0", "false", "no", "off"):
            capacity, required = _exact_gpu_unique_plan(
                single_chunk_words, self.exact_batch_cap, device)
            if capacity:
                try:
                    unique_table_buffer = cl.Buffer(
                        self.context, mf.READ_WRITE, required)
                    unique_hits_buffer = cl.Buffer(
                        self.context, mf.READ_WRITE,
                        exact_record_capacity * np.uint32().itemsize)
                    winner_hits_buffer = cl.Buffer(
                        self.context, mf.READ_WRITE,
                        self._exact_words_per_rule_cap * np.uint32().itemsize)
                except Exception as exc:
                    # A driver may have less allocatable memory than its
                    # advertised global-memory budget. Release partial scratch
                    # allocations and retain the compact exact fallback.
                    unique_table_buffer = None
                    unique_hits_buffer = None
                    winner_hits_buffer = None
                    log(yellow(
                        f"[CELF profile] GPU exact-dedup scratch unavailable; "
                        f"using compact D2H fallback ({exc})."))
                else:
                    self.exact_gpu_unique_slots_g = unique_table_buffer
                    self.exact_hit_slots_g = unique_hits_buffer
                    self.exact_winner_slots_g = winner_hits_buffer
                    self.exact_compact_hit_slots_g = None
                    self.exact_rule_offsets_g = None
                    self.exact_gpu_unique_capacity = capacity
                    self.exact_gpu_unique_bytes = required
                    self.exact_gpu_unique_total_bytes = (
                        required + exact_record_capacity * np.uint32().itemsize
                        + self._exact_words_per_rule_cap * np.uint32().itemsize)
                    self.exact_gpu_unique_enabled = True
        if not self.exact_gpu_unique_enabled:
            # One bounded segment per rule. A rule produces at most one slot
            # per word, so each segment has _exact_words_per_rule_cap entries.
            self.exact_hit_slots_g = cl.Buffer(
                self.context, mf.READ_WRITE,
                exact_record_capacity * np.uint32().itemsize)
            self.exact_compact_hit_slots_g = cl.Buffer(
                self.context, mf.READ_WRITE,
                exact_record_capacity * np.uint32().itemsize)
            self.exact_rule_offsets_g = cl.Buffer(
                self.context, mf.READ_ONLY,
                (self.exact_batch_cap + 1) * np.uint32().itemsize)
        self.exact_rule_hit_counts_g = cl.Buffer(
            self.context, mf.READ_WRITE,
            self.exact_batch_cap * np.int32().itemsize)
        self._exact_counts_host = np.empty(self.exact_batch_cap, dtype=np.int32)
        self._exact_offsets_host = np.empty(self.exact_batch_cap + 1, dtype=np.uint32)
        self.exact_batch_chunks = 0
        self.exact_gpu_unique_batches = 0
        self.exact_winner_d2d_copies = 0
        self.exact_winner_d2d_bytes = 0
        self._last_exact_batch_rule_positions = None
        self._last_exact_batch_counts = None
        self._last_gpu_recorded_hits = None
        self._last_winner_d2d_event = None
        self.exact_nonempty_rule_rows = 0
        self.exact_count_d2h_copies = 0
        self.exact_count_d2h_bytes = 0
        self.exact_compaction_launches = 0
        self.exact_result_d2h_copies = 0
        self.exact_result_d2h_bytes = 0
        # Fine-grained timings for the exact-score hot path. GPU event times
        # are device execution/transfer durations; *_wait_wall includes any
        # queued work that had to finish before the readback completed.
        self.exact_stage_profile = {}
        # (rule_idx, slots ndarray) for the most recent SINGLE-rule
        # score_batch() call, if any -- consumed by apply_winner_and_clear()
        # when that same rule turns out to be the round's winner, and
        # invalidated (set to None) by any multi-rule score_batch() call or
        # once consumed/at the start of a round, since it's only valid
        # against the `active` set it was computed against.
        self._last_single_hits = None

    def remaining_active_count(self):
        host = np.empty(self.W, dtype=np.uint32)
        cl.enqueue_copy(self.queue, host, self.active_g).wait()
        return int(np.unpackbits(host.view(np.uint8)).sum())

    def score_batch(self, rule_indices, wordlist_path, progress_callback=None):
        """Scores len(rule_indices) rules (given as row indices into
        self.encoded) against the CURRENT active set. Returns
        (len(rule_indices),) int64 array of gains. May internally
        chunk if len(rule_indices) > self.rule_batch_size.

        All GPU commands below are enqueued WITHOUT an intermediate
        .wait() -- self.queue is an in-order queue, so the device
        already executes them in submission order without the host
        needing to block between steps. The only synchronization point
        is the final host_gains readback. Waiting after every single
        upload/fill/kernel-launch (as earlier versions of this method
        did) adds one full host<->device round trip per step for no
        correctness benefit, and that round-trip latency -- not GPU
        compute -- is what dominates a single-rule lazy-heap
        revalidation, since there's very little actual kernel work to
        hide it behind."""
        # NOTE: transfers/zeroing below are sized to the ACTUAL chunk
        # length `n`, not the allocated rule_batch_size. Most
        # score_batch() calls during lazy-heap revalidation only need
        # to rescore a small handful of candidates (that's the whole
        # point of the upper-bound pruning above this call) even
        # though rules_g/gains_g are sized for the worst case
        # (rule_batch_size, for the upper-bound pass in pass 1). An
        # earlier version always copied/zeroed/read back the full
        # rule_batch_size-sized region regardless of n, which meant a
        # 1-2 rule revalidation still paid for a 1024-row H2D copy, a
        # 1024-entry buffer fill, and a 1024-entry D2H readback -- pure
        # overhead on the hot path this strategy is supposed to keep
        # cheap. Bounding every transfer to n removes that overhead
        # entirely without changing kernel launch sizing, which was
        # already correctly bounded by n/sub_num.
        #
        # FAST PATH: a single-candidate rescore is the overwhelmingly
        # common case during greedy-round revalidation (see this
        # module's docstring -- most rounds need 0 or 1 dispatches,
        # and once a round does need one it's usually just the current
        # best candidate getting re-checked). For that case, use
        # score_single_and_record_kernel instead of score_kernel: same
        # cost (one pass over the resident wordlist), but it also
        # records every hit's exact hash-table slot. If this candidate
        # goes on to win its round, apply_winner_and_clear() below can
        # reuse that recorded list directly -- clearing just `gain`
        # slots -- instead of re-scanning the whole wordlist a second
        # time purely to rediscover positions already known here.
        self.last_gpu_dispatches = 0
        if len(rule_indices) == 1:
            ridx = int(rule_indices[0])
            gain, slots = self._score_single_recording(
                ridx, wordlist_path, progress_callback=progress_callback)
            self._last_single_hits = (ridx, slots)
            return np.array([gain], dtype=np.int64)
        self._last_single_hits = None  # multi-rule batch: no single recorded candidate anymore
        out = np.zeros(len(rule_indices), dtype=np.int64)
        word_chunk_total = (len(self._word_chunks_gpu) if self._word_chunks_gpu is not None
                            else len(self._word_chunks_host) if self._word_chunks_host is not None
                            else None)
        rule_chunk_count = int(math.ceil(len(rule_indices) / self.rule_batch_size))
        progress_total = (word_chunk_total * rule_chunk_count
                          if word_chunk_total is not None else None)
        progress_done = 0
        for cs in range(0, len(rule_indices), self.rule_batch_size):
            ce = min(cs + self.rule_batch_size, len(rule_indices))
            idx_chunk = rule_indices[cs:ce]
            n = len(idx_chunk)
            rules_batch_np = np.ascontiguousarray(self.encoded[idx_chunk])
            rules_region_g = self.rules_g.get_sub_region(0, n * MAX_RULE_LEN)
            gains_region_g = self.gains_g.get_sub_region(0, n * np.int32().itemsize)
            cl.enqueue_copy(self.queue, rules_region_g, rules_batch_np)
            cl.enqueue_fill_buffer(self.queue, gains_region_g, np.int32(0), 0,
                                    n * np.int32().itemsize)

            for words_g, num_words in self._iter_word_chunks(wordlist_path):
                rules_per_sub = max(1, min(n, MAX_DISPATCH_ITEMS // max(num_words, 1)))
                for sub_start in range(0, n, rules_per_sub):
                    sub_end = min(sub_start + rules_per_sub, n)
                    sub_num = sub_end - sub_start
                    # Use the parent buffers and pass a rule-row base index to
                    # the kernel. Non-zero get_sub_region() offsets are unsafe
                    # here: rule rows are MAX_RULE_LEN bytes (255 by default),
                    # and neither the rule nor int32 gain stride guarantees the
                    # CL_DEVICE_MEM_BASE_ADDR_ALIGN required by clCreateSubBuffer.
                    global_size = (int(math.ceil(num_words * sub_num / LOCAL_WORK_SIZE)) * LOCAL_WORK_SIZE,)
                    self.score_kernel(self.queue, global_size, (LOCAL_WORK_SIZE,),
                                       words_g, self.rules_g, self.hash_table_g,
                                       self.hash_table_occupied_g, self.active_g,
                                       self.gains_g, np.uint32(num_words),
                                       np.uint32(sub_num), np.uint32(sub_start),
                                       np.uint32(MAX_WORD_LEN),
                                       np.uint32(self.hash_table_mask))
                    self.last_gpu_dispatches += 1
                progress_done += 1
                if progress_callback is not None:
                    progress_callback(progress_done, progress_total, n, int(num_words))

            host_gains = np.zeros(n, dtype=np.int32)
            cl.enqueue_copy(self.queue, host_gains, gains_region_g).wait()
            out[cs:ce] = host_gains
        return out

    def _score_single_recording(self, rule_idx, wordlist_path, progress_callback=None):
        """Scores ONE rule (by row index into self.encoded) against the
        current active set using score_single_and_record_kernel, and
        returns (gain, slots) where `slots` is the (gain,) uint32 array
        of every hash-table slot it hit -- the information
        score_against_active_kernel's plain counting mode discards.
        Costs the same one wordlist pass score_kernel would have for a
        single rule; the recording is "free" (same kernel launch,
        extra output buffer) rather than an extra pass."""
        self.last_gpu_dispatches = 0
        rule_len = int(self.rule_lens[rule_idx])
        cl.enqueue_copy(self.queue, self.single_rule_g,
                         np.ascontiguousarray(self.encoded[rule_idx]))
        slot_parts = []
        chunk_total = (len(self._word_chunks_gpu) if self._word_chunks_gpu is not None
                       else len(self._word_chunks_host) if self._word_chunks_host is not None
                       else None)
        chunk_done = 0
        for words_g, num_words in self._iter_word_chunks(wordlist_path):
            hit_slots_region_g = self._single_slots_region_cache.get(num_words)
            if hit_slots_region_g is None:
                hit_slots_region_g = self.hit_slots_g.get_sub_region(
                    0, max(1, num_words) * np.uint32().itemsize)
                self._single_slots_region_cache[num_words] = hit_slots_region_g
            cl.enqueue_fill_buffer(self.queue, self.hit_count_g, np.int32(0), 0,
                                    np.int32().itemsize)
            global_size = (int(math.ceil(num_words / LOCAL_WORK_SIZE)) * LOCAL_WORK_SIZE,)
            self.record_kernel(self.queue, global_size, (LOCAL_WORK_SIZE,),
                                words_g, self.single_rule_g, self.hash_table_g,
                                self.hash_table_occupied_g, self.active_g,
                                hit_slots_region_g, self.hit_count_g,
                                np.uint32(num_words), np.uint32(rule_len),
                                np.uint32(MAX_WORD_LEN), np.uint32(self.hash_table_mask))
            self.last_gpu_dispatches += 1
            # The slots copy is unavoidably dependent on the count (we
            # can't size/issue it before the kernel tells us how many
            # hits there were), so this is a genuine 2-round-trip
            # dependency chain, not an artifact of how the code is
            # written. An earlier version of this comment claimed
            # reading back a worst-case-sized (max_chunk_words) slots
            # buffer unconditionally would collapse this to one round
            # trip -- it does remove a .wait(), but at RANKER_EXACT_BATCH
            # / large-chunk scale it traded a cheap latency wait for an
            # expensive host-side np.zeros() allocation+memset AND a
            # PCIe transfer sized to the chunk instead of to the actual
            # (usually much smaller) hit count, which measured SLOWER
            # end-to-end. Reverted: read the count, then copy exactly
            # `cnt` elements into a reused (not freshly allocated) host
            # buffer, so the only recurring per-call cost is the two
            # waits plus a transfer proportional to real data.
            cl.enqueue_copy(self.queue, self._single_count_host, self.hit_count_g).wait()
            cnt = int(self._single_count_host[0])
            if cnt:
                host_slots = np.empty(cnt, dtype=np.uint32)
                cl.enqueue_copy(self.queue, host_slots,
                                 hit_slots_region_g.get_sub_region(
                                     0, cnt * np.uint32().itemsize)).wait()
                slot_parts.append(host_slots)
            chunk_done += 1
            if progress_callback is not None:
                progress_callback(chunk_done, chunk_total, 1, int(num_words))
        # DEDUPLICATE across the whole wordlist before this becomes the
        # round's "exact" gain. Two different base words can both produce
        # the same cracked output under one rule (e.g. two words that
        # collapse to the same string after a truncate/lowercase rule, or
        # simply two independent words that happen to equal the same
        # cracked password); each is a separate recorded hit but they
        # cover the SAME target. Counting them separately -- as the raw
        # per-chunk `cnt` used to -- inflates the candidate's gain above
        # its true marginal coverage, exactly the gap rulest's
        # `_celf_select_from_upper_bounds` docstring calls out: only a
        # deduplicated score may ever decide a round's winner. The old
        # code here (and the batch score_against_active_kernel path
        # callers must not treat as exact) counted raw hits, which is why
        # a rule that happened to re-cover already-picked ground many
        # times over could out-rank a rule with genuinely higher unique
        # coverage.
        slots = _unique_exact_slots(slot_parts)
        total_gain = int(slots.shape[0])
        return total_gain, slots

    def _profile_clock(self):
        return time.perf_counter() if self.exact_profiling_enabled else 0.0

    def _record_exact_stage(self, name, seconds):
        if not self.exact_profiling_enabled:
            return
        entry = self.exact_stage_profile.setdefault(name, [0, 0.0])
        entry[0] += 1
        entry[1] += max(0.0, float(seconds))

    @staticmethod
    def _event_seconds(event):
        """Return an OpenCL event duration in seconds when profiling exists."""
        if event is None:
            return None
        try:
            profile = event.profile
            return max(0.0, (int(profile.end) - int(profile.start)) / 1_000_000_000.0)
        except Exception:
            # Profiling is optional; older drivers may not expose event timing.
            return None

    def record_exact_batch_winner(self, rule_idx):
        """Preserve one current batch winner's unique slots on the GPU.

        The per-rule hash table/list scratch is reused by the next exact batch.
        Copy only the selected rule's unique slot list D2D to a dedicated
        buffer, so apply_winner_and_clear can use the recorded-slot kernel
        without a host hit transfer or a second full wordlist pass.
        """
        if not self.exact_gpu_unique_enabled:
            raise RuntimeError("GPU exact-winner capture requires GPU exact deduplication")
        positions = self._last_exact_batch_rule_positions or {}
        local_idx = positions.get(int(rule_idx))
        if local_idx is None or self._last_exact_batch_counts is None:
            raise RuntimeError(f"No exact GPU batch result is available for rule {rule_idx}")
        count = int(self._last_exact_batch_counts[local_idx])
        if count < 0 or count > self._exact_words_per_rule_cap:
            raise RuntimeError(f"Invalid exact winner hit count for rule {rule_idx}: {count}")
        if count:
            previous_copy = self._event_seconds(self._last_winner_d2d_event)
            if previous_copy is not None:
                self._record_exact_stage("winner_slots_d2d_gpu", previous_copy)
            byte_count = count * np.dtype(np.uint32).itemsize
            src_offset = (
                local_idx * self._exact_words_per_rule_cap * np.dtype(np.uint32).itemsize)
            # Use byte offsets instead of get_sub_region(): OpenCL sub-buffer
            # origins must satisfy CL_DEVICE_MEM_BASE_ADDR_ALIGN, while a
            # rule segment stride (words_per_rule * 4) is not necessarily
            # aligned. A direct buffer copy accepts arbitrary byte offsets.
            # Same in-order queue: this copy completes before any later batch
            # reset or winner-clear kernel, without a host synchronization.
            self._last_winner_d2d_event = cl.enqueue_copy(
                self.queue, self.exact_winner_slots_g, self.exact_hit_slots_g,
                byte_count=byte_count, src_offset=src_offset, dst_offset=0)
            self.exact_winner_d2d_copies += 1
            self.exact_winner_d2d_bytes += byte_count
        if count == 0:
            self._last_winner_d2d_event = None
        self._last_single_hits = None
        self._last_gpu_recorded_hits = (int(rule_idx), count)
        return count

    def score_exact_batch(self, rule_indices, wordlist_path, progress_callback=None):
        """Return exact deduplicated gains for a batch of candidate rules.

        For one resident word chunk, a bounded per-rule GPU hash set computes
        exact unique counts directly; only the small count vector is copied to
        the host, avoiding hit-stream D2H and CPU np.unique. Multi-chunk inputs
        retain the compact hit-stream fallback so duplicates spanning chunks
        are still removed exactly.

        With RANKER_GREEDY_PROFILE=1, collect separate CPU, synchronization,
        kernel and transfer timings. Readback wait durations are intentionally
        reported separately from GPU event durations because the former include
        waiting for earlier queued work and must not be summed with device times.
        """
        batch_started = self._profile_clock()
        n = len(rule_indices)
        self.last_gpu_dispatches = 0
        if n == 0:
            return {}
        if n > self.exact_batch_cap:
            raise ValueError(
                f"score_exact_batch got {n} rules, exceeds exact_batch_cap={self.exact_batch_cap}")

        t0 = self._profile_clock()
        rules_batch_np = np.ascontiguousarray(self.encoded[np.asarray(rule_indices, dtype=np.int64)])
        rules_region_g = self.rules_g.get_sub_region(0, n * MAX_RULE_LEN)
        rules_copy_event = cl.enqueue_copy(self.queue, rules_region_g, rules_batch_np)
        self._record_exact_stage("rules_pack_and_enqueue_cpu", self._profile_clock() - t0)
        rules_event_seconds = (self._event_seconds(rules_copy_event)
                                if self.exact_profiling_enabled else None)
        if rules_event_seconds is not None:
            self._record_exact_stage("rules_h2d_gpu", rules_event_seconds)

        if self.exact_gpu_unique_enabled:
            out = {}
            for words_g, num_words in self._iter_word_chunks(wordlist_path):
                num_words = int(num_words)
                if num_words * n > MAX_DISPATCH_ITEMS:
                    raise RuntimeError(
                        "GPU exact-dedup batch exceeded MAX_DISPATCH_ITEMS after planning")
                # Only the active n rule segments need clearing. The buffer
                # is sized to exact_batch_cap, but late CELF rounds often
                # resolve smaller batches.
                table_bytes = (
                    self.exact_gpu_unique_capacity * n * np.dtype(np.int32).itemsize)
                t0 = self._profile_clock()
                unique_reset_event = cl.enqueue_fill_buffer(
                    self.queue, self.exact_gpu_unique_slots_g, np.int32(-1),
                    0, table_bytes)
                count_fill_event = cl.enqueue_fill_buffer(
                    self.queue, self.exact_rule_hit_counts_g, np.int32(0),
                    0, n * np.int32().itemsize)
                self._record_exact_stage("exact_unique_reset_enqueue_cpu", self._profile_clock() - t0)

                t0 = self._profile_clock()
                global_size = (
                    int(math.ceil((num_words * n) / LOCAL_WORK_SIZE)) * LOCAL_WORK_SIZE,)
                exact_event = self.exact_gpu_unique_kernel(
                    self.queue, global_size, (LOCAL_WORK_SIZE,),
                    words_g, rules_region_g, self.hash_table_g,
                    self.hash_table_occupied_g, self.active_g,
                    self.exact_gpu_unique_slots_g, self.exact_hit_slots_g,
                    self.exact_rule_hit_counts_g,
                    np.uint32(num_words), np.uint32(n),
                    np.uint32(self.exact_gpu_unique_capacity),
                    np.uint32(self._exact_words_per_rule_cap),
                    np.uint32(MAX_WORD_LEN), np.uint32(self.hash_table_mask))
                self._record_exact_stage("exact_kernel_enqueue_cpu", self._profile_clock() - t0)
                self.last_gpu_dispatches += 1
                self.exact_batch_chunks += 1
                self.exact_gpu_unique_batches += 1

                host_counts = self._exact_counts_host[:n]
                t0 = self._profile_clock()
                count_copy_event = cl.enqueue_copy(
                    self.queue, host_counts, self.exact_rule_hit_counts_g)
                count_copy_event.wait()
                self._record_exact_stage("count_readback_wait_wall", self._profile_clock() - t0)
                if self.exact_profiling_enabled:
                    for stage, event in (("exact_unique_reset_gpu", unique_reset_event),
                                         ("count_reset_gpu", count_fill_event),
                                         ("exact_kernel_gpu", exact_event),
                                         ("count_d2h_gpu", count_copy_event)):
                        elapsed = self._event_seconds(event)
                        if elapsed is not None:
                            self._record_exact_stage(stage, elapsed)
                self.exact_count_d2h_copies += 1
                self.exact_count_d2h_bytes += int(host_counts.nbytes)
                if np.any(host_counts < 0) or np.any(host_counts > num_words):
                    raise RuntimeError(
                        "GPU exact deduplication returned an invalid per-rule unique count")
                self.exact_nonempty_rule_rows += int(np.count_nonzero(host_counts))
                self._last_exact_batch_rule_positions = {
                    int(ridx): local_i for local_i, ridx in enumerate(rule_indices)
                }
                self._last_exact_batch_counts = host_counts.copy()
                for local_i, ridx in enumerate(rule_indices):
                    out[int(ridx)] = (int(host_counts[local_i]), None)
                if progress_callback is not None:
                    progress_callback(1, 1, n, num_words)
            self._record_exact_stage(
                "score_exact_batch_total_wall", self._profile_clock() - batch_started)
            return out

        slot_parts = {int(ridx): [] for ridx in rule_indices}
        chunk_total = (len(self._word_chunks_gpu) if self._word_chunks_gpu is not None
                       else len(self._word_chunks_host) if self._word_chunks_host is not None
                       else None)
        chunk_done = 0
        for words_g, num_words in self._iter_word_chunks(wordlist_path):
            num_words = int(num_words)
            pair_count = num_words * n

            t0 = self._profile_clock()
            count_fill_event = cl.enqueue_fill_buffer(
                self.queue, self.exact_rule_hit_counts_g, np.int32(0), 0,
                n * np.int32().itemsize)
            global_size = (int(math.ceil(pair_count / LOCAL_WORK_SIZE)) * LOCAL_WORK_SIZE,)
            exact_event = self.exact_batch_kernel(
                self.queue, global_size, (LOCAL_WORK_SIZE,),
                words_g, rules_region_g, self.hash_table_g,
                self.hash_table_occupied_g, self.active_g,
                self.exact_hit_slots_g, self.exact_rule_hit_counts_g,
                np.uint32(num_words), np.uint32(n),
                np.uint32(self._exact_words_per_rule_cap),
                np.uint32(MAX_WORD_LEN), np.uint32(self.hash_table_mask))
            self._record_exact_stage("exact_kernel_enqueue_cpu", self._profile_clock() - t0)
            self.last_gpu_dispatches += 1
            self.exact_batch_chunks += 1

            # Small control readback: n counters, not an n x num_words matrix.
            host_counts = self._exact_counts_host[:n]
            t0 = self._profile_clock()
            count_copy_event = cl.enqueue_copy(
                self.queue, host_counts, self.exact_rule_hit_counts_g)
            count_copy_event.wait()
            self._record_exact_stage("count_readback_wait_wall", self._profile_clock() - t0)
            if self.exact_profiling_enabled:
                for stage, event in (("count_reset_gpu", count_fill_event),
                                     ("exact_kernel_gpu", exact_event),
                                     ("count_d2h_gpu", count_copy_event)):
                    elapsed = self._event_seconds(event)
                    if elapsed is not None:
                        self._record_exact_stage(stage, elapsed)
            self.exact_count_d2h_copies += 1
            self.exact_count_d2h_bytes += int(host_counts.nbytes)
            if np.any(host_counts < 0) or np.any(host_counts > num_words):
                raise RuntimeError(
                    "GPU exact scoring returned an invalid per-rule hit count")

            t0 = self._profile_clock()
            offsets = self._exact_offsets_host[:n + 1]
            offsets[0] = 0
            offsets[1:] = np.cumsum(host_counts, dtype=np.uint64).astype(np.uint32)
            total_hits = int(offsets[n])
            self._record_exact_stage("prefix_offsets_cpu", self._profile_clock() - t0)
            if total_hits:
                # Upload the small prefix vector, then compact only the
                # actual hits. Binary search maps each packed index back to
                # its rule-local source segment without a rule-id side array.
                t0 = self._profile_clock()
                offsets_copy_event = cl.enqueue_copy(
                    self.queue, self.exact_rule_offsets_g, offsets)
                compact_global = (
                    int(math.ceil(total_hits / LOCAL_WORK_SIZE)) * LOCAL_WORK_SIZE,)
                compact_event = self.exact_compact_kernel(
                    self.queue, compact_global, (LOCAL_WORK_SIZE,),
                    self.exact_hit_slots_g, self.exact_rule_offsets_g,
                    self.exact_compact_hit_slots_g, np.uint32(n),
                    np.uint32(self._exact_words_per_rule_cap),
                    np.uint32(total_hits))
                self._record_exact_stage("compaction_enqueue_cpu", self._profile_clock() - t0)
                self.last_gpu_dispatches += 1
                self.exact_compaction_launches += 1

                # Exactly one bulk D2H result read per non-empty word chunk.
                host_compact = np.empty(total_hits, dtype=np.uint32)
                t0 = self._profile_clock()
                result_copy_event = cl.enqueue_copy(
                    self.queue, host_compact, self.exact_compact_hit_slots_g)
                result_copy_event.wait()
                self._record_exact_stage("result_readback_wait_wall", self._profile_clock() - t0)
                if self.exact_profiling_enabled:
                    for stage, event in (("offsets_h2d_gpu", offsets_copy_event),
                                         ("compaction_kernel_gpu", compact_event),
                                         ("result_d2h_gpu", result_copy_event)):
                        elapsed = self._event_seconds(event)
                        if elapsed is not None:
                            self._record_exact_stage(stage, elapsed)
                self.exact_result_d2h_copies += 1
                self.exact_result_d2h_bytes += int(host_compact.nbytes)
                t0 = self._profile_clock()
                self.exact_nonempty_rule_rows += _append_compacted_exact_hits(
                    rule_indices, host_compact, host_counts, slot_parts)
                self._record_exact_stage("split_hits_cpu", self._profile_clock() - t0)

            chunk_done += 1
            if progress_callback is not None:
                progress_callback(chunk_done, chunk_total, n, num_words)

        out = {}
        for ridx in rule_indices:
            ridx = int(ridx)
            parts = slot_parts[ridx]
            t0 = self._profile_clock()
            # The common resident-wordlist path has one chunk. The helper
            # avoids concatenating a single segment into a needless copy.
            slots = _unique_exact_slots(parts)
            self._record_exact_stage("unique_cpu", self._profile_clock() - t0)
            out[ridx] = (int(slots.shape[0]), slots)
        self._record_exact_stage("score_exact_batch_total_wall", self._profile_clock() - batch_started)
        return out

    def apply_winner_and_clear(self, rule_idx, rule_str, wordlist_path):
        """Runs the winning rule once against the wordlist, clearing
        every cracked hash it (still) covers out of `active`. Returns
        the true number of bits actually cleared this round.

        FAST PATH: if `rule_idx` is the rule _score_single_recording()
        most recently scored (i.e. score_batch() was last called with
        just this one candidate -- the common case, see score_batch's
        docstring), its exact hit-slot list is already known, captured
        against this same, still-unchanged `active` set (nothing else
        can have modified `active` between that scoring call and this
        one -- rounds only mutate it here, once, for the chosen
        winner). Clearing those recorded slots directly with
        clear_recorded_slots_kernel costs one tiny launch over `gain`
        items instead of a full extra wordlist pass.

        Falls back to the original full-wordlist apply_and_clear_kernel
        pass whenever that cache doesn't apply: round 1 (winner is
        read directly off the upper-bound pass, never individually
        rescored), or a round whose winner came from a multi-rule
        rescore batch (no per-rule recording happens there)."""
        self.last_gpu_dispatches = 0
        if (self._last_gpu_recorded_hits is not None
                and self._last_gpu_recorded_hits[0] == rule_idx):
            _, n_hits = self._last_gpu_recorded_hits
            self._last_gpu_recorded_hits = None
            if n_hits == 0:
                return 0
            cl.enqueue_fill_buffer(self.queue, self.cleared_count_g, np.int32(0), 0,
                                    np.int32().itemsize)
            global_size = (int(math.ceil(n_hits / LOCAL_WORK_SIZE)) * LOCAL_WORK_SIZE,)
            self.clear_recorded_kernel(
                self.queue, global_size, (LOCAL_WORK_SIZE,),
                self.active_g, self.exact_winner_slots_g, self.cleared_count_g,
                np.uint32(n_hits))
            self.last_gpu_dispatches += 1
            host_count = np.zeros(1, dtype=np.int32)
            cl.enqueue_copy(self.queue, host_count, self.cleared_count_g).wait()
            winner_copy_seconds = self._event_seconds(self._last_winner_d2d_event)
            if winner_copy_seconds is not None:
                self._record_exact_stage("winner_slots_d2d_gpu", winner_copy_seconds)
            self._last_winner_d2d_event = None
            return int(host_count[0])

        self._last_gpu_recorded_hits = None
        if self._last_single_hits is not None and self._last_single_hits[0] == rule_idx:
            _, slots = self._last_single_hits
            self._last_single_hits = None
            n_hits = len(slots)
            if n_hits == 0:
                return 0
            slots_g = cl.Buffer(self.context,
                                 cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                                 hostbuf=np.ascontiguousarray(slots, dtype=np.uint32))
            cl.enqueue_fill_buffer(self.queue, self.cleared_count_g, np.int32(0), 0,
                                    np.int32().itemsize)
            global_size = (int(math.ceil(n_hits / LOCAL_WORK_SIZE)) * LOCAL_WORK_SIZE,)
            self.clear_recorded_kernel(self.queue, global_size, (LOCAL_WORK_SIZE,),
                                        self.active_g, slots_g, self.cleared_count_g,
                                        np.uint32(n_hits))
            self.last_gpu_dispatches += 1
            host_count = np.zeros(1, dtype=np.int32)
            cl.enqueue_copy(self.queue, host_count, self.cleared_count_g).wait()
            return int(host_count[0])

        self._last_single_hits = None
        rb = rule_str.encode('utf-8', errors='surrogateescape')[:MAX_RULE_LEN]
        rule_np = np.zeros(MAX_RULE_LEN, dtype=np.uint8)
        rule_np[:len(rb)] = np.frombuffer(rb, dtype=np.uint8)
        cl.enqueue_copy(self.queue, self.single_rule_g, rule_np)
        cl.enqueue_fill_buffer(self.queue, self.cleared_count_g, np.int32(0), 0,
                                np.int32().itemsize)

        for words_g, num_words in self._iter_word_chunks(wordlist_path):
            global_size = (int(math.ceil(num_words / LOCAL_WORK_SIZE)) * LOCAL_WORK_SIZE,)
            self.clear_kernel(self.queue, global_size, (LOCAL_WORK_SIZE,),
                               words_g, self.single_rule_g, self.hash_table_g,
                               self.hash_table_occupied_g, self.active_g,
                               self.cleared_count_g, np.uint32(num_words),
                               np.uint32(len(rb)), np.uint32(MAX_WORD_LEN),
                               np.uint32(self.hash_table_mask))
            self.last_gpu_dispatches += 1

        host_count = np.zeros(1, dtype=np.int32)
        cl.enqueue_copy(self.queue, host_count, self.cleared_count_g).wait()
        return int(host_count[0])


def _collect_fresh_exact_batch(candidate_heap, fresh_this_round, cap,
                               can_beat, *, scan_factor=4):
    """Collect fresh contenders within a bounded heap window.

    Non-fresh entries interleaved among fresh candidates are deferred and
    pushed back unchanged. Exact-scoring is safe here because it does not
    mutate the active coverage set; all contenders are compared before commit.
    """
    import heapq
    cap = max(1, int(cap))
    scan_limit = max(cap, cap * max(1, int(scan_factor)))
    resolved, deferred = [], []
    scanned = 0
    while candidate_heap and len(resolved) < cap and scanned < scan_limit:
        entry = heapq.heappop(candidate_heap)
        scanned += 1
        _neg_priority, idx, bound = entry
        idx = int(idx)
        if not can_beat(int(bound), idx):
            deferred.append(entry)
            break
        if idx in fresh_this_round:
            fresh_this_round.discard(idx)
            resolved.append(idx)
        else:
            deferred.append(entry)
    for entry in deferred:
        heapq.heappush(candidate_heap, entry)
    return resolved


def _append_compacted_exact_hits(rule_indices, host_hits, rule_counts, slot_parts):
    """Split one packed hit stream into per-rule parts using its counts.

    Duplicates are retained here and removed by the final exact ``np.unique``
    per rule across all word chunks.
    """
    counts = np.asarray(rule_counts, dtype=np.int64)
    hits = np.asarray(host_hits, dtype=np.uint32)
    if counts.ndim != 1 or counts.size != len(rule_indices):
        raise ValueError("per-rule exact hit counts do not match rule batch")
    if np.any(counts < 0):
        raise ValueError("per-rule exact hit counts must be non-negative")
    expected = int(counts.sum(dtype=np.int64))
    if hits.size != expected:
        raise ValueError(
            f"compacted exact-hit stream has {hits.size} slots; expected {expected}")
    offset = 0
    nonempty = 0
    for ridx, count in zip(rule_indices, counts):
        count = int(count)
        if count:
            slot_parts[int(ridx)].append(hits[offset:offset + count])
            nonempty += 1
        offset += count
    return nonempty


def celf_select_recompute_gpu(rules, wordlist_path, cracked_hashes_sorted,
                               rule_batch_size, words_per_gpu_batch,
                               device_id=None, budget=None, cost_alpha=0.0):
    """Lazy-greedy max-coverage selection using a batched CELF heap.

    The previous implementation kept a fixed array sorted by the original
    full-target upper bound. As the active target set shrank, more candidates
    had to be revalidated because the round's best marginal gain decreased,
    causing more full-wordlist GPU rescans per selected rule.

    This version keeps the current upper bound of each candidate in a max-heap
    (implemented as min-heap of negative gains). Once a candidate is rescored,
    its exact gain becomes its new bound and is pushed back into the heap.
    A round stops as soon as the heap's next bound cannot beat the current
    exact winner. This preserves the CELF lazy-greedy invariant and the
    original deterministic tie-break: smaller rule index wins equal gain.

    cost_alpha enables cost-weighted CELF (ported from rulest's
    `_celf_select_from_upper_bounds`): the heap is ordered by
    gain / cost(rule) instead of raw gain, where cost(rule) grows with
    token count as max(1, parsed_command_count(rule)) ** cost_alpha. With the
    default cost_alpha=0.0 every rule costs 1.0 and this is byte-for-byte
    the old equal-cost greedy -- selection order and output are unchanged.
    With cost_alpha > 0, a cheaper rule that covers the same (or only
    marginally more) of the active target set is preferred over a pricier
    one, which is the one capability the old equal-cost greedy had no way
    to express at all.

    RANKER_GREEDY_RESCORE_BATCH controls speculative contenders rescored
    together after the first candidate (default 256). Its effective value
    is clamped by rule_batch_size and MAX_DISPATCH_ITEMS / max_chunk_words,
    so a batch does not split into multiple kernel launches unnecessarily.

    RANKER_EXACT_BATCH controls how many lazily-promoted candidates are
    resolved to exact, deduplicated gains together (default 256). It is
    clamped to 256 and to the same dispatch ceiling. For a single resident
    word chunk, exact unique counts are computed with a per-rule GPU hash set
    and only counters are copied to the host; multi-chunk lists use the
    compact hit-stream fallback to preserve cross-chunk deduplication. The
    GPU-dedup path can be disabled with RANKER_EXACT_GPU_DEDUP=0.

    These are tuning defaults based on the supplied profile, not a claim
    that a new RTX 3060 Ti benchmark has already confirmed a speedup.
    """
    import heapq

    overlong = [r for r in rules if len(r.encode('utf-8', errors='surrogateescape')) > MAX_RULE_LEN]
    if overlong:
        raise ValueError(
            f"{len(overlong)} candidate rules exceed MAX_RULE_LEN={MAX_RULE_LEN}; "
            "refusing to truncate rule bytes."
        )

    if budget is not None:
        try:
            budget = int(budget)
        except (TypeError, ValueError) as exc:
            raise ValueError("Selection budget must be a non-negative integer (0 means saturation).") from exc
        if budget < 0:
            raise ValueError("Selection budget cannot be negative; use 0 to continue until saturation.")

    n_rules = len(rules)
    log(f"{blue('Recompute-GPU greedy select:')} {cyan(f'{n_rules:,}')} {bold('candidates,')} "
        f"{cyan(f'{len(cracked_hashes_sorted):,}')} {bold('cracked universe')}")

    encoded = np.zeros((n_rules, MAX_RULE_LEN), dtype=np.uint8)
    rule_lens = np.zeros(n_rules, dtype=np.uint32)
    for i, r in enumerate(rules):
        rb = r.encode('utf-8', errors='surrogateescape')[:MAX_RULE_LEN]
        encoded[i, :len(rb)] = np.frombuffer(rb, dtype=np.uint8)
        rule_lens[i] = len(rb)

    t_scorer0 = time.time()
    scorer = _GpuScorer(encoded, len(cracked_hashes_sorted), cracked_hashes_sorted,
                         rule_batch_size, words_per_gpu_batch, device_id,
                         wordlist_path=wordlist_path, rule_lens=rule_lens)
    t_scorer_init = time.time() - t_scorer0

    # --- Profiling (RANKER_GREEDY_PROFILE=1) -----------------------------
    # Per-stage {count, total_seconds} so a tuning pass can see WHERE the
    # time actually goes -- GPU-dispatch latency (many small round-trips),
    # kernel compute time against a big resident wordlist, or Python/heap
    # overhead -- instead of guessing from the overall rules/s figure.
    # Overhead when disabled is one bool check per call site.
    profiling = os.environ.get('RANKER_GREEDY_PROFILE', '0') == '1'
    prof = {} if profiling else None
    resolve_batch_sizes = [] if profiling else None

    def _prof(name, dt, n=1):
        if prof is None:
            return
        c, t = prof.get(name, (0, 0.0))
        prof[name] = (c + n, t + dt)

    class _Timed:
        __slots__ = ('name', 'n', 't0')
        def __init__(self, name, n=1):
            self.name = name
            self.n = n
        def __enter__(self):
            if profiling:
                self.t0 = time.time()
            return self
        def __exit__(self, *exc):
            if profiling:
                _prof(self.name, time.time() - self.t0, self.n)

    if profiling:
        log(f"{dim(f'[CELF profile] scorer init (hash table + wordlist preload): {t_scorer_init:.2f}s')}")

    # Pass 1: exact score against the full target set. These values are valid
    # upper bounds for every later round because coverage is monotone.
    upper_bound = np.zeros(n_rules, dtype=np.int64)
    total_batches = math.ceil(n_rules / rule_batch_size)
    # min_interval matches the web UI's own PROGRESS_LOG_MIN_INTERVAL (app.py)
    # so this stage never redraws faster than the browser will ever display:
    # redrawing at the default 0.5s cadence just produces frames the UI
    # throttle immediately discards, for no benefit, over a stage that can
    # run for a long time on a large rule pool.
    pbar = ProgressBar(total=total_batches, desc=cyan("Upper-bound pass (rule batches)"),
                unit="batch", min_interval=2.0)
    for start in range(0, n_rules, rule_batch_size):
        end = min(start + rule_batch_size, n_rules)
        idx_chunk = np.arange(start, end)
        with _Timed("upper_bound_pass", n=end - start):
            upper_bound[start:end] = scorer.score_batch(idx_chunk, wordlist_path)
        pbar.update(1)
    pbar.close()

    # costs[index] is read every round by priority()/push(), including for
    # rules that start out with bound=0 and never enter the heap, so it has
    # to stay a full-length, O(1)-indexable sequence either way -- but it
    # skips all per-rule Python work in the (default) cost_alpha<=0 case,
    # where cost is always 1.0 and priority == raw gain.
    if cost_alpha <= 0:
        costs = _ConstantCosts(1.0)
    else:
        costs = [_rule_cost(r, cost_alpha) for r in rules]

    # Max-heap by gain/cost priority; smaller rule index wins ties naturally
    # because heap entries are (-priority, rule_index, raw_gain). A
    # candidate's exact gain replaces its older, looser bound after it is
    # rescored. The raw gain is carried alongside the priority so winner
    # bookkeeping (cleared counts, apply_winner_and_clear) always deals in
    # true coverage counts, never in cost-normalized scores.
    candidate_heap = [
        (-int(upper_bound[i]) / costs[i], int(i), int(upper_bound[i]))
        for i in range(n_rules)
        if upper_bound[i] > 0
    ]
    heapq.heapify(candidate_heap)
    n_active = len(candidate_heap)
    log(f"{green('Candidates with >=1 hit:')} {cyan(f'{n_active:,}')}/{cyan(f'{n_rules:,}')}")

    # Describe the candidate landscape before greedy selection. The raw
    # upper-bound kernel counts (word, rule) hits and can include duplicates;
    # these are pruning bounds, NOT exact unique-coverage gains. Emit these
    # diagnostics only when profiling is enabled to keep the default path
    # free of an extra O(n_rules) analysis pass.
    if profiling:
        zero_hit = n_rules - n_active
        active_pct = (100.0 * n_active / n_rules) if n_rules else 0.0
        log(
            f"[CELF profile] candidate pool: total={n_rules:,}, active={n_active:,} "
            f"({active_pct:.2f}%), zero-hit={zero_hit:,}."
        )
        if candidate_heap:
            _top_priority, top_idx, top_bound = candidate_heap[0]
            top_priority = -float(_top_priority)
            log(
                f"[CELF profile] top-1 priority upper bound: rule={int(top_idx)}, "
                f"raw_hits={int(top_bound):,}, priority={top_priority:,.4f}."
            )
        else:
            log("[CELF profile] top-1 priority upper bound: none (no active candidates).")

        active_bounds = upper_bound[upper_bound > 0]
        for top_n in (10, 100):
            take = min(top_n, int(active_bounds.size))
            if take <= 0:
                log(f"[CELF profile] top-{top_n} raw upper-bound distribution: n=0.")
                continue
            top_values = np.partition(active_bounds, active_bounds.size - take)[-take:]
            log(
                f"[CELF profile] top-{top_n} raw upper-bound distribution: n={take}, "
                f"min={int(top_values.min()):,}, median={float(np.median(top_values)):,.1f}, "
                f"mean={float(top_values.mean()):,.1f}, max={int(top_values.max()):,}."
            )

    # A zero or omitted budget means there is no user-imposed rule-count cap.
    # The greedy loop then stops only when every remaining candidate has zero
    # exact marginal coverage (or the candidate heap is exhausted).
    unlimited_selection = budget is None or budget == 0
    limit = n_active if unlimited_selection else min(int(budget), n_active)
    selection_target = "saturation" if unlimited_selection else f"{limit:,}"
    if unlimited_selection:
        log(f"{blue('Selection budget:')} {cyan('0')} — no fixed rule-count cap; "
            f"continuing until candidate-pool saturation ({n_active:,} active candidates max).")
    else:
        log(f"{blue('Selection budget:')} {cyan(f'{limit:,}')} rules.")
    greedy_rescore_batch = max(
        1,
        int(os.environ.get('RANKER_GREEDY_RESCORE_BATCH', '256')),
    )
    max_words_per_dispatch = max(
        1, int(getattr(scorer, '_max_chunk_words', words_per_gpu_batch)))
    max_rules_per_dispatch = max(1, MAX_DISPATCH_ITEMS // max_words_per_dispatch)
    greedy_rescore_batch = min(
        greedy_rescore_batch,
        max(1, int(rule_batch_size)),
        max_rules_per_dispatch,
    )

    selected = []
    round_num = 0
    total_rescored_rules = 0
    total_gpu_dispatches = 0
    round_t0 = time.time()
    first_round_exact_challengers = 0
    first_round_batch_tightened = 0
    first_round_seed_idx = None
    first_round_winner_idx = None
    first_round_winner_gain = None
    first_round_elapsed = None
    first_round_dispatches = 0
    first_round_rescored = 0
    post_first_winner_started_at = None
    post_first_winner_rescored = 0
    post_first_winner_rescore_rate = RollingRate(
        window_seconds=30.0, min_elapsed_seconds=10.0
    )

    # Same reasoning as the upper-bound pass above: this is the long-running
    # greedy-selection stage (minutes to hours for a large budget), so keep
    # its redraw cadence no faster than the web UI's own log throttle.
    pbar = ProgressBar(
        total=limit,
        desc=cyan("CELF (to saturation)" if unlimited_selection else "CELF"),
        unit="rule", bar_width=14,
        rate_window_seconds=30.0, rate_min_elapsed_seconds=10.0,
        min_interval=2.0,
    )

    def _can_beat(bound, idx, cur_priority, cur_idx):
        p = bound / costs[idx]
        return p > cur_priority or (p == cur_priority and idx < cur_idx)

    has_exact_batch = hasattr(scorer, 'score_exact_batch')
    exact_resolve_cap = max(1, int(getattr(scorer, 'exact_batch_cap', 1)))
    round_progress_log_state = {"last_log_at": 0.0}

    def _round_progress_callback(stage):
        """Update the live progress postfix and emit a durable log heartbeat.

        A CELF round can rescore a large fraction of the candidate pool before
        its first winner is committed. The selected/limit counter must remain
        semantically accurate, so inner work is reported separately rather
        than incrementing the winner counter prematurely.
        """
        def _report(done, total, batch_n, words_n):
            chunk_text = f"{done}/{total}" if total else f"{done}/?"
            now = time.monotonic()
            # The scorer updates last_gpu_dispatches as each kernel is
            # launched. Include those in-flight launches before the scoring
            # method returns and the outer loop folds them into this round.
            live_dispatches = dispatches_this_pick + int(
                getattr(scorer, 'last_gpu_dispatches', 0))
            if post_first_winner_started_at is None:
                rescored_rate_text = "--"
            else:
                in_flight_rescored = (
                    int(math.ceil(batch_n * min(1.0, done / total)))
                    if round_num > 1 and total else (batch_n if round_num > 1 else 0)
                )
                observed_rescored = (
                    post_first_winner_rescored + rescored_this_pick + in_flight_rescored
                )
                post_first_winner_rescore_rate.set_count(observed_rescored, now=now)
                rescored_rate = post_first_winner_rescore_rate.rate(now=now)
                rescored_rate_text = (
                    f"{rescored_rate:,.1f}" if rescored_rate is not None else "--"
                )
            postfix = (
                f"round={round_num} | stage={stage}:{chunk_text} "
                f"| selected={len(selected)}/{selection_target} | batch={batch_n} "
                f"| gpu_dispatches={live_dispatches} "
                f"| rescored={rescored_this_pick} "
                f"| rescored/s={rescored_rate_text}"
            )
            pbar.set_postfix_str(postfix, refresh=False)
            if now - round_progress_log_state["last_log_at"] >= 8.0:
                log(
                    f"CELF round {round_num}: {stage} {chunk_text} chunks; "
                    f"batch={batch_n} rules, words/chunk={words_n:,}, "
                    f"selected={len(selected)}/{selection_target}, "
                    f"gpu_dispatches={live_dispatches}, "
                    f"rescored={rescored_this_pick}, "
                    f"rescored/s={rescored_rate_text}."
                )
                round_progress_log_state["last_log_at"] = now
        return _report

    try:
        _score_batch_supports_progress = (
            "progress_callback" in inspect.signature(scorer.score_batch).parameters)
    except (TypeError, ValueError):
        _score_batch_supports_progress = False

    def _score_batch_with_progress(rule_indices, progress_callback):
        # Lightweight test/fallback scorers may implement only the original
        # two-argument API. Production _GpuScorer exposes chunk callbacks.
        if _score_batch_supports_progress:
            return scorer.score_batch(
                rule_indices, wordlist_path, progress_callback=progress_callback)
        return scorer.score_batch(rule_indices, wordlist_path)

    termination_reason = None
    while len(selected) < limit and candidate_heap:
        round_num += 1
        dispatches_this_pick = 0
        rescored_this_pick = 0
        if round_num == 1:
            pbar.set_postfix_str(
                f"round=1 | seed exact starting | selected=0/{selection_target} | "
                f"heap={len(candidate_heap):,}", refresh=True)
            log(
                f"CELF first round started: selected=0/{selection_target}, "
                f"challengers={len(candidate_heap):,}. Inner scoring progress "
                f"will be logged while the first winner is being resolved."
            )

        # Seed this round with one EXACT (deduplicated) evaluation -- never
        # trust the pass-1 upper_bound or a batch-tightened bound as the
        # round winner outright, even for round 1 and even for the heap's
        # current top: score_against_active_kernel (used for the upper-bound
        # pass and for multi-rule batch rescoring below) counts every
        # (word, rule) hit on an active target, so it can overcount a
        # candidate whose rule maps several different words onto the same
        # still-uncovered cracked password. Only _score_single_recording's
        # deduplicated slot set -- what score_batch() of length 1 now
        # returns -- is trustworthy as an exact gain. This mirrors rulest's
        # `_celf_select_from_upper_bounds`, which never lets a batch bound
        # pick a winner either; it only ever tightens the heap.
        _neg_priority, seed_idx, _bound = heapq.heappop(candidate_heap)
        seed_idx = int(seed_idx)
        if profiling and round_num == 1:
            first_round_seed_idx = seed_idx
        with _Timed("seed_exact"):
            seed_gain = int(_score_batch_with_progress(
                np.asarray([seed_idx], dtype=np.int64),
                _round_progress_callback("seed-exact"))[0])
        dispatches_this_pick += max(1, int(getattr(scorer, 'last_gpu_dispatches', 1)))
        rescored_this_pick += 1
        total_rescored_rules += 1

        best_idx = seed_idx
        best_gain = seed_gain
        best_priority = best_gain / costs[best_idx]
        # Indices whose heap entry is currently a batch-tightened bound,
        # not yet an exact score -- they must be singly exact-scored before
        # they are allowed to beat/replace best_idx this round.
        fresh_this_round = set()

        while candidate_heap:
            top_bound = int(candidate_heap[0][2])
            top_idx = int(candidate_heap[0][1])
            # No unseen candidate can beat the exact winner's priority. For
            # equal priority, only a smaller original index could replace it.
            if not _can_beat(top_bound, top_idx, best_priority, best_idx):
                break

            if top_idx in fresh_this_round:
                # This candidate's heap entry is a batch bound, not an
                # exact score yet. Gather a small group of fresh
                # contenders that still beat the current best and resolve
                # them in ONE dedup-exact dispatch (score_exact_batch)
                # instead of one GPU round-trip per candidate -- the
                # per-candidate version of this is what made round
                # latency dominate after the correctness fix (every
                # promoted candidate used to cost a full wordlist-pass
                # round-trip on its own). Correctness is unchanged: each
                # resolved candidate still gets a true deduplicated gain
                # before it is allowed to contend for the win, same as a
                # single score_batch([idx]) call would give.
                resolve_batch = _collect_fresh_exact_batch(
                    candidate_heap, fresh_this_round, exact_resolve_cap,
                    lambda bound, idx: _can_beat(bound, idx, best_priority, best_idx),
                    scan_factor=4)
                if not resolve_batch:
                    continue
                if profiling:
                    resolve_batch_sizes.append(len(resolve_batch))

                if has_exact_batch:
                    pbar.set_postfix_str(
                        f"round={round_num} | exact batch starting "
                        f"| batch={len(resolve_batch)} rules "
                        f"| selected={len(selected)}/{selection_target} "
                        f"| gpu_dispatches={dispatches_this_pick} "
                        f"| rescored={rescored_this_pick}", refresh=True)
                    with _Timed("fresh_resolve_exact_batch", n=len(resolve_batch)):
                        exact = scorer.score_exact_batch(
                            resolve_batch, wordlist_path,
                            progress_callback=_round_progress_callback("exact-resolve"))
                    dispatches_this_pick += max(1, int(getattr(scorer, 'last_gpu_dispatches', 1)))
                else:
                    # Fallback for scorers without score_exact_batch (e.g.
                    # the pure-Python test fake, which is already exact
                    # per-call and not GPU-latency bound).
                    exact = {}
                    with _Timed("fresh_resolve_fallback", n=len(resolve_batch)):
                        for ridx in resolve_batch:
                            g = int(scorer.score_batch(
                                np.asarray([ridx], dtype=np.int64), wordlist_path)[0])
                            exact[ridx] = (g, None)
                    dispatches_this_pick += len(resolve_batch)
                if profiling and round_num == 1:
                    # Count true deduplicated exact challenger evaluations,
                    # excluding the seed candidate which is reported separately.
                    first_round_exact_challengers += len(resolve_batch)
                rescored_this_pick += len(resolve_batch)
                total_rescored_rules += len(resolve_batch)

                batch_best_idx = None
                batch_best_gain = 0
                batch_best_priority = float("-inf")
                for ridx in resolve_batch:
                    gain = int(exact[ridx][0])
                    priority = gain / costs[ridx]
                    if (batch_best_idx is None or priority > batch_best_priority
                            or (priority == batch_best_priority and ridx < batch_best_idx)):
                        batch_best_idx = int(ridx)
                        batch_best_gain = gain
                        batch_best_priority = priority

                batch_replaced_best = (
                    batch_best_idx is not None
                    and _can_beat(batch_best_gain, batch_best_idx, best_priority, best_idx)
                )
                if batch_replaced_best:
                    if best_gain > 0:
                        heapq.heappush(
                            candidate_heap, (-best_priority, best_idx, best_gain))
                    best_idx = batch_best_idx
                    best_gain = batch_best_gain
                    best_priority = batch_best_priority
                    winner_slots = exact[batch_best_idx][1]
                    if winner_slots is not None:
                        scorer._last_single_hits = (batch_best_idx, winner_slots)
                    elif getattr(scorer, "exact_gpu_unique_enabled", False):
                        scorer.record_exact_batch_winner(batch_best_idx)

                # Every other exact candidate remains eligible in a later
                # round with its now-tight (exact) heap priority.
                for ridx in resolve_batch:
                    ridx = int(ridx)
                    if batch_replaced_best and ridx == batch_best_idx:
                        continue
                    gain = int(exact[ridx][0])
                    if gain > 0:
                        heapq.heappush(candidate_heap, (-gain / costs[ridx], ridx, gain))
                continue

            batch = []
            while candidate_heap and len(batch) < greedy_rescore_batch:
                top_bound = int(candidate_heap[0][2])
                top_idx = int(candidate_heap[0][1])
                if not _can_beat(top_bound, top_idx, best_priority, best_idx):
                    break
                if top_idx in fresh_this_round:
                    break
                heapq.heappop(candidate_heap)
                batch.append(top_idx)

            if not batch:
                continue

            # score_against_active_kernel's raw per-rule counts: admissible
            # (never smaller than true marginal gain) but possibly inflated
            # by duplicate word->target hits, so these only TIGHTEN each
            # candidate's bound -- they never get compared against
            # best_priority directly, and never replace best_idx.
            pbar.set_postfix_str(
                f"round={round_num} | batch-tighten starting "
                f"| batch={len(batch)} rules | selected={len(selected)}/{selection_target} "
                f"| gpu_dispatches={dispatches_this_pick} "
                f"| rescored={rescored_this_pick}", refresh=False)
            with _Timed("batch_tighten", n=len(batch)):
                gains = _score_batch_with_progress(
                    np.asarray(batch, dtype=np.int64),
                    _round_progress_callback("batch-tighten"))
            dispatches_this_pick += max(1, int(getattr(scorer, 'last_gpu_dispatches', 1)))
            if profiling and round_num == 1:
                first_round_batch_tightened += len(batch)
            rescored_this_pick += len(batch)
            total_rescored_rules += len(batch)

            for local_i, ridx in enumerate(batch):
                ridx = int(ridx)
                gain = int(gains[local_i])
                if gain > 0:
                    heapq.heappush(candidate_heap, (-gain / costs[ridx], ridx, gain))
                    fresh_this_round.add(ridx)

        if best_gain <= 0:
            # No remaining rule contributes any new cracked entries: this is
            # the exact saturation condition for an unlimited selection.
            # Keep the profile total accurate for the final zero-gain round.
            total_gpu_dispatches += dispatches_this_pick
            termination_reason = "saturation reached (no positive marginal coverage remains)"
            break

        with _Timed("apply_winner_and_clear"):
            true_cleared = scorer.apply_winner_and_clear(
                best_idx, rules[best_idx], wordlist_path)
        dispatches_this_pick += int(getattr(scorer, 'last_gpu_dispatches', 0))
        total_gpu_dispatches += dispatches_this_pick
        selected.append((rules[best_idx], true_cleared))
        n_active -= 1

        pbar.update(1)
        round_elapsed = time.time() - round_t0
        round_t0 = time.time()
        if round_num == 1:
            post_first_winner_started_at = time.monotonic()
            post_first_winner_rescored = 0
            post_first_winner_rescore_rate.reset(
                initial_count=0, now=post_first_winner_started_at
            )
            pbar.reset_rate_window(refresh=False)
            log(
                f"CELF first round committed: winner={best_idx}, gain={best_gain:,}, "
                f"elapsed={round_elapsed:.1f}s, gpu_dispatches={dispatches_this_pick:,}, "
                f"rescored={rescored_this_pick:,}.")
            if profiling:
                first_round_winner_idx = int(best_idx)
                first_round_winner_gain = int(best_gain)
                first_round_elapsed = float(round_elapsed)
                first_round_dispatches = int(dispatches_this_pick)
                first_round_rescored = int(rescored_this_pick)
                upper_bound_elapsed = float(prof.get("upper_bound_pass", (0, 0.0))[1])
                log(
                    f"[CELF profile] first winner: rule={first_round_winner_idx}, "
                    f"exact_gain={first_round_winner_gain:,}, "
                    f"seed_rule={first_round_seed_idx}, "
                    f"winner_after_celf={first_round_elapsed:.2f}s, "
                    f"upper_bound_plus_first_winner={upper_bound_elapsed + first_round_elapsed:.2f}s."
                )
                log(
                    f"[CELF profile] first-round challenger work: "
                    f"exact_verified={first_round_exact_challengers:,} (excluding seed), "
                    f"upper_bounds_tightened={first_round_batch_tightened:,}, "
                    f"seed_exact=1, total_rescored={first_round_rescored:,}, "
                    f"gpu_dispatches={first_round_dispatches:,}."
                )
        if round_num > 1 and post_first_winner_started_at is not None:
            post_first_winner_rescored += rescored_this_pick
        if post_first_winner_started_at is not None:
            post_first_winner_rescore_rate.set_count(
                post_first_winner_rescored, now=time.monotonic()
            )
            rescored_rate = post_first_winner_rescore_rate.rate()
            rescored_rate_text = (
                f"{rescored_rate:,.1f}" if rescored_rate is not None else "--"
            )
            post_elapsed = max(0.001, time.monotonic() - post_first_winner_started_at)
            avg_rule_rate_text = (
                f"{max(0, len(selected) - 1) / post_elapsed:,.1f}"
                if post_elapsed >= 1.0 and len(selected) > 1 else "--"
            )
        else:
            rescored_rate_text = "--"
            avg_rule_rate_text = "--"
        pbar.set_postfix({
            "round": round_num,
            "rescored/s": rescored_rate_text,
            "avg_rule/s": avg_rule_rate_text,
            "gpu_dispatches": dispatches_this_pick,
            "rescored": rescored_this_pick,
            "heap": n_active,
            "s/round": f"{round_elapsed:.1f}",
        })

    pbar.close()
    if termination_reason is None:
        if unlimited_selection and (not candidate_heap or len(selected) >= limit):
            termination_reason = "saturation reached (candidate pool exhausted)"
        elif len(selected) >= limit:
            termination_reason = f"selection budget reached ({limit:,} rules)"
        else:
            termination_reason = "candidate pool exhausted before the requested budget"
    log(f"{blue('Selection stop:')} {termination_reason}. Selected {len(selected):,} rules.")

    remaining = scorer.remaining_active_count()
    total_covered = len(cracked_hashes_sorted) - remaining
    if profiling:
        log(f"{blue('Greedy profile:')} {cyan(f'{total_rescored_rules:,}')} "
            f"candidate rescoring(s) after the initial pass; "
            f"rescore_batch={cyan(str(greedy_rescore_batch))}, "
            f"exact_batch_cap={cyan(str(exact_resolve_cap))}, "
            f"gpu_kernel_dispatches={cyan(f'{total_gpu_dispatches:,}')}")
        if getattr(scorer, 'exact_batch_cap_was_clamped', False):
            log(yellow(
                f"[CELF profile] RANKER_EXACT_BATCH was clamped to "
                f"{exact_resolve_cap} to respect MAX_DISPATCH_ITEMS."))
        exact_chunks = int(getattr(scorer, 'exact_batch_chunks', 0))
        count_copies = int(getattr(scorer, 'exact_count_d2h_copies', 0))
        count_bytes = int(getattr(scorer, 'exact_count_d2h_bytes', 0))
        result_copies = int(getattr(scorer, 'exact_result_d2h_copies', 0))
        compact_launches = int(getattr(scorer, 'exact_compaction_launches', 0))
        nonempty_rows = int(getattr(scorer, 'exact_nonempty_rule_rows', 0))
        result_bytes = int(getattr(scorer, 'exact_result_d2h_bytes', 0))
        if exact_chunks:
            result_mib = result_bytes / (1024.0 * 1024.0)
            count_mib = count_bytes / (1024.0 * 1024.0)
            winner_d2d_bytes = int(getattr(scorer, 'exact_winner_d2d_bytes', 0))
            winner_d2d_copies = int(getattr(scorer, 'exact_winner_d2d_copies', 0))
            log(dim(
                f"[CELF profile] exact-result D2H: {result_copies:,} compact "
                f"bulk reads / {compact_launches:,} GPU compactions; "
                f"{result_mib:.1f} MiB hit data; counters: {count_copies:,} "
                f"small reads, {count_mib:.3f} MiB; "
                f"{nonempty_rows:,} non-empty rule rows across "
                f"{exact_chunks:,} chunks; winner-slot D2D cache: "
                f"{winner_d2d_copies:,} copies, "
                f"{winner_d2d_bytes / (1024.0 * 1024.0):.1f} MiB."))

        total_time = sum(t for _, t in prof.values())
        log(f"{blue('--- CELF stage breakdown (RANKER_GREEDY_PROFILE) ---')}")
        for name in ("upper_bound_pass", "seed_exact", "fresh_resolve_exact_batch",
                     "fresh_resolve_fallback", "batch_tighten", "apply_winner_and_clear"):
            if name not in prof:
                continue
            count, secs = prof[name]
            pct = (secs / total_time * 100) if total_time else 0.0
            avg_ms = (secs / count * 1000) if count else 0.0
            log(f"  {cyan(name):<32} calls={count:>7,}  total={secs:>7.1f}s "
                f"({pct:4.1f}%)  avg={avg_ms:7.2f}ms/call")
        log(f"  {cyan('TOTAL (instrumented)'):<32} {dim(f'{total_time:.1f}s')}")

        if resolve_batch_sizes:
            sizes = np.asarray(resolve_batch_sizes)
            at_cap = int((sizes >= exact_resolve_cap).sum())
            resolve_msg = (
                f"[CELF profile] fresh-resolve batches: n={len(sizes):,}, "
                f"mean size={sizes.mean():.1f}, at cap={at_cap:,}/{len(sizes):,}"
            )
            log(dim(resolve_msg))
            if len(sizes) and at_cap / len(sizes) > 0.3:
                if exact_resolve_cap < 256:
                    hint_msg = (
                        "[CELF profile] >30% of fresh-resolve batches hit exact_batch_cap -- "
                        f"test a higher RANKER_EXACT_BATCH (currently {exact_resolve_cap}, "
                        "supported maximum 256) to reduce dispatch count."
                    )
                else:
                    hint_msg = (
                        "[CELF profile] >30% of fresh-resolve batches hit the supported "
                        "RANKER_EXACT_BATCH maximum (256); further gains require reducing "
                        "per-batch overhead or changing the scoring/compaction path, not "
                        "raising this setting."
                    )
                log(yellow(hint_msg))
            elif len(sizes) and sizes.mean() < max(2, exact_resolve_cap / 4):
                hint_msg = (
                    "[CELF profile] fresh-resolve batches are small relative to "
                    "exact_batch_cap -- GPU round-trip latency is likely not the "
                    "bottleneck here; look at batch_tighten/upper_bound_pass instead."
                )
                log(dim(hint_msg))

        if getattr(scorer, 'exact_gpu_unique_enabled', False):
            unique_batches = int(getattr(scorer, 'exact_gpu_unique_batches', 0))
            log(dim(
                f"[CELF profile] exact dedup: GPU per-rule open-addressing, "
                f"batches={unique_batches:,}, capacity={scorer.exact_gpu_unique_capacity:,} "
                f"slots/rule, table={scorer.exact_gpu_unique_bytes / (1024.0 * 1024.0):.1f} MiB, "
                f"total scratch={getattr(scorer, 'exact_gpu_unique_total_bytes', scorer.exact_gpu_unique_bytes) / (1024.0 * 1024.0):.1f} MiB "
                f"for batch cap={scorer.exact_batch_cap}; result-slot D2H and CPU unique "
                "are bypassed for the single-chunk path."))
        else:
            log(dim(
                "[CELF profile] exact dedup: compact result D2H + CPU unique "
                "(GPU unique path unavailable/disabled or multiple word chunks)."))

        exact_stage_profile = getattr(scorer, 'exact_stage_profile', {})
        if exact_stage_profile:
            log(f"{blue('--- exact scoring internals (RANKER_GREEDY_PROFILE) ---')}")
            exact_stage_order = (
                "rules_pack_and_enqueue_cpu", "rules_h2d_gpu",
                "exact_unique_reset_enqueue_cpu", "exact_unique_reset_gpu",
                "count_reset_gpu", "exact_kernel_enqueue_cpu", "exact_kernel_gpu",
                "count_d2h_gpu", "count_readback_wait_wall",
                "prefix_offsets_cpu", "compaction_enqueue_cpu",
                "offsets_h2d_gpu", "compaction_kernel_gpu", "result_d2h_gpu",
                "result_readback_wait_wall", "winner_slots_d2d_gpu",
                "split_hits_cpu", "unique_cpu",
                "score_exact_batch_total_wall",
            )
            for name in exact_stage_order:
                if name not in exact_stage_profile:
                    continue
                calls, secs = exact_stage_profile[name]
                avg_ms = secs / calls * 1000.0 if calls else 0.0
                log(f"  {cyan(name):<34} calls={calls:>8,}  total={secs:>8.2f}s "
                    f"avg={avg_ms:>7.3f}ms")
            log(dim(
                "[CELF profile] GPU event durations are device-side timings; "
                "*_wait_wall includes synchronization with previously queued work "
                "and is not additive to GPU event durations."))

        if "batch_tighten" in prof and "fresh_resolve_exact_batch" in prof:
            bt_count, bt_secs = prof["batch_tighten"]
            fr_count, fr_secs = prof["fresh_resolve_exact_batch"]
            if bt_count and fr_count:
                bt_ms = bt_secs / bt_count * 1000
                fr_ms = fr_secs / fr_count * 1000
                profile_msg = (
                    f"[CELF profile] avg batch_tighten dispatch: {bt_ms:.2f}ms/candidate vs "
                    f"avg fresh_resolve_exact_batch dispatch: {fr_ms:.2f}ms/candidate"
                )
                log(dim(profile_msg))

    log(f"{green('Done.')} {bold('Selected')} {cyan(f'{len(selected):,}')} {bold('rules,')} "
        f"{bold('covering')} {cyan(f'{total_covered:,}')}/{cyan(f'{len(cracked_hashes_sorted):,}')} "
        f"{bold('cracked entries')} -- {dim('selection state: O(n_rules) + O(universe bits)')}")
    # RULEOPS_CONCENTRATOR_FEEDBACK_EXPORT_V1: optional exact-gain export.
    import os as _feedback_os
    _feedback_out = _feedback_os.environ.get("RULEOPS_CELF_FEEDBACK_OUT", "").strip()
    if _feedback_out:
        import json as _feedback_json
        _feedback_dir = _feedback_os.path.dirname(_feedback_os.path.abspath(_feedback_out))
        _feedback_os.makedirs(_feedback_dir, exist_ok=True)
        _feedback_tmp = _feedback_out + f".tmp-{_feedback_os.getpid()}"
        _feedback_payload = {
            "schema": "ruleops.celf-feedback.v1",
            "rules": [
                {"rule": str(_rule), "marginal_gain": int(_gain)}
                for _rule, _gain in selected
            ],
        }
        try:
            with open(_feedback_tmp, "w", encoding="utf-8") as _feedback_fh:
                _feedback_json.dump(_feedback_payload, _feedback_fh, ensure_ascii=False)
                _feedback_fh.write("\n")
            _feedback_os.replace(_feedback_tmp, _feedback_out)
            log(f"[CELF feedback] Exported {len(selected):,} rule/gain rows to {_feedback_out}")
        except OSError as _feedback_exc:
            try:
                if _feedback_os.path.exists(_feedback_tmp):
                    _feedback_os.unlink(_feedback_tmp)
            except OSError:
                pass
            log(f"[CELF feedback] Export failed: {_feedback_exc}")
    return selected

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Memory-light GPU recompute+lazy-greedy max-coverage selection.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('-r', '--ranking-csv', help="ranker output CSV (Rule_Data/Combined_Score columns)")
    src.add_argument('-f', '--rules-file', help="Plain .rule file (already ranked/optimized)")
    ap.add_argument('-w', '--wordlist', required=True)
    ap.add_argument('-k', '--cracked', required=True, help="Cracked passwords list")
    ap.add_argument('-o', '--output', required=True, help="Output .rule path")
    ap.add_argument('-c', '--candidates', type=int, default=20000,
                     help="How many top-scored rules to feed into greedy select (default 20000).")
    ap.add_argument('-b', '--budget', type=int, default=None,
                     help="Max rules in final selection (default: run to saturation).")
    ap.add_argument('-B', '--budgets', type=str, default=None,
                     help="Comma-separated budget cutoffs exported as separate files, e.g. '64,250,5000'.")
    ap.add_argument('-R', '--rule-batch-size', type=int, default=1024,
                     help="Candidate rules scored per GPU dispatch during the "
                          "upper-bound pass, AND the chunk size the greedy-"
                          "select round loop scans candidates in (see "
                          "'gpu_dispatches' in the greedy-select progress "
                          "bar -- most rounds should need 0 or 1, since a "
                          "round's scan stops as soon as the best remaining "
                          "candidate's upper bound can't beat what's already "
                          "been found; a value staying high most rounds "
                          "means genuinely many close candidates need "
                          "rescoring, not that this is set wrong). Raise "
                          "this to amortize each GPU dispatch's near-fixed "
                          "launch cost across more candidates when dispatches "
                          "ARE needed.")
    ap.add_argument('-W', '--words-batch-size', type=int, default=DEFAULT_WORDS_PER_GPU_BATCH)
    ap.add_argument('--max-word-len', type=int, default=MAX_WORD_LEN)
    ap.add_argument('-d', '--device', type=int, default=None)
    args = ap.parse_args(argv)

    class _Ns:
        pass
    ns = _Ns()
    ns.rules_file = args.rules_file
    ns.ranking_csv = args.ranking_csv
    ns.candidates = args.candidates
    rules = load_candidate_rules(ns)

    cracked_hashes_sorted, n_skipped = load_cracked_universe(args.cracked, args.max_word_len)
    if n_skipped:
        log(f"{yellow('Warning:')} skipped {cyan(f'{n_skipped:,}')} cracked entries longer than --max-word-len")

    selected = celf_select_recompute_gpu(
        rules, args.wordlist, cracked_hashes_sorted,
        rule_batch_size=args.rule_batch_size,
        words_per_gpu_batch=args.words_batch_size,
        device_id=args.device,
        budget=args.budget,
    )

    budgets = parse_budgets(args.budgets) if args.budgets else None
    if budgets:
        save_output_multi(selected, args.output, budgets)
    else:
        save_output(selected, args.output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
