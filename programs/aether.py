#!/usr/bin/env python3
"""
Aether Hashcat Rule Performance Benchmark Tool.
The preflight validator admits Hashcat -r rules that the OpenCL interpreter
implements faithfully, including supported multi-command chains and Hashcat 8.1 NnXY replacement and AN<delimiter>STR<delimiter> string insertion.
"""
from __future__ import annotations

import pyopencl as cl
import numpy as np
import time
import os
import json
import argparse
import hashlib
import re
import textwrap
from pathlib import Path
from typing import List, Dict, Tuple, Any
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from datetime import datetime

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utilities.aether_validation import validate_rule_file, validate_rule_records, write_validation_artifacts, _parse_rule

# Color codes for terminal output
class Colors:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    END = '\033[0m'

# Visualization styles
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# ============================================================================
# AETHER OPENCL RULE BENCHMARK KERNEL (sequential Hashcat rule interpreter)
# ============================================================================
OPENCL_KERNEL_SOURCE = r"""
#define MAX_WORD_LEN 256
#define MAX_RULE_LEN 256
#define MAX_OUTPUT_LEN 512

int is_lower(uchar c) {
    return (c >= 'a' && c <= 'z');
}
int is_upper(uchar c) {
    return (c >= 'A' && c <= 'Z');
}
int is_digit(uchar c) {
    return (c >= '0' && c <= '9');
}
int is_alnum(uchar c) {
    return is_lower(c) || is_upper(c) || is_digit(c);
}
uchar toggle_case(uchar c) {
    if (is_lower(c)) return c - 32;
    if (is_upper(c)) return c + 32;
    return c;
}
uchar to_lower(uchar c) {
    if (is_upper(c)) return c + 32;
    return c;
}
uchar to_upper(uchar c) {
    if (is_lower(c)) return c - 32;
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
int parse_position(uchar c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'Z') return c - 'A' + 10;
    if (c >= 'a' && c <= 'z') return c - 'a' + 10;
    return 0;
}
int count_char(const uchar* str, int len, uchar x) {
    int cnt = 0;
    for (int i = 0; i < len; i++) if (str[i] == x) cnt++;
    return cnt;
}

unsigned int char_to_pos(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'Z') return c - 'A' + 10;
    if (c >= 'a' && c <= 'z') return c - 'a' + 10;
    return 0xFFFFFFFF;
}
static int hex_value(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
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
            case 'E': {
                *out_len = in_len;
                int capitalize_next = 1;
                for (int i = 0; i < in_len; i++) {
                    out[i] = capitalize_next ? to_upper(in[i]) : to_lower(in[i]);
                    if (out[i] != in[i]) changed = 1;
                    /* Hashcat E uses ASCII space only as the title separator. */
                    capitalize_next = (in[i] == ' ');
                }
                break;
            }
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
            case 'e': {
                *out_len = in_len;
                int uppercase_next = 1;
                for (int i = 0; i < in_len; i++) {
                    if (in[i] == arg) {
                        /* Separator bytes are preserved and start a new word. */
                        out[i] = in[i];
                        uppercase_next = 1;
                    } else {
                        out[i] = uppercase_next ? to_upper(in[i]) : to_lower(in[i]);
                        uppercase_next = 0;
                    }
                    if (out[i] != in[i]) changed = 1;
                }
                /* Hashcat also uppercases byte zero, even when it is the separator. */
                if (in_len > 0) {
                    out[0] = to_upper(out[0]);
                    if (out[0] != in[0]) changed = 1;
                }
                break;
            }
            case 'D': if (n>=0&&n<in_len){ *out_len=in_len-1; for(int i=0;i<n;i++) out[i]=in[i]; for(int i=n+1;i<in_len;i++) out[i-1]=in[i]; changed=1; } break;
            case 'L': if (n>=0&&n<in_len){ *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; out[n]=(unsigned char)(in[n] << 1); changed=1; } break;
            case 'R': if (n>=0&&n<in_len){ *out_len=in_len; for(int i=0;i<in_len;i++) out[i]=in[i]; out[n]=(unsigned char)(in[n] >> 1); changed=1; } break;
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
    if (cmd_len >= 4 && cmd[0] == 'A') {
        int insert_pos = (cmd[1] == 'z') ? in_len : (int)char_to_pos(cmd[1]);
        if (insert_pos < 0) return 0;
        if (insert_pos > in_len) insert_pos = in_len;
        unsigned char payload[MAX_RULE_LEN];
        int payload_len = 0, closed = 0, i = 3;
        while (i < cmd_len) {
            if (cmd[i] == '\\' && i + 3 < cmd_len && cmd[i + 1] == 'x' &&
                hex_value(cmd[i + 2]) >= 0 && hex_value(cmd[i + 3]) >= 0) {
                int value = (hex_value(cmd[i + 2]) << 4) | hex_value(cmd[i + 3]);
                i += 4;
                if (cmd[2] < 0x80 && value == cmd[2]) { closed = 1; break; }
                if (payload_len >= MAX_RULE_LEN) return 0;
                payload[payload_len++] = (unsigned char)value;
                continue;
            }
            if (cmd[i] == cmd[2]) { i++; closed = 1; break; }
            if (payload_len >= MAX_RULE_LEN) return 0;
            payload[payload_len++] = cmd[i++];
        }
        if (!closed || i != cmd_len || payload_len == 0) return 0;
        if (in_len + payload_len >= MAX_OUTPUT_LEN) return -2;
        for (int i = 0; i < insert_pos; i++) out[i] = in[i];
        for (int i = 0; i < payload_len; i++) out[insert_pos + i] = payload[i];
        for (int i = insert_pos; i < in_len; i++) out[payload_len + i] = in[i];
        *out_len = in_len + payload_len;
        return 1;
    }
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

__kernel void rule_processor(
    __global const uchar* words,
    __global const uchar* rules,
    __global uchar* results,
    const uint num_words,
    const uint num_rules,
    const uint max_word_len,
    const uint max_rule_len,
    const uint max_result_len)
{
    uint global_id = get_global_id(0);
    uint word_idx = global_id / num_rules;
    uint rule_idx = global_id % num_rules;

    if (word_idx >= num_words || rule_idx >= num_rules) return;

    uint word_offset = word_idx * max_word_len;
    uint rule_offset = rule_idx * max_rule_len;
    // Results use a transposed [result_byte][work_item] layout. Adjacent
    // work-items therefore write adjacent addresses, instead of being
    // separated by max_result_len bytes (512 in the benchmark configuration).
    // This is especially important for pN, which writes many output bytes.
    uint total_work_items = num_words * num_rules;

    // Fast path for isolated pN rules (the exact workload used by Aether's
    // operator heatmap).  A generic interpreter pass would materialize the
    // expanded word in private scratch buffers, copy it into `output`, and
    // then copy it again to global memory. The final result is simply N+1
    // copies of the original word, so write it directly in coalesced layout.
    // Multi-command rules deliberately remain on the full interpreter path.
    if (max_rule_len >= 3 &&
        rules[rule_offset] == (uchar)'p' &&
        rules[rule_offset + 2] == (uchar)0) {
        uint times = char_to_pos(rules[rule_offset + 1]);
        if (times != 0xFFFFFFFFu) {
            uint direct_word_len = 0;
            while (direct_word_len < max_word_len &&
                   words[word_offset + direct_word_len] != (uchar)0) {
                direct_word_len++;
            }

            if (times > 0 && direct_word_len > 0) {
                uint direct_out_len = direct_word_len * (times + 1u);
                if (direct_out_len < max_result_len &&
                    direct_out_len <= MAX_OUTPUT_LEN) {
                    for (uint rep = 0; rep <= times; rep++) {
                        uint output_base = rep * direct_word_len;
                        for (uint i = 0; i < direct_word_len; i++) {
                            uint output_pos = output_base + i;
                            results[output_pos * total_work_items + global_id] =
                                words[word_offset + i];
                        }
                    }
                    results[direct_out_len * total_work_items + global_id] = (uchar)0;
                } else {
                    // Match the interpreter's overflow behavior: reject the
                    // candidate and leave an empty result slot.
                    results[global_id] = (uchar)0;
                }
            } else {
                // p0 and empty inputs are identity/no-op cases in Aether.
                results[global_id] = (uchar)0;
            }
            return;
        }
    }

    uchar word[MAX_WORD_LEN];
    int word_len = 0;
    for (int i = 0; i < max_word_len; i++) {
        uchar c = words[word_offset + i];
        if (c == 0) break;
        word[i] = c;
        word_len++;
    }

    uchar rule[MAX_RULE_LEN];
    int rule_len = 0;
    for (int i = 0; i < max_rule_len; i++) {
        uchar c = rules[rule_offset + i];
        if (c == 0) break;
        rule[i] = c;
        rule_len++;
    }

    uchar output[MAX_OUTPUT_LEN];
    int out_len = 0;
    int changed = 0;

    // Apply every command in the rule line in sequence. This supports normal
    // Hashcat -r rule chains as well as Hashcat 8.0 h/H/S/v/B operators and Hashcat 8.1 NnXY/A string insertion.
    apply_hashcat_rule(word, word_len, rule, rule_len, output, &out_len, &changed);

    // Reserve one byte for the NUL terminator in the transposed result buffer.
    if (changed > 0 && out_len > 0 && out_len < max_result_len && out_len <= MAX_OUTPUT_LEN) {
        for (int i = 0; i < out_len; i++) {
            results[(uint)i * total_work_items + global_id] = output[i];
        }
        results[(uint)out_len * total_work_items + global_id] = 0;
    } else {
        results[global_id] = 0;
    }
}
"""

# ============================================================================
# REST OF THE SCRIPT (unchanged except for minor adjustments)
# ============================================================================
# The following classes and functions remain largely the same as in the original,
# but we keep them here for completeness. They use the new kernel.
# ============================================================================

def print_banner():
    """Print enhanced banner"""
    banner = f"""
{Colors.BOLD}{Colors.CYAN}
╔════════════════════════════════════════════════════════════════╗
║                HASHCAT RULE PERFORMANCE BENCHMARK             ║
║               Advanced Visualization Edition                  ║
║                  Michelson-Morley Inspired                    ║
╚════════════════════════════════════════════════════════════════╝
{Colors.END}
{Colors.YELLOW}
🔬 Scientific-Grade Performance Analysis
📊 Advanced Data Visualization  
⚡ OpenCL GPU Acceleration
🎯 Michelson-Morley Precision Methodology
{Colors.END}
"""
    print(banner)

class VisualizationEngine:
    """Advanced visualization engine for benchmark results"""
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.setup_styles()
    
    def setup_styles(self):
        plt.rcParams['figure.figsize'] = [12, 8]
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12

    @staticmethod
    def _literal_rule_command(rule: str) -> str:
        """Return the complete rule-file command without math/text rewriting."""
        command = str(rule)
        # Keep unusual whitespace visible in static charts and avoid accidental
        # line breaks changing how a Hashcat command is read.
        return (command.replace('\t', r'\t')
                       .replace('\r', r'\r')
                       .replace('\n', r'\n'))

    @staticmethod
    def _rule_base36(value: str):
        if not value:
            return None
        char = value[0]
        if '0' <= char <= '9':
            return ord(char) - ord('0')
        if 'A' <= char <= 'Z':
            return ord(char) - ord('A') + 10
        if 'a' <= char <= 'z':
            return ord(char) - ord('a') + 10
        return None

    @classmethod
    def _describe_operator_signature(cls, opcode: str, args: str = '') -> str:
        """Return a complete, argument-aware description of a Hashcat rule opcode.

        Wording follows Hashcat's rule-file documentation. Positions are byte
        offsets (Hashcat's rule engine is byte-oriented), and base-36 operands
        are decoded before being shown to the user.
        """
        no_arg = {
            ':': 'no operation; pass the input word through unchanged',
            'l': 'convert every character to lowercase',
            'u': 'convert every character to uppercase',
            'c': 'lowercase the word, then uppercase its first character',
            'C': 'uppercase the word, then lowercase its first character',
            't': 'toggle the case of every character',
            'r': 'reverse the entire word',
            'd': 'append one complete copy of the word to itself',
            'f': 'append the reversed word to the original word (reflect)',
            'h': 'encode every input byte as two lowercase hexadecimal digits',
            'H': 'encode every input byte as two uppercase hexadecimal digits',
            'S': 'apply Hashcat/JtR-style shifted-case mapping to every character',
            'k': 'swap the first two characters',
            'K': 'swap the last two characters',
            'q': 'duplicate each character next to itself (for example, abc → aabbcc)',
            'E': 'lowercase the word, then uppercase its first character and each character after a space',
            '{': 'rotate the word left by one character',
            '}': 'rotate the word right by one character',
            '[': 'delete the first character',
            ']': 'delete the last character',
        }
        if opcode in no_arg and not args:
            return no_arg[opcode]

        n = cls._rule_base36(args[:1])
        generic = {
            'p': 'append N additional copies of the entire word',
            'y': 'duplicate the first N characters at the beginning of the word',
            'Y': 'duplicate the last N characters at the end of the word',
            'z': 'prepend N additional copies of the first character',
            'Z': 'append N additional copies of the last character',
            'T': 'toggle the case of the character at byte position N',
            'D': 'delete the character at byte position N',
            'L': 'bitwise left-shift the byte at position N by one bit',
            'R': 'bitwise right-shift the byte at position N by one bit',
            '+': 'increase the byte at position N by 1 (modulo 256)',
            '-': 'decrease the byte at position N by 1 (modulo 256)',
            '.': 'replace the byte at position N with the next byte (N+1)',
            ',': 'replace the byte at position N with the previous byte (N−1)',
            "'": 'truncate the word at byte position N (keep bytes before N)',
            '$': 'append the specified character',
            '^': 'prepend the specified character',
            '@': 'remove every occurrence of the specified character',
            'e': 'title-case the word using the specified character as a separator',
            's': 'replace every occurrence of one character with another',
            'x': 'extract M bytes starting at byte position N',
            'O': 'remove M bytes starting at byte position N',
            '*': 'swap the bytes at positions N and M',
            'i': 'insert the specified character at byte position N',
            'o': 'overwrite the byte at position N with the specified character',
            'v': 'insert the specified character after every N bytes',
            'B': 'add the specified character byte value to the byte at position N (modulo 256)',
            '3': 'toggle the character immediately after the (N+1)th occurrence of the specified character',
            'N': 'replace the zero-based Nth occurrence of one character with another',
            'A': 'insert a literal string at a selected byte position (0 prepends; z appends)',
        }
        if opcode in generic and not args:
            return generic[opcode]

        if opcode == 'p' and n is not None:
            return f'append {n} additional {"copy" if n == 1 else "copies"} of the entire word'
        if opcode == 'y' and n is not None:
            return f'duplicate the first {n} {"character" if n == 1 else "characters"} at the beginning of the word'
        if opcode == 'Y' and n is not None:
            return f'append the last {n} {"character" if n == 1 else "characters"} to the word'
        if opcode == 'z' and n is not None:
            return f'prepend {n} additional {"copy" if n == 1 else "copies"} of the first character'
        if opcode == 'Z' and n is not None:
            return f'append {n} additional {"copy" if n == 1 else "copies"} of the last character'
        if opcode == 'T' and n is not None:
            return f'toggle the case of the character at byte position {n}'
        if opcode == 'D' and n is not None:
            return f'delete the character at byte position {n}'
        if opcode == 'L' and n is not None:
            return f'bitwise left-shift the byte at position {n} by one bit (discard overflow)'
        if opcode == 'R' and n is not None:
            return f'bitwise right-shift the byte at position {n} by one bit'
        if opcode == '+' and n is not None:
            return f'increase the byte at position {n} by 1 (modulo 256)'
        if opcode == '-' and n is not None:
            return f'decrease the byte at position {n} by 1 (modulo 256)'
        if opcode == '.' and n is not None:
            return f'replace the byte at position {n} with the next byte at position {n + 1}'
        if opcode == ',' and n is not None:
            return f'replace the byte at position {n} with the previous byte at position {n - 1}'
        if opcode == "'" and n is not None:
            return f'truncate the word at byte position {n} (keep the first {n} bytes)'
        if opcode == '{' and n is not None:
            return f'rotate the word left by {n} {"position" if n == 1 else "positions"}'
        if opcode == '}' and n is not None:
            return f'rotate the word right by {n} {"position" if n == 1 else "positions"}'

        if opcode in {'$', '^', '@'} and args:
            char = repr(args[0])
            return {
                '$': f'append character {char}',
                '^': f'prepend character {char}',
                '@': f'remove every occurrence of character {char}',
            }[opcode]
        if opcode == 'e' and args:
            separator = repr(args[0])
            return (
                f'title-case using {separator} as separator: uppercase the first character and the character '
                f'after each separator; lowercase other letters and keep separators'
            )
        if opcode == 's' and len(args) >= 2:
            return f'replace every occurrence of {args[0]!r} with {args[1]!r}'
        if opcode in {'x', 'O', '*'} and len(args) >= 2:
            first = cls._rule_base36(args[0])
            second = cls._rule_base36(args[1])
            if first is not None and second is not None:
                if opcode == 'x':
                    return f'extract up to {second} bytes starting at byte position {first}'
                if opcode == 'O':
                    return f'remove up to {second} bytes starting at byte position {first}'
                return f'swap the bytes at positions {first} and {second}'
        if opcode in {'i', 'o', 'v', 'B', '3'} and len(args) >= 2:
            position = cls._rule_base36(args[0])
            char = repr(args[1])
            if position is not None:
                if opcode == 'i':
                    return f'insert character {char} at byte position {position}'
                if opcode == 'o':
                    return f'overwrite byte position {position} with character {char}'
                if opcode == 'v':
                    return f'insert character {char} after every {position} bytes'
                if opcode == 'B':
                    return f'add byte value {ord(args[1])} ({ord(args[1]):#04x}) to byte at position {position} (modulo 256)'
                if opcode == '3':
                    return f'toggle the character after the {position + 1}th occurrence of {char} (zero-based index {position})'
        if opcode == 'N' and len(args) >= 3:
            occurrence = cls._rule_base36(args[0])
            if occurrence is not None:
                ordinal = occurrence + 1
                suffix = 'th' if 10 <= ordinal % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(ordinal % 10, 'th')
                return (
                    f'replace the {ordinal}{suffix} occurrence (zero-based index {occurrence}) '
                    f'of {args[1]!r} with {args[2]!r}'
                )
        if opcode == 'A' and len(args) >= 3:
            position_arg = args[0]
            position_value = cls._rule_base36(position_arg) if position_arg != 'z' else None
            delimiter = args[1]
            raw_payload = args[2:]
            # Parser signatures retain the source spelling of the string atom.
            # Remove its closing delimiter (literal or escaped) before display.
            if raw_payload.endswith(delimiter):
                raw_payload = raw_payload[:-1]
            elif len(raw_payload) >= 4 and re.search(r'\\x[0-9a-fA-F]{2}$', raw_payload):
                escaped = raw_payload[-4:]
                if int(escaped[2:], 16) == ord(delimiter):
                    raw_payload = raw_payload[:-4]
            # Keep escaped byte notation visible and unambiguous in the chart.
            payload_display = repr(raw_payload.replace('\\x', r'\x'))
            if position_arg == 'z':
                return f'append string {payload_display}'
            if position_value == 0:
                return f'prepend string {payload_display}'
            if position_value is not None:
                return f'insert string {payload_display} at byte position {position_value}'
        if opcode.startswith('~'):
            class_op = opcode[1:] if len(opcode) > 1 else ''
            class_name = args[:1]
            class_names = {
                'l': 'lowercase letters', 'u': 'uppercase letters', 'd': 'digits',
                's': 'special characters', 'h': 'hexadecimal characters',
                'H': 'uppercase hexadecimal characters', 'a': 'letters', 'b': 'space characters',
            }
            class_desc = class_names.get(class_name, f'character class {class_name!r}')
            if class_op == 's' and len(args) >= 2:
                return f'replace every byte in {class_desc} with {args[1]!r}'
            if class_op == '@':
                return f'remove every byte in {class_desc}'
            if class_op == 'e':
                return f'title-case the word using runs of {class_desc} as separators'
        if opcode:
            raw_args = f' with arguments {args!r}' if args else ''
            return f'Hashcat operator {opcode!r}{raw_args} (description unavailable)'
        return 'unparsed rule operation'

    @classmethod
    def _describe_hashcat_rule(cls, rule: str) -> str:
        """Return a readable operation chain while retaining the exact source command."""
        command = str(rule)
        try:
            status, _reason, _count, signatures = _parse_rule(command)
            if signatures:
                return ' → '.join(cls._describe_operator_signature(op, args) for op, args in signatures)
        except Exception:
            pass
        return 'Hashcat rule command; see the exact source syntax'

    @staticmethod
    def _wrap_chart_description(value: str, width: int = 44) -> str:
        """Wrap complete rule descriptions for compact chart labels without truncating them."""
        return textwrap.fill(
            str(value), width=max(16, int(width)),
            break_long_words=False, break_on_hyphens=False,
        )

    @staticmethod
    def _robust_color_limits(matrix, *, signed: bool = False, low_percentile: float = 2.0,
                             high_percentile: float = 98.0):
        """Return percentile-clipped color limits; annotations retain exact values."""
        values = np.asarray(matrix, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return (-1.0, 1.0) if signed else (0.0, 1.0)
        if signed:
            limit = float(np.percentile(np.abs(values), high_percentile))
            if not np.isfinite(limit) or limit <= 0:
                limit = max(float(np.max(np.abs(values))), 1e-6)
            return -limit, limit
        lower, upper = (float(value) for value in np.percentile(values, [low_percentile, high_percentile]))
        if not upper > lower:
            padding = max(abs(lower) * 0.05, 1e-6)
            lower -= padding
            upper += padding
        return lower, upper

    @classmethod
    def _operator_row_is_unresolved(cls, operator_data: Dict[str, Any], word_lengths,
                                    status_key: str) -> bool:
        unresolved = {'below_timer_resolution', 'not_significant', 'not_measured', 'reference_unavailable'}
        by_length = operator_data.get('by_word_length') or {}
        statuses = []
        for length in word_lengths:
            entry = by_length.get(str(length))
            if not isinstance(entry, dict):
                statuses.append('not_measured')
            else:
                statuses.append(entry.get(status_key, 'not_measured'))
        return bool(statuses) and all(status in unresolved for status in statuses)


    def create_performance_radar(self, rule_performance: List[Tuple[str, Dict]], filename: str):
        """Render the fastest rules with their exact source commands as legend labels.

        Hashcat rule commands are literal text. In particular, '$', '^' and
        backslashes must not be interpreted by Matplotlib's MathText parser,
        and long commands must not be abbreviated because that makes distinct
        rules appear identical in the chart legend.
        """
        if not rule_performance:
            return

        top_rules = rule_performance[:20]
        rules = [self._literal_rule_command(rule) or '<empty rule>' for rule, _ in top_rules]
        rule_descriptions = [self._describe_hashcat_rule(rule) for rule, _ in top_rules]
        times = [data.get('gpu_kernel_time_seconds', data.get('execution_time', float('inf'))) * 1_000_000
                 for _, data in top_rules]
        ops_sec = [data.get('gpu_operations_per_sec', data.get('operations_per_sec', 0.0)) / 1000
                   for _, data in top_rules]
        cv_values = [data['metrics']['cv_percent'] for _, data in top_rules]
        # Convert every metric to a relative 0-100 score where 100 is always
        # better. Scores are normalized across the rules visible in this chart:
        # lower kernel time and lower CV are better; higher throughput is better.
        times_norm = self.normalize_data(times, invert=True)
        ops_norm = self.normalize_data(ops_sec)
        cv_norm = self.normalize_data(cv_values, invert=True)
        categories = [
            'Raw Full-rule GPU Kernel Time (μs)\n(quality score, 0-100)',
            'GPU Throughput (K ops/sec)\n(quality score, 0-100)',
            'Consistency (CV %)\n(quality score, 0-100)',
        ]

        # Reserve a dedicated right-hand area for 20 complete rule commands.
        # A wider figure keeps the full Hashcat syntax readable without clipping.
        fig, ax = plt.subplots(figsize=(26, 24), subplot_kw=dict(projection='polar'))
        angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        for rule, description, time_n, ops_n, cv_n in zip(rules, rule_descriptions, times_norm, ops_norm, cv_norm):
            metric_scores = [time_n, ops_n, cv_n]
            # Equal-weight arithmetic mean provides an explicit overall score.
            # Polygon area is useful for visual shape comparison, but is not
            # mathematically equivalent to this mean and must not rank rules.
            mean_score = float(np.mean(metric_scores))
            values = metric_scores + metric_scores[:1]
            ax.plot(
                angles, values, 'o-', linewidth=2,
                label=(f'{self._wrap_chart_description(rule, 28)}\n'
                       f'{self._wrap_chart_description(description, 54)}\n'
                       f'[mean {mean_score:.0f}/100]'),
                markersize=6, alpha=0.7,
            )
            ax.fill(angles, values, alpha=0.1)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_yticklabels(['0', '20', '40', '60', '80', '100'])
        ax.grid(True, alpha=0.3)
        ax.set_title('Rule Performance Radar Chart\n(Top 20 Rules · Relative Scores)', size=16, pad=20)
        ax.text(
            0.5, -0.10,
            '100 = best and 0 = worst among the displayed Top 20 rules.\n'
            'Lower is better for time and CV; higher is better for throughput. '
            'Axes have equal weight; compare legend mean scores, not polygon area. '
            'Rule-level times are raw full-rule event times; no-op subtraction is used only in the operator heatmap.',
            transform=ax.transAxes, ha='center', va='top', fontsize=9,
        )

        legend = ax.legend(
            bbox_to_anchor=(1.06, 1.0),
            loc='upper left',
            borderaxespad=0,
            fontsize=7.1,
            labelspacing=0.48,
            handlelength=2.2,
            frameon=False,
        )
        # Disable MathText after creating the legend: Hashcat syntax such as
        # '$1', '^2' and '\' must remain exactly as it appears in the .rule file.
        for label in legend.get_texts():
            label.set_parse_math(False)
            label.set_fontfamily('DejaVu Sans Mono')
            label.set_fontsize(7.1)

        fig.subplots_adjust(left=0.02, right=0.50, top=0.92, bottom=0.06)
        output_path = os.path.join(self.output_dir, f"{filename}_radar.png")
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"{Colors.GREEN}Radar chart saved: {filename}_radar.png{Colors.END}")
    
    @staticmethod
    def _format_operator_duration_ns(value_ns: float) -> str:
        value = float(value_ns)
        if abs(value) < 1_000.0:
            return f"{value:.1f} ns"
        if abs(value) < 1_000_000.0:
            return f"{value / 1_000.0:.2f} µs"
        return f"{value / 1_000_000.0:.3f} ms"

    def _create_classic_operator_heatmap(self, operator_performance: Dict[str, Dict], filename: str):
        """Render the familiar compact RULEOPS 2.9.2 operator heatmap.

        The layout, red/yellow/green palette and white in-cell labels are kept
        deliberately familiar. Values come from the fixed 1,000-word, 16-byte
        reference measurement so every operator is compared at one workload.
        Unlike the historical implementation, signed negative deltas are not
        clipped and the raw duration is labelled as a median.
        """
        operator_names = sorted(operator_performance)
        if not operator_names:
            return

        entries = []
        baselines = []
        for name in operator_names:
            item = operator_performance.get(name) or {}
            point = (item.get('by_word_length') or {}).get('16') or {}
            delta_ns = point.get('mean_delta_ns')
            raw_ns = point.get('median_raw_kernel_ns')
            baseline_ns = point.get('mean_baseline_kernel_ns')
            try:
                delta_us = float(delta_ns) / 1_000.0
            except (TypeError, ValueError):
                delta_us = float(item.get('gpu_kernel_time_us', float('nan')))
            try:
                raw_us = float(raw_ns) / 1_000.0 if raw_ns is not None else float(item.get('raw_single_operator_kernel_us', float('nan')))
            except (TypeError, ValueError):
                raw_us = float('nan')
            try:
                baseline_us = float(baseline_ns) / 1_000.0 if baseline_ns is not None else float(item.get('baseline_noop_kernel_us', float('nan')))
            except (TypeError, ValueError):
                baseline_us = float('nan')
            entries.append({'name': name, 'delta_us': delta_us, 'raw_us': raw_us, 'baseline_us': baseline_us})
            if np.isfinite(baseline_us):
                baselines.append(baseline_us)

        operator_count = len(operator_names)
        target_grid_aspect = 1.5
        exact_layouts = [
            (cols, operator_count // cols)
            for cols in range(1, operator_count + 1)
            if operator_count % cols == 0
            and 0.4 <= cols / (operator_count // cols) <= 2.5
        ]
        if exact_layouts:
            grid_cols, grid_rows = min(
                exact_layouts,
                key=lambda shape: abs(np.log((shape[0] / shape[1]) / target_grid_aspect)),
            )
        else:
            grid_cols = min(operator_count, max(1, int(np.ceil(np.sqrt(operator_count * target_grid_aspect)))))
            grid_rows = int(np.ceil(operator_count / grid_cols))

        heatmap_data = np.full((grid_rows, grid_cols), np.nan)
        char_labels = np.full((grid_rows, grid_cols), '', dtype=object)
        for idx, entry in enumerate(entries):
            row, col = divmod(idx, grid_cols)
            heatmap_data[row, col] = entry['delta_us']
            char_labels[row, col] = entry['name']

        baseline_us = float(np.mean(baselines)) if baselines else None
        figure_width = max(8.0, grid_cols * 1.8 + 1.2)
        figure_height = max(6.0, grid_rows * 1.5 + 2.2)
        fig, ax = plt.subplots(figsize=(figure_width, figure_height))
        im = ax.imshow(heatmap_data, cmap='RdYlGn_r', aspect='auto', interpolation='nearest')
        for idx, entry in enumerate(entries):
            row, col = divmod(idx, grid_cols)
            delta_us = entry['delta_us']
            raw_us = entry['raw_us']
            if np.isfinite(raw_us):
                cell_text = f"{char_labels[row, col]}\nΔ {delta_us:.3f} µs\nraw median {raw_us:.3f} µs"
            else:
                cell_text = f"{char_labels[row, col]}\nΔ {delta_us:.3f} µs"
            # Keep the classic 2.9.2 grid visually clean: statistical status
            # labels belong to the detailed diagnostic heatmaps, not in these
            # compact cells. The signed delta and raw duration remain visible.
            ax.text(
                col, row, cell_text, ha='center', va='center', color='black', fontsize=8,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7),
            )

        fig.colorbar(im, ax=ax, label='Signed no-op-adjusted GPU Kernel Time (µs)')
        if baseline_us is not None:
            title = (
                'Incremental Operator GPU Kernel Time\n'
                f'(fixed 1,000-word / 16-byte reference; signed operator − no-op delta; baseline {baseline_us:.3f} µs; lower = faster)'
            )
            note = (
                'Classic RULEOPS 2.9.2 grid layout · Fixed reference: 1,000 words / 16 B. '
                'Δ = operator − paired no-op: positive Δ means extra device time; negative Δ means the operator event '
                'was measured faster than its paired no-op, NOT negative execution time or negative work. '
                'Statistical confidence and timer-resolution classifications are shown only in the detailed diagnostic heatmaps.'
            )
        else:
            title = 'Raw Individual Operator GPU Kernel Time\n(no-op baseline unavailable; no subtraction applied)'
            note = 'Classic RULEOPS 2.9.2 grid layout. Values are raw OpenCL event durations; no-op baseline correction was unavailable.'
        ax.set_title(title, pad=20)
        ax.text(0.5, -0.07, note, transform=ax.transAxes, ha='center', va='top', fontsize=8, wrap=True)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.subplots_adjust(left=0.015, right=0.94, top=0.88, bottom=0.12)
        output_path = os.path.join(self.output_dir, f"{filename}_heatmap.png")
        fig.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.04)
        plt.close(fig)
        print(f"{Colors.GREEN}Classic RULEOPS 2.9.2-style operator heatmap saved: {output_path}{Colors.END}")

    def create_performance_heatmap(self, operator_performance: Dict[str, Dict], filename: str):
        """Write operator heatmaps with robust color clipping and compact diagnostics.

        The classic 2.9.2-style grid remains unchanged. Diagnostic matrices sort
        rows by measured effect and collapse rows whose incremental effect is
        unresolved across every input length; all individual values remain in
        the operator JSON and interactive HTML report.
        """
        if not operator_performance:
            return

        operator_names = sorted(operator_performance)
        has_length_matrix = any(
            isinstance(operator_performance[name], dict)
            and isinstance(operator_performance[name].get('by_word_length'), dict)
            for name in operator_names
        )

        if has_length_matrix:
            self._create_classic_operator_heatmap(operator_performance, filename)
            word_lengths = [8, 16, 32, 64]
            metrics = [
                ('latency', 'Operator Kernel Latency (fixed 1k reference)', 'median_raw_kernel_ns',
                 'ns', 'viridis', f'{filename}_operator_latency_heatmap.png'),
                ('incremental', 'Incremental Operator Cost (fixed 1k reference, signed)', 'mean_delta_ns',
                 'ns', 'coolwarm', f'{filename}_operator_incremental_heatmap.png'),
                ('normalized', 'Normalized Incremental Cost (median ns/word)', 'median_delta_ns_per_word',
                 'ns/word', 'coolwarm', f'{filename}_operator_normalized_heatmap.png'),
                ('throughput', 'Estimated Input + Output Payload Rate (adaptive workload)', 'estimated_payload_gbps',
                 'GB/s', 'magma', f'{filename}_operator_throughput_heatmap.png'),
            ]
            unresolved_statuses = {'not_significant', 'below_timer_resolution', 'not_measured', 'reference_unavailable'}

            for metric_key, title, field, unit, cmap, output_name in metrics:
                rows = []
                for operator in operator_names:
                    by_length = operator_performance[operator].get('by_word_length', {})
                    values = []
                    annotations = []
                    statuses = []
                    for word_length in word_lengths:
                        entry = by_length.get(str(word_length))
                        entry = entry if isinstance(entry, dict) else {}
                        value = entry.get(field)
                        try:
                            numeric = float(value)
                            if not np.isfinite(numeric):
                                numeric = float('nan')
                        except (TypeError, ValueError):
                            numeric = float('nan')
                        values.append(numeric)
                        status_key = 'adaptive_measurement_status' if metric_key in {'normalized', 'throughput'} else 'measurement_status'
                        statuses.append(entry.get(status_key, 'not_measured'))
                        annotations.append((entry, numeric))

                    finite = [value for value in values if np.isfinite(value)]
                    if metric_key in {'incremental', 'normalized'}:
                        score = max((abs(value) for value in finite), default=-1.0)
                    else:
                        score = max(finite, default=-1.0)
                    rows.append({
                        'operator': operator,
                        'values': values,
                        'annotations': annotations,
                        'statuses': statuses,
                        'score': score,
                    })

                # Sort visible operators by largest observed effect, with stable
                # alphabetical tie-breaking for reproducible reports.
                rows.sort(key=lambda row: (-row['score'], row['operator']))
                can_group_unresolved = metric_key in {'incremental', 'normalized'}
                grouped_rows = []
                unresolved_rows = []
                for row in rows:
                    has_observation = any(np.isfinite(value) for value in row['values'])
                    all_unresolved = all(status in unresolved_statuses for status in row['statuses'])
                    if can_group_unresolved and all_unresolved and has_observation:
                        unresolved_rows.append(row)
                    else:
                        grouped_rows.append(row)

                display_rows = list(grouped_rows)
                if unresolved_rows:
                    display_rows.append({
                        'operator': f'Unresolved / no significant effect ({len(unresolved_rows)})',
                        'values': [float('nan')] * len(word_lengths),
                        'annotations': [({}, float('nan')) for _ in word_lengths],
                        'statuses': ['grouped_unresolved'] * len(word_lengths),
                        'score': -1.0,
                        'grouped_count': len(unresolved_rows),
                    })
                if not display_rows:
                    continue

                matrix = np.asarray([row['values'] for row in display_rows], dtype=float)
                annotations = [['' for _ in word_lengths] for _ in display_rows]
                for row_index, row in enumerate(display_rows):
                    if row.get('grouped_count'):
                        for col, word_length in enumerate(word_lengths):
                            col_count = sum(
                                1 for grouped in unresolved_rows
                                if grouped['statuses'][col] in unresolved_statuses
                            )
                            annotations[row_index][col] = f'{col_count} operators\nno resolved effect\nfull detail in JSON/HTML'
                        continue
                    # Short status codes shown in every cell. This set covers
                    # both "we measured a value, here's its confidence"
                    # statuses (NS/TR/UNC/NEG/MIX/OK) and "we could not
                    # produce a number at all at this word length" statuses
                    # (N/M, REF, LIM, ERR). Previously only the first group
                    # was rendered; a cell whose value was NaN (no number to
                    # show) was left completely blank with no explanation,
                    # which is indistinguishable from a rendering glitch.
                    # Every cell now gets a status label, so a blank cell
                    # should never appear on any of these heatmaps.
                    status_codes = {
                        'not_significant': ('NS', 'not significant'),
                        'below_timer_resolution': ('TR', 'below timer resolution'),
                        'uncertain': ('UNC', 'uncertain'),
                        'negative_delta': ('NEG', 'faster than no-op'),
                        'mixed_sign': ('MIX', 'variant signs differ'),
                        'measurable': ('OK', 'resolved'),
                        'not_measured': ('N/M', 'not measured at this length'),
                        'reference_unavailable': ('REF', 'no-op reference unavailable'),
                        'reference_error': ('REF', 'no-op reference failed'),
                        'skipped_output_limit': ('LIM', 'output exceeds result buffer'),
                        'benchmark_error': ('ERR', 'measurement failed'),
                    }
                    for col, (entry, numeric) in enumerate(row['annotations']):
                        status_key = 'adaptive_measurement_status' if metric_key in {'normalized', 'throughput'} else 'measurement_status'
                        status = entry.get(status_key, 'measured' if np.isfinite(numeric) else 'not_measured')
                        code, long_label = status_codes.get(status, (status.upper()[:4] if status else 'N/M', status or 'no data'))

                        if not np.isfinite(numeric):
                            # No number to show at this word length: make that
                            # explicit instead of leaving the cell blank.
                            reason = entry.get('reason')
                            text_value = f'— ({long_label})' if status not in status_codes else f'— {long_label}'
                            if reason:
                                text_value += f'\n{reason[:40]}'
                            text_value += f'\n{code}'
                            annotations[row_index][col] = text_value
                            continue

                        if metric_key == 'latency':
                            text_value = self._format_operator_duration_ns(numeric)
                            text_value += f"\nN={int(entry.get('fixed_reference_workload_words', 1000)):,}"
                        elif metric_key in {'incremental', 'normalized'}:
                            if metric_key == 'normalized':
                                text_value = f'{numeric:.4g} ns/word'
                            else:
                                text_value = self._format_operator_duration_ns(numeric)
                            if entry.get('work_items'):
                                text_value += f"\nN={int(entry['work_items']):,}"
                            # Keep image cells compact. Full CI bounds, sample
                            # distributions and status reasons remain in JSON/HTML.
                            if status in status_codes:
                                text_value += '\n' + code
                        else:
                            text_value = f'{numeric:.2f} GB/s'
                            if entry.get('work_items'):
                                text_value += f"\nN={int(entry['work_items']):,}"
                            # Throughput previously never showed a status code
                            # at all; now it matches incremental/normalized.
                            if status in status_codes and status != 'measurable':
                                text_value += '\n' + code
                        annotations[row_index][col] = text_value

                if not np.isfinite(matrix).any():
                    continue

                if metric_key in {'latency', 'incremental', 'normalized'}:
                    finite_abs = np.abs(matrix[np.isfinite(matrix)])
                    unit_reference = float(np.percentile(finite_abs, 98)) if finite_abs.size else 0.0
                    divisor = 1.0 if unit_reference < 1_000.0 else 1_000.0 if unit_reference < 1_000_000.0 else 1_000_000.0
                    display_unit = 'ns' if divisor == 1.0 else 'µs' if divisor == 1_000.0 else 'ms'
                    plot_matrix = matrix / divisor
                    colorbar_label = f'{title} ({display_unit}{"/word" if metric_key == "normalized" else ""})'
                    vmin, vmax = self._robust_color_limits(
                        plot_matrix, signed=metric_key in {'incremental', 'normalized'},
                        low_percentile=2.0, high_percentile=98.0,
                    )
                else:
                    plot_matrix = matrix
                    colorbar_label = 'Estimated useful payload throughput (GB/s)'
                    vmin, vmax = self._robust_color_limits(plot_matrix, signed=False, low_percentile=2.0, high_percentile=98.0)

                ylabels = []
                max_label_lines = 1
                for row in display_rows:
                    if row.get('grouped_count'):
                        label = f"{row['operator']}\n({int(row['grouped_count'])} variants grouped)"
                    else:
                        description = self._describe_operator_signature(row['operator'], '')
                        label = f"{row['operator']} — {self._wrap_chart_description(description, 42)}"
                    ylabels.append(label)
                    max_label_lines = max(max_label_lines, label.count('\n') + 1)
                # Give wrapped labels enough vertical room; reduce type size as
                # operator rows grow, but never abbreviate the semantic text.
                row_pitch = max(0.42, 0.16 + 0.19 * max_label_lines)
                figure_height = max(6.5, len(display_rows) * row_pitch + 3.6)
                fig, ax = plt.subplots(figsize=(14.5, figure_height))
                im = ax.imshow(plot_matrix, cmap=cmap, aspect='auto', interpolation='nearest', vmin=vmin, vmax=vmax)
                ax.set_xticks(range(len(word_lengths)))
                ax.set_xticklabels([f'{length} B' for length in word_lengths])
                ax.set_yticks(range(len(display_rows)))
                label_fontsize = 5.8 if len(display_rows) > 28 else 6.4
                tick_labels = ax.set_yticklabels(ylabels, fontfamily='DejaVu Sans', fontsize=label_fontsize)
                for tick_label in tick_labels or []:
                    if hasattr(tick_label, 'set_parse_math'):
                        tick_label.set_parse_math(False)
                ax.set_xlabel('Input word length')
                ax.set_ylabel('Hashcat opcode — operation meaning')
                annotation_font = 6.2 if len(display_rows) > 28 else 7.0
                for row in range(len(display_rows)):
                    for col in range(len(word_lengths)):
                        if annotations[row][col]:
                            ax.text(
                                col, row, annotations[row][col], ha='center', va='center',
                                fontsize=annotation_font, color='black',
                                bbox=dict(boxstyle='round,pad=0.18', facecolor='white', alpha=0.76),
                            )
                fig.colorbar(im, ax=ax, label=colorbar_label)
                clip_note = 'Color scale clipped to the 2nd–98th percentile; in-cell numbers are unclipped.'
                if metric_key == 'latency':
                    note = (
                        'HOW TO READ: raw median OpenCL START→END duration at a fixed 1,000-word reference. '
                        'This is a low-load diagnostic comparison, not a production-scale crack-rate prediction. ' + clip_note
                    )
                elif metric_key == 'incremental':
                    note = (
                        'HOW TO READ: signed Δ = operator − paired no-op at exactly 1,000 words. Positive Δ adds measured device time; '
                        'negative Δ means the operator event measured faster than its paired no-op, not negative work. '
                        'Fixed-1k values are diagnostic and may not transfer linearly to million-word batches. ' + clip_note
                    )
                elif metric_key == 'normalized':
                    note = (
                        'HOW TO READ: adaptive signed Δ divided by selected work-items (ns/word). Each cell shows its actual workload tier. '
                        'Positive = added time per word; negative = faster than paired no-op, not negative cost. ' + clip_note
                    )
                else:
                    note = (
                        'HOW TO READ: estimated logical payload rate = (input bytes + estimated output bytes) × work-items / raw operator time. '
                        'This is not a physical VRAM/DRAM counter. Workload tiers adapt to the target event duration; data-dependent operators may emit fewer bytes. '
                        + clip_note
                    )
                ax.set_title(title, pad=15)
                missing_data_legend = (
                    'N/M: not measured at this word length · REF: no-op reference unavailable/failed · '
                    'LIM: operator output exceeds the result buffer · ERR: measurement failed.'
                )
                if metric_key in {'incremental', 'normalized'}:
                    status_legend = (
                        'STATUS LEGEND  OK: resolved +Δ · NEG: faster than no-op · MIX: variant signs differ · NS: CI crosses 0 · TR: timer threshold · UNC: high variation · '
                        + missing_data_legend + ' Full CI in JSON/HTML.'
                    )
                else:
                    status_legend = (
                        'STATUS LEGEND  OK: resolved +Δ · NEG: faster than no-op · MIX: variant signs differ · NS: not significant · TR: timer threshold · UNC: uncertain · '
                        + missing_data_legend + ' Diagnostic only for this raw metric.'
                    )
                fig.text(0.5, 0.074, note, ha='center', va='bottom', fontsize=7.2, wrap=True)
                fig.text(0.5, 0.039, status_legend, ha='center', va='bottom', fontsize=6.6, wrap=True)
                fig.subplots_adjust(left=0.36, right=0.95, top=0.92, bottom=0.24)
                output_path = os.path.join(self.output_dir, output_name)
                fig.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
                plt.close(fig)
                print(f"{Colors.GREEN}Operator {metric_key} heatmap saved: {output_path}{Colors.END}")
            return

        # Compatibility visualization for pre-2.9.3 flat operator-cost JSON.
        values = [float(operator_performance[name].get('gpu_kernel_time_us', float('nan'))) for name in operator_names]
        count = len(operator_names)
        cols = min(count, max(1, int(np.ceil(np.sqrt(count * 1.5)))))
        rows = int(np.ceil(count / cols))
        matrix = np.full((rows, cols), np.nan)
        labels = np.full((rows, cols), '', dtype=object)
        for index, (name, value) in enumerate(zip(operator_names, values)):
            row, col = divmod(index, cols)
            matrix[row, col] = value
            labels[row, col] = name
        fig, ax = plt.subplots(figsize=(max(8.0, cols * 1.8), max(6.0, rows * 1.5)))
        im = ax.imshow(matrix, cmap='coolwarm', aspect='auto', interpolation='nearest')
        for index, entry in enumerate(operator_performance.values()):
            row, col = divmod(index, cols)
            value = values[index]
            text = self._format_operator_duration_ns(value * 1_000.0)
            ax.text(col, row, f'{labels[row, col]}\n{text}', ha='center', va='center', fontsize=8)
        fig.colorbar(im, ax=ax, label='Signed baseline-adjusted operator time (µs)')
        ax.set_title('Legacy Incremental Operator GPU Kernel Time\n(signed delta retained; lower = faster)')
        ax.set_xticks([])
        ax.set_yticks([])
        fig.savefig(os.path.join(self.output_dir, f'{filename}_heatmap.png'), dpi=300, bbox_inches='tight')
        plt.close(fig)

    @staticmethod
    def _relative_tier_specs(times_us: List[float]):
        """Return fixed absolute latency bands; method name retained for compatibility.

        These are descriptive bins for the current benchmark workload, not
        hardware-independent performance grades or dataset-relative terciles.
        """
        values = np.asarray(times_us, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return []
        return [
            {'id': 'fastest', 'label': '≤10 µs', 'color': '#2ecc71', 'min_us': None, 'max_us': 10.0},
            {'id': 'middle', 'label': '>10–15 µs', 'color': '#f1c40f', 'min_us': 10.0, 'max_us': 15.0},
            {'id': 'slowest', 'label': '>15 µs', 'color': '#e74c3c', 'min_us': 15.0, 'max_us': None},
        ]

    @classmethod
    def _relative_performance_tiers(cls, times_us: List[float]):
        """Return counts for fixed absolute bands (legacy name retained)."""
        specs = cls._relative_tier_specs(times_us)
        values = np.asarray(times_us, dtype=float)
        values = values[np.isfinite(values)]
        counts = []
        for spec in specs:
            if spec['id'] == 'fastest':
                count = int(np.count_nonzero(values <= 10.0))
            elif spec['id'] == 'middle':
                count = int(np.count_nonzero((values > 10.0) & (values <= 15.0)))
            else:
                count = int(np.count_nonzero(values > 15.0))
            counts.append(count)
        return counts, [spec['label'] for spec in specs], [spec['color'] for spec in specs]

    def create_interactive_report(self, rule_performance: List[Tuple[str, Dict]], filename: str,
                                  corpus_description: str = "", validation_summary: Dict[str, Any] | None = None,
                                  default_export_rule_count: int = 500,
                                  operator_performance: Dict[str, Dict[str, Any]] | None = None):
        """Write a self-contained HTML report with interactive tier filtering/export."""
        valid_rows = []
        for rule, data in rule_performance:
            kernel_seconds = data.get('gpu_kernel_time_seconds', data.get('execution_time'))
            try:
                kernel_seconds = float(kernel_seconds)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(kernel_seconds) or kernel_seconds < 0:
                continue
            metrics = data.get('gpu_kernel_metrics') or data.get('metrics') or {}
            e2e_seconds = data.get('end_to_end_time_seconds')
            try:
                e2e_us = float(e2e_seconds) * 1_000_000 if e2e_seconds is not None else None
                if e2e_us is not None and not np.isfinite(e2e_us):
                    e2e_us = None
            except (TypeError, ValueError):
                e2e_us = None
            ops_sec = data.get('gpu_operations_per_sec', data.get('operations_per_sec', 0.0))
            try:
                ops_sec = float(ops_sec)
                if not np.isfinite(ops_sec):
                    ops_sec = 0.0
            except (TypeError, ValueError):
                ops_sec = 0.0
            cv = metrics.get('cv_percent')
            try:
                cv = float(cv) if cv is not None and np.isfinite(float(cv)) else None
            except (TypeError, ValueError):
                cv = None
            valid_rows.append({
                'command': str(rule),
                'description': self._describe_hashcat_rule(rule),
                'gpu_kernel_time_us': kernel_seconds * 1_000_000,
                'p95_gpu_kernel_time_us': (float(metrics['p95_time']) * 1_000_000
                                           if metrics.get('p95_time') is not None else None),
                'ci95_low_gpu_kernel_time_us': (float(metrics['ci95_low_time']) * 1_000_000
                                                if metrics.get('ci95_low_time') is not None else None),
                'ci95_high_gpu_kernel_time_us': (float(metrics['ci95_high_time']) * 1_000_000
                                                 if metrics.get('ci95_high_time') is not None else None),
                'iqr_gpu_kernel_time_us': (float(metrics['iqr_time']) * 1_000_000
                                           if metrics.get('iqr_time') is not None else None),
                'gpu_kernel_sample_count': int(metrics.get('sample_size', data.get('raw_kernel_sample_count', 0)) or 0),
                'cv_percent': cv,
                'end_to_end_time_us': e2e_us,
                'gpu_ops_per_sec': ops_sec,
            })

        if not valid_rows:
            print(f"{Colors.YELLOW}No valid GPU timing data available for interactive report{Colors.END}")
            return

        valid_rows.sort(key=lambda row: row['gpu_kernel_time_us'])
        specs = self._relative_tier_specs([row['gpu_kernel_time_us'] for row in valid_rows])
        tiers = []
        for spec in specs:
            if spec['id'] == 'fastest':
                selected = [row for row in valid_rows if row['gpu_kernel_time_us'] <= 10.0]
            elif spec['id'] == 'middle':
                selected = [row for row in valid_rows if 10.0 < row['gpu_kernel_time_us'] <= 15.0]
            else:
                selected = [row for row in valid_rows if row['gpu_kernel_time_us'] > 15.0]
            tiers.append({
                **spec,
                'count': len(selected),
                'percent': (len(selected) / len(valid_rows)) * 100.0,
                'rules': selected,
            })

        kernel_times = [row['gpu_kernel_time_us'] for row in valid_rows]
        all_ops = [row['gpu_ops_per_sec'] for row in valid_rows]
        operator_rows = []
        for opcode, operator_data in sorted((operator_performance or {}).items()):
            operator_description = self._describe_operator_signature(opcode, '')
            for word_length, point in sorted((operator_data.get('by_word_length') or {}).items(), key=lambda item: int(item[0])):
                if not isinstance(point, dict):
                    continue
                reference = point.get('reference_measurement') or {}
                if reference.get('success'):
                    operator_stats = reference.get('operator') or {}
                    delta_stats = reference.get('paired_delta') or {}
                    operator_rows.append({
                        'operator': opcode, 'operator_description': operator_description,
                        'command': point.get('reference_command', opcode),
                        'description': self._describe_hashcat_rule(point.get('reference_command', opcode)),
                        'word_length_bytes': int(word_length), 'mode': 'fixed 1k reference',
                        'workload_words': int(reference.get('work_items', point.get('fixed_reference_workload_words', 1000))),
                        'raw_median_ns': operator_stats.get('median_ns'),
                        'delta_mean_ns': delta_stats.get('mean_ns'),
                        'delta_median_ns': delta_stats.get('median_ns'),
                        'ci95_low_ns': delta_stats.get('ci95_low_ns'),
                        'ci95_high_ns': delta_stats.get('ci95_high_ns'),
                        'ns_per_word': None, 'ns_per_input_byte': None,
                        'payload_gbps': reference.get('estimated_payload_gbps'),
                        'status': reference.get('measurement_status', point.get('measurement_status', 'unknown')),
                        'samples': reference.get('sample_count', point.get('reference_sample_count', 0)),
                        'selection_reason': reference.get('workload_selection_reason', 'fixed 1,000-word comparison reference'),
                    })
                for measurement in point.get('variant_measurements') or []:
                    if not measurement.get('success'):
                        continue
                    command = str(measurement.get('command', opcode))
                    delta_stats = measurement.get('paired_delta') or {}
                    operator_stats = measurement.get('operator') or {}
                    operator_rows.append({
                        'operator': opcode, 'operator_description': operator_description,
                        'command': command, 'description': self._describe_hashcat_rule(command),
                        'word_length_bytes': int(word_length), 'mode': 'adaptive',
                        'workload_words': int(measurement.get('selected_workload_tier', measurement.get('work_items', 0))),
                        'raw_median_ns': operator_stats.get('median_ns'),
                        'delta_mean_ns': delta_stats.get('mean_ns'),
                        'delta_median_ns': delta_stats.get('median_ns'),
                        'ci95_low_ns': delta_stats.get('ci95_low_ns'),
                        'ci95_high_ns': delta_stats.get('ci95_high_ns'),
                        'ns_per_word': measurement.get('delta_ns_per_word'),
                        'ns_per_input_byte': measurement.get('delta_ns_per_input_byte'),
                        'payload_gbps': measurement.get('estimated_payload_gbps'),
                        'status': measurement.get('measurement_status', 'unknown'),
                        'samples': measurement.get('sample_count', 0),
                        'selection_reason': measurement.get('workload_selection_reason', ''),
                    })
        payload = {
            'meta': {
                'file_name': str(filename),
                'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
                'corpus_description': str(corpus_description or ''),
                'total_rules': len(valid_rows),
                'mean_gpu_kernel_time_us': float(np.mean(kernel_times)),
                'median_gpu_kernel_time_us': float(np.median(kernel_times)),
                'mean_gpu_ops_per_sec': float(np.mean(all_ops)) if all_ops else 0.0,
                'profiling_enabled': bool(getattr(self, 'profiling_enabled', True)),
                'primary_metric': 'GPU Kernel Time · OpenCL Event Profiling',
                'rule_timing_statistic': 'median of every raw OpenCL event sample; confidence interval uses hierarchical bootstrap over independent runs and within-run events',
                'rule_timing_sample_policy': 'all raw samples retained; IQR outliers are counted but never removed',
                'default_rule_timing_samples': int(getattr(self, 'iterations', 50)) * int(rule_performance[0][1].get('test_runs', 3) if rule_performance else 3),
                'raw_event_samples_per_rule': int(getattr(self, 'iterations', 50)) * int(rule_performance[0][1].get('test_runs', 3) if rule_performance else 3),
                'independent_run_groups_per_rule': int(rule_performance[0][1].get('test_runs', 3) if rule_performance else 3),
                'iterations_per_independent_run': int(getattr(self, 'iterations', 50)),
                'validation_summary': dict(validation_summary or {}),
                'default_export_rule_count': max(1, int(default_export_rule_count or 1)),
                'latency_band_definition': 'absolute per-kernel event time bands: <=10 µs, >10–15 µs, >15 µs; descriptive for this workload/device, not universal grades',
                'operator_profile_rows': len(operator_rows),
            },
            'tiers': tiers,
            'operator_rows': operator_rows,
        }
        # Escape HTML-significant characters even though the data is inside a
        # non-executable JSON script element; this prevents a rule containing
        # </script> from terminating the data block.
        data_json = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
        data_json = (data_json.replace('&', r'\u0026').replace('<', r'\u003c')
                              .replace('>', r'\u003e').replace('\u2028', r'\u2028')
                              .replace('\u2029', r'\u2029'))
        html = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Aether · Interactive GPU Rule Performance</title>
<style>
:root{color-scheme:dark;--bg:#0d131b;--panel:#151e29;--panel2:#101720;--line:#2b3948;--text:#e8eef5;--muted:#93a1b2;--green:#2ecc71;--yellow:#f1c40f;--red:#e74c3c;--blue:#3498db}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1440px;margin:0 auto;padding:30px 28px 48px}.eyebrow{font:11px ui-monospace,monospace;letter-spacing:.13em;color:#9fbd83;text-transform:uppercase}
h1{font-size:clamp(25px,3vw,38px);line-height:1.15;margin:8px 0}p{color:var(--muted);margin:7px 0}.subline{font-size:13px;margin-bottom:22px}
.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:20px 0}.stat,.panel{background:var(--panel);border:1px solid var(--line);border-radius:13px}.stat{padding:15px}.stat small{display:block;color:var(--muted);font-size:11px}.stat b{display:block;font:600 22px ui-monospace,monospace;margin-top:7px}
.layout{display:grid;grid-template-columns:minmax(280px,390px) minmax(0,1fr);gap:16px;align-items:start}.panel{padding:18px;min-width:0}.panel h2{font-size:17px;margin:0 0 4px}.chart-wrap{display:block;padding:10px 0 0}.histogram{display:grid;gap:12px;width:100%}.histogram-row{display:grid;grid-template-columns:88px minmax(0,1fr) 48px;gap:9px;align-items:center;width:100%;border:0;background:transparent;color:var(--text);padding:4px 0;cursor:pointer;text-align:left}.histogram-row.active .histogram-label{color:#c8f2ab}.histogram-label{font:12px ui-monospace,monospace;color:var(--muted)}.histogram-track{height:20px;background:#0b1118;border:1px solid var(--line);border-radius:5px;overflow:hidden}.histogram-bar{height:100%;border-radius:4px;min-width:0}.histogram-count{font:12px ui-monospace,monospace;text-align:right}.operator-panel{margin-top:16px}.operator-panel table{min-width:1180px}.operator-panel td.desc{min-width:260px;color:var(--muted)}.operator-panel td.rule{width:120px}.operator-panel[hidden]{display:none}.rule-desc{display:block;color:var(--muted);font:11px/1.45 system-ui,sans-serif;white-space:normal;margin-top:3px}
.legend{display:grid;gap:8px;margin-top:12px}.tier-button{width:100%;display:grid;grid-template-columns:12px minmax(0,1fr) auto;gap:10px;align-items:center;text-align:left;padding:10px 11px;border:1px solid var(--line);border-radius:8px;background:var(--panel2);color:var(--text);cursor:pointer}.tier-button:hover,.tier-button.active{border-color:#91b66d;background:#1c2a25}.swatch{width:10px;height:10px;border-radius:50%}.tier-button strong{font-size:12px}.tier-button small{display:block;color:var(--muted);font-size:11px}.tier-count{font:12px ui-monospace,monospace;color:#dbe7d0}
.toolbar{display:flex;flex-wrap:wrap;gap:9px;align-items:center;margin:14px 0}.toolbar input{flex:1;min-width:190px;background:#0c131c;border:1px solid var(--line);border-radius:7px;color:var(--text);padding:10px 12px}.export-count-control{display:flex;flex-wrap:wrap;align-items:center;gap:8px;color:var(--muted);font-size:12px}.toolbar .export-count-control input{flex:0 0 112px;width:112px;min-width:112px}.export-fastest-toolbar{margin-top:8px;margin-bottom:4px}.button{border:1px solid #547342;background:#21301f;color:#d8edc9;border-radius:7px;padding:10px 13px;font-weight:650;cursor:pointer}.button:hover{background:#2d4328}.button:disabled{opacity:.4;cursor:not-allowed}.selection-note{font-size:12px;margin:0 0 10px}
.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:8px}table{border-collapse:collapse;width:100%;min-width:780px}th,td{padding:10px 11px;border-bottom:1px solid #293542;text-align:left;vertical-align:top}th{position:sticky;top:0;background:#202b38;color:#aab9c9;font-size:10px;letter-spacing:.06em;text-transform:uppercase}td{font-size:12px}td.rule{width:48%;font:12px/1.55 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;color:#e2eaf2}td.num{font:11px ui-monospace,monospace;white-space:nowrap}.pagination{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-top:12px;color:var(--muted);font-size:11px}.pagination button{border:1px solid var(--line);background:#111a24;color:var(--text);padding:7px 10px;border-radius:6px}.pagination button:disabled{opacity:.35;cursor:not-allowed}.footnote{font-size:11px;margin-top:16px}
.tabs{display:flex;gap:8px;margin:18px 0 16px;border-bottom:1px solid var(--line)}.tab-button{background:transparent;border:0;color:var(--muted);font:600 13px system-ui,sans-serif;padding:10px 4px;cursor:pointer;border-bottom:2px solid transparent;margin-bottom:-1px}.tab-button:hover{color:var(--text)}.tab-button.active{color:var(--text);border-bottom-color:#91b66d}.tab-button[hidden]{display:none}.tab-panel[hidden]{display:none}
@media(max-width:900px){main{padding:20px 14px}.layout{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:430px){.stats{grid-template-columns:1fr 1fr}.stat{padding:11px}.stat b{font-size:17px}.panel{padding:13px}}
</style>
</head>
<body><main>
<div class="eyebrow">Aether · OpenCL Event Profiling</div><h1 id="report-title">Interactive GPU Rule Performance</h1>
<p class="subline" id="report-subtitle">Click a performance tier to inspect the exact Hashcat commands measured in that group.</p>
<section class="stats" aria-label="Benchmark summary">
 <div class="stat"><small>Rules benchmarked</small><b id="total-rules">—</b></div><div class="stat"><small>Mean of Rule-Median GPU Kernel Times</small><b id="mean-time">—</b></div><div class="stat"><small>Median of Rule-Median GPU Kernel Times</small><b id="median-time">—</b></div><div class="stat"><small>Mean GPU throughput</small><b id="mean-throughput">—</b></div>
</section>
<div class="tabs" role="tablist" aria-label="Report sections"><button class="tab-button active" id="tab-button-rules" type="button" role="tab" aria-selected="true" aria-controls="tab-panel-rules">Rules</button><button class="tab-button" id="tab-button-operator" type="button" role="tab" aria-selected="false" aria-controls="tab-panel-operator" hidden>Isolated Operator Benchmarking</button></div>
<div class="tab-panel" id="tab-panel-rules" role="tabpanel" aria-labelledby="tab-button-rules">
<div class="layout"><section class="panel"><h2>Absolute GPU Kernel Latency Bands</h2><p>Fixed thresholds for the current workload: ≤10 µs, &gt;10–15 µs and &gt;15 µs. These are descriptive bands, not hardware-independent grades.</p>
 <div class="chart-wrap"><div class="histogram" id="tier-chart" role="group" aria-label="Histogram of absolute GPU kernel latency bands"></div></div>
 <div class="legend" id="tier-legend"></div></section>
 <section class="panel"><h2 id="table-title">Rules</h2><p class="selection-note" id="selection-note"></p><div class="toolbar"><input id="rule-search" type="search" placeholder="Filter exact rule commands…" aria-label="Filter rule commands"><button class="button" id="export-tier" type="button">↓ Download category .rule</button></div>
 <div class="toolbar export-fastest-toolbar"><label class="export-count-control" for="export-count"><span>Fastest rules to download</span><input id="export-count" type="number" min="1" step="1" value="500"></label><button class="button" id="export-fastest" type="button">↓ Download fastest rules .rule</button></div><p class="selection-note" id="export-count-note"></p>
 <div class="table-wrap"><table><thead><tr><th>Exact Hashcat rule command</th><th>Median GPU Kernel Time</th><th>95% CI (median)</th><th>P95</th><th>IQR</th><th>Samples</th><th>GPU ops/sec</th><th>End-to-End Time</th><th>CV</th></tr></thead><tbody id="rule-rows"></tbody></table></div>
 <div class="pagination"><span id="page-status">—</span><div><button id="previous-page" type="button">Previous</button> <button id="next-page" type="button">Next</button></div></div>
 </section></div>
</div>
<div class="tab-panel" id="tab-panel-operator" role="tabpanel" aria-labelledby="tab-button-operator" hidden>
<section class="panel operator-panel" id="operator-section"><h2>Isolated Operator Profile</h2><p>Full operator variants remain available here and in the operator-cost JSON. Fixed 1k reference rows are diagnostic; adaptive rows use workload tiers selected to reach the target event duration.</p><div class="toolbar"><input id="operator-search" type="search" placeholder="Filter opcode, rule command or description…" aria-label="Filter isolated operator profile"></div><div class="table-wrap"><table><thead><tr><th>Opcode</th><th>Exact variant</th><th>Operation</th><th>Input</th><th>Mode</th><th>Words</th><th>Raw median</th><th>Median signed Δ</th><th>95% CI (Δ)</th><th>ns/word</th><th>ns/input-byte</th><th>Payload GB/s</th><th>Status</th><th>Samples</th><th>Workload selection</th></tr></thead><tbody id="operator-rows"></tbody></table></div></section>
</div>
<p class="footnote">Full-rule times are raw OpenCL event START/END durations from every measured kernel launch; the rule-level statistic uses the median of all raw samples. P95, IQR, sample count and CV are computed from the same retained observations; no IQR outliers are discarded. End-to-End Time is diagnostic only. Isolated-operator profiling reports paired signed deltas against no-op. Negative Δ means measured faster than paired no-op, not negative work. The absolute latency bands are fixed display thresholds for this run's workload; do not compare them across different work-item counts or GPUs without context.</p>
</main>
<script id="report-data" type="application/json">__AETHER_REPORT_JSON__</script>
<script>
'use strict';
const report=JSON.parse(document.getElementById('report-data').textContent);
const $=id=>document.getElementById(id);let activeTier=report.tiers[0]||null;let page=0;const pageSize=100;
const rankedRules=report.tiers.flatMap(tier=>tier.rules).sort((a,b)=>a.gpu_kernel_time_us-b.gpu_kernel_time_us);
const fmt=(v,d=3)=>Number.isFinite(Number(v))?Number(v).toLocaleString(undefined,{minimumFractionDigits:d,maximumFractionDigits:d}):'—';
const fmtRate=v=>Number.isFinite(Number(v))?Number(v).toLocaleString(undefined,{maximumFractionDigits:0}):'—';
$('report-title').textContent=report.meta.file_name+' · GPU Rule Performance';
const validation=report.meta.validation_summary||{};const skipped=Number(validation.invalid_rules||0)+Number(validation.cli_only_rules||0)+Number(validation.unsupported_rules||0);$('report-subtitle').textContent=(report.meta.corpus_description?report.meta.corpus_description+' · ':'')+report.meta.total_rules.toLocaleString()+' benchmarkable rules · '+skipped.toLocaleString()+' skipped by preflight · generated '+report.meta.generated_at;
$('total-rules').textContent=report.meta.total_rules.toLocaleString();$('mean-time').textContent=fmt(report.meta.mean_gpu_kernel_time_us)+' µs';$('median-time').textContent=fmt(report.meta.median_gpu_kernel_time_us)+' µs';$('mean-throughput').textContent=fmtRate(report.meta.mean_gpu_ops_per_sec)+' ops/s';
function renderHistogram(){const root=$('tier-chart');root.replaceChildren();const maxCount=Math.max(1,...report.tiers.map(t=>t.count));report.tiers.forEach(tier=>{const row=document.createElement('button');row.type='button';row.className='histogram-row'+(activeTier&&activeTier.id===tier.id?' active':'');row.setAttribute('aria-label',`${tier.label}: ${tier.count} rules, ${fmt(tier.percent,1)} percent`);const label=document.createElement('span');label.className='histogram-label';label.textContent=tier.label;const track=document.createElement('span');track.className='histogram-track';const bar=document.createElement('span');bar.className='histogram-bar';bar.style.display='block';bar.style.width=(tier.count/maxCount*100)+'%';bar.style.background=tier.color;track.append(bar);const count=document.createElement('span');count.className='histogram-count';count.textContent=tier.count.toLocaleString();row.append(label,track,count);row.addEventListener('click',()=>selectTier(tier.id));root.append(row);});}
function renderLegend(){const root=$('tier-legend');root.replaceChildren();report.tiers.forEach(tier=>{const b=document.createElement('button');b.type='button';b.className='tier-button'+(activeTier&&activeTier.id===tier.id?' active':'');const sw=document.createElement('span');sw.className='swatch';sw.style.background=tier.color;const copy=document.createElement('span');const strong=document.createElement('strong');strong.textContent=tier.label;const small=document.createElement('small');small.textContent=`${fmt(tier.percent,1)}% of tested rules`;copy.append(strong,small);const count=document.createElement('span');count.className='tier-count';count.textContent=tier.count.toLocaleString();b.append(sw,copy,count);b.addEventListener('click',()=>selectTier(tier.id));root.append(b);});}
function selectTier(id){activeTier=report.tiers.find(t=>t.id===id)||report.tiers[0]||null;page=0;$('rule-search').value='';renderHistogram();renderLegend();renderTable();}
function renderTable(){const body=$('rule-rows');body.replaceChildren();if(!activeTier){$('table-title').textContent='No rules';$('selection-note').textContent='No valid GPU timing data was recorded.';$('page-status').textContent='0 rules';$('export-tier').disabled=true;return;}const query=$('rule-search').value.trim().toLowerCase();const filtered=activeTier.rules.filter(r=>!query||r.command.toLowerCase().includes(query));const pageCount=Math.max(1,Math.ceil(filtered.length/pageSize));page=Math.max(0,Math.min(page,pageCount-1));const start=page*pageSize;filtered.slice(start,start+pageSize).forEach(rule=>{const tr=document.createElement('tr');const cmd=document.createElement('td');cmd.className='rule';const exact=document.createElement('div');exact.textContent=rule.command;const meaning=document.createElement('small');meaning.className='rule-desc';meaning.textContent=rule.description||'Hashcat rule command';cmd.append(exact,meaning);const gpu=document.createElement('td');gpu.className='num';gpu.textContent=fmt(rule.gpu_kernel_time_us)+' µs';const ci=document.createElement('td');ci.className='num';ci.textContent=(rule.ci95_low_gpu_kernel_time_us===null||rule.ci95_high_gpu_kernel_time_us===null)?'—':fmt(rule.ci95_low_gpu_kernel_time_us)+'–'+fmt(rule.ci95_high_gpu_kernel_time_us)+' µs';const p95=document.createElement('td');p95.className='num';p95.textContent=rule.p95_gpu_kernel_time_us===null?'—':fmt(rule.p95_gpu_kernel_time_us)+' µs';const iqr=document.createElement('td');iqr.className='num';iqr.textContent=rule.iqr_gpu_kernel_time_us===null?'—':fmt(rule.iqr_gpu_kernel_time_us)+' µs';const samples=document.createElement('td');samples.className='num';samples.textContent=Number(rule.gpu_kernel_sample_count||0).toLocaleString();const rate=document.createElement('td');rate.className='num';rate.textContent=fmtRate(rule.gpu_ops_per_sec);const e2e=document.createElement('td');e2e.className='num';e2e.textContent=rule.end_to_end_time_us===null?'—':fmt(rule.end_to_end_time_us)+' µs';const cv=document.createElement('td');cv.className='num';cv.textContent=rule.cv_percent===null?'—':fmt(rule.cv_percent,2)+'%';tr.append(cmd,gpu,ci,p95,iqr,samples,rate,e2e,cv);body.append(tr);});$('table-title').textContent=activeTier.label+' · rules';$('selection-note').textContent=`${activeTier.count.toLocaleString()} rules in this category. Search filters the table; download exports the entire category.`;$('page-status').textContent=filtered.length?`Showing ${start+1}–${Math.min(start+pageSize,filtered.length)} of ${filtered.length.toLocaleString()} matching rules`:'No matching rules';$('previous-page').disabled=page===0;$('next-page').disabled=page>=pageCount-1;$('export-tier').disabled=!activeTier.rules.length;}
function downloadRuleFile(rules,suffix){if(!rules.length)return;const contents=rules.map(r=>r.command).join('\n')+'\n';const url=URL.createObjectURL(new Blob([contents],{type:'text/plain;charset=utf-8'}));const a=document.createElement('a');a.href=url;const safeBase=report.meta.file_name.replace(/[^A-Za-z0-9._-]+/g,'_')||'aether_rules';a.download=safeBase+'_'+suffix+'.rule';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$('rule-search').addEventListener('input',()=>{page=0;renderTable()});$('previous-page').addEventListener('click',()=>{page--;renderTable()});$('next-page').addEventListener('click',()=>{page++;renderTable()});$('export-tier').addEventListener('click',()=>{if(activeTier)downloadRuleFile(activeTier.rules,activeTier.id);});
const exportCountInput=$('export-count');const configuredExportCount=Math.max(1,Math.floor(Number(report.meta.default_export_rule_count)||500));const availableExportCount=rankedRules.length;exportCountInput.max=String(availableExportCount);exportCountInput.value=String(Math.min(configuredExportCount,availableExportCount));$('export-fastest').disabled=availableExportCount===0;
$('export-count-note').textContent=availableExportCount?`Default from Aether settings: ${configuredExportCount.toLocaleString()} rules. ${availableExportCount.toLocaleString()} benchmarked rules are available in this report; export is limited to the available count.`:'No benchmarked rules are available to export.';
$('export-fastest').addEventListener('click',()=>{const requested=Number(exportCountInput.value);if(!Number.isSafeInteger(requested)||requested<1){$('export-count-note').textContent='Enter a whole number greater than zero.';return;}const count=Math.min(requested,availableExportCount);if(!count)return;downloadRuleFile(rankedRules.slice(0,count),`fastest_${count}_rules`);$('export-count-note').textContent=`Downloaded the ${count.toLocaleString()} fastest rules from ${availableExportCount.toLocaleString()} benchmarked rules.`;});
function selectTab(name){const rulesActive=name==='rules';$('tab-panel-rules').hidden=!rulesActive;$('tab-panel-operator').hidden=rulesActive;$('tab-button-rules').classList.toggle('active',rulesActive);$('tab-button-rules').setAttribute('aria-selected',String(rulesActive));$('tab-button-operator').classList.toggle('active',!rulesActive);$('tab-button-operator').setAttribute('aria-selected',String(!rulesActive));}
$('tab-button-rules').addEventListener('click',()=>selectTab('rules'));$('tab-button-operator').addEventListener('click',()=>selectTab('operator'));
function renderOperatorTable(){const rows=report.operator_rows||[];const tabButton=$('tab-button-operator');if(!rows.length){tabButton.hidden=true;selectTab('rules');return;}tabButton.hidden=false;const body=$('operator-rows');const draw=()=>{body.replaceChildren();const query=$('operator-search').value.trim().toLowerCase();rows.filter(row=>[row.operator,row.command,row.description,row.operator_description,row.status,row.mode].join(' ').toLowerCase().includes(query)).forEach(row=>{const tr=document.createElement('tr');const delta=row.delta_median_ns??row.delta_mean_ns;const ci=(row.ci95_low_ns===null||row.ci95_high_ns===null)?'—':fmt(row.ci95_low_ns,1)+'–'+fmt(row.ci95_high_ns,1)+' ns';const values=[row.operator+' — '+row.operator_description,row.command,row.description,row.word_length_bytes+' B',row.mode,Number(row.workload_words||0).toLocaleString(),row.raw_median_ns===null?'—':fmt(row.raw_median_ns,1)+' ns',delta===null?'—':(Number(delta)>=0?'+':'')+fmt(delta,1)+' ns',ci,row.ns_per_word===null?'—':fmt(row.ns_per_word,4),row.ns_per_input_byte===null?'—':fmt(row.ns_per_input_byte,5),row.payload_gbps===null?'—':fmt(row.payload_gbps,2),row.status,row.samples,row.selection_reason||'—'];values.forEach((value,index)=>{const td=document.createElement('td');td.textContent=value??'—';if(index===1)td.className='rule';if(index===2)td.className='desc';tr.append(td);});body.append(tr);});};$('operator-search').addEventListener('input',draw);draw();}
renderHistogram();renderLegend();renderTable();renderOperatorTable();
</script></body></html>'''
        html = html.replace('__AETHER_REPORT_JSON__', data_json)
        output_path = os.path.join(self.output_dir, f"{filename}_interactive.html")
        with open(output_path, 'w', encoding='utf-8', newline='\n') as report_file:
            report_file.write(html)
        print(f"{Colors.GREEN}Interactive HTML report saved: {filename}_interactive.html{Colors.END}")
    def create_statistical_summary(self, rule_performance: List[Tuple[str, Dict]], filename: str, corpus_description: str = ""):
        if not rule_performance:
            print(f"{Colors.YELLOW}No performance data available for statistical summary{Colors.END}")
            return
        try:
            rules = [rule for rule, _ in rule_performance]
            times = [data.get('gpu_kernel_time_seconds', data.get('execution_time', float('inf'))) * 1_000_000
                     for _, data in rule_performance if np.isfinite(data.get('gpu_kernel_time_seconds', data.get('execution_time', float('inf'))))]
            cv_values = [(data.get('gpu_kernel_metrics') or data.get('metrics') or {}).get('cv_percent')
                         for _, data in rule_performance if (data.get('gpu_kernel_metrics') or data.get('metrics') or {}).get('cv_percent') is not None]
            ops_sec = [data.get('gpu_operations_per_sec', data.get('operations_per_sec', 0.0))
                       for _, data in rule_performance]
            if not times:
                print(f"{Colors.RED}No execution time data available for statistical summary{Colors.END}")
                return
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            # 1. Performance distribution
            axes[0,0].hist(times, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            axes[0,0].axvline(np.mean(times), color='red', linestyle='--', label=f'Mean: {np.mean(times):.2f}μs')
            axes[0,0].axvline(np.median(times), color='green', linestyle='--', label=f'Median: {np.median(times):.2f}μs')
            axes[0,0].set_xlabel('Raw full-rule GPU Kernel Time (μs)')
            axes[0,0].set_ylabel('Frequency')
            axes[0,0].set_title('Raw Full-rule GPU Kernel Time Distribution')
            axes[0,0].legend()
            axes[0,0].grid(True, alpha=0.3)
            # 2. Consistency vs Performance
            if times and cv_values and len(times) == len(cv_values):
                scatter = axes[0,1].scatter(times, cv_values, c=ops_sec if ops_sec else times, cmap='viridis', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
                axes[0,1].set_xlabel('Raw full-rule GPU Kernel Time (μs)')
                axes[0,1].set_ylabel('Coefficient of Variation (%)')
                axes[0,1].set_title('Raw Full-rule GPU Kernel Time vs Consistency')
                plt.colorbar(scatter, ax=axes[0,1], label='GPU Operations/sec' if ops_sec else 'Raw Full-rule GPU Kernel Time (μs)')
                axes[0,1].grid(True, alpha=0.3)
            else:
                axes[0,1].text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=axes[0,1].transAxes)
                axes[0,1].set_title('Raw Full-rule GPU Kernel Time vs Consistency (No Data)')
            # 3. Top 10 fastest Hashcat rule commands. Rule files contain
            # command strings, not semantic names: show each complete source
            # line verbatim without rank prefixes, truncation, or MathText.
            if rule_performance:
                top_10 = sorted(
                    rule_performance,
                    key=lambda item: item[1].get(
                        'gpu_kernel_time_seconds', item[1].get('execution_time', float('inf'))
                    )
                )[:min(10, len(rule_performance))]
                top_rules = [self._literal_rule_command(rule) or '<empty rule>' for rule, _ in top_10]
                top_times = [
                    data.get('gpu_kernel_time_seconds', data.get('execution_time', float('inf'))) * 1_000_000
                    for _, data in top_10
                ]
                fastest_us = min(top_times)
                slower_pct = [((value / fastest_us) - 1.0) * 100.0 if fastest_us > 0 else 0.0
                              for value in top_times]
                y_positions = np.arange(len(top_rules))
                bars = axes[1,0].barh(
                    y_positions, slower_pct,
                    color=plt.cm.Greens_r(np.linspace(0.2, 0.8, len(top_rules)))
                )
                axes[1,0].set_yticks(y_positions, labels=top_rules)
                axes[1,0].set_xlabel('Slower than fastest rule (%) — raw full-rule time')
                axes[1,0].set_ylabel('Exact Hashcat rule-file command')
                axes[1,0].set_title('Top 10 Fastest Hashcat Rule Commands (Raw Full-rule Time)')
                axes[1,0].grid(True, alpha=0.3, axis='x')
                axes[1,0].invert_yaxis()  # rank 1 (fastest) at the top
                for tick in axes[1,0].get_yticklabels():
                    tick.set_fontfamily('DejaVu Sans Mono')
                    tick.set_fontsize(8)
                    tick.set_parse_math(False)
                max_delta = max(slower_pct, default=0.0)
                x_max = max(max_delta * 1.35, 0.12)
                axes[1,0].set_xlim(0, x_max)
                label_pad = x_max * 0.015
                for bar, absolute_us, delta_pct in zip(bars, top_times, slower_pct):
                    width = bar.get_width()
                    axes[1,0].text(
                        width + label_pad, bar.get_y() + bar.get_height()/2,
                        f'{absolute_us:.3f} µs  (+{delta_pct:.3f}%)',
                        ha='left', va='center', fontsize=8
                    )
                axes[1,0].text(
                    0.0, -0.20,
                    'Labels are the exact rule commands from the input file (not descriptive rule names).',
                    ha='left', va='top', fontsize=8, transform=axes[1,0].transAxes
                )
            else:
                axes[1,0].text(0.5, 0.5, 'No rule performance data', ha='center', va='center', transform=axes[1,0].transAxes)
                axes[1,0].set_title('Top 10 Fastest Hashcat Rule Commands (No Data)')
            # 4. Fixed absolute latency bands replace the tautological tercile pie.
            if times:
                counts, categories, category_colors = self._relative_performance_tiers(times)
                bars = axes[1,1].bar(categories, counts, color=category_colors, edgecolor='white')
                axes[1,1].set_title('Absolute GPU Kernel Latency Bands')
                axes[1,1].set_xlabel('Raw per-rule OpenCL event time')
                axes[1,1].set_ylabel('Number of rules')
                axes[1,1].grid(True, alpha=0.25, axis='y')
                max_count = max(counts, default=0)
                for bar, count in zip(bars, counts):
                    axes[1,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(0.3, max_count * 0.015),
                                   f'{count:,}', ha='center', va='bottom', fontsize=9)
                axes[1,1].text(
                    0.5, -0.16,
                    'Fixed bands: ≤10 µs · >10–15 µs · >15 µs. Descriptive only; interpret for the current workload/device.',
                    ha='center', va='top', fontsize=8, transform=axes[1,1].transAxes, wrap=True
                )
            else:
                axes[1,1].text(0.5, 0.5, 'No execution time data', ha='center', va='center', transform=axes[1,1].transAxes)
                axes[1,1].set_title('Absolute GPU Kernel Latency Bands (No Data)')
            fig.suptitle('Comprehensive Statistical Summary — Raw Full-rule GPU Timings', fontsize=16, y=0.99)
            fig.text(0.5, 0.015, 'These rule-level charts use full raw OpenCL event times. No-op baseline subtraction is applied only to the isolated-operator heatmap.', ha='center', va='bottom', fontsize=8)
            if corpus_description:
                fig.text(0.5, 0.962, corpus_description, ha='center', va='top', fontsize=10)
            plt.tight_layout(rect=(0, 0.04, 1, 0.94))
            plt.savefig(os.path.join(self.output_dir, f"{filename}_statistical.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"{Colors.GREEN}Statistical summary saved: {filename}_statistical.png{Colors.END}")
        except Exception as e:
            print(f"{Colors.RED}Error creating statistical summary: {e}{Colors.END}")
    
    def create_performance_distribution(self, rule_performance: List[Tuple[str, Dict]], filename: str):
        if not rule_performance:
            print(f"{Colors.YELLOW}No performance data available for distribution plot{Colors.END}")
            return
        try:
            times = [data['execution_time'] * 1000000 for _, data in rule_performance if 'execution_time' in data]
            if not times:
                print(f"{Colors.RED}No execution time data available{Colors.END}")
                return
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            # 1. Histogram with density
            axes[0,0].hist(times, bins=30, alpha=0.7, color='lightblue', edgecolor='black', density=True, label='Distribution')
            try:
                from scipy.stats import gaussian_kde
                density = gaussian_kde(times)
                xs = np.linspace(min(times), max(times), 200)
                axes[0,0].plot(xs, density(xs), 'r-', linewidth=2, label='Density Curve')
            except ImportError:
                pass
            axes[0,0].axvline(np.mean(times), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(times):.2f}μs')
            axes[0,0].axvline(np.median(times), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(times):.2f}μs')
            axes[0,0].set_xlabel('Raw full-rule GPU Kernel Time (μs)')
            axes[0,0].set_ylabel('Density')
            axes[0,0].set_title('Performance Distribution with Density Curve')
            axes[0,0].legend()
            axes[0,0].grid(True, alpha=0.3)
            # 2. Box plot
            box_plot = axes[0,1].boxplot([times], vert=True, patch_artist=True,
                                          boxprops=dict(facecolor='lightgreen', alpha=0.7),
                                          medianprops=dict(color='red', linewidth=2))
            axes[0,1].set_ylabel('Raw full-rule GPU Kernel Time (μs)')
            axes[0,1].set_title('Raw Full-rule GPU Kernel Time Box Plot')
            axes[0,1].set_xticks([1])
            axes[0,1].set_xticklabels(['All Rules'])
            axes[0,1].grid(True, alpha=0.3)
            stats_text = f"""Statistics:
Mean: {np.mean(times):.2f}μs
Median: {np.median(times):.2f}μs
Std: {np.std(times):.2f}μs
Min: {np.min(times):.2f}μs
Max: {np.max(times):.2f}μs
Q1: {np.percentile(times, 25):.2f}μs
Q3: {np.percentile(times, 75):.2f}μs"""
            axes[0,1].text(1.05, 0.95, stats_text, transform=axes[0,1].transAxes,
                           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                           fontfamily='monospace', fontsize=8)
            # 3. Cumulative distribution
            sorted_times = np.sort(times)
            cdf = np.arange(1, len(sorted_times)+1) / len(sorted_times)
            axes[1,0].plot(sorted_times, cdf, 'b-', linewidth=2, label='CDF')
            axes[1,0].set_xlabel('Raw full-rule GPU Kernel Time (μs)')
            axes[1,0].set_ylabel('Cumulative Probability')
            axes[1,0].set_title('Raw Full-rule GPU Kernel Time Cumulative Distribution')
            axes[1,0].grid(True, alpha=0.3)
            axes[1,0].legend()
            for p in [25,50,75,90,95]:
                p_val = np.percentile(times, p)
                axes[1,0].axvline(p_val, color='red', linestyle='--', alpha=0.7)
                axes[1,0].text(p_val, 0.5, f'{p}%', rotation=90, va='center', ha='right')
            # 4. Violin plot
            try:
                violin_parts = axes[1,1].violinplot([times], showmeans=True, showmedians=True)
                for pc in violin_parts['bodies']:
                    pc.set_facecolor('lightcoral')
                    pc.set_alpha(0.7)
                violin_parts['cmeans'].set_color('green')
                violin_parts['cmedians'].set_color('blue')
                axes[1,1].set_ylabel('Raw full-rule GPU Kernel Time (μs)')
                axes[1,1].set_title('Raw Full-rule GPU Kernel Time Violin Plot')
                axes[1,1].set_xticks([1])
                axes[1,1].set_xticklabels(['All Rules'])
                axes[1,1].grid(True, alpha=0.3)
            except:
                axes[1,1].hist(times, bins=30, alpha=0.7, color='lightcoral', edgecolor='black')
                axes[1,1].set_xlabel('Raw full-rule GPU Kernel Time (μs)')
                axes[1,1].set_ylabel('Frequency')
                axes[1,1].set_title('Raw Full-rule GPU Kernel Time Distribution (Fallback)')
                axes[1,1].grid(True, alpha=0.3)
            plt.suptitle('Raw Full-rule GPU Kernel Time Distribution Analysis', fontsize=16, y=0.98)
            fig.text(0.5, 0.01, 'Full-rule event times are raw. No-op baseline subtraction is used only for the isolated-operator heatmap.', ha='center', va='bottom', fontsize=8)
            plt.tight_layout(rect=(0, 0.04, 1, 0.94))
            plt.savefig(os.path.join(self.output_dir, f"{filename}_distribution.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"{Colors.GREEN}Performance distribution saved: {filename}_distribution.png{Colors.END}")
        except Exception as e:
            print(f"{Colors.RED}Error creating performance distribution: {e}{Colors.END}")
    
    def normalize_data(self, data: List[float], invert: bool = False) -> List[float]:
        """Normalize values to relative 0-100 quality scores (100 is best).

        Scores are relative to the values passed in (the visible Top 20 rules),
        not an absolute hardware-independent performance grade. Non-finite
        measurements receive 0; if all finite values tie, all receive 100.
        """
        if not data:
            return []

        numeric_values = []
        for value in data:
            try:
                numeric_values.append(float(value))
            except (TypeError, ValueError):
                numeric_values.append(float('nan'))

        finite_values = [value for value in numeric_values if np.isfinite(value)]
        if not finite_values:
            return [0.0] * len(numeric_values)

        min_val, max_val = min(finite_values), max(finite_values)
        if max_val == min_val:
            return [100.0 if np.isfinite(value) else 0.0 for value in numeric_values]

        scores = []
        for value in numeric_values:
            if not np.isfinite(value):
                scores.append(0.0)
                continue
            score = (value - min_val) / (max_val - min_val)
            if invert:
                score = 1.0 - score
            scores.append(float(np.clip(score * 100.0, 0.0, 100.0)))
        return scores
    
    def generate_dashboard(self, performance_data: Dict, filename: str):
        print(f"{Colors.CYAN}Generating comprehensive visualization dashboard...{Colors.END}")
        if 'rule_performance' in performance_data:
            rp = performance_data['rule_performance']
            self.create_performance_radar(rp, filename)
            self.create_performance_heatmap(performance_data.get('operator_performance', {}), filename)
            mode = performance_data.get('word_corpus_mode', 'unknown').replace('_', ' ').title()
            words = int(performance_data.get('test_words_count', 0) or 0)
            corpus_description = f'{mode} corpus · {words:,} words per rule' if words else ''
            validation_summary = performance_data.get('validation_summary') or {}
            self.create_statistical_summary(rp, filename, corpus_description=corpus_description)
            self.create_interactive_report(
                rp, filename, corpus_description=corpus_description,
                validation_summary=validation_summary,
                default_export_rule_count=getattr(self, 'default_export_rule_count', 500),
                operator_performance=performance_data.get('operator_performance', {})
            )
            self.create_performance_distribution(rp, filename)
        print(f"{Colors.GREEN}Dashboard generation complete!{Colors.END}")

class RulePerformanceTester:
    def __init__(self, platform_index=0, device_index=0):
        self.visualizer = None
        self.output_dir = None
        self.last_validation_report = None
        self.active_rule_line_numbers = []
        self.setup_opencl(platform_index, device_index)
    
    def setup_opencl(self, platform_index: int, device_index: int):
        try:
            platforms = cl.get_platforms()
            if not platforms: raise RuntimeError("No OpenCL platforms found")
            platform = platforms[platform_index]
            devices = platform.get_devices(cl.device_type.GPU)
            if not devices:
                raise RuntimeError(
                    "No OpenCL GPU device found. Aether reports GPU kernel timing "
                    "and will not silently fall back to a CPU device."
                )
            device = devices[device_index]
            print(f"{Colors.GREEN}Using device: {device.name}{Colors.END}")
            print(f"{Colors.CYAN}Device memory: {device.global_mem_size // (1024*1024)} MB{Colors.END}")
            self.context = cl.Context([device])
            # Aether always profiles OpenCL events. This is deliberately not
            # an opt-in setting: GPU Kernel Time, ranking and optimization
            # budgets all depend on device-side START/END timestamps.
            self.profiling_enabled = True
            queue_properties = cl.command_queue_properties.PROFILING_ENABLE
            self.queue = cl.CommandQueue(
                self.context,
                properties=queue_properties
            )
            self.device = device
            print(
                f"{Colors.GREEN}OpenCL event profiling: ENABLED "
                f"(PROFILING_ENABLE; required for GPU Kernel Time){Colors.END}"
            )
            try:
                self.program = cl.Program(self.context, OPENCL_KERNEL_SOURCE).build()
                self.kernel = cl.Kernel(self.program, 'rule_processor')
                print(f"{Colors.GREEN}OpenCL kernel compiled successfully{Colors.END}")
            except Exception as e:
                print(f"{Colors.RED}Kernel compilation failed: {e}{Colors.END}")
                try:
                    build_log = self.program.get_build_info(device, cl.program_build_info.LOG)
                    print(f"{Colors.YELLOW}Build log: {build_log}{Colors.END}")
                except: pass
                raise
        except Exception as e:
            print(f"{Colors.RED}OpenCL initialization failed: {e}{Colors.END}")
            raise
    
    def setup_visualization(self, output_dir: str):
        self.visualizer = VisualizationEngine(output_dir)
        print(f"{Colors.GREEN}Visualization engine initialized{Colors.END}")
    
    @staticmethod
    def _make_diverse_word_variant(seed_word: bytes, seed_index: int, cycle_index: int) -> bytes:
        """Create a deterministic variant without changing length or character class.

        Lowercase letters remain lowercase, uppercase remain uppercase, digits
        remain digits, and non-alphanumeric bytes stay unchanged. This keeps
        the per-position character-class and word-length profile matched to the
        identical-dictionary mode while changing the actual input contents.
        """
        if cycle_index <= 0:
            return seed_word
        payload = (
            b"RULEOPS-AETHER-CORPUS-v1\0"
            + seed_word
            + seed_index.to_bytes(4, "little", signed=False)
            + cycle_index.to_bytes(8, "little", signed=False)
        )
        digest = hashlib.blake2s(payload, digest_size=32).digest()
        varied = bytearray(seed_word)
        for position, char in enumerate(seed_word):
            value = digest[position]
            if 97 <= char <= 122:       # a-z
                varied[position] = 97 + (value % 26)
            elif 65 <= char <= 90:      # A-Z
                varied[position] = 65 + (value % 26)
            elif 48 <= char <= 57:      # 0-9
                varied[position] = 48 + (value % 10)
            # Keep punctuation and other bytes unchanged.
        return bytes(varied)

    def setup_test_data(self, max_words: int = 1000, identical_dicts: bool = False):
        """Build an exactly-sized test corpus for either dictionary mode.

        Both modes always contain exactly ``max_words`` entries and therefore
        launch the same number of GPU work items per rule. The identical mode
        repeats the fixed seed dictionary; the diverse mode generates
        deterministic, length-preserving content variants from those seeds.
        """
        builtin_words = [
            b"password", b"123456", b"qwerty", b"letmein", b"welcome", b"monkey", b"dragon", b"master",
            b"hello", b"freedom", b"whatever", b"computer", b"internet", b"sunshine", b"princess", b"charlie"
        ]
        count = max(1, int(max_words))
        self.test_words_requested = count
        self.test_word_seed_count = len(builtin_words)
        self.word_corpus_mode = "identical" if identical_dicts else "diverse"
        self.word_corpus_generator = (
            "repeated_seed_dictionary" if identical_dicts
            else "deterministic_length_preserving_variants_v1"
        )

        if identical_dicts:
            self.test_words = [builtin_words[index % len(builtin_words)] for index in range(count)]
            mode_label = "Identical dictionary (16 seed words repeated)"
        else:
            self.test_words = [
                self._make_diverse_word_variant(
                    builtin_words[index % len(builtin_words)],
                    index % len(builtin_words),
                    index // len(builtin_words),
                )
                for index in range(count)
            ]
            mode_label = "Diverse dictionary (deterministic content variants)"

        # Store the profile for reports so the matched workload is auditable.
        length_counts = {}
        for word in self.test_words:
            key = str(len(word))
            length_counts[key] = length_counts.get(key, 0) + 1
        self.word_length_distribution = dict(sorted(length_counts.items(), key=lambda item: int(item[0])))

        print(f"{Colors.GREEN}{mode_label}{Colors.END}")
        print(f"{Colors.CYAN}Test words: {len(self.test_words):,} / {count:,} requested{Colors.END}")
        print(f"{Colors.CYAN}GPU work-items per rule: exactly {len(self.test_words):,} in either mode{Colors.END}")
        print(f"{Colors.CYAN}Word-length profile: {self.word_length_distribution}{Colors.END}")
        # One byte is reserved for the NUL terminator, so a 65-byte stride
        # supports the full 64-byte input range used by operator profiling.
        self.max_word_len = 65
        self.max_rule_len = 256
        self.max_result_len = 512
        print(f"{Colors.CYAN}Max input word length: {self.max_word_len - 1} bytes{Colors.END}")
        print(f"{Colors.CYAN}Rule line limit: 255 UTF-8 bytes (packed stride: {self.max_rule_len} bytes incl. NUL){Colors.END}")
        print(f"{Colors.CYAN}Max result length: {self.max_result_len}{Colors.END}")
    
    @staticmethod
    def _bootstrap_grouped_median_ci(sample_groups, resamples: int = 500, seed: int = 1729):
        """Hierarchical bootstrap CI for the median, resampling runs and events."""
        groups = []
        for group in sample_groups or []:
            values = np.asarray(group, dtype=float)
            values = values[np.isfinite(values)]
            if values.size:
                groups.append(values)
        if not groups:
            return None, None
        if len(groups) == 1:
            pooled = groups[0]
            rng = np.random.default_rng(seed)
            boot = np.median(rng.choice(pooled, size=(resamples, pooled.size), replace=True), axis=1)
        else:
            rng = np.random.default_rng(seed)
            boot = np.empty(resamples, dtype=float)
            group_count = len(groups)
            for index in range(resamples):
                selected = rng.integers(0, group_count, size=group_count)
                draw = [rng.choice(groups[group_index], size=groups[group_index].size, replace=True)
                        for group_index in selected]
                boot[index] = float(np.median(np.concatenate(draw)))
        low, high = np.percentile(boot, [2.5, 97.5])
        return float(low), float(high)

    @staticmethod
    def calculate_performance_metrics(execution_times: List[float], sample_groups=None) -> Dict[str, Any]:
        """Summarize every raw event sample; retain outliers and report their IQR fences."""
        values = np.asarray(execution_times, dtype=float)
        values = values[np.isfinite(values)]
        if not values.size:
            return {}
        mean = float(np.mean(values))
        median = float(np.median(values))
        std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        q1, q3 = (float(value) for value in np.percentile(values, [25, 75]))
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        outlier_count = int(np.count_nonzero((values < lower_fence) | (values > upper_fence)))
        if sample_groups is not None:
            ci_low, ci_high = RulePerformanceTester._bootstrap_grouped_median_ci(sample_groups)
            ci_method = 'hierarchical bootstrap of median (run clusters, then event samples)'
            run_count = sum(1 for group in sample_groups if len(group))
        else:
            ci_low, ci_high = RulePerformanceTester._bootstrap_grouped_median_ci([values.tolist()])
            ci_method = 'event-sample bootstrap of median'
            run_count = 1
        return {
            'mean_time': mean,
            'median_time': median,
            'std_time': std,
            'min_time': float(np.min(values)),
            'max_time': float(np.max(values)),
            'cv_percent': (std / abs(mean) * 100.0) if mean else 0.0,
            'sample_size': int(values.size),
            'outliers_removed': 0,
            'outlier_count_iqr': outlier_count,
            'q1_time': q1,
            'q3_time': q3,
            'iqr_time': iqr,
            'p10_time': float(np.percentile(values, 10)),
            'p90_time': float(np.percentile(values, 90)),
            'p95_time': float(np.percentile(values, 95)),
            'ci95_low_time': ci_low,
            'ci95_high_time': ci_high,
            'ci_method': ci_method,
            'independent_run_count': run_count,
            'all_raw_samples_retained': True,
        }

    @staticmethod
    def _event_kernel_time_ns(event) -> int:
        """Return integer device execution time from OpenCL event timestamps."""
        try:
            start_ns = int(event.profile.start)
            end_ns = int(event.profile.end)
        except Exception as exc:
            raise RuntimeError(
                "OpenCL event profiling data is unavailable. Ensure the command "
                "queue was created with PROFILING_ENABLE and the event completed."
            ) from exc
        elapsed_ns = end_ns - start_ns
        if elapsed_ns <= 0:
            raise RuntimeError(
                f"OpenCL reported an invalid kernel profiling interval: {start_ns}..{end_ns} ns"
            )
        return elapsed_ns

    @staticmethod
    def _event_kernel_time_seconds(event) -> float:
        return RulePerformanceTester._event_kernel_time_ns(event) / 1_000_000_000.0
    
    def prepare_rule_buffers(self, rules: List[bytes]) -> Tuple[cl.Buffer, int]:
        rule_buffer_size = len(rules) * self.max_rule_len
        rule_data = np.zeros(rule_buffer_size, dtype=np.uint8)
        for i, rule in enumerate(rules):
            if len(rule) >= self.max_rule_len:
                raise ValueError(
                    f"Rule at batch index {i} is {len(rule)} bytes; maximum supported is {self.max_rule_len - 1}"
                )
            rule_start = i * self.max_rule_len
            for j, char in enumerate(rule):
                rule_data[rule_start + j] = char
        rules_buf = cl.Buffer(self.context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=rule_data)
        return rules_buf, len(rules)
    
    def prepare_word_buffers(self, words: List[bytes]) -> Tuple[cl.Buffer, int]:
        word_buffer_size = len(words) * self.max_word_len
        word_data = np.zeros(word_buffer_size, dtype=np.uint8)
        for i, word in enumerate(words):
            word_start = i * self.max_word_len
            for j, char in enumerate(word[:self.max_word_len - 1]):
                word_data[word_start + j] = char
        words_buf = cl.Buffer(self.context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=word_data)
        return words_buf, len(words)
    
    def test_single_rule_performance(self, rule: bytes, test_runs: int = 5) -> Dict[str, Any]:
        """Benchmark one rule with GPU-only and host end-to-end timings.

        The primary execution_time metric is derived exclusively from OpenCL
        event START/END timestamps. End-to-end timing separately includes the
        Python enqueue loop and queue completion wait, but excludes buffer
        allocation and one-time kernel argument setup.
        """
        try:
            gpu_kernel_sample_groups = []
            end_to_end_times = []
            for _run in range(test_runs):
                words_buf = rules_buf = result_buf = None
                warmup_events = []
                measured_events = []
                try:
                    words_buf, num_words = self.prepare_word_buffers(self.test_words)
                    rules_buf, num_rules = self.prepare_rule_buffers([rule])
                    result_size = num_words * num_rules * self.max_result_len
                    result_buf = cl.Buffer(self.context, cl.mem_flags.WRITE_ONLY, result_size)
                    global_size = (num_words * num_rules,)
                    self.kernel.set_args(
                        words_buf, rules_buf, result_buf,
                        np.uint32(num_words), np.uint32(num_rules),
                        np.uint32(self.max_word_len), np.uint32(self.max_rule_len),
                        np.uint32(self.max_result_len)
                    )

                    # Warm up this rule's kernel before collecting timestamps.
                    # Warm-up events are never included in either metric.
                    warmup_iterations = max(3, min(10, self.iterations // 10))
                    warmup_events = [
                        cl.enqueue_nd_range_kernel(self.queue, self.kernel, global_size, None)
                        for _ in range(warmup_iterations)
                    ]
                    self.queue.finish()

                    # OpenCL event START..END measures device execution only.
                    # Wall time separately captures host dispatch + completion.
                    end_to_end_start_ns = time.perf_counter_ns()
                    for _ in range(self.iterations):
                        measured_events.append(
                            cl.enqueue_nd_range_kernel(self.queue, self.kernel, global_size, None)
                        )
                    self.queue.finish()
                    end_to_end_elapsed_ns = time.perf_counter_ns() - end_to_end_start_ns

                    event_durations = [
                        self._event_kernel_time_seconds(event) for event in measured_events
                    ]
                    gpu_kernel_sample_groups.append(list(event_durations))
                    end_to_end_times.append(
                        (end_to_end_elapsed_ns / 1_000_000_000.0) / self.iterations
                    )
                finally:
                    for event in warmup_events + measured_events:
                        if hasattr(event, 'release'):
                            event.release()
                    for buffer in (words_buf, rules_buf, result_buf):
                        if buffer is not None and hasattr(buffer, 'release'):
                            buffer.release()

            raw_gpu_samples = [value for run_group in gpu_kernel_sample_groups for value in run_group]
            gpu_metrics = self.calculate_performance_metrics(raw_gpu_samples, sample_groups=gpu_kernel_sample_groups)
            end_to_end_metrics = self.calculate_performance_metrics(end_to_end_times)
            total_operations = num_words * num_rules * self.iterations * test_runs
            operations_per_kernel = num_words * num_rules
            gpu_operations_per_sec = (
                operations_per_kernel / gpu_metrics['median_time']
                if gpu_metrics['median_time'] > 0 else 0
            )
            end_to_end_operations_per_sec = (
                operations_per_kernel / end_to_end_metrics['mean_time']
                if end_to_end_metrics['mean_time'] > 0 else 0
            )
            return {
                # Backward-compatible aliases: existing charts, sorted files,
                # and optimizer continue to consume the primary GPU-only time.
                # Median of every raw OpenCL event sample is the robust primary metric.
                'execution_time': gpu_metrics['median_time'],
                'gpu_kernel_time_seconds': gpu_metrics['median_time'],
                'end_to_end_time_seconds': end_to_end_metrics['mean_time'],
                'operations_per_sec': gpu_operations_per_sec,
                'gpu_operations_per_sec': gpu_operations_per_sec,
                'end_to_end_operations_per_sec': end_to_end_operations_per_sec,
                'operations_per_kernel': operations_per_kernel,
                'total_operations': total_operations,
                'timing_method': 'opencl_event_profiling',
                'success': True,
                'metrics': gpu_metrics,
                'gpu_kernel_metrics': gpu_metrics,
                'end_to_end_metrics': end_to_end_metrics,
                'test_runs': test_runs,
                'iterations_per_run': self.iterations,
                'raw_kernel_sample_count': len(raw_gpu_samples),
                'raw_kernel_samples_ns_by_run': [
                    [int(round(value * 1_000_000_000.0)) for value in run_group]
                    for run_group in gpu_kernel_sample_groups
                ],
            }
        except Exception as e:
            print(f"{Colors.RED}Error testing rule {rule}: {e}{Colors.END}")
            return {
                'execution_time': float('inf'),
                'gpu_kernel_time_seconds': float('inf'),
                'end_to_end_time_seconds': float('inf'),
                'total_operations': 0,
                'operations_per_sec': 0,
                'success': False,
                'timing_method': 'opencl_event_profiling',
                'error': str(e)
            }

    @staticmethod
    def _operator_output_length(command: bytes, input_length: int):
        """Estimate transformed payload length for throughput reporting.

        The estimate follows this Aether kernel's implemented length-changing
        commands. Content-dependent purges use the deterministic profiling
        corpus pattern where practical; unknown commands fall back to input
        length and remain explicitly labelled as an estimate in the report.
        """
        if not command:
            return input_length
        opcode = chr(command[0])

        def position_value(value):
            if not value:
                return 0
            char = value[0]
            if 48 <= char <= 57:
                return char - 48
            if 65 <= char <= 90:
                return char - 65 + 10
            if 97 <= char <= 122:
                return char - 97 + 10
            return 0

        if opcode == 'p':
            return input_length * (position_value(command[1:2]) + 1)
        if opcode == 'y':
            return input_length + min(position_value(command[1:2]), input_length)
        if opcode == 'Y':
            n = position_value(command[1:2])
            return input_length + n if n <= input_length else input_length
        if opcode in {'z', 'Z'}:
            n = position_value(command[1:2])
            return input_length + n if n > 0 and input_length > 0 else input_length
        if opcode in {'d', 'f', 'q', 'h', 'H'}:
            return input_length * 2
        if opcode in {'^', '$', 'i'}:
            return input_length + 1
        if opcode in {'[', ']'}:
            return max(0, input_length - 1) if input_length > 1 else input_length
        if opcode == 'D':
            n = position_value(command[1:2])
            return input_length - 1 if n < input_length else input_length
        if opcode == "'":
            n = position_value(command[1:2])
            return n if n < input_length else input_length
        if opcode == 'L':
            n = position_value(command[1:2])
            return input_length - n if n < input_length else input_length
        if opcode == 'R':
            n = position_value(command[1:2])
            return n + 1 if n < input_length else input_length
        if opcode in {'x', 'O'} and len(command) >= 3:
            offset = position_value(command[1:2])
            amount = position_value(command[2:3])
            if offset >= input_length or amount <= 0:
                return input_length
            affected = min(amount, input_length - offset)
            return affected if opcode == 'x' else input_length - affected
        if opcode == 'v' and len(command) >= 3:
            interval = position_value(command[1:2])
            if 0 < interval < input_length + 1:
                return input_length + (input_length // interval)
        if opcode == '@' and len(command) >= 2:
            # Profiling inputs are deterministic repeated ASCII patterns.
            # Count the purged byte in that exact pattern rather than treating
            # every purge as an arbitrary worst-case output length.
            pattern = bytes(65 + ((index * 7 + input_length * 3) % 26) for index in range(input_length))
            return input_length - pattern.count(command[1])
        # Fixed-length transformations, filters, and unknown operators retain
        # the input length in this useful-payload estimate.
        return input_length

    @staticmethod
    def _format_operator_duration_ns(value_ns: float) -> str:
        value = float(value_ns)
        if abs(value) < 1_000.0:
            return f"{value:.1f} ns"
        if abs(value) < 1_000_000.0:
            return f"{value / 1_000.0:.2f} µs"
        return f"{value / 1_000_000.0:.3f} ms"

    @staticmethod
    def _operator_sample_summary(values_ns: List[float]) -> Dict[str, Any]:
        values = np.asarray(values_ns, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return {}
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        half_width = 1.96 * std / np.sqrt(values.size) if values.size > 1 else float('inf')
        relative_half_width = (
            half_width / abs(mean) * 100.0
            if mean and np.isfinite(half_width) else None
        )
        return {
            'mean_ns': mean,
            'median_ns': float(np.median(values)),
            'p10_ns': float(np.percentile(values, 10)),
            'p90_ns': float(np.percentile(values, 90)),
            'p95_ns': float(np.percentile(values, 95)),
            'std_ns': std,
            'cv_percent': (std / abs(mean) * 100.0) if mean else None,
            'sample_size': int(values.size),
            'ci95_low_ns': mean - half_width,
            'ci95_high_ns': mean + half_width,
            'ci95_half_width_ns': half_width,
            'ci95_relative_half_width_percent': relative_half_width,
        }

    def _operator_workload_sizes(self) -> List[int]:
        """Return increasing workload tiers bounded by reported device memory."""
        requested_max = int(getattr(self, 'operator_max_words', 1_000_000))
        requested_max = max(1, min(requested_max, 1_000_000))
        global_mem = int(getattr(getattr(self, 'device', None), 'global_mem_size', 0) or 0)
        max_alloc = int(getattr(getattr(self, 'device', None), 'max_mem_alloc_size', 0) or 0)
        bytes_per_item = int(self.max_word_len + self.max_result_len)
        if global_mem > 0:
            # Keep the profiling workspace to at most 25% of reported VRAM.
            requested_max = min(requested_max, max(1, int(global_mem * 0.25) // bytes_per_item))
        if max_alloc > 0:
            # The transposed result buffer is the largest individual allocation.
            requested_max = min(requested_max, max(1, max_alloc // self.max_result_len))
        # Keep the original 1,000-word Aether workload as the explicit
        # reference tier, then scale up when its device event is too short.
        tiers = [1_000, 25_000, 100_000, 500_000, 1_000_000]
        sizes = sorted({min(value, requested_max) for value in tiers if min(value, requested_max) > 0})
        if not sizes:
            sizes = [requested_max]
        return sizes

    def _measure_operator_workload(
        self,
        command: bytes,
        word_length: int,
        num_words: int,
        *,
        warmup_count: int,
        initial_samples: int,
        max_samples: int,
        adaptive: bool,
    ) -> Dict[str, Any]:
        """Measure command and no-op in alternating paired OpenCL event samples."""
        words_buf = result_buf = baseline_rules_buf = command_rules_buf = None
        events = []
        try:
            word_data = np.zeros((num_words, self.max_word_len), dtype=np.uint8)
            # Identical deterministic contents isolate the effect of word
            # length and operator behavior while avoiding Python string lists.
            pattern = np.asarray(
                [65 + ((index * 7 + word_length * 3) % 26) for index in range(word_length)],
                dtype=np.uint8,
            )
            word_data[:, :word_length] = pattern
            words_buf = cl.Buffer(
                self.context,
                cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=word_data,
            )
            baseline_rules_buf, _ = self.prepare_rule_buffers([b':'])
            command_rules_buf, _ = self.prepare_rule_buffers([command])
            result_buf = cl.Buffer(
                self.context, cl.mem_flags.WRITE_ONLY,
                int(num_words * self.max_result_len),
            )
            global_size = (int(num_words),)

            def enqueue_once(rule_buffer):
                self.kernel.set_args(
                    words_buf, rule_buffer, result_buf,
                    np.uint32(num_words), np.uint32(1),
                    np.uint32(self.max_word_len), np.uint32(self.max_rule_len),
                    np.uint32(self.max_result_len),
                )
                event = cl.enqueue_nd_range_kernel(self.queue, self.kernel, global_size, None)
                events.append(event)
                return event

            def run_pairs(pair_count, start_index):
                baseline_events = []
                operator_events = []
                for sample_index in range(pair_count):
                    # Alternate launch order to reduce systematic clock/queue bias.
                    if (start_index + sample_index) % 2 == 0:
                        baseline_events.append(enqueue_once(baseline_rules_buf))
                        operator_events.append(enqueue_once(command_rules_buf))
                    else:
                        operator_events.append(enqueue_once(command_rules_buf))
                        baseline_events.append(enqueue_once(baseline_rules_buf))
                # The command queue is in-order. Waiting for the last event
                # completes the full paired batch, avoids a host/GPU idle gap
                # after every tiny kernel, and leaves each event's own START/END
                # timestamps available for device-side timing.
                if baseline_events or operator_events:
                    (operator_events or baseline_events)[-1].wait()
                baseline_values = [float(self._event_kernel_time_ns(event)) for event in baseline_events]
                operator_values = [float(self._event_kernel_time_ns(event)) for event in operator_events]
                return baseline_values, operator_values

            warmup_baseline, warmup_operator = run_pairs(warmup_count // 2, 0)
            baseline_samples, operator_samples = run_pairs(initial_samples, len(warmup_baseline))
            paired_deltas = [op - base for base, op in zip(baseline_samples, operator_samples)]
            timer_resolution = int(
                getattr(getattr(self, 'device', None), 'profiling_timer_resolution', 0) or 0
            )
            threshold_ns = max(1, timer_resolution * 10)

            while adaptive and len(paired_deltas) < max_samples:
                delta_summary = self._operator_sample_summary(paired_deltas)
                mean_delta = float(delta_summary['mean_ns'])
                ci_low = float(delta_summary['ci95_low_ns'])
                ci_high = float(delta_summary['ci95_high_ns'])
                ci_crosses_zero = ci_low <= 0.0 <= ci_high
                below_timer_resolution = abs(mean_delta) <= threshold_ns
                cv_value = delta_summary.get('cv_percent')
                relative_ci_value = delta_summary.get('ci95_relative_half_width_percent')
                cv_percent = float(cv_value) if cv_value is not None else float('inf')
                relative_ci = float(relative_ci_value) if relative_ci_value is not None else float('inf')
                statistically_resolved = not ci_crosses_zero and not below_timer_resolution
                precision_sufficient = cv_percent <= 10.0 and relative_ci <= 25.0
                if below_timer_resolution and not ci_crosses_zero:
                    # Sampling cannot increase the device timer's physical
                    # resolution; retain this separately from significance.
                    break
                if statistically_resolved and precision_sufficient:
                    break
                batch = min(100, max_samples - len(paired_deltas))
                extra_baseline, extra_operator = run_pairs(batch, len(paired_deltas))
                baseline_samples.extend(extra_baseline)
                operator_samples.extend(extra_operator)
                paired_deltas.extend(op - base for base, op in zip(extra_baseline, extra_operator))

            baseline_summary = self._operator_sample_summary(baseline_samples)
            operator_summary = self._operator_sample_summary(operator_samples)
            delta_summary = self._operator_sample_summary(paired_deltas)
            ci_low = float(delta_summary.get('ci95_low_ns', 0.0))
            ci_high = float(delta_summary.get('ci95_high_ns', 0.0))
            mean_delta = float(delta_summary.get('mean_ns', 0.0))
            ci_crosses_zero = ci_low <= 0.0 <= ci_high
            relative_ci_value = delta_summary.get('ci95_relative_half_width_percent')
            cv_value = delta_summary.get('cv_percent')
            relative_ci = float(relative_ci_value) if relative_ci_value is not None else float('inf')
            cv_percent = float(cv_value) if cv_value is not None else float('inf')
            if ci_crosses_zero:
                status = 'not_significant'
                status_reason = '95% confidence interval overlaps zero after paired sampling.'
            elif abs(mean_delta) <= threshold_ns:
                status = 'below_timer_resolution'
                status_reason = (
                    f'Absolute delta is within the practical timer threshold ({threshold_ns} ns).'
                )
            elif cv_percent > 10.0 or relative_ci > 25.0:
                status = 'uncertain'
                status_reason = (
                    f'Paired delta variation remains high (CV {cv_percent:.1f}%, '
                    f'relative 95% CI half-width {relative_ci:.1f}%).'
                )
            elif ci_high < 0.0:
                status = 'negative_delta'
                status_reason = (
                    'The operator event was consistently faster than the paired no-op (95% CI below zero). '
                    'This is a signed timing/baseline observation, not negative execution time or negative work; '
                    'do not interpret it as a negative operator cost.'
                )
            else:
                status = 'measurable'
                status_reason = '95% confidence interval is above zero and precision targets are met.'

            return {
                'success': True,
                'work_items': int(num_words),
                'word_length_bytes': int(word_length),
                'warmup_launches': int(warmup_count),
                'sample_count': len(paired_deltas),
                'timer_resolution_ns': timer_resolution,
                'noise_threshold_ns': threshold_ns,
                'baseline': baseline_summary,
                'operator': operator_summary,
                'paired_delta': delta_summary,
                'measurement_status': status,
                'measurement_status_reason': status_reason,
                'maximum_samples_reached': len(paired_deltas) >= max_samples,
                'requested_minimum_samples': int(initial_samples),
                'configured_maximum_samples': int(max_samples),
            }
        finally:
            for event in events:
                if hasattr(event, 'release'):
                    event.release()
            for buffer in (words_buf, baseline_rules_buf, command_rules_buf, result_buf):
                if buffer is not None and hasattr(buffer, 'release'):
                    buffer.release()

    def _benchmark_operator_signature(self, command: bytes, word_length: int) -> Dict[str, Any]:
        output_length = self._operator_output_length(command, word_length)
        if output_length + 1 >= self.max_result_len or output_length > 512:
            return {
                'success': False,
                'measurement_status': 'skipped_output_limit',
                'word_length_bytes': int(word_length),
                'estimated_output_bytes_per_item': int(output_length),
                'reason': 'Estimated output does not fit the Aether result buffer.',
            }

        sizes = self._operator_workload_sizes()
        target_ns = float(getattr(self, 'operator_target_kernel_us', 200.0)) * 1_000.0
        warmup_count = max(10, min(1000, int(getattr(self, 'operator_warmup_launches', 50))))
        min_samples = max(100, int(getattr(self, 'operator_min_samples', 100)))
        max_samples = max(min_samples, int(getattr(self, 'operator_max_samples', 1000)))

        # Calibration is deliberately more than a single tiny launch.  It
        # finds the smallest tier likely to meet the requested device-event
        # duration; the fully sampled measurement below verifies that choice.
        calibration_attempts = []
        successful_tiers = []
        chosen_size = sizes[0]
        calibration_ns = None
        selection_reason = 'largest_available_tier_before_calibration'
        for candidate_size in sizes:
            try:
                probe = self._measure_operator_workload(
                    command, word_length, candidate_size,
                    warmup_count=10, initial_samples=8, max_samples=8, adaptive=False,
                )
                candidate_raw_ns = float(probe['operator']['median_ns'])
                successful_tiers.append(candidate_size)
                calibration_attempts.append({
                    'work_items': int(candidate_size),
                    'operator_median_ns': candidate_raw_ns,
                    'status': 'ok',
                })
                chosen_size = candidate_size
                calibration_ns = candidate_raw_ns
                if candidate_raw_ns >= target_ns:
                    selection_reason = 'smallest_tier_meeting_target_during_calibration'
                    break
            except Exception as exc:
                calibration_attempts.append({
                    'work_items': int(candidate_size),
                    'status': 'allocation_or_execution_error',
                    'reason': str(exc),
                })
                continue

        if not successful_tiers:
            return {
                'success': False,
                'measurement_status': 'allocation_or_execution_error',
                'word_length_bytes': int(word_length),
                'reason': 'No profiling workload tier could be allocated and executed.',
                'calibration_attempts': calibration_attempts,
            }

        if selection_reason != 'smallest_tier_meeting_target_during_calibration':
            selection_reason = (
                'largest_successful_tier_below_target'
                if successful_tiers[-1] == sizes[-1]
                else 'largest_successful_tier_after_higher_tier_failures'
            )

        measured = None
        measured_size = chosen_size
        measured_attempts = []
        # Re-check the calibration decision with the full sample budget.  If
        # the 8-pair probe was optimistic/noisy, advance to the next tier and
        # re-measure instead of silently publishing an under-sized workload.
        candidate_sizes = [size for size in sizes if size >= chosen_size]
        for candidate_size in candidate_sizes:
            try:
                candidate_measurement = self._measure_operator_workload(
                    command, word_length, candidate_size,
                    warmup_count=warmup_count,
                    initial_samples=min_samples,
                    max_samples=max_samples,
                    adaptive=True,
                )
            except Exception as exc:
                measured_attempts.append({
                    'work_items': int(candidate_size),
                    'status': 'allocation_or_execution_error',
                    'reason': str(exc),
                })
                continue
            candidate_raw_ns = float(candidate_measurement['operator']['median_ns'])
            measured_attempts.append({
                'work_items': int(candidate_size),
                'operator_median_ns': candidate_raw_ns,
                'status': 'target_met' if candidate_raw_ns >= target_ns else 'below_target',
            })
            measured = candidate_measurement
            measured_size = candidate_size
            if candidate_raw_ns >= target_ns:
                break

        if measured is None:
            return {
                'success': False,
                'measurement_status': 'allocation_or_execution_error',
                'word_length_bytes': int(word_length),
                'reason': 'Selected profiling tiers failed during fully sampled measurement.',
                'calibration_attempts': calibration_attempts,
                'measurement_attempts': measured_attempts,
            }

        raw_latency_ns = float(measured['operator']['median_ns'])
        mean_delta_ns = float(measured['paired_delta']['mean_ns'])
        estimated_payload_bytes = int(word_length + output_length)
        throughput_gbps = (
            (measured_size * estimated_payload_bytes) / raw_latency_ns
            if raw_latency_ns > 0 else 0.0
        )
        if raw_latency_ns >= target_ns:
            workload_selection_reason = (
                'target_duration_verified_at_selected_tier'
                if measured_size == chosen_size
                else 'advanced_to_larger_tier_after_full_sample_missed_target'
            )
        elif any(item.get('status') == 'allocation_or_execution_error' for item in measured_attempts):
            workload_selection_reason = 'largest_allocatable_tier_below_target'
        else:
            workload_selection_reason = 'maximum_configured_tier_below_target'

        measured.update({
            'success': True,
            'command': command.decode('utf-8', errors='surrogateescape'),
            'selected_workload_tier': int(measured_size),
            'candidate_workload_tiers': sizes,
            'calibration_operator_median_ns': calibration_ns,
            'calibration_attempts': calibration_attempts,
            'measurement_attempts': measured_attempts,
            'calibration_selection_reason': selection_reason,
            'workload_selection_reason': workload_selection_reason,
            'target_kernel_duration_ns': int(target_ns),
            'target_duration_met': bool(raw_latency_ns >= target_ns),
            'estimated_output_bytes_per_item': int(output_length),
            'estimated_payload_bytes_per_item': estimated_payload_bytes,
            'delta_ns_per_word': mean_delta_ns / measured_size,
            'delta_ns_per_input_byte': mean_delta_ns / (measured_size * word_length),
            'estimated_payload_gbps': float(throughput_gbps),
            'throughput_is_estimate': True,
        })
        return measured

    def benchmark_individual_operators(self, rules: List[bytes], test_runs: int = 3) -> Dict[str, Dict[str, Any]]:
        """Profile isolated operators with a fixed 1k reference and adaptive workloads.

        Every operator/input-length cell keeps a statistically sampled 1,000-word
        reference measurement for apples-to-apples heatmap comparisons. A second,
        independent measurement adapts its workload to the requested device-event
        duration; its signed delta is normalized to ns/word and ns/input-byte.
        """
        signatures = {}
        for raw_rule in rules:
            try:
                rule_text = raw_rule.decode('utf-8', errors='surrogateescape')
                status, _reason, _count, parsed = _parse_rule(rule_text)
                if status != 'valid':
                    continue
                for operator, args in parsed:
                    signatures.setdefault(operator, set()).add(operator + args)
            except (UnicodeDecodeError, TypeError, ValueError):
                continue
        if not signatures:
            return {}

        max_variants_per_operator = 16
        sampled_commands = {}
        for operator, command_set in signatures.items():
            ordered = sorted(command_set)
            if len(ordered) > max_variants_per_operator:
                indices = np.linspace(0, len(ordered) - 1, max_variants_per_operator, dtype=int)
                ordered = [ordered[index] for index in indices]
            sampled_commands[operator] = ordered

        word_lengths = [8, 16, 32, 64]
        results = {}
        total_variants = sum(len(commands) for commands in sampled_commands.values())
        completed = 0
        workload_tiers = self._operator_workload_sizes()
        min_samples = max(100, int(getattr(self, 'operator_min_samples', 100)))
        max_samples = max(min_samples, int(getattr(self, 'operator_max_samples', 1000)))
        warmup_count = max(10, min(1000, int(getattr(self, 'operator_warmup_launches', 50))))
        reference_words = 1_000
        timer_resolution = int(
            getattr(getattr(self, 'device', None), 'profiling_timer_resolution', 0) or 0
        )
        self.operator_profile_config = {
            'word_lengths_bytes': word_lengths,
            'reference_workload_words': reference_words,
            'reference_workload_is_fixed': True,
            'reference_workload_samples': min_samples,
            'reference_command_selection': 'middle sorted sampled argument variant for each operator family',
            'workload_tiers': workload_tiers,
            'target_kernel_duration_us': float(getattr(self, 'operator_target_kernel_us', 200.0)),
            'minimum_paired_samples': min_samples,
            'maximum_paired_samples': max_samples,
            'warmup_launches_per_rule': warmup_count,
            'measurement_order': 'alternating_paired_noop_and_operator_launches',
            'normalization': {
                'delta_ns_per_word': 'paired signed delta divided by selected work-items',
                'delta_ns_per_input_byte': 'paired signed delta divided by selected work-items × input word length',
            },
            'profiling_timer_resolution_ns': timer_resolution,
            'practical_timer_threshold_ns': max(1, timer_resolution * 10),
            'memory_budget_fraction': 0.25,
            'variant_cap_per_operator': max_variants_per_operator,
        }

        for operator in sorted(sampled_commands):
            commands = sampled_commands[operator]
            per_length_variants = {str(length): [] for length in word_lengths}
            errors = []
            reference_by_length = {}
            # Use a representative argument variant for this operator family.
            # This fixed-size reference is intentionally never scaled with VRAM.
            reference_command = commands[len(commands) // 2].encode('utf-8', errors='surrogateescape')
            reference_output_length_by_length = {}
            print(
                f"{Colors.CYAN}  Operator {operator!r}: fixed reference at "
                f"{reference_words:,} words, then adaptive profiling across {word_lengths} B{Colors.END}"
            )
            for word_length in word_lengths:
                output_length = self._operator_output_length(reference_command, word_length)
                reference_output_length_by_length[str(word_length)] = int(output_length)
                if reference_words not in workload_tiers:
                    reference_by_length[str(word_length)] = {
                        'success': False,
                        'measurement_status': 'reference_unavailable',
                        'reason': 'The device memory cap does not permit the fixed 1,000-word reference tier.',
                    }
                    continue
                result_capacity = int(getattr(self, 'max_result_len', 512))
                if output_length + 1 >= result_capacity or output_length > 512:
                    reference_by_length[str(word_length)] = {
                        'success': False,
                        'measurement_status': 'skipped_output_limit',
                        'reason': 'Representative operator output does not fit the Aether result buffer.',
                    }
                    continue
                try:
                    reference_measurement = self._measure_operator_workload(
                        reference_command, word_length, reference_words,
                        warmup_count=warmup_count,
                        initial_samples=min_samples,
                        max_samples=max_samples,
                        adaptive=True,
                    )
                    reference_by_length[str(word_length)] = reference_measurement
                    if reference_measurement.get('success'):
                        print(
                            f"{Colors.CYAN}    fixed 1k / {word_length:>2} B: "
                            f"{self._format_operator_duration_ns(reference_measurement['operator']['median_ns'])} raw, "
                            f"{self._format_operator_duration_ns(reference_measurement['paired_delta']['mean_ns'])} Δ, "
                            f"{reference_measurement.get('sample_count', 0)} samples, "
                            f"{reference_measurement.get('measurement_status', 'unknown')}{Colors.END}"
                        )
                except Exception as exc:
                    reference_by_length[str(word_length)] = {
                        'success': False,
                        'measurement_status': 'reference_error',
                        'reason': str(exc),
                    }

            for command in commands:
                completed += 1
                command_bytes = command.encode('utf-8', errors='surrogateescape')
                print(
                    f"{Colors.CYAN}  Operator {operator!r}: profiling variant "
                    f"{completed}/{total_variants} ({command!r}) across word lengths {word_lengths}{Colors.END}"
                )
                for word_length in word_lengths:
                    try:
                        measurement = self._benchmark_operator_signature(command_bytes, word_length)
                    except Exception as exc:
                        measurement = {
                            'success': False,
                            'measurement_status': 'benchmark_error',
                            'word_length_bytes': word_length,
                            'reason': str(exc),
                        }
                    if measurement.get('success'):
                        per_length_variants[str(word_length)].append(measurement)
                        print(
                            f"{Colors.CYAN}    {word_length:>2} B: "
                            f"adaptive {measurement.get('selected_workload_tier', 0):,} words, "
                            f"{self._format_operator_duration_ns(measurement['operator']['median_ns'])} raw, "
                            f"{self._format_operator_duration_ns(measurement['paired_delta']['mean_ns'])} Δ, "
                            f"{measurement.get('delta_ns_per_word', 0.0):+.4f} ns/word, "
                            f"{measurement.get('delta_ns_per_input_byte', 0.0):+.5f} ns/input-byte, "
                            f"{measurement.get('sample_count', 0)} samples, "
                            f"{measurement.get('measurement_status', 'unknown')}, "
                            f"{measurement.get('workload_selection_reason', 'selection unknown')}{Colors.END}"
                        )
                    else:
                        errors.append({
                            'command': command,
                            'word_length_bytes': word_length,
                            'reason': measurement.get('reason', 'measurement skipped'),
                            'status': measurement.get('measurement_status'),
                        })

            by_word_length = {}
            for word_length in word_lengths:
                variants = per_length_variants[str(word_length)]
                reference_measurement = reference_by_length.get(str(word_length), {})
                if not variants and not reference_measurement.get('success'):
                    by_word_length[str(word_length)] = {
                        'measurement_status': 'not_measured',
                        'adaptive_measurement_status': 'not_measured',
                        'fixed_reference_workload_words': reference_words,
                        'measurement_count': 0,
                        'reference_measurement': reference_measurement,
                    }
                    continue

                adaptive_raw_values = [float(item['operator']['median_ns']) for item in variants]
                adaptive_delta_values = [float(item['paired_delta']['mean_ns']) for item in variants]
                adaptive_delta_per_word = [float(item['delta_ns_per_word']) for item in variants]
                adaptive_delta_per_byte = [float(item['delta_ns_per_input_byte']) for item in variants]
                adaptive_throughput = [float(item['estimated_payload_gbps']) for item in variants]
                adaptive_workloads = [
                    int(item.get('selected_workload_tier', item.get('work_items', 1)))
                    for item in variants
                ]
                adaptive_statuses = [item['measurement_status'] for item in variants]

                if reference_measurement.get('success'):
                    reference_raw = float(reference_measurement['operator']['median_ns'])
                    reference_baseline = float(reference_measurement['baseline']['median_ns'])
                    reference_delta = float(reference_measurement['paired_delta']['mean_ns'])
                    reference_ci_low = float(reference_measurement['paired_delta']['ci95_low_ns'])
                    reference_ci_high = float(reference_measurement['paired_delta']['ci95_high_ns'])
                    reference_status = reference_measurement['measurement_status']
                    reference_sample_count = int(reference_measurement.get('sample_count', 0))
                    reference_delta_median = float(reference_measurement['paired_delta']['median_ns'])
                else:
                    # If 1k cannot be allocated, retain adaptive values but make
                    # the loss of the fixed reference explicit in the report.
                    reference_raw = None
                    reference_baseline = None
                    reference_delta = None
                    reference_ci_low = None
                    reference_ci_high = None
                    reference_status = reference_measurement.get('measurement_status', 'reference_unavailable')
                    reference_sample_count = 0
                    reference_delta_median = None

                significant_signs = {
                    status for status in adaptive_statuses
                    if status in {'measurable', 'negative_delta'}
                }
                if adaptive_statuses and len(set(adaptive_statuses)) == 1:
                    adaptive_status = adaptive_statuses[0]
                elif len(significant_signs) > 1:
                    adaptive_status = 'mixed_sign'
                elif 'uncertain' in adaptive_statuses:
                    adaptive_status = 'uncertain'
                elif 'not_significant' in adaptive_statuses:
                    adaptive_status = 'not_significant'
                elif 'below_timer_resolution' in adaptive_statuses:
                    adaptive_status = 'below_timer_resolution'
                elif significant_signs == {'negative_delta'}:
                    adaptive_status = 'negative_delta'
                elif significant_signs == {'measurable'}:
                    adaptive_status = 'measurable'
                elif adaptive_statuses:
                    adaptive_status = 'not_significant'
                else:
                    adaptive_status = 'not_measured'

                variant_measurements = variants
                by_word_length[str(word_length)] = {
                    # Comparable heatmap columns always use the exact 1k-word reference.
                    'median_raw_kernel_ns': reference_raw,
                    'mean_raw_kernel_ns': reference_raw,
                    'mean_baseline_kernel_ns': reference_baseline,
                    'mean_delta_ns': reference_delta,
                    'median_delta_ns': reference_delta_median,
                    'delta_ci95_low_ns': reference_ci_low,
                    'delta_ci95_high_ns': reference_ci_high,
                    'measurement_status': reference_status,
                    'fixed_reference_workload_words': reference_words,
                    'reference_sample_count': reference_sample_count,
                    'reference_measurement': reference_measurement,
                    # Workload-adaptive metrics are kept separate and normalized.
                    'adaptive_median_raw_kernel_ns': float(np.median(adaptive_raw_values)) if adaptive_raw_values else None,
                    'adaptive_mean_delta_ns': float(np.mean(adaptive_delta_values)) if adaptive_delta_values else None,
                    'mean_delta_ns_per_word': float(np.mean(adaptive_delta_per_word)) if adaptive_delta_per_word else None,
                    'median_delta_ns_per_word': float(np.median(adaptive_delta_per_word)) if adaptive_delta_per_word else None,
                    'mean_delta_ns_per_input_byte': float(np.mean(adaptive_delta_per_byte)) if adaptive_delta_per_byte else None,
                    'median_delta_ns_per_input_byte': float(np.median(adaptive_delta_per_byte)) if adaptive_delta_per_byte else None,
                    'estimated_payload_gbps': float(np.mean(adaptive_throughput)) if adaptive_throughput else None,
                    'estimated_payload_bytes_per_item': float(np.mean([item['estimated_payload_bytes_per_item'] for item in variants])) if variants else None,
                    'work_items': int(round(float(np.median(adaptive_workloads)))) if adaptive_workloads else None,
                    'work_items_min': int(min(adaptive_workloads)) if adaptive_workloads else None,
                    'work_items_max': int(max(adaptive_workloads)) if adaptive_workloads else None,
                    'adaptive_workload_tiers_used': sorted(set(adaptive_workloads)),
                    'sample_count': int(sum(item['sample_count'] for item in variants)) if variants else reference_sample_count,
                    'measurement_count': len(variants),
                    'adaptive_measurement_status': adaptive_status,
                    'adaptive_status_counts': {status: adaptive_statuses.count(status) for status in sorted(set(adaptive_statuses))},
                    'variant_measurements': variant_measurements,
                    'noise_threshold_ns': max(1, timer_resolution * 10),
                    'reference_command': reference_command.decode('utf-8', errors='surrogateescape'),
                    'reference_estimated_output_bytes_per_item': reference_output_length_by_length[str(word_length)],
                }

            reference = by_word_length['16']
            results[operator] = {
                'by_word_length': by_word_length,
                'sampled_commands': list(sampled_commands[operator]),
                'variant_count': len(signatures[operator]),
                'sampled_variant_count': len(commands),
                'errors': errors,
                'gpu_kernel_time_us': (
                    float(reference['mean_delta_ns']) / 1_000.0
                    if reference.get('mean_delta_ns') is not None else None
                ),
                'incremental_cost_us': (
                    float(reference['mean_delta_ns']) / 1_000.0
                    if reference.get('mean_delta_ns') is not None else None
                ),
                'raw_single_operator_kernel_us': (
                    float(reference['median_raw_kernel_ns']) / 1_000.0
                    if reference.get('median_raw_kernel_ns') is not None else None
                ),
                'baseline_noop_kernel_us': (
                    float(reference['mean_baseline_kernel_ns']) / 1_000.0
                    if reference.get('mean_baseline_kernel_ns') is not None else None
                ),
                'raw_minus_baseline_us': (
                    float(reference['mean_delta_ns']) / 1_000.0
                    if reference.get('mean_delta_ns') is not None else None
                ),
                'baseline_adjustment_applied': bool(reference.get('reference_sample_count')),
                'measurement': 'fixed-1k paired signed delta for comparable heatmaps; adaptive measurements normalized by word/byte',
                'raw_measurement': 'median OpenCL event START..END, nanoseconds',
                'reference_word_length_bytes': 16,
                'reference_workload_words': reference_words,
            }

        return results

    def test_rule_file_performance(self, rule_file_path: str, test_runs: int = 3, max_test_rules: int = 1000, output_basename: str = None, profile_operators: bool = False) -> List[Tuple[str, Dict[str, Any]]]:
        print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*60}{Colors.END}")
        print(f"{Colors.BOLD}{Colors.CYAN}Testing rule file: {rule_file_path}{Colors.END}")
        print(f"{Colors.BOLD}{Colors.CYAN}{'='*60}{Colors.END}")
        rules = self.read_rules_from_file(rule_file_path)
        base_name = output_basename or os.path.splitext(os.path.basename(rule_file_path))[0]
        if self.output_dir and self.last_validation_report:
            try:
                for path in write_validation_artifacts(self.last_validation_report, self.output_dir, base_name):
                    print(f"{Colors.CYAN}Validation artifact saved: {path}{Colors.END}")
            except Exception as exc:
                print(f"{Colors.YELLOW}Could not save validation artifacts: {exc}{Colors.END}")
        if not rules:
            print(f"{Colors.RED}No Aether-benchmarkable Hashcat rules found in {rule_file_path}{Colors.END}")
            return []
        operator_performance = {}
        if profile_operators:
            print(f"{Colors.CYAN}Optional isolated operator profiling enabled; profiling individual commands...{Colors.END}")
            operator_performance = self.benchmark_individual_operators(rules, test_runs=test_runs)
        else:
            print(f"{Colors.CYAN}Optional isolated operator profiling skipped.{Colors.END}")
        if self.output_dir and operator_performance:
            operator_report_path = os.path.join(self.output_dir, f"{base_name}_operator_costs.json")
            with open(operator_report_path, 'w', encoding='utf-8') as operator_report:
                first_operator = next(iter(operator_performance.values()))
                json.dump({
                    'schema_version': 3,
                    'measurement': 'fixed-1k reference plus adaptive isolated one-command operator profiling across input word lengths',
                    'time_unit': 'nanoseconds',
                    'display_time_unit': 'automatic (ns, µs, ms)',
                    'reference_word_length_bytes': 16,
                    'reference_workload_words': 1_000,
                    'profiling_config': getattr(self, 'operator_profile_config', {}),
                    'baseline_role': 'fixed 1,000-word reference for comparable heatmap latency/delta, plus paired empty-rule (:) event at each adaptive workload; device-side only, not host/API enqueue overhead',
                    'baseline_adjustment': 'signed mean(operator OpenCL event START..END - paired no-op event START..END); negative values are retained for diagnosis, but are never interpreted as negative execution time or negative work',
                    'delta_interpretation': 'Δ = operator event time − paired no-op event time. Positive Δ indicates additional measured device time. Negative Δ means the operator event measured faster than its paired no-op; this is a signed baseline/timing observation, not a negative physical cost. Check status and 95% CI before ranking.',
                    'measurement_confidence': '95% normal-approximation confidence interval over paired event deltas. Statuses: measurable (CI entirely above zero and precision targets met), negative_delta (CI entirely below zero and precision targets met; diagnostic only), mixed_sign (significant positive and negative variants), not_significant (CI overlaps zero), below_timer_resolution (effect within practical timer threshold), uncertain (variation/CI width remains high).',
                    'heatmaps': {
                        'classic_2_9_2': f'{base_name}_heatmap.png',
                        'latency': f'{base_name}_operator_latency_heatmap.png',
                        'incremental_cost': f'{base_name}_operator_incremental_heatmap.png',
                        'normalized_cost': f'{base_name}_operator_normalized_heatmap.png',
                        'estimated_payload_throughput': f'{base_name}_operator_throughput_heatmap.png',
                    },
                    'normalization_note': 'Adaptive signed delta is additionally normalized to ns/word and ns/input-byte. Fixed 1,000-word reference metrics remain available for direct cross-length comparisons.',
                    'throughput_note': 'Estimated logical input+output payload rate; content-dependent filters may emit less. This is not a device DRAM bandwidth counter.',
                    'operators': operator_performance,
                }, operator_report, indent=2, ensure_ascii=False)
            print(f"{Colors.GREEN}Individual operator GPU-kernel-time report saved: {operator_report_path}{Colors.END}")
        if len(rules) > max_test_rules:
            print(f"{Colors.YELLOW}Limiting to first {max_test_rules} benchmarkable rules (out of {len(rules)}){Colors.END}")
            rules = rules[:max_test_rules]
            self.active_rule_line_numbers = self.active_rule_line_numbers[:max_test_rules]
        rule_performance = []
        total_rules = len(rules)
        successful_tests = 0
        for i, rule in enumerate(rules):
            rule_str = rule.decode('utf-8', errors='surrogateescape')
            source_line_number = self.active_rule_line_numbers[i] if i < len(self.active_rule_line_numbers) else None
            print(f"{Colors.WHITE}  Testing rule {i+1}/{total_rules} (source line {source_line_number}): {Colors.YELLOW}{rule_str}{Colors.END}")
            performance_data = self.test_single_rule_performance(rule, test_runs)
            performance_data['source_line_number'] = source_line_number
            if performance_data['success']:
                successful_tests += 1
                rule_performance.append((rule_str, performance_data))
                time_color = Colors.GREEN if performance_data['execution_time'] < 0.001 else Colors.YELLOW if performance_data['execution_time'] < 0.01 else Colors.RED
                cv_color = Colors.GREEN if performance_data['metrics']['cv_percent'] < 10 else Colors.YELLOW if performance_data['metrics']['cv_percent'] < 20 else Colors.RED
                print(f"    {Colors.CYAN}GPU kernel:{Colors.END} {time_color}{performance_data['gpu_kernel_time_seconds'] * 1e6:.3f} µs{Colors.END} "
                      f"{Colors.CYAN}End-to-end:{Colors.END} {performance_data['end_to_end_time_seconds'] * 1e6:.3f} µs "
                      f"{Colors.CYAN}GPU ops/sec:{Colors.END} {Colors.MAGENTA}{performance_data['gpu_operations_per_sec']:,.0f}{Colors.END} "
                      f"{Colors.CYAN}CV:{Colors.END} {cv_color}{performance_data['metrics']['cv_percent']:.1f}%{Colors.END} "
                      f"{Colors.CYAN}Independent groups:{Colors.END} {performance_data['test_runs']}")
            else:
                print(f"    {Colors.RED}FAILED: {performance_data.get('error', 'Unknown error')}{Colors.END}")
            print(f"{Colors.CYAN}  Rule benchmark progress: {i + 1}/{total_rules} rules completed{Colors.END}")
        rule_performance.sort(key=lambda x: x[1]['execution_time'])
        success_color = Colors.GREEN if successful_tests == total_rules else Colors.YELLOW if successful_tests > total_rules * 0.8 else Colors.RED
        print(f"\n{success_color}Completed: {successful_tests}/{total_rules} rules successful{Colors.END}")
        if self.visualizer and rule_performance:
            base_name = output_basename or os.path.splitext(os.path.basename(rule_file_path))[0]
            self.visualizer.generate_dashboard({
                'rule_performance': rule_performance,
                'test_runs': test_runs,
                'timestamp': datetime.now().isoformat(),
                'word_corpus_mode': self.word_corpus_mode,
                'test_words_count': len(self.test_words),
                'validation_summary': (self.last_validation_report or {}).get('summary', {}),
                'operator_performance': operator_performance,
            }, base_name)
        return rule_performance
    
    def read_rules_from_file(self, file_path: str) -> List[bytes]:
        """Validate a Hashcat rule file before passing safe entries to OpenCL.

        The source-line mapping is retained so performance artifacts can point
        back to the exact original line. Invalid, CLI-only and currently
        unsupported commands are reported separately and never benchmarked.
        """
        try:
            self.last_validation_report = validate_rule_file(file_path)
            summary = self.last_validation_report["summary"]
            benchmark_rules = self.last_validation_report["benchmark_rules"]
            self.active_rule_line_numbers = [int(item["line_number"]) for item in benchmark_rules]
            rules = [str(item["rule"]).encode("utf-8", errors="surrogateescape") for item in benchmark_rules]
            print(
                f"{Colors.GREEN}Aether validation: {summary['benchmarkable_rules']:,} benchmarkable; "
                f"{summary['invalid_rules']:,} invalid; {summary['cli_only_rules']:,} CLI-only; "
                f"{summary['unsupported_rules']:,} valid for Hashcat but unsupported by this Aether kernel; "
                f"{summary['comment_lines']:,} comments; {summary['blank_lines']:,} blank lines.{Colors.END}"
            )
            return rules
        except Exception as exc:
            self.last_validation_report = None
            self.active_rule_line_numbers = []
            print(f"{Colors.RED}Error validating rule file {file_path}: {exc}{Colors.END}")
            return []

    def save_sorted_rules(self, rule_performance: List[Tuple[str, Dict[str, Any]]], output_file: str):
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"# Rules sorted by performance (fastest first)\n")
                f.write(f"# Generated by RulePerformanceTester\n")
                f.write(f"# Total rules: {len(rule_performance)}\n")
                f.write(f"# Test words per rule: {len(getattr(self, 'test_words', []))}\n")
                f.write(f"# Dictionary mode: {getattr(self, 'word_corpus_mode', 'unknown')}\n")
                f.write(f"# Word-length distribution: {getattr(self, 'word_length_distribution', {})}\n")
                f.write(f"# Workload matched across dictionary modes: yes\n")
                f.write(f"# Test date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# Primary metric: GPU kernel execution time from OpenCL event START..END timestamps\n")
                f.write(f"# End-to-end time includes host enqueue + queue completion wait (diagnostic only)\n")
                f.write(f"# Performance metadata is stored as standalone comments immediately before each rule.\n\n")
                for rule, perf_data in rule_performance:
                    source_line = perf_data.get('source_line_number')
                    if source_line is not None:
                        f.write(f"# Source line: {int(source_line)}\n")
                    f.write(
                        f"# GPU {perf_data['gpu_kernel_time_seconds']:.9f}s | "
                        f"E2E {perf_data['end_to_end_time_seconds']:.9f}s | "
                        f"{perf_data['gpu_operations_per_sec']:,.0f} GPU ops/sec | "
                        f"{perf_data['metrics']['cv_percent']:.1f}% CV\n"
                    )
                    # Hashcat rule files require comments to be standalone lines;
                    # never append diagnostic text to an executable rule command.
                    f.write(f"{rule}\n")
            print(f"{Colors.GREEN}Sorted rules saved to: {output_file}{Colors.END}")
        except Exception as e:
            print(f"{Colors.RED}Error saving sorted rules: {e}{Colors.END}")
    
    def save_performance_report(self, rule_performance: List[Tuple[str, Dict[str, Any]]], report_file: str,
                                identical_dicts: bool = False):
        try:
            report_data = {
                "metadata": {
                    "total_rules": len(rule_performance),
                    "test_date": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "test_iterations": self.iterations,
                    "test_runs_per_rule": (rule_performance[0][1].get("test_runs", 0) if rule_performance else 0),
                    "test_words_count": len(self.test_words),
                    "requested_test_words_count": int(getattr(self, "test_words_requested", len(self.test_words))),
                    "gpu_work_items_per_rule": len(self.test_words),
                    "word_corpus_mode": getattr(self, "word_corpus_mode", "identical" if identical_dicts else "diverse"),
                    "word_corpus_generator": getattr(self, "word_corpus_generator", "unknown"),
                    "word_corpus_seed_words": int(getattr(self, "test_word_seed_count", 0)),
                    "word_length_distribution": getattr(self, "word_length_distribution", {}),
                    "workload_matched_across_corpus_modes": True,
                    "word_corpus_comparison_note": "Both modes use the same word count and per-position character-class/word-length profile; only word contents and repetition differ.",
                    "max_word_len": self.max_word_len,
                    "max_rule_len": self.max_rule_len,
                    "identical_dicts_mode": identical_dicts,
                    "timing_method": "opencl_event_profiling",
                    "opencl_profiling_enabled": bool(getattr(self, "profiling_enabled", False)),
                    "opencl_command_queue_property": "PROFILING_ENABLE",
                    "primary_time_metric": "gpu_kernel_time_seconds",
                    "gpu_kernel_statistic": "median of all raw OpenCL event samples; 95% CI from hierarchical bootstrap by run and event",
                    "gpu_kernel_sample_policy": "retain all event samples; report IQR outlier count but remove none",
                    "rule_validation": (self.last_validation_report or {}).get("summary", {}),
                    "rule_validation_policy": "Hashcat 8 -r syntax plus sequential Aether OpenCL interpreter compatibility; supported command chains and h/H/S/v/B/N/A are benchmarked, unsupported commands are reported and not benchmarked.",
                    "end_to_end_time_definition": "Host enqueue loop plus queue completion wait; excludes buffer allocation and kernel argument setup.",
                    "device_name": str(getattr(getattr(self, 'device', None), 'name', 'unknown')),
                    "device_type": "GPU",
                    "profiling_timer_resolution_ns": int(getattr(getattr(self, 'device', None), 'profiling_timer_resolution', 0) or 0)
                },
                "rules": [
                    {
                        "rule": rule,
                        # Keep execution_time_seconds for compatibility; it now
                        # explicitly aliases the GPU-only OpenCL event duration.
                        "execution_time_seconds": perf_data['gpu_kernel_time_seconds'],
                        "gpu_kernel_time_seconds": perf_data['gpu_kernel_time_seconds'],
                        "end_to_end_time_seconds": perf_data['end_to_end_time_seconds'],
                        "operations_per_second": perf_data['gpu_operations_per_sec'],
                        "gpu_operations_per_second": perf_data['gpu_operations_per_sec'],
                        "end_to_end_operations_per_second": perf_data['end_to_end_operations_per_sec'],
                        "operations_per_kernel": perf_data['operations_per_kernel'],
                        "timing_method": perf_data['timing_method'],
                        "total_operations": perf_data['total_operations'],
                        "performance_rank": i + 1,
                        "source_line_number": perf_data.get("source_line_number"),
                        "statistical_metrics": perf_data['gpu_kernel_metrics'],
                        "end_to_end_statistical_metrics": perf_data['end_to_end_metrics'],
                        "raw_kernel_sample_count": perf_data.get('raw_kernel_sample_count', 0),
                        "raw_kernel_samples_ns_by_run": perf_data.get('raw_kernel_samples_ns_by_run', []),
                    }
                    for i, (rule, perf_data) in enumerate(rule_performance)
                ]
            }
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, indent=2)
            print(f"{Colors.GREEN}Performance report saved to: {report_file}{Colors.END}")
        except Exception as e:
            print(f"{Colors.RED}Error saving performance report: {e}{Colors.END}")

class RuleSetOptimizer:
    def __init__(self, max_rules: int = 1000, max_total_time: float = 60.0):
        self.max_rules = max_rules
        self.max_total_time = max_total_time
    
    def create_optimized_set(self, performance_reports: List[str], output_file: str):
        all_rules = []
        for report_file in performance_reports:
            if os.path.exists(report_file):
                try:
                    with open(report_file, 'r') as f:
                        data = json.load(f)
                        all_rules.extend(data['rules'])
                    print(f"{Colors.GREEN}Loaded performance data from {report_file}{Colors.END}")
                except Exception as e:
                    print(f"{Colors.RED}Error loading performance report {report_file}: {e}{Colors.END}")
        if not all_rules:
            print(f"{Colors.RED}No performance data found!{Colors.END}")
            return

        # Validate again at the final write boundary. Input preflight protects the
        # GPU benchmark; this check protects the optimized .rule artifact itself.
        validation = validate_rule_records(all_rules)
        all_rules = validation["valid_rules"]
        validation_summary = validation["summary"]
        validation_issues = validation["issues"]
        if validation_issues:
            print(
                f"{Colors.YELLOW}Optimized output validation rejected "
                f"{len(validation_issues):,} rule(s); details are included in the optimization report.{Colors.END}"
            )

        def gpu_time(rule):
            return rule.get('gpu_kernel_time_seconds', rule.get('execution_time_seconds', float('inf')))

        all_rules.sort(key=gpu_time)
        selected_rules = []
        total_time = 0.0
        for rule in all_rules:
            rule_gpu_time = gpu_time(rule)
            if len(selected_rules) < self.max_rules and total_time + rule_gpu_time <= self.max_total_time:
                selected_rules.append(rule)
                total_time += rule_gpu_time
        with open(output_file, 'w') as f:
            f.write("# Optimized rule set - fastest GPU-kernel-time rules\n")
            f.write(f"# Total rules: {len(selected_rules)}\n")
            f.write(
                f"# Candidate validation: {validation_summary['benchmarkable_rules']} valid; "
                f"{validation_summary['invalid_rules']} invalid; "
                f"{validation_summary['cli_only_rules']} CLI-only; "
                f"{validation_summary['unsupported_rules']} unsupported by Aether\n"
            )
            f.write(f"# Estimated cumulative GPU kernel time: {total_time:.9f}s\n")
            f.write(f"# Max rules constraint: {self.max_rules}\n")
            f.write(f"# Max cumulative GPU kernel time constraint: {self.max_total_time}s\n")
            f.write(f"# Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            for rule in selected_rules:
                f.write(f"{rule['rule']}\n")
        report_file = output_file.replace('.rule', '_optimization_report.json')
        optimization_report = {
            "optimization_parameters": {
                "max_rules": self.max_rules,
                "max_total_time": self.max_total_time,
                "actual_rules_selected": len(selected_rules),
                "actual_total_gpu_kernel_time_seconds": total_time,
                "timing_metric": "gpu_kernel_time_seconds"
            },
            "rule_validation": {
                "summary": validation_summary,
                "rejected_rules": validation_issues,
            },
            "selected_rules": selected_rules
        }
        with open(report_file, 'w') as f:
            json.dump(optimization_report, f, indent=2)
        print(f"\n{Colors.GREEN}Optimized rule set created: {output_file}{Colors.END}")
        print(
            f"{Colors.CYAN}Final validation: {validation_summary['benchmarkable_rules']:,} valid, "
            f"{len(validation_issues):,} rejected.{Colors.END}"
        )
        print(f"{Colors.CYAN}Selected {len(selected_rules)} rules with cumulative GPU kernel time {total_time:.9f}s{Colors.END}")
        print(f"{Colors.CYAN}Optimization report: {report_file}{Colors.END}")

RULE_FILE_EXTENSIONS = frozenset({'.rule', '.rules', '.hr', '.hashcat', '.txt'})


def find_rule_files(rule_paths: List[str]) -> List[str]:
    """Resolve rule files using the same extensions accepted by the web UI."""
    rule_files = []
    for path in rule_paths:
        candidate = Path(path)
        if candidate.is_file():
            if candidate.suffix.lower() in RULE_FILE_EXTENSIONS:
                rule_files.append(str(candidate))
            else:
                accepted = ', '.join(sorted(RULE_FILE_EXTENSIONS))
                print(f"{Colors.YELLOW}Warning: {path} has an unsupported extension (accepted: {accepted}); skipping{Colors.END}")
        elif candidate.is_dir():
            rule_files_found = sorted(
                file_path for file_path in candidate.rglob('*')
                if file_path.is_file() and file_path.suffix.lower() in RULE_FILE_EXTENSIONS
            )
            if rule_files_found:
                rule_files.extend(str(file_path) for file_path in rule_files_found)
                print(f"{Colors.GREEN}Found {len(rule_files_found)} rule files in {path}{Colors.END}")
            else:
                print(f"{Colors.YELLOW}Warning: No supported rule files found in directory {path}{Colors.END}")
        else:
            print(f"{Colors.YELLOW}Warning: Path not found: {path}{Colors.END}")
    return sorted(set(rule_files))


def build_rule_output_names(rule_files: List[str], labels_by_path: Dict[str, str]) -> Dict[str, str]:
    """Map input paths to clean, unique output stems without exposing storage IDs."""
    used_names = set()
    output_names = {}
    for rule_file in rule_files:
        requested_label = labels_by_path.get(os.path.abspath(rule_file), os.path.basename(rule_file))
        label_name = os.path.basename(str(requested_label or 'rules'))
        output_name = os.path.splitext(label_name)[0]
        output_name = re.sub(r'[^A-Za-z0-9._ -]+', '_', output_name).strip(' ._-')[:120] or 'rules'
        unique_name = output_name
        suffix = 2
        while unique_name.casefold() in used_names:
            tail = f'-{suffix}'
            unique_name = f'{output_name[:120 - len(tail)]}{tail}'
            suffix += 1
        used_names.add(unique_name.casefold())
        output_names[os.path.abspath(rule_file)] = unique_name
    return output_names

def main():
    print_banner()
    parser = argparse.ArgumentParser(
        description='Hashcat Rule Performance Benchmark Tool with Advanced Visualizations',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f'''
{Colors.BOLD}Examples:{Colors.END}
  {Colors.CYAN}# Basic testing with visualizations{Colors.END}
  python3 rule_benchmark.py -r best64.rule --visualize
  
  {Colors.CYAN}# Limit number of rules for quick testing{Colors.END}
  python3 rule_benchmark.py -r best64.rule --max-test-rules 100
  
  {Colors.CYAN}# Full testing with optimization{Colors.END}
  python3 rule_benchmark.py -r best64.rule --visualize --optimize --max-optimize-rules 500

  {Colors.CYAN}# Precision mode: test reject/filter rules with tiled built-in words{Colors.END}
  python3 rule_benchmark.py -r best64.rule --identical-dicts

  {Colors.CYAN}# Precision mode + increased word count for more GPU work per measurement{Colors.END}
  python3 rule_benchmark.py -r best64.rule --identical-dicts --max-words 5000 --iterations 100
        '''
    )
    parser.add_argument('--rules', '-r', nargs='+', required=True, help='Rule files (.rule, .rules, .hr, .hashcat, .txt) or directories containing them')
    parser.add_argument('--rule-labels', nargs='+', default=None, help='Optional display/output names aligned with --rules (used by the RULEOPS web UI to hide internal upload IDs)')
    parser.add_argument('--output', '-o', default='./benchmark_results', help='Output directory for results')
    parser.add_argument('--iterations', '-i', type=int, default=50, help='Measured OpenCL kernel launches per independent run (default 50)')
    parser.add_argument('--test-runs', type=int, default=3, help='Number of independent measurement groups per rule (default 3; total raw event samples = iterations × test-runs)')
    parser.add_argument('--max-words', type=int, default=1000, help='Exact number of test words/work-items per full-rule benchmark (default baseline: 1,000)')
    parser.add_argument('--profile-operators', action='store_true', help='Run optional isolated per-operator profiling and generate operator heatmaps')
    parser.add_argument('--operator-target-us', type=float, default=200.0, help='Target minimum device-side event duration for isolated operator profiling')
    parser.add_argument('--operator-min-samples', type=int, default=100, help='Minimum paired operator/no-op profiling samples per point (minimum 100)')
    parser.add_argument('--operator-max-samples', type=int, default=1000, help='Maximum paired profiling samples when confidence/variation requires more (maximum 1000)')
    parser.add_argument('--operator-warmup-launches', type=int, default=50, help='Warm-up GPU kernel launches before isolated operator timing (10–1000)')
    parser.add_argument('--operator-max-words', type=int, default=1000000, help='Maximum work-items used by adaptive isolated operator profiling')
    parser.add_argument('--max-test-rules', type=int, default=1000, help='Maximum number of rules to test')
    parser.add_argument('--optimize', action='store_true', help='Create optimized rule set after benchmarking')
    parser.add_argument('--max-optimize-rules', type=int, default=500, help='Maximum rules for optimized set')
    parser.add_argument('--max-time', type=float, default=30.0, help='Maximum cumulative GPU kernel execution time in seconds for optimized set')
    parser.add_argument('--visualize', action='store_true', help='Generate PNG dashboards and interactive HTML rule-tier reports')
    parser.add_argument('--dpi', type=int, default=300, help='DPI for output images')
    parser.add_argument('--visualization-output', default=None, help='Separate output directory for visualizations')
    parser.add_argument('--platform', type=int, default=0, help='OpenCL platform index')
    parser.add_argument('--device', type=int, default=0, help='OpenCL device index')
    # ── Matched dictionary corpus modes ─────────────────────────────────────
    parser.add_argument(
        '--identical-dicts',
        action='store_true',
        help=(
            'Repeat the fixed 16-word seed dictionary to exactly --max-words entries. '
            'Without this flag, Aether creates deterministic content variants while '
            'preserving the same word-length and character-class profile. Both modes '
            'use exactly --max-words GPU work-items per rule.'
        )
    )
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    viz_output = args.visualization_output or os.path.join(args.output, 'visualizations')
    os.makedirs(viz_output, exist_ok=True)
    plt.rcParams['figure.dpi'] = args.dpi
    
    rule_files = find_rule_files(args.rules)
    if args.rule_labels is not None and len(args.rule_labels) != len(args.rules):
        parser.error('--rule-labels must contain exactly one name for each --rules argument')
    labels_by_path = {os.path.abspath(path): label for path, label in zip(args.rules, args.rule_labels or [])}
    output_names_by_path = build_rule_output_names(rule_files, labels_by_path)
    if not rule_files:
        print(f"{Colors.RED}No rule files found in specified paths!{Colors.END}")
        return
    print(f"\n{Colors.GREEN}Found {len(rule_files)} rule files to test:{Colors.END}")
    for rf in rule_files: print(f"  {Colors.CYAN}{rf}{Colors.END}")
    
    try:
        tester = RulePerformanceTester(platform_index=args.platform, device_index=args.device)
        tester.output_dir = args.output
        tester.iterations = args.iterations
        tester.profile_operators = bool(args.profile_operators)
        tester.operator_target_kernel_us = max(1.0, args.operator_target_us)
        tester.operator_min_samples = max(100, min(1000, args.operator_min_samples))
        tester.operator_max_samples = max(tester.operator_min_samples, min(1000, args.operator_max_samples))
        tester.operator_max_words = max(1, min(1000000, args.operator_max_words))
        tester.operator_warmup_launches = max(10, min(1000, args.operator_warmup_launches))
        tester.default_export_rule_count = args.max_optimize_rules
        if args.visualize: tester.setup_visualization(viz_output)
        tester.setup_test_data(
            max_words=args.max_words,
            identical_dicts=args.identical_dicts
        )
        print(f"\n{Colors.BOLD}{Colors.CYAN}Configuration Summary:{Colors.END}")
        print(f"  {Colors.WHITE}Test iterations:{Colors.END} {Colors.YELLOW}{tester.iterations}{Colors.END}")
        print(f"  {Colors.WHITE}Independent run groups per rule:{Colors.END} {Colors.YELLOW}{args.test_runs}{Colors.END}")
        print(f"  {Colors.WHITE}Raw OpenCL event samples per rule:{Colors.END} {Colors.YELLOW}{args.iterations * args.test_runs:,}{Colors.END} ({args.iterations} iterations × {args.test_runs} groups)")
        print(f"  {Colors.WHITE}Max test rules:{Colors.END} {Colors.YELLOW}{args.max_test_rules}{Colors.END}")
        print(f"  {Colors.WHITE}Max words:{Colors.END} {Colors.YELLOW}{args.max_words}{Colors.END}")
        if tester.profile_operators:
            print(f"  {Colors.WHITE}Optional operator profiling:{Colors.END} {Colors.GREEN}ON{Colors.END} · {Colors.YELLOW}{tester.operator_min_samples}–{tester.operator_max_samples} paired samples, {tester.operator_warmup_launches} warm-up launches, target {tester.operator_target_kernel_us:g} µs, max {tester.operator_max_words:,} work-items{Colors.END}")
        else:
            print(f"  {Colors.WHITE}Optional operator profiling:{Colors.END} {Colors.YELLOW}OFF{Colors.END} (standard rule benchmark only){Colors.END}")
        print(f"  {Colors.WHITE}Test words loaded:{Colors.END} {Colors.YELLOW}{len(tester.test_words):,}{Colors.END}")
        corpus_label = "Identical (seed dictionary repeated)" if args.identical_dicts else "Diverse (length-preserving variants)"
        print(f"  {Colors.WHITE}Dictionary mode:{Colors.END} {Colors.MAGENTA}{corpus_label}{Colors.END}")
        print(f"  {Colors.WHITE}GPU work-items per rule:{Colors.END} {Colors.YELLOW}{len(tester.test_words):,}{Colors.END} (matched across modes)")
    except Exception as e:
        print(f"{Colors.RED}Failed to initialize tester: {e}{Colors.END}")
        return
    
    performance_reports = []
    for rule_file in rule_files:
        base_name = output_names_by_path.get(os.path.abspath(rule_file), os.path.splitext(os.path.basename(rule_file))[0])
        rule_performance = tester.test_rule_file_performance(
            rule_file, test_runs=args.test_runs, max_test_rules=args.max_test_rules, output_basename=base_name,
            profile_operators=args.profile_operators
        )
        if rule_performance:
            sorted_rules_file = os.path.join(args.output, f"{base_name}_sorted.rule")
            report_file = os.path.join(args.output, f"{base_name}_performance_report.json")
            tester.save_sorted_rules(rule_performance, sorted_rules_file)
            tester.save_performance_report(rule_performance, report_file,
                                           identical_dicts=args.identical_dicts)
            performance_reports.append(report_file)
            print(f"\n{Colors.BOLD}{Colors.CYAN}Performance Summary for {rule_file}:{Colors.END}")
            fastest_time = rule_performance[0][1]['execution_time']
            fastest_color = Colors.GREEN if fastest_time < 0.001 else Colors.YELLOW if fastest_time < 0.01 else Colors.RED
            print(f"  {Colors.WHITE}Fastest GPU rule:{Colors.END} {Colors.YELLOW}{rule_performance[0][0]}{Colors.END} {Colors.CYAN}({fastest_color}{fastest_time * 1e6:.3f} µs GPU kernel){Colors.END}")
            print(f"  {Colors.WHITE}Fastest end-to-end:{Colors.END} {rule_performance[0][1]['end_to_end_time_seconds'] * 1e6:.3f} µs (host + GPU wait)")
            slowest_time = rule_performance[-1][1]['execution_time']
            slowest_color = Colors.GREEN if slowest_time < 0.001 else Colors.YELLOW if slowest_time < 0.01 else Colors.RED
            print(f"  {Colors.WHITE}Slowest GPU rule:{Colors.END} {Colors.YELLOW}{rule_performance[-1][0]}{Colors.END} {Colors.CYAN}({slowest_color}{slowest_time * 1e6:.3f} µs GPU kernel){Colors.END}")
            avg_time = sum(p[1]['execution_time'] for p in rule_performance) / len(rule_performance)
            avg_color = Colors.GREEN if avg_time < 0.001 else Colors.YELLOW if avg_time < 0.01 else Colors.RED
            avg_e2e = sum(p[1]['end_to_end_time_seconds'] for p in rule_performance) / len(rule_performance)
            print(f"  {Colors.WHITE}Average GPU kernel time:{Colors.END} {avg_color}{avg_time * 1e6:.3f} µs{Colors.END}")
            print(f"  {Colors.WHITE}Average end-to-end time:{Colors.END} {avg_e2e * 1e6:.3f} µs\n")
    
    if args.optimize and performance_reports:
        print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*60}{Colors.END}")
        print(f"{Colors.BOLD}{Colors.CYAN}Creating Optimized Rule Set{Colors.END}")
        print(f"{Colors.BOLD}{Colors.CYAN}{'='*60}{Colors.END}")
        optimizer = RuleSetOptimizer(max_rules=args.max_optimize_rules, max_total_time=args.max_time)
        optimized_file = os.path.join(args.output, "optimized_rules.rule")
        optimizer.create_optimized_set(performance_reports, optimized_file)
    
    print(f"\n{Colors.BOLD}{Colors.GREEN}{'='*60}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.GREEN}Rule performance testing completed!{Colors.END}")
    print(f"{Colors.BOLD}{Colors.CYAN}All results saved to: {os.path.abspath(args.output)}{Colors.END}")
    if args.visualize:
        print(f"{Colors.BOLD}{Colors.MAGENTA}Visualizations saved to: {os.path.abspath(viz_output)}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.GREEN}{'='*60}{Colors.END}")

if __name__ == "__main__":
    main()
