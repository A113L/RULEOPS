"""
The full space of atomic GPU-compatible hashcat rules
(GPUCompatibleRulesGenerator), and the OpenCL C kernel template
(GPU_KERNEL_TEMPLATE) that implements the same rule DSL on-device: single
bloom-filter membership test, single-rule sweep, and rule-chain search
kernels. Kept as one module since the generator's rule-space directly
mirrors what the kernel below is able to execute.
"""
import string

from . import state
from .common import (
    log_info, HashcatRuleValidator, POSITION_CHARS, MAX_RULE_LEN,
    is_aggressive_truncation_rule,
)
from utilities.hashcat_rule_validation import HASHCAT_MAX_RULE_LINE_BYTES

class GPUCompatibleRulesGenerator:
    def __init__(self): self.validator = HashcatRuleValidator()
    def generate_gpu_compatible_rules(self):
        rules = set()
        digits = '0123456789'
        rules.update(['l','u','c','C','t','r','d','f','q','E','h','H','S','{','}','[',']','k','K',':'])
        for cmd in ('T','D','L','R','+','-','.',',',"'",'z','Z','y','Y'):
            for p in POSITION_CHARS: rules.add(f'{cmd}{p}')
        for p in POSITION_CHARS: rules.add(f'p{p}')
        for cmd in ('x','*','O'):
            for p1 in digits:
                for p2 in digits: rules.add(f'{cmd}{p1}{p2}')
        for i in range(33,127):
            ch = chr(i); rules.add(f'^{ch}'); rules.add(f'${ch}'); rules.add(f'@{ch}')
        for orig in string.ascii_lowercase+string.ascii_uppercase:
            for sub in string.digits+string.punctuation:
                if orig != sub: rules.add(f's{orig}{sub}')
        chars = string.ascii_letters+string.digits+'!@#$%^&*()_+-=[]{}|;:,.<>?/~'
        for p in digits:
            for ch in chars: rules.add(f'i{p}{ch}'); rules.add(f'o{p}{ch}')
        for n in range(1,10):
            for ch in ('p','y','Y','z','Z'): rules.add(f'{ch}{n}')
        for n in POSITION_CHARS:
            for code in range(33, 127):
                ch = chr(code)
                rules.add(f'v{n}{ch}')
                rules.add(f'B{n}{ch}')
        for sep in '-_.,;:|/\\+*&^%$#@!~`': rules.add(f'e{sep}')
        rules.update(('N0sX', 'N1sX', 'N0e3', 'N1e3', 'N0a@', 'N1a@', 'N0o0', 'N1eo', 'NAaX'))
        # Hashcat 8.1 A-string rules are generated exclusively by the dedicated
        # fixed-inventory Stage-S A-String family. Keep them out of Stage 0 and
        # this static global atomic seed set.
        chars2 = string.ascii_letters+string.digits+'!@#$%^&*()_+-=[]{}|;:,.<>?/~'
        for n in digits:
            for sep in chars2: rules.add(f'3{n}{sep}')
        if state.EXCLUDE_AGGRESSIVE_TRUNCATION:
            # HashcatRuleValidator.validate_rule_for_gpu() is the actual choke
            # point that drops x/O/' rules below (it checks the same flag),
            # so every stage downstream of this static atomic pool -- Stage S,
            # Stage 2/3, genetic, token_strip, CELF -- already never sees
            # them. This count is just for an accurate log line here, at the
            # earliest point in the pipeline.
            excluded = sum(1 for r in rules if is_aggressive_truncation_rule(r))
            if excluded:
                log_info(f"Excluding {excluded:,} aggressive truncation rules (x/O/') from the atomic pool")
        valid = [r for r in rules if self.validator.validate_rule_for_gpu(r) and 1 <= len(r.encode("utf-8", errors="surrogateescape")) <= HASHCAT_MAX_RULE_LINE_BYTES]
        log_info(f"Generated {len(valid):,} atomic rules")
        return valid

GPU_KERNEL_TEMPLATE = r"""
#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable

#define MAX_WORD_LEN         {MAX_WORD_LEN}
#define MAX_RULE_LEN         {MAX_RULE_LEN}
#define MAX_OUTPUT_LEN       {MAX_OUTPUT_LEN}
#define MAX_CHAIN_STRING_LEN {MAX_CHAIN_STRING_LEN}
#define MAX_CHAINS_TO_FIND   {MAX_SAFE_RESULTS_PER_BATCH}
#define MAX_CHAIN_DEPTH      {MAX_CHAIN_DEPTH}
#define BLOOM_HASH_FUNCTIONS {BLOOM_HASH_FUNCTIONS}
#define BLOOM_NUM_SHARDS     {BLOOM_NUM_SHARDS}
#define BLOOM_SHARD_BITS     {BLOOM_SHARD_BITS}
#define BLOOM_SHARD_BYTES    {BLOOM_SHARD_BYTES}

inline uint bloom_shard_idx(uint h1, uint h2, uint i, uint shard_bits) {{
    return (h1 + i * h2) & (shard_bits - 1);
}}

int bloom(__global const uchar *bf, const unsigned char *w, int len) {{
    for (int s = 0; s < BLOOM_NUM_SHARDS; s++) {{
        uint seed1 = 0xDEADBEEFu + (uint)s;
        uint seed2 = 0xCAFEBABEu + (uint)s;
        uint h1 = seed1 ^ 2166136261U;
        uint h2 = seed2 ^ 2166136261U;
        for (int i = 0; i < len; i++) {{
            h1 ^= w[i]; h1 *= 16777619U;
            h2 ^= w[i]; h2 *= 16777619U;
        }}
        for (int i = 0; i < BLOOM_HASH_FUNCTIONS; i++) {{
            uint idx = bloom_shard_idx(h1, h2, i, BLOOM_SHARD_BITS);
            uint byte_off = s * BLOOM_SHARD_BYTES + (idx >> 3);
            if (!(bf[byte_off] & (1 << (idx & 7)))) return 0;
        }}
    }}
    return 1;
}}

// Bloom-test BASE with one byte payload inserted at POSITION, without first
// materializing the transformed word in private memory. The byte order and
// FNV seeds intentionally mirror bloom() exactly.
inline int bloom_a_string(__global const uchar *bf,
                          __global const uchar *base, int base_off, int base_len,
                          __global const uchar *payload, int payload_off, int payload_len,
                          int position) {{
    int output_len = base_len + payload_len;
    for (int s = 0; s < BLOOM_NUM_SHARDS; s++) {{
        uint seed1 = 0xDEADBEEFu + (uint)s;
        uint seed2 = 0xCAFEBABEu + (uint)s;
        uint h1 = seed1 ^ 2166136261U;
        uint h2 = seed2 ^ 2166136261U;
        for (int i = 0; i < output_len; i++) {{
            uchar value;
            if (i < position) value = base[base_off + i];
            else if (i < position + payload_len) value = payload[payload_off + i - position];
            else value = base[base_off + i - payload_len];
            h1 ^= value; h1 *= 16777619U;
            h2 ^= value; h2 *= 16777619U;
        }}
        for (int i = 0; i < BLOOM_HASH_FUNCTIONS; i++) {{
            uint idx = bloom_shard_idx(h1, h2, i, BLOOM_SHARD_BITS);
            uint byte_off = s * BLOOM_SHARD_BYTES + (idx >> 3);
            if (!(bf[byte_off] & (1 << (idx & 7)))) return 0;
        }}
    }}
    return 1;
}}

// Decodes hashcat's position/count encoding: '0'-'9' -> 0-9, 'A'-'Z' -> 10-35, else -1.
inline int dpos(unsigned char c) {{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'Z') return c - 'A' + 10;
    return -1;
}}

inline int hex_value(unsigned char c) {{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}}

inline uchar shift_case_mask(uchar c) {{
    if ((c >= 65 && c <= 93) || (c >= 97 && c <= 125)) return 32;
    switch (c) {{
        case 33: return 16; case 34: return 5; case 35: return 16;
        case 36: return 16; case 37: return 16; case 38: return 17;
        case 39: return 5; case 40: return 17; case 41: return 25;
        case 42: return 18; case 43: return 22; case 44: return 16;
        case 45: return 114; case 46: return 16; case 47: return 16;
        case 48: return 25; case 49: return 16; case 50: return 114;
        case 51: return 16; case 52: return 16; case 53: return 16;
        case 54: return 104; case 55: return 17; case 56: return 18;
        case 57: return 17; case 58: return 1; case 59: return 1;
        case 60: return 16; case 61: return 22; case 62: return 16;
        case 63: return 16; case 64: return 114; case 94: return 104;
        case 95: return 114; case 96: return 30; case 126: return 30;
        default: return 0;
    }}
}}
inline uchar shift_case(uchar c) {{ return c ^ shift_case_mask(c); }}

int apply(__global const unsigned char *rs, int rl,
          const unsigned char *in, int il,
          unsigned char *out, int *ol) {{
    *ol = il;
    // Hot search kernels mutate the same private word buffer in place; avoid
    // repeating a full copy for every atom in a chain when the pointers alias.
    if (out != in) for (int i = 0; i < il; i++) out[i] = in[i];
    out[il] = '\0';
    if (!rl || !il) return 1;
    unsigned char cmd = rs[0]; int changed = 0;
    if (rl == 1) {{
        switch (cmd) {{
        case 'l': for (int i = 0; i < *ol; i++) out[i] = (out[i] >= 'A' && out[i] <= 'Z') ? out[i] + 32 : out[i]; changed = 1; break;
        case 'u': for (int i = 0; i < *ol; i++) out[i] = (out[i] >= 'a' && out[i] <= 'z') ? out[i] - 32 : out[i]; changed = 1; break;
        case 'c': if (*ol > 0) {{
            out[0] = (out[0] >= 'a' && out[0] <= 'z') ? out[0] - 32 : out[0];
            for (int i = 1; i < *ol; i++) out[i] = (out[i] >= 'A' && out[i] <= 'Z') ? out[i] + 32 : out[i];
        }} changed = 1; break;
        case 'C': if (*ol > 0) {{
            out[0] = (out[0] >= 'A' && out[0] <= 'Z') ? out[0] + 32 : out[0];
            for (int i = 1; i < *ol; i++) out[i] = (out[i] >= 'a' && out[i] <= 'z') ? out[i] - 32 : out[i];
        }} changed = 1; break;
        case 't': for (int i = 0; i < *ol; i++) {{
            if (out[i] >= 'a' && out[i] <= 'z') out[i] -= 32;
            else if (out[i] >= 'A' && out[i] <= 'Z') out[i] += 32;
        }} changed = 1; break;
        case 'h':
        case 'H': {{
            const uchar hex_lower[16] = {{'0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f'}};
            const uchar hex_upper[16] = {{'0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F'}};
            if (*ol * 2 >= MAX_OUTPUT_LEN) return 0;
            int old_len = *ol;
            int new_len = old_len * 2;
            for (int i = old_len - 1; i >= 0; i--) {{
                uchar v = out[i];
                out[i * 2] = (cmd == 'h') ? hex_lower[v >> 4] : hex_upper[v >> 4];
                out[i * 2 + 1] = (cmd == 'h') ? hex_lower[v & 15] : hex_upper[v & 15];
            }}
            *ol = new_len; changed = 1; break;
        }}
        case 'S': for (int i = 0; i < *ol; i++) out[i] = shift_case(out[i]); changed = 1; break;
        case 'r': for (int i = 0; i < *ol/2; i++) {{
            unsigned char t = out[i]; out[i] = out[*ol-1-i]; out[*ol-1-i] = t;
        }} changed = 1; break;
        case 'd': if (*ol*2 <= MAX_OUTPUT_LEN) {{
            for (int i = 0; i < *ol; i++) out[*ol+i] = out[i]; *ol *= 2;
        }} changed = 1; break;
        case 'f': if (*ol*2 <= MAX_OUTPUT_LEN) {{
            for (int i = 0; i < *ol; i++) out[*ol+i] = out[*ol-1-i]; *ol *= 2;
        }} changed = 1; break;
        case '{{': if (*ol > 1) {{
            unsigned char f = out[0];
            for (int i = 0; i < *ol-1; i++) out[i] = out[i+1];
            out[*ol-1] = f;
        }} changed = 1; break;
        case '}}': if (*ol > 1) {{
            unsigned char l = out[*ol-1];
            for (int i = *ol-1; i > 0; i--) out[i] = out[i-1];
            out[0] = l;
        }} changed = 1; break;
        case '[': if (*ol > 0) {{
            for (int i = 0; i < *ol-1; i++) out[i] = out[i+1]; (*ol)--;
        }} changed = 1; break;
        case ']': if (*ol > 0) (*ol)--; changed = 1; break;
        case 'k': if (*ol >= 2) {{
            unsigned char t = out[0]; out[0] = out[1]; out[1] = t;
        }} changed = 1; break;
        case 'K': if (*ol >= 2) {{
            unsigned char t = out[*ol-2]; out[*ol-2] = out[*ol-1]; out[*ol-1] = t;
        }} changed = 1; break;
        case ':': break;
        case 'q': if (*ol*2 <= MAX_OUTPUT_LEN) {{
            int old_len = *ol;
            for (int i = old_len - 1; i >= 0; i--) {{
                uchar value = out[i];
                out[i * 2] = value;
                out[i * 2 + 1] = value;
            }}
            *ol = old_len * 2;
        }} changed = 1; break;
        case 'E': {{
            int cap = 1;
            for (int i = 0; i < *ol; i++) {{
                if (cap && out[i] >= 'a' && out[i] <= 'z') out[i] -= 32;
                else if (!cap && out[i] >= 'A' && out[i] <= 'Z') out[i] += 32;
                cap = (out[i] == ' ');
            }} changed = 1;
        }} break;
        }}
    }} else if (rl == 2) {{
        unsigned char p = rs[1];
        int pv = dpos(p);
        if (cmd == '^') {{
            if (*ol+1 <= MAX_OUTPUT_LEN) {{
                for (int i = *ol; i > 0; i--) out[i] = out[i-1];
                out[0] = p; (*ol)++;
            }} changed = 1;
        }} else if (cmd == '$') {{
            if (*ol+1 <= MAX_OUTPUT_LEN) {{
                out[*ol] = p; (*ol)++;
            }} changed = 1;
        }} else if (cmd == '@') {{
            int nl = 0;
            for (int i = 0; i < *ol; i++) if (out[i] != p) out[nl++] = out[i];
            *ol = nl; changed = 1;
        }} else if (cmd == 'e') {{
            // Hashcat eX: lowercase non-separators, capitalize the first
            // character and the character immediately after each separator.
            int upper_next = 1;
            for (int i = 0; i < *ol; i++) {{
                uchar current = out[i];
                if (current == p) {{ upper_next = 1; continue; }}
                if (upper_next && current >= 'a' && current <= 'z') out[i] = current - 32;
                else if (!upper_next && current >= 'A' && current <= 'Z') out[i] = current + 32;
                upper_next = 0;
            }}
            changed = 1;
        }} else if (cmd == 'p' && pv >= 0) {{
            int n = pv;
            if (n > 0 && *ol*(n+1) <= MAX_OUTPUT_LEN) {{
                int o = *ol;
                for (int r = 0; r < n; r++) {{
                    for (int i = 0; i < o; i++) out[*ol+i] = out[i];
                    *ol += o;
                }} changed = 1;
            }}
        }} else if (cmd == 'T' && pv >= 0) {{
            int pos = pv;
            if (pos < *ol) {{
                if (out[pos] >= 'a' && out[pos] <= 'z') out[pos] -= 32;
                else if (out[pos] >= 'A' && out[pos] <= 'Z') out[pos] += 32;
                changed = 1;
            }}
        }} else if (cmd == 'D' && pv >= 0) {{
            int pos = pv;
            if (pos < *ol) {{
                for (int i = pos; i < *ol-1; i++) out[i] = out[i+1];
                (*ol)--; changed = 1;
            }}
        }} else if (cmd == 'L' && pv >= 0) {{
            int pos = pv;
            if (pos < *ol) {{ out[pos] <<= 1; changed = 1; }}
        }} else if (cmd == 'R' && pv >= 0) {{
            int pos = pv;
            if (pos < *ol) {{ out[pos] >>= 1; changed = 1; }}
        }} else if (cmd == '+' && pv >= 0) {{
            int pos = pv;
            if (pos < *ol) {{ out[pos] = (uchar)(out[pos] + 1); changed = 1; }}
        }} else if (cmd == '-' && pv >= 0) {{
            int pos = pv;
            if (pos < *ol) {{ out[pos] = (uchar)(out[pos] - 1); changed = 1; }}
        }} else if ((cmd == '.' || cmd == ',') && pv >= 0) {{
            int pos = pv;
            if (cmd == '.' && pos < *ol - 1) {{ out[pos] = out[pos + 1]; changed = 1; }}
            else if (cmd == ',' && pos > 0 && pos < *ol) {{ out[pos] = out[pos - 1]; changed = 1; }}
        }} else if (cmd == '\'' && pv >= 0) {{
            int pos = pv;
            if (pos < *ol) {{ *ol = pos; changed = 1; }}
        }} else if (cmd == 'z' && pv >= 0) {{
            // Reference (common.py): `if n>0 and w: w = [w[0]]*n + w`.
            // *ol==0 was previously unguarded, reading out[0] out of the
            // written range (stale/garbage stack contents -- nondeterministic
            // across launches, the root cause of CELF exact-batch vs.
            // recording-scan mismatches on candidates that reach this op).
            int n = pv;
            if (n>0 && *ol>0 && *ol+n <= MAX_OUTPUT_LEN) {{
                unsigned char f = out[0];
                for (int i = *ol+n-1; i >= n; i--) out[i] = out[i-n];
                for (int i = 0; i < n; i++) out[i] = f;
                *ol += n; changed = 1;
            }}
        }} else if (cmd == 'Z' && pv >= 0) {{
            // Reference: `if n>0 and w: w = w + [w[-1]]*n`. Same *ol==0 guard
            // as 'z' above -- out[*ol-1] previously underflowed when empty.
            int n = pv;
            if (n>0 && *ol>0 && *ol+n <= MAX_OUTPUT_LEN) {{
                unsigned char l = out[*ol-1];
                for (int i = 0; i < n; i++) out[*ol+i] = l;
                *ol += n; changed = 1;
            }}
        }} else if (cmd == 'y' && pv >= 0) {{
            // Reference: `if n>0: w = w[:n] + w`, i.e. PREPEND the first
            // min(n, len(w)) characters. The previous version appended
            // `out[i]` for i in [0,n) at the *end* of the string (wrong
            // operation: prepend vs append) and, whenever n > *ol, read
            // out[i] for i >= *ol -- past the characters this chain had
            // actually written, into whatever was left in that GPU
            // work-item's private stack slot by an unrelated, earlier
            // candidate/word. That garbage differs between the fast
            // upper-bound pass, the batched exact pass and the later
            // singleton recording scan (different dispatches reuse that
            // stack memory differently), so the same candidate could
            // silently produce different output strings -- and therefore a
            // different target-table hit -- in each pass. That is exactly
            // the batch/recorded gain mismatch CELF was tripping on.
            int n = pv;
            int k = (n < *ol) ? n : *ol;
            if (k>0 && *ol+k <= MAX_OUTPUT_LEN) {{
                for (int i = *ol-1; i >= 0; i--) out[i+k] = out[i];
                // out[0..k-1] already hold the original prefix untouched by
                // the shift above (every shift target index is >= k), which
                // is exactly the prepended copy required.
                *ol += k; changed = 1;
            }}
        }} else if (cmd == 'Y' && pv >= 0) {{
            // Reference: `if n>0 and len(w)>=n: w = w + w[-n:]`. The previous
            // version only checked *ol+n <= MAX_OUTPUT_LEN, so n > *ol made
            // it read out[*ol-n+i], i.e. a negative/underflowed index --
            // again a nondeterministic out-of-range stack read instead of
            // the correct Python no-op.
            int n = pv;
            if (n>0 && n <= *ol && *ol+n <= MAX_OUTPUT_LEN) {{
                for (int i = 0; i < n; i++) out[*ol+i] = out[*ol-n+i];
                *ol += n; changed = 1;
            }}
        }}
    }} else if (rl == 3) {{
        unsigned char p1 = rs[1], p2 = rs[2];
        if (cmd == 's') {{
            for (int i = 0; i < *ol; i++) if (out[i] == p1) {{ out[i] = p2; changed = 1; }}
        }} else if (cmd == 'i') {{
            int pos = dpos(p1);
            if (pos >= 0 && pos <= *ol && *ol+1 <= MAX_OUTPUT_LEN) {{
                for (int i = *ol; i > pos; i--) out[i] = out[i-1];
                out[pos] = p2; (*ol)++; changed = 1;
            }}
        }} else if (cmd == 'o') {{
            int pos = dpos(p1);
            if (pos >= 0 && pos < *ol) {{ out[pos] = p2; changed = 1; }}
        }} else if (cmd == 'v') {{
            int n = dpos(p1);
            if (n > 0 && n < *ol + 1) {{
                int new_len = *ol + (*ol / n);
                if (new_len < MAX_OUTPUT_LEN) {{
                    int src = *ol - 1, dst = new_len - 1;
                    while (src >= 0) {{
                        // Build backwards: emit the separator first so it
                        // lands AFTER this byte in the final forward string.
                        // Emitting it after the byte here reverses placement
                        // (e.g. "abcd" + v2- incorrectly becomes "a-bc-d").
                        if ((src + 1) % n == 0) out[dst--] = p2;
                        out[dst--] = out[src];
                        src--;
                    }}
                    *ol = new_len; changed = 1;
                }}
            }}
        }} else if (cmd == 'B') {{
            int pos = dpos(p1);
            if (pos >= 0 && pos < *ol) {{ out[pos] = (uchar)(out[pos] + p2); changed = 1; }}
        }} else if (cmd == 'x') {{
            int a = dpos(p1), b = dpos(p2);
            if (a >= 0 && b >= 0 && a < *ol && a + b <= *ol) {{
                int nl = 0;
                int end = a + b;
                for (int i = a; i < end; i++) out[nl++] = out[i];
                *ol = nl; changed = 1;
            }}
        }} else if (cmd == 'O') {{
            int n = dpos(p1), m = dpos(p2);
            if (n >= 0 && n < *ol && m > 0 && n + m <= *ol) {{
                for (int i = n + m; i < *ol; i++) out[i-m] = out[i];
                *ol -= m; changed = 1;
            }}
        }} else if (cmd == '*') {{
            int a = dpos(p1), b = dpos(p2);
            if (a >= 0 && b >= 0 && a < *ol && b < *ol && a != b) {{
                unsigned char t = out[a]; out[a] = out[b]; out[b] = t; changed = 1;
            }}
        }} else if (cmd == '3') {{
            int n = dpos(p1), cnt = 0, found = -1;
            if (n < 0) return 0;
            for (int i = 0; i < *ol; i++) if (out[i] == p2 && ++cnt == n + 1) {{ found = i; break; }}
            if (found != -1 && found+1 < *ol) {{
                if (out[found+1] >= 'a' && out[found+1] <= 'z') out[found+1] -= 32;
                else if (out[found+1] >= 'A' && out[found+1] <= 'Z') out[found+1] += 32;
                changed = 1;
            }}
        }}
    }} else if (rl == 4 && cmd == 'N') {{
        int occurrence = dpos(rs[1]);
        if (occurrence >= 0) {{
            int seen = 0;
            for (int i = 0; i < *ol; i++) {{
                if (out[i] == rs[2]) {{
                    if (seen == occurrence) {{ out[i] = rs[3]; changed = 1; break; }}
                    seen++;
                }}
            }}
        }}
    }} else if (rl >= 4 && cmd == 'A') {{
        int insert_pos = (rs[1] == 'z') ? *ol : dpos(rs[1]);
        if (insert_pos >= 0) {{
            if (insert_pos > *ol) insert_pos = *ol;
            int payload_len = 0, closed = 0, i = 3;
            while (i < rl) {{
                if (rs[i] == '\\' && i + 3 < rl && rs[i+1] == 'x' &&
                    hex_value(rs[i+2]) >= 0 && hex_value(rs[i+3]) >= 0) {{
                    int value = (hex_value(rs[i+2]) << 4) | hex_value(rs[i+3]);
                    i += 4;
                    if (rs[2] < 0x80 && value == rs[2]) {{ closed = 1; break; }}
                    payload_len++;
                    continue;
                }}
                if (rs[i] == rs[2]) {{ i++; closed = 1; break; }}
                payload_len++;
                i++;
            }}
            if (closed && i == rl && payload_len > 0 && *ol + payload_len < MAX_OUTPUT_LEN) {{
                for (int j = *ol - 1; j >= insert_pos; j--) out[j + payload_len] = out[j];
                int src = 3, dst = insert_pos;
                while (src < rl) {{
                    if (rs[src] == '\\' && src + 3 < rl && rs[src+1] == 'x' &&
                        hex_value(rs[src+2]) >= 0 && hex_value(rs[src+3]) >= 0) {{
                        int value = (hex_value(rs[src+2]) << 4) | hex_value(rs[src+3]);
                        src += 4;
                        if (rs[2] < 0x80 && value == rs[2]) break;
                        out[dst++] = (uchar)value;
                        continue;
                    }}
                    if (rs[src] == rs[2]) break;
                    out[dst++] = rs[src++];
                }}
                *ol += payload_len;
                changed = 1;
            }}
        }}
    }}
    out[*ol] = '\0';
    return changed ? 1 : 0;
}}

__kernel void find_single_rules_gpu(
    __global const unsigned char *bw, __global const int *bo, __global const int *bl,
    __global const unsigned char *rs, __global const int *ro, __global const int *rl,
    __global const uchar *bf, const int word_start, const int nw, const int nr,
    __global volatile uint *hit_counts)
{{
    // Adjacent lanes read adjacent BASE words, even for small rule batches.
    int wi = word_start + (int)get_global_id(0);
    int ri = (int)get_global_id(1);
    if (ri >= nr || wi >= word_start + nw) return;
    unsigned char ow[MAX_OUTPUT_LEN];
    int wl = bl[wi];
    for (int i = 0; i < wl; i++) ow[i] = bw[bo[wi] + i];
    ow[wl] = '\0';
    int rlen = rl[ri];
    int ol; apply(rs + ro[ri], rlen, ow, wl, ow, &ol);
    int same = (ol == wl);
    for (int i = 0; i < wl && same; i++) if (ow[i] != bw[bo[wi] + i]) same = 0;
    if (!same && ol > 0 && bloom(bf, ow, ol)) atomic_inc(hit_counts + ri);
}}

// Dedicated Stage-S A-string path. The host pre-decodes each unique payload
// once per batch; each work-item hashes the virtual BASE-prefix + payload +
// BASE-suffix byte sequence directly without parsing or materializing output.
__kernel void find_a_string_rules_gpu(
    __global const unsigned char *bw, __global const int *bo, __global const int *bl,
    __global const unsigned char *payload_bytes,
    __global const int *payload_offsets, __global const int *payload_lengths,
    __global const int *rule_payload_indices, __global const int *rule_positions,
    __global const uchar *bf, const int word_start, const int nw, const int nr,
    __global volatile uint *hit_counts)
{{
    // Adjacent lanes evaluate adjacent BASE words for one A atom. This keeps
    // word and payload reads coalesced without allocating a private output.
    int wi = word_start + (int)get_global_id(0);
    int ri = (int)get_global_id(1);
    if (ri >= nr || wi >= word_start + nw) return;

    int wl = bl[wi];
    int payload_index = rule_payload_indices[ri];
    int payload_len = payload_lengths[payload_index];
    if (wl > 0 && payload_len > 0 && wl + payload_len < MAX_OUTPUT_LEN) {{
        int insert_pos = rule_positions[ri];
        if (insert_pos < 0 || insert_pos > wl) insert_pos = wl;
        int base_offset = bo[wi];
        int payload_offset = payload_offsets[payload_index];
        if (bloom_a_string(
            bf, bw, base_offset, wl, payload_bytes, payload_offset,
            payload_len, insert_pos
        )) atomic_inc(hit_counts + ri);
    }}
}}

__kernel void find_rule_chains_gpu(
    __global const unsigned char *bw, __global const int *bo, __global const int *bl,
    __global const unsigned char *rs, __global const int *ro, __global const int *rl,
    __global const int *cseq, __global const int *cdep,
    __global const uchar *bf, const int nw, const int nc, const int mcd,
    __global char *found, __global volatile int *cnt, __global int *foundw)
{{
    int wi = (int)get_global_id(0);
    int ci = (int)get_global_id(1);
    if (ci >= nc || wi >= nw) return;
    unsigned char cur[MAX_OUTPUT_LEN];
    char cb[MAX_CHAIN_STRING_LEN]; int cp = 0;
    int wl = bl[wi]; for (int i = 0; i < wl; i++) cur[i] = bw[bo[wi] + i]; cur[wl] = '\0';
    int cl_ = wl, dep = cdep[ci]; if (dep < 1 || dep > mcd) return;
    __global const unsigned char *wp = bw + bo[wi];
    for (int d = 0; d < dep; d++) {{
        int ri = cseq[ci * mcd + d]; if (ri < 0) break;
        int rlen = rl[ri];
        int separator_len = (d < dep-1) ? 1 : 0;
        // MAX_CHAIN_STRING_LEN includes the final NUL: allow 255 source
        // bytes, but never emit a silently truncated multi-atom chain.
        if (rlen <= 0 || cp + rlen + separator_len > MAX_CHAIN_STRING_LEN-1) return;
        for (int i = 0; i < rlen; i++) cb[cp++] = rs[ro[ri] + i];
        if (separator_len) cb[cp++] = ' ';
        int nl; apply(rs + ro[ri], rlen, cur, cl_, cur, &nl);
        if (nl == 0) return;
        cur[nl] = '\0'; cl_ = nl;
    }}
    cb[cp] = '\0';
    int same = (cl_ == wl); for (int i = 0; i < wl && same; i++) if (cur[i] != wp[i]) same = 0;
    if (!same && bloom(bf, cur, cl_)) {{
        int idx = atomic_inc(cnt);
        if (idx < MAX_CHAINS_TO_FIND) {{
            __global char *p = found + idx * MAX_CHAIN_STRING_LEN;
            for (int i = 0; i < cp && i < MAX_CHAIN_STRING_LEN-1; i++) p[i] = cb[i];
            p[cp] = '\0';
            foundw[idx] = wi;
        }}
    }}
}}

// Count-only variant for Stage S, Stage 2 and Stage 3 exact verification.
// It applies the same chain semantics and Bloom membership test as
// find_rule_chains_gpu, but updates one compact counter per chain instead of
// emitting a record for every hit. Avoiding local barriers is intentional:
// Bloom-positive rates are sparse, so a per-hit atomic is cheaper than a
// work-group reduction that synchronizes every candidate tile.
__kernel void count_rule_chains_gpu(
    __global const unsigned char *bw, __global const int *bo, __global const int *bl,
    __global const unsigned char *rs, __global const int *ro, __global const int *rl,
    __global const int *cseq, __global const int *cdep,
    __global const uchar *bf, const int word_start, const int nw,
    const int nc, const int mcd, __global volatile int *counts)
{{
    // One workgroup evaluates one chain over a contiguous BASE-word tile.
    // Bloom-positive matches are sparse, so skip barriers/local reduction and
    // increment the chain counter only for actual Bloom-positive candidates.
    int wi = word_start + (int)get_global_id(0);
    int ci = (int)get_global_id(1);

    if (ci < nc && wi < word_start + nw) {{
        unsigned char cur[MAX_OUTPUT_LEN];
        int wl = bl[wi];
        for (int i = 0; i < wl; i++) cur[i] = bw[bo[wi] + i];
        cur[wl] = '\0';
        int cl_ = wl, dep = cdep[ci], valid = (dep >= 1 && dep <= mcd);
        __global const unsigned char *wp = bw + bo[wi];
        for (int d = 0; d < dep && valid; d++) {{
            int ri = cseq[ci * mcd + d];
            if (ri < 0) break;
            int rlen = rl[ri];
            int nl;
            apply(rs + ro[ri], rlen, cur, cl_, cur, &nl);
            if (nl == 0) {{ valid = 0; break; }}
            cur[nl] = '\0';
            cl_ = nl;
        }}
        if (valid) {{
            int same = (cl_ == wl);
            for (int i = 0; i < wl && same; i++) if (cur[i] != wp[i]) same = 0;
            if (!same && bloom(bf, cur, cl_)) atomic_inc(counts + ci);
        }}
    }}
}}

// Stage-3 GA bitmap evaluator. It keeps exact per-word hit identity on the GPU
// but writes one bit per (chain, BASE word), instead of emitting a textual
// record and word index for every Bloom-positive hit. This removes the
// MAX_CHAINS_TO_FIND result cap and the per-hit host decoding/grouping path.
__kernel void bitmap_rule_chains_gpu(
    __global const unsigned char *bw, __global const int *bo, __global const int *bl,
    __global const unsigned char *rs, __global const int *ro, __global const int *rl,
    __global const int *cseq, __global const int *cdep,
    __global const uchar *bf, const int word_start, const int nw,
    const int nc, const int mcd, const int bitmap_words,
    __global volatile uint *hit_bits)
{{
    int wi = word_start + (int)get_global_id(0);
    int ci = (int)get_global_id(1);
    if (ci >= nc || wi >= word_start + nw) return;

    int wl = bl[wi];
    if (wl <= 0 || wl >= MAX_OUTPUT_LEN) return;

    uchar cur[MAX_OUTPUT_LEN];
    __global const uchar *word = bw + bo[wi];
    for (int i = 0; i < wl; i++) cur[i] = word[i];
    cur[wl] = '\0';

    int cl = wl;
    int dep = cdep[ci];
    if (dep < 1 || dep > mcd) return;
    for (int d = 0; d < dep; d++) {{
        int ri = cseq[ci * mcd + d];
        if (ri < 0) return;
        int rlen = rl[ri];
        if (rlen <= 0 || rlen >= MAX_RULE_LEN) return;
        int nl = 0;
        apply(rs + ro[ri], rlen, cur, cl, cur, &nl);
        if (nl <= 0 || nl >= MAX_OUTPUT_LEN) return;
        cl = nl;
        cur[cl] = '\0';
    }}

    int same = (cl == wl);
    for (int i = 0; i < wl && same; i++) if (cur[i] != word[i]) same = 0;
    if (same || !bloom(bf, cur, cl)) return;

    uint row_offset = (uint)ci * (uint)bitmap_words;
    uint bit_word = (uint)wi >> 5;
    uint bit_mask = 1U << ((uint)wi & 31U);
    atomic_or((volatile __global int *)(hit_bits + row_offset + bit_word), (int)bit_mask);
}}

// GA bitmap evaluator with work-group packing. Every lane evaluates one BASE
// word for the same chain, stores a 0/1 result in a tiny local array, and one
// lane packs each group of 32 flags into a unique uint bitmap word. Unlike the
// atomic variant above, each output uint has exactly one writer, so this path
// needs no global atomic operation and writes every bitmap word (including
// zero words) directly. That also removes the separate bitmap memset pass.
__kernel void bitmap_rule_chains_grouped_gpu(
    __global const unsigned char *bw, __global const int *bo, __global const int *bl,
    __global const unsigned char *rs, __global const int *ro, __global const int *rl,
    __global const int *cseq, __global const int *cdep,
    __global const uchar *bf, const int word_start, const int nw,
    const int nc, const int mcd, const int bitmap_words,
    __local uchar *lane_hits,
    __global uint *hit_bits)
{{
    const uint lid = (uint)get_local_id(0);
    const uint local_size = (uint)get_local_size(0);
    const uint packs_per_group = local_size >> 5;
    const uint group_word_start = (uint)word_start + (uint)get_group_id(0) * local_size;
    const int wi = (int)(group_word_start + lid);
    const int ci = (int)get_global_id(1);
    uchar hit = 0;

    // Do not return before the barrier: padded BASE lanes must participate in
    // the local pack, and invalid candidates simply contribute a zero bit.
    if (ci < nc && wi < word_start + nw) {{
        const int wl = bl[wi];
        if (wl > 0 && wl < MAX_OUTPUT_LEN) {{
            uchar cur[MAX_OUTPUT_LEN];
            __global const uchar *word = bw + bo[wi];
            for (int i = 0; i < wl; i++) cur[i] = word[i];
            cur[wl] = '\0';

            int cl = wl;
            const int dep = cdep[ci];
            int valid = (dep >= 1 && dep <= mcd);
            for (int d = 0; d < dep && valid; d++) {{
                const int ri = cseq[ci * mcd + d];
                if (ri < 0) {{ valid = 0; break; }}
                const int rlen = rl[ri];
                if (rlen <= 0 || rlen >= MAX_RULE_LEN) {{ valid = 0; break; }}
                int nl = 0;
                apply(rs + ro[ri], rlen, cur, cl, cur, &nl);
                if (nl <= 0 || nl >= MAX_OUTPUT_LEN) {{ valid = 0; break; }}
                cl = nl;
                cur[cl] = '\0';
            }}

            if (valid) {{
                int same = (cl == wl);
                for (int i = 0; i < wl && same; i++) if (cur[i] != word[i]) same = 0;
                if (!same && bloom(bf, cur, cl)) hit = 1;
            }}
        }}
    }}

    lane_hits[lid] = hit;
    barrier(CLK_LOCAL_MEM_FENCE);

    // The host chooses a local size divisible by 32. The first local_size/32
    // lanes each pack one disjoint group of 32 input flags into one uint.
    if (lid < packs_per_group) {{
        const uint first = lid << 5;
        uint mask = 0;
        for (uint bit = 0; bit < 32; bit++)
            mask |= ((uint)(lane_hits[first + bit] != 0)) << bit;
        const uint bitmap_index = (group_word_start >> 5) + lid;
        if (ci < nc && bitmap_index < (uint)bitmap_words)
            hit_bits[(uint)ci * (uint)bitmap_words + bitmap_index] = mask;
    }}
}}

__kernel void build_bloom_filter_gpu(
    __global const unsigned char *bw, __global const int *bo, __global const int *bl,
    const int nw, volatile __global int *bf)
{{
    int gid = get_global_id(0);
    if (gid >= nw) return;
    int wlen = bl[gid];
    __global const unsigned char *word = bw + bo[gid];
    for (int s = 0; s < BLOOM_NUM_SHARDS; s++) {{
        uint seed1 = 0xDEADBEEFu + (uint)s;
        uint seed2 = 0xCAFEBABEu + (uint)s;
        uint h1 = seed1 ^ 2166136261U;
        uint h2 = seed2 ^ 2166136261U;
        for (int i = 0; i < wlen; i++) {{
            h1 ^= word[i]; h1 *= 16777619U;
            h2 ^= word[i]; h2 *= 16777619U;
        }}
        for (int i = 0; i < BLOOM_HASH_FUNCTIONS; i++) {{
            uint idx = (h1 + i * h2) & (BLOOM_SHARD_BITS - 1);
            uint widx = (s * (BLOOM_SHARD_BYTES / 4)) + (idx >> 5);
            int mask = 1 << (idx & 31);
            atomic_or(bf + widx, mask);
        }}
    }}
}}

// --exact-recovery verification kernel. Applies the FULL rule chain
// cseq[pair_chain_idx[gid]] to word pair_word_idx[gid] using the SAME
// per-token apply() loop as find_rule_chains_gpu above (unmodified — no new
// rule semantics here, just chain application), and unconditionally writes
// the resulting string + length to host-visible buffers. No bloom test, no
// atomic counter: meant to be called only on the small (chain, word) pairs
// already flagged as bloom hits during selection, so every gid is a real
// result the host wants to see, not a candidate that might not match.
__kernel void verify_pairs_gpu(
    __global const unsigned char *bw, __global const int *bo, __global const int *bl,
    __global const unsigned char *rs, __global const int *ro, __global const int *rl,
    __global const int *cseq, __global const int *cdep,
    __global const int *pair_word_idx, __global const int *pair_chain_idx,
    const int npairs, const int mcd,
    __global unsigned char *out, __global int *out_len)
{{
    int gid = get_global_id(0);
    if (gid >= npairs) return;
    int wi = pair_word_idx[gid], ci = pair_chain_idx[gid];
    unsigned char cur[MAX_OUTPUT_LEN];
    int wl = bl[wi]; for (int i = 0; i < wl; i++) cur[i] = bw[bo[wi] + i]; cur[wl] = '\0';
    int cl_ = wl, dep = cdep[ci];
    for (int d = 0; d < dep; d++) {{
        int ri = cseq[ci * mcd + d]; if (ri < 0) break;
        int rlen = rl[ri];
        int nl; apply(rs + ro[ri], rlen, cur, cl_, cur, &nl);
        cur[nl] = '\0'; cl_ = nl;
    }}
    if (cl_ > MAX_OUTPUT_LEN) cl_ = MAX_OUTPUT_LEN;
    out_len[gid] = cl_;
    __global unsigned char *p = out + (long)gid * MAX_OUTPUT_LEN;
    for (int i = 0; i < cl_; i++) p[i] = cur[i];
}}
inline ulong celf_fnv1a64(__private const uchar *data, int len) {{
    ulong h = (ulong)14695981039346656037UL;
    for (int i = 0; i < len; i++) {{ h ^= (ulong)data[i]; h *= (ulong)1099511628211UL; }}
    return h;
}}

inline ulong celf_mix64(ulong x) {{
    x += (ulong)0x9E3779B97F4A7C15UL;
    x = (x ^ (x >> 30)) * (ulong)0xBF58476D1CE4E5B9UL;
    x = (x ^ (x >> 27)) * (ulong)0x94D049BB133111EBUL;
    return x ^ (x >> 31);
}}

// RULEST_CELF_PACKED_TARGETS_V10_1: byte payload uses per-target offsets.
inline int celf_find_target_slot(
    __global const ulong *target_hashes,
    __global const int *slot_target_ids,
    __global const uint *occupied,
    __global const uchar *target_bytes, __global const ulong *target_offsets, __global const int *target_lengths,
    __private const uchar *candidate,
    int candidate_len,
    uint table_mask)
{{
    ulong key = celf_fnv1a64(candidate, candidate_len);
    uint slot = (uint)(celf_mix64(key) & (ulong)table_mask);
    for (uint probe = 0; probe <= table_mask; probe++) {{
        uint bit_word = slot >> 5;
        uint bit_mask = 1U << (slot & 31U);
        if ((occupied[bit_word] & bit_mask) == 0U) return -1;
        if (target_hashes[slot] == key) {{
            int target_id = slot_target_ids[slot];
            if (target_id >= 0 && target_lengths[target_id] == candidate_len) {{
                int same = 1;
                for (int j = 0; j < candidate_len; j++) {{
                    if (target_bytes[target_offsets[target_id] + (ulong)j] != candidate[j]) {{ same = 0; break; }}
                }}
                if (same) return (int)slot;
            }}
        }}
        slot = (slot + 1U) & table_mask;
    }}
    return -1;
}}

// Optional lazy initialization for exact-score bitmap words. The normal
// path still uses one contiguous enqueue_fill_buffer before each batch.
// When a positive generation is supplied, each (candidate, target-word)
// location is cleared on first touch in that generation. A small atomic
// lock prevents two work-items from racing the first clear.
inline void celf_ensure_seen_word(
    __global uint *seen, __global int *epochs,
    const uint seen_index, const int generation)
{{
    volatile __global int *epoch_ptr = (volatile __global int *)(epochs + seen_index);
    for (;;) {{
        int observed = atomic_cmpxchg(epoch_ptr, 0, 0);
        if (observed == generation) {{
            mem_fence(CLK_GLOBAL_MEM_FENCE);
            return;
        }}
        if (observed == -1) continue; // another work-item is initializing it
        int previous = atomic_cmpxchg(epoch_ptr, observed, -1);
        if (previous == observed) {{
            seen[seen_index] = 0U;
            mem_fence(CLK_GLOBAL_MEM_FENCE);
            atomic_xchg(epoch_ptr, generation);
            return;
        }}
    }}
}}

// Every (base word, candidate chain) work item applies the same chain DSL as
// the main search kernel, then performs exact target-table lookup on the GPU.
// score_mode selects raw-hit upper bounds (mode 0) or unique-target marginals
// with a per-candidate bitmap (modes 1/2); only mode 2 records winning slots.
// Stale heap values remain admissible upper bounds after the active set shrinks.
__kernel void celf_score_chains_gpu(
    __global const uchar *bw, __global const int *bo, __global const int *bl,
    __global const uchar *rs, __global const int *ro, __global const int *rl,
    __global const int *cseq, __global const int *cdep,
    __global const int *candidate_indices,
    __global const ulong *target_hashes, __global const int *slot_target_ids,
    __global const uint *occupied, __global const uint *active,
    __global const uchar *target_bytes, __global const ulong *target_offsets, __global const int *target_lengths,
    __global uint *seen, __global int *seen_epochs, __global int *gains,
    __global int *hit_slots, __global int *hit_count,
    const int nw, const int nc, const int word_start, const int mcd,
    const uint table_mask, const int bitmap_words,
    const int score_mode, const int seen_generation)
{{
    size_t gid = get_global_id(0);
    size_t total = (size_t)nw * (size_t)nc;
    if (gid >= total || nw <= 0) return;
    int word_local = (int)(gid % (size_t)nw);
    int ci = (int)(gid / (size_t)nw);
    int candidate_id = candidate_indices[ci];
    int wi = word_local + word_start;
    int wl = bl[wi];
    if (wl <= 0 || wl > MAX_OUTPUT_LEN) return;

    uchar cur[MAX_OUTPUT_LEN];
    for (int i = 0; i < wl; i++) cur[i] = bw[bo[wi] + i];
    cur[wl] = '\0';
    int cl = wl;
    int dep = cdep[candidate_id];
    if (dep < 1 || dep > mcd) return;
    for (int d = 0; d < dep; d++) {{
        int ri = cseq[candidate_id * mcd + d];
        if (ri < 0) return;
        int rlen = rl[ri];
        if (rlen <= 0 || rlen >= MAX_RULE_LEN) return;
        int nl = 0;
        apply(rs + ro[ri], rlen, cur, cl, cur, &nl);
        if (nl <= 0 || nl > MAX_OUTPUT_LEN) return;
        cl = nl;
        cur[cl] = '\0';
    }}

    // Match the existing Rulest search contract: no-op chains do not count.
    int same = (cl == wl);
    for (int i = 0; i < wl && same; i++) if (cur[i] != bw[bo[wi] + i]) same = 0;
    if (same) return;

    int slot = celf_find_target_slot(target_hashes, slot_target_ids, occupied,
                                     target_bytes, target_offsets, target_lengths, cur, cl, table_mask);
    if (slot < 0) return;
    uint slot_u = (uint)slot;
    uint slot_word = slot_u >> 5;
    uint slot_mask = 1U << (slot_u & 31U);
    if ((active[slot_word] & slot_mask) == 0U) return;
    int target_id = slot_target_ids[slot];
    if (target_id < 0) return;

    // score_mode 0: fast raw-hit upper bound (duplicates may overcount).
    // score_mode 1: exact distinct-target gain per candidate, no hit-slot output.
    // score_mode 2: exact singleton gain plus target-slot recording for winner.
    if (score_mode == 0) {{
        atomic_inc((volatile __global int *)(gains + ci));
        return;
    }}

    // Exact modes deduplicate target IDs with one bitmap row per candidate.
    __global uint *seen_rule = seen + ci * bitmap_words;
    uint seen_word = ((uint)target_id) >> 5;
    uint seen_mask = 1U << (((uint)target_id) & 31U);
    if (seen_generation > 0) {{
        uint seen_index = (uint)ci * (uint)bitmap_words + seen_word;
        celf_ensure_seen_word(seen, seen_epochs, seen_index, seen_generation);
    }}
    uint previous = (uint)atomic_or((volatile __global int *)(seen_rule + seen_word), (int)seen_mask);
    if ((previous & seen_mask) != 0U) return;
    atomic_inc((volatile __global int *)(gains + ci));
    if (score_mode == 2) {{
        int out_idx = atomic_inc((volatile __global int *)hit_count);
        if (out_idx >= 0) hit_slots[out_idx] = slot;
    }}
}}

// Compact one preserved exact-winner bitmap into target IDs. Ordering is
// intentionally unspecified (the consumer stores IDs as a set), and only
// the compacted prefix is copied back to the host.
__kernel void celf_compact_seen_bitmap(
    __global const uint *seen,
    __global const int *seen_epochs,
    __global int *target_ids,
    __global int *target_count_out,
    const int target_count,
    const int bitmap_words,
    const int seen_generation)
{{
    int word_index = (int)get_global_id(0);
    if (word_index >= bitmap_words) return;
    if (seen_generation > 0 && seen_epochs[word_index] != seen_generation) return;
    uint bits = seen[word_index];
    uint base_id = (uint)word_index * 32U;
    uint remaining_targets = (uint)target_count - base_id;
    if (remaining_targets < 32U) {{
        if (remaining_targets == 0U) return;
        bits &= (1U << remaining_targets) - 1U;
    }}
    while (bits != 0U) {{
        uint low_bit = bits & (~bits + 1U);
        uint bit_index = 31U - (uint)clz(low_bit);
        int output_index = atomic_inc((volatile __global int *)target_count_out);
        if (output_index >= 0 && output_index < target_count) {{
            target_ids[output_index] = (int)(base_id + bit_index);
        }}
        bits &= bits - 1U;
    }}
}}

__kernel void celf_clear_active_slots(
    __global uint *active, __global const int *slots, const int n_slots)
{{
    int gid = (int)get_global_id(0);
    if (gid >= n_slots) return;
    uint slot = (uint)slots[gid];
    uint mask = 1U << (slot & 31U);
    atomic_and((volatile __global int *)(active + (slot >> 5)), (int)(~mask));
}}
"""
