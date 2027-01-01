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
            # Stage 2, token_strip, CELF -- already never sees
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
            if (*ol > 0 && out[0] >= 'a' && out[0] <= 'z') out[0] -= 32;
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

// Dedicated Stage-S A-string path.
// GPU-native Stage-S A-string expansion. Each row represents one payload
// and each column represents one of its 36 positional insertions or append.
// Invalid positions are rejected on-device, so the host no longer creates
// one Python rule string (or position/index pair) for every payload position.
__kernel void generate_a_string_rules_gpu(
    __global const unsigned char *bw, __global const int *bo, __global const int *bl,
    __global const unsigned char *payload_bytes,
    __global const int *payload_offsets, __global const int *payload_lengths,
    __global const uchar *bf, const int word_start, const int nw,
    const int npayloads, __global volatile uint *hit_counts)
{{
    int wi = word_start + (int)get_global_id(0);
    int candidate = (int)get_global_id(1);
    if (wi >= word_start + nw || candidate >= npayloads * 37) return;

    int payload_index = candidate / 37;
    int position_code = candidate - payload_index * 37;
    int payload_len = payload_lengths[payload_index];
    if (payload_len <= 0 || payload_len > 31) return;

    int wl = bl[wi];
    if (wl <= 0 || wl + payload_len >= MAX_OUTPUT_LEN) return;
    int insert_pos;
    if (position_code == 36) {{
        insert_pos = wl; // Hashcat 'z': append
    }} else {{
        // Positions 0..(36 - payload_len) keep the last inserted byte at
        // or before index 35. Other position columns are invalid for this
        // payload and never reach the Bloom test.
        if (position_code > 36 - payload_len) return;
        insert_pos = position_code;
    }}

    int base_offset = bo[wi];
    int payload_offset = payload_offsets[payload_index];
    if (bloom_a_string(
        bf, bw, base_offset, wl, payload_bytes, payload_offset,
        payload_len, insert_pos
    )) atomic_inc(hit_counts + candidate);
}}

// Compatibility path for callers that already supply a pre-expanded A-rule
// batch. New Stage-S runs use generate_a_string_rules_gpu above.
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

// Compact device-side random chain generation for Stage 2. Atom lists are
// grouped by operation cost and accompanied by cumulative bucket offsets,
// allowing each work-item to sample uniformly from atoms that fit the
// remaining Hashcat 31-operation budget without scanning the full pool.
inline uint stage2_rng_next(__private uint *state) {{
    uint value = *state;
    value ^= value << 13;
    value ^= value >> 17;
    value ^= value << 5;
    if (value == 0U) value = 0xA341316CU;
    *state = value;
    return value;
}}

inline int stage2_pick_atom(
    __global const int *atoms,
    __global const int *prefix,
    const int max_cost,
    __private uint *state,
    __private int *picked_cost)
{{
    int cap = max_cost;
    if (cap > 31) cap = 31;
    if (cap < 1) return -1;
    int eligible = prefix[cap];
    if (eligible <= 0) return -1;
    uint draw = stage2_rng_next(state) % (uint)eligible;
    int low = 1, high = cap;
    while (low < high) {{
        int middle = (low + high) >> 1;
        if (prefix[middle] > (int)draw) high = middle;
        else low = middle + 1;
    }}
    int before = (low > 1) ? prefix[low - 1] : 0;
    *picked_cost = low;
    return atoms[before + ((int)draw - before)];
}}

__kernel void generate_stage2_chains_gpu(
    __global const int *ordinary_atoms, __global const int *ordinary_prefix,
    __global const int *a_atoms, __global const int *a_prefix,
    __global const int *hot_atoms, __global const int *hot_prefix,
    __global const int *hot_a_atoms, __global const int *hot_a_prefix,
    __global const int *all_atoms, __global const int *all_prefix,
    __global const int *rule_lengths,
    const int depth, const int max_depth, const int candidate_count,
    const int max_a_atoms, const float a_fraction, const int hot_attempts,
    const uint seed, const int ordinary_count, const int a_count,
    const int all_count, const int hot_count, const int hot_a_count,
    const int min_ordinary_cost, const int min_a_cost,
    __global volatile uint *dedup_table, const int dedup_table_size,
    __global volatile uint *unique_count, const int persistent_capacity,
    __global int *persistent_sequences, __global int *persistent_depths,
    __global int *out_sequences, __global int *out_depths)
{{
    int gid = (int)get_global_id(0);
    if (gid >= candidate_count) return;
    out_depths[gid] = 0;
    __global int *row = out_sequences + (long)gid * max_depth;
    for (int slot = 0; slot < max_depth; slot++) row[slot] = -1;
    if (depth < 1 || depth > max_depth || all_count <= 0) return;

    uint state = seed ^ ((uint)(gid + 1) * 0x9E3779B9U) ^ ((uint)depth * 0x85EBCA6BU);
    if (state == 0U) state = 0xC2B2AE35U;

    int requested_a = max_a_atoms;
    if (requested_a > depth) requested_a = depth;
    if (requested_a > a_count) requested_a = a_count;
    int force_a = 0;
    if (depth >= 2 && requested_a > 0 &&
        (ordinary_count > 0 || requested_a == depth)) {{
        float fraction = a_fraction;
        if (fraction < 0.0f) fraction = 0.0f;
        if (fraction > 0.5f) fraction = 0.5f;
        float draw_fraction = (float)(stage2_rng_next(&state) & 0x00FFFFFFU) / 16777216.0f;
        force_a = draw_fraction < fraction;
    }}

    int a_pos0 = -1, a_pos1 = -1;
    if (force_a && requested_a == 1) {{
        a_pos0 = gid % depth;
    }} else if (force_a && requested_a >= 2) {{
        int combinations = (depth * (depth - 1)) / 2;
        int selected = gid % combinations;
        for (int first = 0; first < depth - 1 && a_pos0 < 0; first++) {{
            int row_count = depth - first - 1;
            if (selected < row_count) {{
                a_pos0 = first;
                a_pos1 = first + 1 + selected;
            }} else selected -= row_count;
        }}
    }}

    int sampler_uses_ordinary = ordinary_count > 0;
    int sampler_min_cost = sampler_uses_ordinary ? min_ordinary_cost : min_a_cost;
    int hot_position = -1;
    int hot_a_position = -1;
    if (gid < hot_attempts && force_a && hot_a_count > 0) hot_a_position = a_pos0;
    if (gid < hot_attempts && hot_count > 0) {{
        int ordinary_slots = depth - (force_a ? requested_a : 0);
        if (ordinary_slots > 0) {{
            int selected_slot = (int)(stage2_rng_next(&state) % (uint)ordinary_slots);
            for (int slot = 0; slot < depth; slot++) {{
                int is_a_slot = force_a && (slot == a_pos0 || slot == a_pos1);
                if (!is_a_slot) {{
                    if (selected_slot == 0) {{ hot_position = slot; break; }}
                    selected_slot--;
                }}
            }}
        }}
    }}

    int remaining = 31;
    int serialized_len = 0;
    int selected_a0 = -1, selected_a1 = -1;
    for (int slot = 0; slot < depth; slot++) {{
        int is_a_slot = force_a && (slot == a_pos0 || slot == a_pos1);
        int future_a = 0;
        if (force_a) {{
            if (a_pos0 > slot) future_a++;
            if (a_pos1 > slot) future_a++;
        }}
        int slots_after = depth - slot - 1;
        int future_ordinary = slots_after - future_a;
        int reserve;
        int atom = -1;
        int atom_cost = 0;

        if (is_a_slot) {{
            reserve = future_a * min_a_cost + future_ordinary * min_ordinary_cost;
            int cap = remaining - reserve;
            for (int retry = 0; retry < 17; retry++) {{
                if (slot == hot_a_position && hot_a_count > 0)
                    atom = stage2_pick_atom(hot_a_atoms, hot_a_prefix, cap, &state, &atom_cost);
                else
                    atom = stage2_pick_atom(a_atoms, a_prefix, cap, &state, &atom_cost);
                if (atom < 0 || (atom != selected_a0 && atom != selected_a1)) break;
            }}
        }} else {{
            if (force_a) reserve = future_a * min_a_cost + future_ordinary * min_ordinary_cost;
            else reserve = slots_after * sampler_min_cost;
            int cap = remaining - reserve;
            if (slot == hot_position) {{
                atom = stage2_pick_atom(hot_atoms, hot_prefix, cap, &state, &atom_cost);
                if (atom < 0) {{
                    if (sampler_uses_ordinary)
                        atom = stage2_pick_atom(ordinary_atoms, ordinary_prefix, cap, &state, &atom_cost);
                    else
                        atom = stage2_pick_atom(all_atoms, all_prefix, cap, &state, &atom_cost);
                }}
            }} else {{
                if (sampler_uses_ordinary)
                    atom = stage2_pick_atom(ordinary_atoms, ordinary_prefix, cap, &state, &atom_cost);
                else
                    atom = stage2_pick_atom(all_atoms, all_prefix, cap, &state, &atom_cost);
            }}
        }}
        if (atom < 0 || atom_cost < 1 || atom_cost > remaining) return;
        if (slot > 0) serialized_len++;
        serialized_len += rule_lengths[atom];
        if (serialized_len > MAX_CHAIN_STRING_LEN - 1) return;
        row[slot] = atom;
        remaining -= atom_cost;
        if (is_a_slot) {{
            if (selected_a0 < 0) selected_a0 = atom;
            else selected_a1 = atom;
        }}
    }}
    out_depths[gid] = depth;

    // Device-side open-addressing deduplication. The table stores a global
    // persistent-row index, so comparisons remain valid across generator
    // launches. 0 means empty; UINT_MAX is a short-lived insertion lock.
    mem_fence(CLK_GLOBAL_MEM_FENCE);
    uint hash = 2166136261U ^ (uint)depth;
    for (int slot = 0; slot < depth; slot++) {{
        hash ^= (uint)row[slot];
        hash *= 16777619U;
    }}
    if (hash == 0U) hash = 1U;
    uint slot_index = hash & (uint)(dedup_table_size - 1);
    int inserted = 0;
    for (int probe = 0; probe < dedup_table_size; probe++) {{
        uint previous = atomic_cmpxchg(dedup_table + slot_index, 0U, 0xFFFFFFFFU);
        if (previous == 0U) {{
            uint persistent_index = atomic_inc(unique_count);
            if (persistent_index >= (uint)persistent_capacity) {{
                atomic_xchg(dedup_table + slot_index, 0U);
                out_depths[gid] = 0;
                return;
            }}
            persistent_depths[persistent_index] = depth;
            for (int slot = 0; slot < max_depth; slot++) {{
                persistent_sequences[(long)persistent_index * max_depth + slot] =
                    (slot < depth) ? row[slot] : -1;
            }}
            mem_fence(CLK_GLOBAL_MEM_FENCE);
            atomic_xchg(dedup_table + slot_index, persistent_index + 1U);
            inserted = 1;
            break;
        }}
        if (previous == 0xFFFFFFFFU) {{
            // Another work-item owns this slot. Wait until it publishes its
            // persistent row before comparing the actual full sequence.
            do {{ previous = atomic_add(dedup_table + slot_index, 0U); }}
            while (previous == 0xFFFFFFFFU);
        }}
        if (previous != 0U) {{
            int previous_index = (int)previous - 1;
            int equal = previous_index >= 0 && persistent_depths[previous_index] == depth;
            for (int slot = 0; slot < depth && equal; slot++) {{
                if (persistent_sequences[(long)previous_index * max_depth + slot] != row[slot]) equal = 0;
            }}
            if (equal) {{
                out_depths[gid] = 0;
                return;
            }}
        }}
        slot_index = (slot_index + 1U) & (uint)(dedup_table_size - 1);
    }}
    if (!inserted) out_depths[gid] = 0;
}}

// Compact only Bloom-positive, deduplicated candidates before the small D2H
// transfer. The host never receives the full generated Stage-2 candidate set.
__kernel void compact_stage2_positive_chains(
    __global const int *sequences, __global const int *depths,
    __global const int *hit_counts, const int candidate_count,
    const int max_depth, __global int *compact_sequences,
    __global int *compact_depths, __global int *compact_counts,
    __global volatile uint *compact_count)
{{
    int gid = (int)get_global_id(0);
    if (gid >= candidate_count || depths[gid] <= 0 || hit_counts[gid] <= 0) return;
    uint output_index = atomic_inc(compact_count);
    if (output_index >= (uint)candidate_count) return;
    int depth = depths[gid];
    compact_depths[output_index] = depth;
    compact_counts[output_index] = hit_counts[gid];
    for (int slot = 0; slot < max_depth; slot++) {{
        compact_sequences[(long)output_index * max_depth + slot] =
            (slot < depth) ? sequences[(long)gid * max_depth + slot] : -1;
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

// Deterministic Stage-S Cartesian family expansion.  The host supplies only
// per-slot token choices and compact descriptor metadata; this kernel maps a
// candidate ordinal to its exact atom-index sequence without constructing any
// Python rule strings or materializing the Cartesian products in host RAM.
__kernel void generate_stage_s_seed_batch_gpu(
    __global const int *choice_values,
    __global const int *slot_choice_offsets,
    __global const int *slot_choice_counts,
    __global const int *descriptor_slot_offsets,
    __global const int *descriptor_depths,
    __global const ulong *descriptor_prefix,
    const int descriptor_count, const ulong candidate_start, const ulong candidate_stride,
    const int candidate_count, const int max_depth,
    __global const int *rule_lengths,
    __global int *out_sequences, __global int *out_depths)
{{
    int gid = (int)get_global_id(0);
    if (gid >= candidate_count) return;
    __global int *row = out_sequences + (long)gid * max_depth;
    for (int slot = 0; slot < max_depth; slot++) row[slot] = -1;
    out_depths[gid] = 0;

    ulong candidate = candidate_start + (ulong)gid * candidate_stride;
    int low = 0, high = descriptor_count;
    while (low < high) {{
        int mid = low + ((high - low) >> 1);
        if (descriptor_prefix[mid + 1] <= candidate) low = mid + 1;
        else high = mid;
    }}
    int descriptor = low;
    if (descriptor >= descriptor_count) return;

    int depth = descriptor_depths[descriptor];
    if (depth < 1 || depth > max_depth) return;
    ulong ordinal = candidate - descriptor_prefix[descriptor];
    int first_slot = descriptor_slot_offsets[descriptor];
    int serialized_len = depth - 1;
    for (int slot = 0; slot < depth; slot++) {{
        int slot_index = first_slot + slot;
        int radix = slot_choice_counts[slot_index];
        if (radix <= 0) return;
        int selected = (int)(ordinal % (ulong)radix);
        ordinal /= (ulong)radix;
        int atom = choice_values[slot_choice_offsets[slot_index] + selected];
        if (atom < 0) return;
        serialized_len += rule_lengths[atom];
        row[slot] = atom;
    }}
    // Match the source rule-line bound before it reaches the chain kernel.
    if (serialized_len > MAX_CHAIN_STRING_LEN - 1) {{
        for (int slot = 0; slot < max_depth; slot++) row[slot] = -1;
        return;
    }}
    out_depths[gid] = depth;
}}

// Date and extended date/special families (Stage-S E/Q). The host uploads
// only a compact table of unique numeric date values and a few family
// descriptors. Each work-item expands one date/option tuple directly into
// atomic rule indices, keeping the large candidate inventory on the device.
__kernel void generate_stage_s_date_batch_gpu(
    __global const uchar *date_digits,
    __global const int *descriptor_date_starts,
    __global const int *descriptor_date_counts,
    __global const int *descriptor_date_lengths,
    __global const int *descriptor_modes,
    __global const int *descriptor_prefix_counts,
    __global const int *descriptor_auxa_offsets,
    __global const int *descriptor_auxa_counts,
    __global const int *descriptor_auxb_offsets,
    __global const int *descriptor_auxb_counts,
    __global const ulong *descriptor_prefix,
    __global const int *auxa_values,
    __global const int *auxb_values,
    __global const int *digit_prefix_ids,
    __global const int *digit_suffix_ids,
    __global const int *bracket_ids,
    const int descriptor_count,
    const ulong candidate_start,
    const ulong candidate_stride,
    const int candidate_count,
    const int max_depth,
    __global const int *rule_lengths,
    __global int *out_sequences,
    __global int *out_depths)
{{
    int gid = (int)get_global_id(0);
    if (gid >= candidate_count) return;
    __global int *row = out_sequences + (long)gid * max_depth;
    for (int i = 0; i < max_depth; i++) row[i] = -1;
    out_depths[gid] = 0;

    ulong candidate = candidate_start + (ulong)gid * candidate_stride;
    int low = 0, high = descriptor_count;
    while (low < high) {{
        int mid = low + ((high - low) >> 1);
        if (descriptor_prefix[mid + 1] <= candidate) low = mid + 1;
        else high = mid;
    }}
    int descriptor = low;
    if (descriptor >= descriptor_count) return;

    int date_count = descriptor_date_counts[descriptor];
    int date_len = descriptor_date_lengths[descriptor];
    int mode = descriptor_modes[descriptor];
    int prefix_count = descriptor_prefix_counts[descriptor];
    int auxa_count = descriptor_auxa_counts[descriptor];
    int auxb_count = descriptor_auxb_counts[descriptor];
    if (date_count <= 0 || date_len < 4 || date_len > 8 || auxa_count <= 0 || auxb_count <= 0) return;

    ulong ordinal = candidate - descriptor_prefix[descriptor];
    ulong options_per_date = (ulong)auxa_count * (ulong)auxb_count;
    int date_offset = (int)(ordinal / options_per_date);
    ulong option = ordinal % options_per_date;
    if (date_offset < 0 || date_offset >= date_count) return;
    int auxa_index = (int)(option / (ulong)auxb_count);
    int auxb_index = (int)(option % (ulong)auxb_count);
    int auxa = auxa_values[descriptor_auxa_offsets[descriptor] + auxa_index];
    int auxb = auxb_values[descriptor_auxb_offsets[descriptor] + auxb_index];

    int depth = date_len;
    if (mode == 2 || mode == 3) depth += 1;
    else if (mode == 10 || mode == 11 || mode == 12) depth += 2;
    else if (mode == 4 || mode == 5) depth += prefix_count;
    else if (mode >= 6 && mode <= 9) depth += 1;
    if (depth < 2 || depth > max_depth) return;

    int pos = 0;
    if (mode == 2 || mode == 3 || mode == 11 || mode == 12) row[pos++] = auxa;
    if (mode == 7 || mode == 9 || mode == 10) row[pos++] = auxa;
    else if (mode == 12) row[pos++] = auxb;
    if (mode == 4 || mode == 5) {{
        for (int i = 0; i < prefix_count; i++) {{
            int bit = (auxa >> i) & 1;
            row[pos++] = bracket_ids[bit];
        }}
    }}

    // Prefix-oriented forms reverse the date and use ^digit atoms.
    int prefix_mode = (mode == 1 || mode == 3 || mode == 5 || mode == 7 || mode == 9 || mode == 12);
    int date_index = descriptor_date_starts[descriptor] + date_offset;
    for (int i = 0; i < date_len; i++) {{
        int source_pos = prefix_mode ? (date_len - 1 - i) : i;
        int digit = (int)date_digits[(long)date_index * 8 + source_pos];
        if (digit < 0 || digit > 9) {{
            for (int j = 0; j < max_depth; j++) row[j] = -1;
            return;
        }}
        row[pos++] = prefix_mode ? digit_prefix_ids[digit] : digit_suffix_ids[digit];
    }}

    // Suffix/prefix special variants and the sampled Q6/Q7 combinations.
    if (mode == 6 || mode == 8) row[pos++] = auxa;
    else if (mode == 10 || mode == 11) row[pos++] = auxb;

    if (pos != depth) {{
        for (int j = 0; j < max_depth; j++) row[j] = -1;
        return;
    }}
    int serialized_len = depth - 1;
    for (int i = 0; i < depth; i++) {{
        int atom = row[i];
        if (atom < 0) {{
            for (int j = 0; j < max_depth; j++) row[j] = -1;
            return;
        }}
        serialized_len += rule_lengths[atom];
    }}
    if (serialized_len > MAX_CHAIN_STRING_LEN - 1) {{
        for (int i = 0; i < max_depth; i++) row[i] = -1;
        return;
    }}
    out_depths[gid] = depth;
}}

// Count-only variant for Stage S and Stage 2 exact verification.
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

// Build CELF's indexed TARGET hash table entirely in device memory. The
// slot-ID array is initialized to -1 before this kernel runs. A 32-bit CAS
// claims each slot; the 64-bit FNV fingerprint and reverse target->slot map
// are written by the winning work-item. Kernel completion is the publication
// barrier before any lookup kernel consumes these arrays.
__kernel void celf_build_target_hash_table(
    __global const uchar *target_bytes,
    __global const ulong *target_offsets,
    __global const int *target_lengths,
    __global ulong *target_hashes,
    volatile __global int *slot_target_ids,
    __global int *target_slots,
    __global int *build_stats,
    const int target_count,
    const uint table_mask,
    const int max_record_len)
{{
    uint target_id = (uint)get_global_id(0);
    if (target_id >= (uint)target_count) return;
    int record_len = target_lengths[target_id];
    if (record_len <= 0 || record_len > max_record_len) return;

    atomic_inc((volatile __global int *)(build_stats + 2)); // eligible rows
    ulong offset = target_offsets[target_id];
    ulong key = (ulong)14695981039346656037UL;
    for (int i = 0; i < record_len; i++) {{
        key ^= (ulong)target_bytes[offset + (ulong)i];
        key *= (ulong)1099511628211UL;
    }}

    uint slot = (uint)(celf_mix64(key) & (ulong)table_mask);
    for (uint probe = 0U; probe <= table_mask; probe++) {{
        int previous = atomic_cmpxchg(
            (volatile __global int *)(slot_target_ids + slot), -1, (int)target_id);
        if (previous == -1) {{
            target_hashes[slot] = key;
            target_slots[target_id] = (int)slot;
            atomic_inc((volatile __global int *)(build_stats + 0)); // inserted
            return;
        }}
        slot = (slot + 1U) & table_mask;
    }}
    atomic_inc((volatile __global int *)(build_stats + 1)); // insertion failures
}}

// Derive the immutable occupied bitmap from the finished slot-ID table. One
// work-item owns a complete 32-slot word, so no atomics are needed here.
__kernel void celf_build_occupied_bitmap(
    __global const int *slot_target_ids,
    __global uint *occupied,
    const int table_size,
    const int bitmap_words)
{{
    int word_index = (int)get_global_id(0);
    if (word_index >= bitmap_words) return;
    uint bits = 0U;
    uint base_slot = (uint)word_index * 32U;
    for (uint bit = 0U; bit < 32U; bit++) {{
        uint slot = base_slot + bit;
        if (slot < (uint)table_size && slot_target_ids[slot] >= 0)
            bits |= (1U << bit);
    }}
    occupied[word_index] = bits;
}}

// Map scored table slots back to original target IDs without keeping a
// table-sized slot->ID mirror in host RAM.
__kernel void celf_gather_target_ids(
    __global const int *slot_target_ids,
    __global const int *slots,
    __global int *target_ids_out,
    const int count,
    const int table_size)
{{
    int gid = (int)get_global_id(0);
    if (gid >= count) return;
    int slot = slots[gid];
    target_ids_out[gid] = (slot >= 0 && slot < table_size) ? slot_target_ids[slot] : -1;
}}

// Clear active bits by original target ID using the GPU-resident reverse map.
__kernel void celf_clear_active_target_ids(
    __global uint *active,
    __global const int *target_slots,
    __global const int *target_ids,
    const int count,
    const int target_count)
{{
    int gid = (int)get_global_id(0);
    if (gid >= count) return;
    int target_id = target_ids[gid];
    if (target_id < 0 || target_id >= target_count) return;
    int slot = target_slots[target_id];
    if (slot < 0) return;
    uint slot_u = (uint)slot;
    uint mask = 1U << (slot_u & 31U);
    atomic_and((volatile __global int *)(active + (slot_u >> 5)), (int)(~mask));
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
