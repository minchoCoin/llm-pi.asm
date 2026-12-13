#include "qwen.h"
#include "unicode.h"

extern const uint8_t tokenizer[];
typedef struct { uint64_t key; uint32_t token, rank; } Merge;
static const void *section(int n) {
    return tokenizer + ((const uint64_t *)tokenizer)[n];
}

static void decode(unsigned id) {
    const unsigned *offset = section(1);
    const uint8_t *bytes = section(2);
    for (unsigned i = offset[id]; i < offset[id+1]; i++) {
        unsigned c = bytes[i];
        if (c == '\n' || c == '\t' || (c >= 32 && c != 127)) write_byte(c);
    }
}

static const Merge *lookup(uint64_t key) {
    const Merge *table = section(3);
    unsigned slot = (key * 0x9e3779b97f4a7c15ULL) >> 45;
    while (table[slot].rank != UINT32_MAX) {
        if (table[slot].key == key) return table + slot;
        slot = (slot+1) & 0x7ffff;
    }
    return NULL;
}

static int bpe(unsigned *ids, const uint8_t *s, int n) {
    const unsigned *byte_id = section(0);
    for (int i = 0; i < n; i++) ids[i] = byte_id[s[i]];
    for (;;) {
        unsigned rank = UINT32_MAX, token = 0;
        int at = -1;
        for (int i = 1; i < n; i++) {
            const Merge *m = lookup(((uint64_t)ids[i-1] << 32) | ids[i]);
            if (m && m->rank < rank) {
                rank = m->rank;
                token = m->token;
                at = i;
            }
        }
        if (at < 0) return n;
        ids[at-1] = token;
        n--;
        for (int i = at; i < n; i++) ids[i] = ids[i+1];
    }
}

static int contains(const unsigned *ranges, int pairs, unsigned c) {
    int low = 0;
    while (low < pairs) {
        int m = (low+pairs)/2;
        if (c < ranges[2*m]) pairs = m;
        else if (c > ranges[2*m+1]) low = m+1;
        else return 1;
    }
    return 0;
}

enum { OTHER, LETTER, NUMBER, SPACE, LIMIT = 4096, MAX_REPLY = 1024 };
// One token per byte in the worst case, plus the template and final END/LF.
_Static_assert(LIMIT + 16 + MAX_REPLY + 2 <= CTX, "Turn exceeds empty context");
#define IN(table, c) contains(table, sizeof(table)/sizeof(unsigned)/2, c)
static int category(unsigned c) {
    if (IN(letter,c)) return LETTER;
    if (IN(number,c)) return NUMBER;
    if (IN(space,c)) return SPACE;
    return OTHER;
}

// Single-line version of the Qwen2/3 pre-tokenizer. Split before BPE so
// digit runs, contractions and leading spaces follow the chat vocabulary.
static int encode(unsigned *ids, const uint8_t *text, int len) {
    uint16_t start[LIMIT+1];
    uint8_t type[LIMIT];
    int chars = 0;
    for (int i = 0; i < len;) {
        start[chars] = i;
        unsigned c = text[i++];
        if (c >= 128) {
            int n = c < 194 ? 0 : c < 224 ? 1 : c < 240 ? 2 : c < 245 ? 3 : 0;
            if (!n || i+n > len) return -1;
            c &= 127 >> (n+1);
            for (int j = 0; j < n; j++) {
                if ((text[i]&192) != 128) return -1;
                c = (c<<6) | (text[i++]&63);
            }
            if ((n == 2 && c < 2048) || (n == 3 && c < 65536) ||
                (c >= 0xd800 && c <= 0xdfff) || c > 0x10ffff) return -1;
        }
        type[chars++] = category(c);
    }
    start[chars] = len;
    int count = 0;
    for (int i = 0; i < chars;) {
        int end = i+1, p = start[i];
        if (text[p] == '\'' && p+1 < len) {
            int a = text[p+1] | 32, b = p+2 < len ? text[p+2] | 32 : 0;
            if (a=='s' || a=='t' || a=='m' || a=='d') end++;
            if (((a=='r' || a=='v') && b=='e') || (a=='l' && b=='l')) end += 2;
        }
        if (end == i+1 && type[i] != NUMBER) {
            if (type[i] == LETTER || (end < chars && type[end] == LETTER)) {
                while (end < chars && type[end] == LETTER) end++;
            } else if (type[i] == OTHER || (text[p]==' ' && end < chars && type[end]==OTHER)) {
                while (end < chars && type[end] == OTHER) end++;
            } else {
                while (end < chars && type[end] == SPACE) end++;
                if (end < chars && end > i+1) end--;
            }
        }
        count += bpe(ids+count, text+p, start[end]-p);
        i = end;
    }
    return count;
}

// The terminal advances two cells for Hangul syllables and common CJK text.
static int double_width(const uint8_t *s, int bytes) {
    if (bytes != 3) return 0;
    unsigned c = ((s[0] & 15) << 12) | ((s[1] & 63) << 6) | (s[2] & 63);
    return (c >= 0x1100 && c <= 0x115f) || (c >= 0x3000 && c <= 0x318f) ||
           (c >= 0x3400 && c <= 0x9fff) || (c >= 0xac00 && c <= 0xd7a3) ||
           (c >= 0xf900 && c <= 0xfaff) || (c >= 0xff01 && c <= 0xff60);
}

static int readline(uint8_t *s) {
    static int cr;
    int n = 0, overflow = 0;
    for (;;) {
        int c = poll_byte();
        if (c < 0) continue;
        if (cr && c == '\n') { cr = 0; continue; }
        cr = c == '\r';
        if (cr || c == '\n') {
            write_byte('\n');
            return overflow ? -1 : n;
        }
        if (c == 8 || c == 127) {
            if (n) {
                int end = n;
                do { n--; } while (n && (s[n]&192)==128);
                if (double_width(s+n, end-n)) print("\b \b");
                print("\b \b");
            }
        } else if (c >= 32) {
            if (n == LIMIT) overflow = 1;
            else { s[n++] = c; write_byte(c); }
        }
    }
}

static void print_uint(uint64_t whole) {
    char digits[20];
    int n = 0;
    do {
        digits[n++] = '0' + whole % 10;
        whole /= 10;
    } while (whole);
    while (n) write_byte(digits[--n]);
}

// Fixed-point hundredths keep slow replies readable without a printf runtime.
static void rate(unsigned tokens, uint64_t elapsed, uint64_t hz) {
    uint64_t hundredths = elapsed ? (tokens * hz * 100 + elapsed/2) / elapsed : 0;
    print_uint(hundredths / 100);
    write_byte('.');
    write_byte('0' + hundredths / 10 % 10);
    write_byte('0' + hundredths % 10);
    print("t/s");
}

static void report(unsigned prompt, unsigned reply, uint64_t prefill,
                   uint64_t decode_time, unsigned pos) {
    extern const uint8_t _start[], __kernel_end[];
    size_t kernel = (uintptr_t)__kernel_end - (uintptr_t)_start;
    size_t bytes = kernel + model_bytes() + pos * kv_bytes_per_token();
    uint64_t hz = timer_hz();
    print(" (p ");
    rate(prompt, prefill, hz);
    print(", d ");
    rate(reply, decode_time, hz);
    print(" t ");
    rate(prompt + reply, prefill + decode_time, hz);
    print(" mem ");
    print_uint((bytes + 500000) / 1000000);
    print("MB)\n");
}

static int command(const uint8_t *line, int len, const char *name) {
    for (int i = 0; i < len; i++)
        if (!name[i] || line[i] != name[i]) return 0;
    return !name[len];
}

void chat(void) {
    unsigned pos = 0;
    print("Ready. /reset clears history.\n");
    for (;;) {
        static uint8_t line[LIMIT];
        static unsigned ids[LIMIT+16];
        print("\nYou> ");
        int len = readline(line);
        if (!len) continue;
        if (len < 0) { print("Input exceeds 4096 bytes.\n"); continue; }
        if (command(line, len, "/reset")) {
            pos = 0;
            print("History cleared.\n");
            continue;
        }
        ids[0] = START;
        ids[1] = 872;
        ids[2] = 198;
        int n = encode(ids+3, line, len);
        if (n < 0) { print("Invalid UTF-8.\n"); continue; }
        n += 3;
        // End user turn, open assistant turn with an empty thinking block.
        const unsigned suffix[] = {END,198,START,77091,198,151667,271,151668,271};
        for (unsigned i = 0; i < sizeof suffix / sizeof *suffix; i++) ids[n++] = suffix[i];
        if (pos+n+MAX_REPLY+2 > CTX) {
            print("Context full. History cleared.\n");
            pos = 0;
        }
        print("Qwen> ");
        int next = END;
        uint64_t start = ticks();
        for (int i = 0; i < n; i++) next = forward(ids[i], pos++, i+1 == n);
        uint64_t ready = ticks();
        int left = MAX_REPLY;
        while (next < EOT && left) {
            decode(next);
            next = forward(next, pos++, --left != 0);
        }
        uint64_t end = ticks();
        if (!left) print(" [reply limit]");
        forward(END, pos++, 0);
        forward(198, pos++, 0);
        report(n, MAX_REPLY - left, ready - start, end - ready, pos);
    }
}
