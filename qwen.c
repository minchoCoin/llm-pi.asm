#include "qwen.h"
#include <arm_acle.h>
#include <arm_neon.h>

typedef struct { unsigned offset, stride, type; } Matrix;
typedef struct {
    unsigned input_norm, q_norm, k_norm, post_norm;
    Matrix q, k, v, o, gate, up, down;
} Layer;
#include "model.h"

int verify_model(void) {
    unsigned crc = ~0u, i = 0;
    for (; i + 8 <= MODEL_SIZE; i += 8)
        crc = __crc32d(crc, *(const uint64_t *)(MODEL + i));
    for (; i < MODEL_SIZE; i++) crc = __crc32b(crc, MODEL[i]);
    return ~crc == MODEL_CRC;
}

static float half(const uint8_t *p) {
    return *(const __fp16 *)p;
}

// Quantize activations once per projection group, shared by all cores.
typedef struct {
    int8_t x[FF];
    float scale[FF / 32];
    int sum[FF / 32];
} Activation;

static void quantize(Activation *a, const float *x, int n) {
    for (int i = 0; i < n; i += 32) {
        float max = 0;
        for (int j = 0; j < 32; j++)
            max = __builtin_fmaxf(max, __builtin_fabsf(x[i+j]));
        a->scale[i/32] = max / 127;
        float inv = max ? 127 / max : 0;
        int sum = 0;
        for (int j = 0; j < 32; j++) {
            int q = (int)__builtin_nearbyintf(x[i+j] * inv);
            a->x[i+j] = q;
            sum += q;
        }
        a->sum[i/32] = sum;
    }
}

// GGML Q4_K has 8 affine groups per 256 weights. The upper four
// scales and minima borrow the top two bits of the first eight bytes.
static inline void scales4(const uint8_t *s, int j, int *sc, int *mn) {
    *sc = j < 4 ? s[j] & 63 : (s[j+4] & 15) | ((s[j-4] >> 6) << 4);
    *mn = j < 4 ? s[j+4] & 63 : (s[j+4] >> 4) | ((s[j] >> 6) << 4);
}

static inline float dot4(const uint8_t *p, const Activation *a, int n) {
    float total = 0;
    for (int i = 0; i < n; i += 256, p += 144) {
        const uint8_t *s = p + 4;
        float d = half(p), m = half(p+2);
        for (int j = 0; j < 8; j++) {
            int sc, mn;
            scales4(s, j, &sc, &mn);
            int b = i/32 + j;
            int32x4_t acc = vdupq_n_s32(0);
            for (int k = 0; k < 32; k += 16) {
                uint8x16_t q = vld1q_u8(p + 16 + (j/2)*32 + k);
                q = j & 1 ? vshrq_n_u8(q, 4) : vandq_u8(q, vdupq_n_u8(15));
                acc = vdotq_s32(acc, vreinterpretq_s8_u8(q), vld1q_s8(a->x + b*32 + k));
            }
            total += a->scale[b] * (d * sc * vaddvq_s32(acc) - m * mn * a->sum[b]);
        }
    }
    return total;
}

// GGML Q6_K stores 128 low-nibble bytes, 64 high-bit bytes,
// sixteen signed scales and a half-precision multiplier.
static inline int8x16_t unpack6(const uint8_t *p, int j, int k) {
    uint8x16_t lo = vld1q_u8(p + (j/4)*64 + (j&1)*32 + k);
    uint8x16_t hi = vld1q_u8(p + 128 + (j/4)*32 + k);
    lo = j & 2 ? vshrq_n_u8(lo, 4) : vandq_u8(lo, vdupq_n_u8(15));
    hi = vshlq_u8(hi, vdupq_n_s8(-2*(j&3)));
    hi = vshlq_n_u8(vandq_u8(hi, vdupq_n_u8(3)), 4);
    return vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo, hi)), vdupq_n_s8(32));
}

static inline float dot6(const uint8_t *p, const Activation *a, int n) {
    float total = 0;
    for (int i = 0; i < n; i += 256, p += 210) {
        const int8_t *s = (const int8_t *)(p + 192);
        float sum = 0;
        for (int j = 0; j < 8; j++) {
            int b = i/32 + j, pair = 0;
            for (int k = 0; k < 32; k += 16) {
                int32x4_t dot = vdotq_s32(vdupq_n_s32(0), unpack6(p,j,k),
                                          vld1q_s8(a->x + b*32 + k));
                pair += s[j*2+k/16] * vaddvq_s32(dot);
            }
            sum += a->scale[b] * pair;
        }
        total += half(p+208) * sum;
    }
    return total;
}

static void embed(float *x, unsigned id) {
    const uint8_t *p = MODEL + embedding.offset + id * embedding.stride;
    if (embedding.type == 12) {
        for (int i = 0; i < DIM; i += 256, p += 144) {
            for (int j = 0; j < 8; j++) {
                int sc, mn;
                scales4(p+4, j, &sc, &mn);
                for (int k = 0; k < 32; k++) {
                    int q = (p[16 + j/2*32 + k] >> (4*(j&1))) & 15;
                    x[i+32*j+k] = half(p)*sc*q - half(p+2)*mn;
                }
            }
        }
        return;
    }
    for (int i = 0; i < DIM; i += 256, p += 210) {
        const int8_t *s = (const int8_t *)(p+192);
        for (int j = 0; j < 16; j++) {
            int8_t v[16];
            vst1q_s8(v, unpack6(p, j/2, (j&1)*16));
            for (int k = 0; k < 16; k++)
                x[i+16*j+k] = v[k] * s[j] * half(p+208);
        }
    }
}

static float exp_fast(float x) {
    if (x < -80) return 0;
    if (x > 80) x = 80;
    int n = (int)__builtin_nearbyintf(x * 1.44269504f);
    float r = x - n * 0.69314718f;
    union { uint32_t bits; float f; } factor = { (unsigned)(n+127) << 23 };
    return factor.f * (1+r*(1+r*(0.5f+r*(1/6.f+r*(1/24.f+r/120.f)))));
}

// Keep GCC from folding the distance between a relocated buffer and the
// fixed GGUF mapping into an absolute pointer in the final norm loop.
static __attribute__((noinline)) void norm(float *out, const float *x, int n, unsigned offset) {
    const float *w = (const float *)(MODEL + offset);
    float sum = 0;
    for (int i = 0; i < n; i++) sum += x[i]*x[i];
    float inv = 1 / __builtin_sqrtf(sum/n + 1e-6f);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

extern const float rope[CTX][HEAD/2][2];
static void rotate(float *x, int pos) {
    for (int i = 0; i < HEAD/2; i++) {
        float c = rope[pos][i][0], s = rope[pos][i][1];
        float a = x[i], b = x[i+HEAD/2];
        x[i] = a*c - b*s;
        x[i+HEAD/2] = a*s + b*c;
    }
}

// Store consecutive positions of each KV head together. This fixed RAM
// window stays put if the firmware relocates the kernel. Each position
// is overwritten before use, so a history reset only rewinds the cursor.
typedef struct { __fp16 k[HEAD], v[HEAD]; } Entry;
typedef Entry History[KV/HEAD][CTX];
static History *const cache = (History *)KV_BASE;
_Static_assert(sizeof(History) * LAYERS <= (1UL << 30), "KV cache exceeds mapped RAM");
size_t kv_bytes_per_token(void) { return sizeof(History) * LAYERS / CTX; }
size_t model_bytes(void) { return MODEL_SIZE; }

static float key[KV], value[KV], scores[CORES][CTX];
static float state[DIM], tmp[DIM], query[Q], attention[Q], gate[FF], up[FF];
static float logits[END+1];
static Activation act;
typedef struct { const Layer *layer; History *history; unsigned pos; } Step;

static void project(unsigned core, Matrix w, float *out, int rows, int cols) {
    int end = rows*(core+1)/CORES;
    for (int r = rows*core/CORES; r < end; r++) {
        const uint8_t *p = MODEL + w.offset + r*w.stride;
        out[r] = w.type == 12 ? dot4(p, &act, cols) : dot6(p, &act, cols);
    }
}

static void qkv(unsigned core, void *data) {
    Step *step = data;
    const Layer *l = step->layer;
    project(core, l->q, query, Q, DIM);
    project(core, l->k, key, KV, DIM);
    project(core, l->v, value, KV, DIM);
}

// Assign each pair of query heads to the owner of its KV head.
static void attend(unsigned core, void *data) {
    Step *step = data;
    unsigned pos = step->pos;
    float *score = scores[core];
    for (unsigned h = core; h < KV/HEAD; h += CORES) {
        Entry *history = (*step->history)[h];
        float *k = key + h*HEAD;
        norm(k, k, HEAD, step->layer->k_norm);
        rotate(k, pos);
        // Normalize and rotate in FP32 before rounding to cache precision.
        for (int i = 0; i < HEAD; i++) {
            history[pos].k[i] = k[i];
            history[pos].v[i] = value[h*HEAD+i];
        }
        for (unsigned g = 2*h; g < 2*h+2; g++) {
            float *q = query + g*HEAD, *out = attention + g*HEAD;
            norm(q, q, HEAD, step->layer->q_norm);
            rotate(q, pos);
            float max = -1e30f;
            for (unsigned t = 0; t <= pos; t++) {
                float dot = 0;
                for (int i = 0; i < HEAD; i++) dot += q[i]*history[t].k[i];
                score[t] = dot * 0.08838834765f;
                if (score[t] > max) max = score[t];
            }
            for (int i = 0; i < HEAD; i++) out[i] = 0;
            float sum = 0;
            for (unsigned t = 0; t <= pos; t++) {
                float weight = exp_fast(score[t] - max);
                sum += weight;
                for (int i = 0; i < HEAD; i++) out[i] += weight*history[t].v[i];
            }
            for (int i = 0; i < HEAD; i++) out[i] /= sum;
        }
    }
}

typedef struct { Matrix w; int cols; } Projection;
static void residual(unsigned core, void *data) {
    const Projection *p = data;
    project(core, p->w, tmp, DIM, p->cols);
    for (unsigned i = core*DIM/CORES; i < (core+1)*DIM/CORES; i++) state[i] += tmp[i];
}

static void swiglu(unsigned core, void *data) {
    const Layer *l = data;
    project(core, l->gate, gate, FF, DIM);
    project(core, l->up, up, FF, DIM);
    for (unsigned i = core*FF/CORES; i < (core+1)*FF/CORES; i++)
        gate[i] *= up[i] / (1 + exp_fast(-gate[i]));
}

static void classify(unsigned core, void *unused) {
    (void)unused;
    project(core, output, logits, END+1, DIM);
}

int forward(unsigned token, unsigned pos, int predict) {
    embed(state, token);
    for (int i = 0; i < LAYERS; i++) {
        const Layer *l = &layers[i];
        Step step = {l, &cache[i], pos};
        norm(tmp, state, DIM, l->input_norm);
        quantize(&act, tmp, DIM);
        parallel(qkv, &step);
        parallel(attend, &step);
        quantize(&act, attention, Q);
        parallel(residual, &(Projection){l->o, Q});
        norm(tmp, state, DIM, l->post_norm);
        quantize(&act, tmp, DIM);
        parallel(swiglu, (void *)l);
        quantize(&act, gate, FF);
        parallel(residual, &(Projection){l->down, FF});
    }
    if (!predict) return 0;
    norm(tmp, state, DIM, final_norm);
    quantize(&act, tmp, DIM);
    parallel(classify, NULL);
    int best = END;
    for (int i = 0; i < EOT; i++)
        if (logits[i] > logits[best]) best = i;
    return logits[EOT] > logits[best] ? EOT : best;
}
