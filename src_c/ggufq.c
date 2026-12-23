/* ggufq: mlcodec-gguf's hot path. For one quantised tensor and a float reference of the same weights:
 *   gq_encode: block codes -> residuals against a prediction made from the block's own law (scales, mins) and the ref
 *   gq_decode: the inverse; the law bytes must already be in place in the output blocks
 *   gq_dequant: block values (used when a Q8_0 file is the reference, and by the tests)
 * The prediction is the same function in both directions and uses only IEEE single operations with no contraction
 * (build with -ffp-contract=off, no fast-math), so a container written on one machine rebuilds on any other.
 * Types use ggml's ids. Layouts follow ggml's block structs. Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md). */
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "ggufq_tables.h"

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

enum { T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q2_K = 10, T_Q3_K = 11,
       T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ4_XS = 23,
       T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ2_S = 22, T_IQ1_S = 19, T_IQ1_M = 29,
       T_IQ3_S_R = 121 };                             /* IQ3_S coded the codebook way (below); not a GGUF type id */

static const float KV4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static float h2f(const uint8_t *p) {
    uint32_t h = (uint32_t)p[0] | ((uint32_t)p[1] << 8), s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) {
        if (m == 0) f = s << 31;
        else { e = 113; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; f = (s << 31) | (e << 23) | (m << 13); }
    } else if (e == 31) f = (s << 31) | (255u << 23) | (m << 13);
    else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}

/* block bytes, weights per block, integer codes per block, code range */
static int tinfo(int t, int *bs, int *wpb, int *nc, int *lo, int *hi) {
    switch (t) {
    case T_Q8_0: *bs = 34; *wpb = 32; *lo = -128; *hi = 127; break;
    case T_Q4_0: *bs = 18; *wpb = 32; *lo = 0; *hi = 15; break;
    case T_Q4_1: *bs = 20; *wpb = 32; *lo = 0; *hi = 15; break;
    case T_Q5_0: *bs = 22; *wpb = 32; *lo = 0; *hi = 31; break;
    case T_Q5_1: *bs = 24; *wpb = 32; *lo = 0; *hi = 31; break;
    case T_IQ4_NL: *bs = 18; *wpb = 32; *lo = 0; *hi = 15; break;
    case T_Q2_K: *bs = 84; *wpb = 256; *lo = 0; *hi = 3; break;
    case T_Q3_K: *bs = 110; *wpb = 256; *lo = 0; *hi = 7; break;
    case T_Q4_K: *bs = 144; *wpb = 256; *lo = 0; *hi = 15; break;
    case T_Q5_K: *bs = 176; *wpb = 256; *lo = 0; *hi = 31; break;
    case T_Q6_K: *bs = 210; *wpb = 256; *lo = 0; *hi = 63; break;
    case T_IQ4_XS: *bs = 136; *wpb = 256; *lo = 0; *hi = 15; break;
    case T_IQ3_S: *bs = 110; *wpb = 256; *lo = 0; *hi = 511; break;
    case T_IQ2_XXS: *bs = 66; *wpb = 256; *lo = 0; *hi = 32 + 255; *nc = 224 + 32; return 0;     /* codebook types: */
    case T_IQ2_XS: *bs = 74; *wpb = 256; *lo = 0; *hi = 32 + 511; *nc = 224 + 32; return 0;      /* sign codes, then */
    case T_IQ2_S: *bs = 82; *wpb = 256; *lo = 0; *hi = 32 + 1023; *nc = 256 + 32; return 0;      /* one rank code a group */
    case T_IQ3_XXS: *bs = 98; *wpb = 256; *lo = 0; *hi = 16 + 255; *nc = 224 + 64; return 0;
    case T_IQ3_S_R: *bs = 110; *wpb = 256; *lo = 0; *hi = 16 + 511; *nc = 256 + 64; return 0;
    case T_IQ1_S: *bs = 50; *wpb = 256; *lo = 0; *hi = 64 + 2047; *nc = 8 + 32; return 0;       /* shift codes, then rank codes */
    case T_IQ1_M: *bs = 56; *wpb = 256; *lo = 0; *hi = 64 + 2047; *nc = 32 + 32; return 0;
    default: return -1;
    }
    *nc = (t == T_IQ3_S) ? 320 : *wpb;
    return 0;
}

EXPORT int gq_info(int t, int *out4) {            /* block bytes, weights, codes per block */
    int bs, wpb, nc, lo, hi;
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    out4[0] = bs; out4[1] = wpb; out4[2] = nc; out4[3] = hi;
    return 0;
}

/* ---------------------------------------------------------------- codes <-> code bytes */
static void get_codes(int t, const uint8_t *b, int16_t *q) {
    int w, j;
    switch (t) {
    case T_Q8_0: for (w = 0; w < 32; w++) q[w] = (int8_t)b[2 + w]; break;
    case T_Q4_0: case T_IQ4_NL: case T_Q4_1: {
        const uint8_t *qs = b + (t == T_Q4_1 ? 4 : 2);
        for (j = 0; j < 16; j++) { q[j] = qs[j] & 15; q[j + 16] = qs[j] >> 4; }
    } break;
    case T_Q5_0: case T_Q5_1: {
        const uint8_t *h = b + (t == T_Q5_1 ? 4 : 2), *qs = h + 4;
        uint32_t qh = (uint32_t)h[0] | ((uint32_t)h[1] << 8) | ((uint32_t)h[2] << 16) | ((uint32_t)h[3] << 24);
        for (j = 0; j < 16; j++) {
            q[j] = (qs[j] & 15) | (((qh >> j) & 1) << 4);
            q[j + 16] = (qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4);
        }
    } break;
    case T_Q2_K: case T_Q3_K: {
        const uint8_t *qs = b + (t == T_Q2_K ? 16 : 32), *hm = b;
        for (w = 0; w < 256; w++) {
            int n = w >> 7, jj = (w & 127) >> 5, l = w & 31;
            int v = (qs[n * 32 + l] >> (2 * jj)) & 3;
            if (t == T_Q3_K) v += ((hm[l] >> (4 * n + jj)) & 1) << 2;
            q[w] = (int16_t)v;
        }
    } break;
    case T_Q4_K: case T_Q5_K: {
        const uint8_t *qs = b + (t == T_Q4_K ? 16 : 48), *qh = b + 16;
        for (w = 0; w < 256; w++) {
            int g = w >> 6, l = w & 31, hi = (w >> 5) & 1;
            int v = hi ? (qs[g * 32 + l] >> 4) : (qs[g * 32 + l] & 15);
            if (t == T_Q5_K) v |= ((qh[l] >> (w >> 5)) & 1) << 4;
            q[w] = (int16_t)v;
        }
    } break;
    case T_Q6_K: {
        const uint8_t *ql = b, *qh = b + 128;
        for (w = 0; w < 256; w++) {
            int h = w >> 7, jj = (w & 127) >> 5, i = w & 31;
            int lo = (ql[h * 64 + (jj & 1) * 32 + i] >> (4 * (jj >> 1))) & 15;
            q[w] = (int16_t)(lo | (((qh[h * 32 + i] >> (2 * jj)) & 3) << 4));
        }
    } break;
    case T_IQ4_XS: {
        const uint8_t *qs = b + 8;
        for (int ib = 0; ib < 8; ib++)
            for (j = 0; j < 16; j++) { q[32 * ib + j] = qs[16 * ib + j] & 15; q[32 * ib + 16 + j] = qs[16 * ib + j] >> 4; }
    } break;
    case T_IQ3_S: {
        const uint8_t *qs = b + 2, *qh = b + 66, *sg = b + 74;
        for (w = 0; w < 256; w++) q[w] = (sg[w >> 3] >> (w & 7)) & 1;
        for (int k = 0; k < 64; k++) q[256 + k] = (int16_t)(qs[k] | (((qh[k >> 3] >> (k & 7)) & 1) << 8));
    } break;
    }
}

static void put_codes(int t, const int16_t *q, uint8_t *b) {
    int w, j;
    switch (t) {
    case T_Q8_0: for (w = 0; w < 32; w++) b[2 + w] = (uint8_t)(int8_t)q[w]; break;
    case T_Q4_0: case T_IQ4_NL: case T_Q4_1: {
        uint8_t *qs = b + (t == T_Q4_1 ? 4 : 2);
        for (j = 0; j < 16; j++) qs[j] = (uint8_t)((q[j] & 15) | ((q[j + 16] & 15) << 4));
    } break;
    case T_Q5_0: case T_Q5_1: {
        uint8_t *h = b + (t == T_Q5_1 ? 4 : 2), *qs = h + 4; uint32_t qh = 0;
        for (j = 0; j < 16; j++) {
            qs[j] = (uint8_t)((q[j] & 15) | ((q[j + 16] & 15) << 4));
            qh |= (uint32_t)((q[j] >> 4) & 1) << j; qh |= (uint32_t)((q[j + 16] >> 4) & 1) << (j + 16);
        }
        h[0] = qh & 255; h[1] = (qh >> 8) & 255; h[2] = (qh >> 16) & 255; h[3] = qh >> 24;
    } break;
    case T_Q2_K: case T_Q3_K: {
        uint8_t *qs = b + (t == T_Q2_K ? 16 : 32), *hm = b;
        memset(qs, 0, 64); if (t == T_Q3_K) memset(hm, 0, 32);
        for (w = 0; w < 256; w++) {
            int n = w >> 7, jj = (w & 127) >> 5, l = w & 31;
            qs[n * 32 + l] |= (uint8_t)((q[w] & 3) << (2 * jj));
            if (t == T_Q3_K) hm[l] |= (uint8_t)(((q[w] >> 2) & 1) << (4 * n + jj));
        }
    } break;
    case T_Q4_K: case T_Q5_K: {
        uint8_t *qs = b + (t == T_Q4_K ? 16 : 48), *qh = b + 16;
        memset(qs, 0, 128); if (t == T_Q5_K) memset(qh, 0, 32);
        for (w = 0; w < 256; w++) {
            int g = w >> 6, l = w & 31, hi = (w >> 5) & 1;
            qs[g * 32 + l] |= (uint8_t)((q[w] & 15) << (4 * hi));
            if (t == T_Q5_K) qh[l] |= (uint8_t)(((q[w] >> 4) & 1) << (w >> 5));
        }
    } break;
    case T_Q6_K: {
        uint8_t *ql = b, *qh = b + 128; memset(b, 0, 192);
        for (w = 0; w < 256; w++) {
            int h = w >> 7, jj = (w & 127) >> 5, i = w & 31;
            ql[h * 64 + (jj & 1) * 32 + i] |= (uint8_t)((q[w] & 15) << (4 * (jj >> 1)));
            qh[h * 32 + i] |= (uint8_t)(((q[w] >> 4) & 3) << (2 * jj));
        }
    } break;
    case T_IQ4_XS: {
        uint8_t *qs = b + 8;
        for (int ib = 0; ib < 8; ib++)
            for (j = 0; j < 16; j++) qs[16 * ib + j] = (uint8_t)((q[32 * ib + j] & 15) | ((q[32 * ib + 16 + j] & 15) << 4));
    } break;
    case T_IQ3_S: {
        uint8_t *qs = b + 2, *qh = b + 66, *sg = b + 74;
        memset(qh, 0, 8); memset(sg, 0, 32);
        for (w = 0; w < 256; w++) sg[w >> 3] |= (uint8_t)((q[w] & 1) << (w & 7));
        for (int k = 0; k < 64; k++) { qs[k] = (uint8_t)(q[256 + k] & 255); qh[k >> 3] |= (uint8_t)(((q[256 + k] >> 8) & 1) << (k & 7)); }
    } break;
    }
}

/* ---------------------------------------------------------------- the law: value(w) = a[w] * code(w) + c[w] (affine
 * types), or step[w] * KV4[code] (IQ4), or IQ3_S below */
static void unpack_q3k_scales(const uint8_t *s12, int8_t *sc) {
    uint32_t aux[4], tmp; const uint32_t k1 = 0x03030303u, k2 = 0x0f0f0f0fu;
    memcpy(aux, s12, 12); tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
    aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
    aux[0] = (aux[0] & k2) | (((tmp >> 0) & k1) << 4);
    aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
    memcpy(sc, aux, 16);
}

static void scale_min_k4(int j, const uint8_t *q, int *sc, int *m) {
    if (j < 4) { *sc = q[j] & 63; *m = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

static void law(int t, const uint8_t *b, float *a, float *c) {
    int w;
    switch (t) {
    case T_Q8_0: { float d = h2f(b); for (w = 0; w < 32; w++) { a[w] = d; c[w] = 0.0f; } } break;
    case T_Q4_0: { float d = h2f(b); for (w = 0; w < 32; w++) { a[w] = d; c[w] = -8.0f * d; } } break;
    case T_Q5_0: { float d = h2f(b); for (w = 0; w < 32; w++) { a[w] = d; c[w] = -16.0f * d; } } break;
    case T_Q4_1: case T_Q5_1: { float d = h2f(b), m = h2f(b + 2); for (w = 0; w < 32; w++) { a[w] = d; c[w] = m; } } break;
    case T_IQ4_NL: { float d = h2f(b); for (w = 0; w < 32; w++) { a[w] = d; c[w] = 0.0f; } } break;
    case T_Q2_K: {
        float d = h2f(b + 80), dm = h2f(b + 82);
        for (w = 0; w < 256; w++) { int s = b[w >> 4]; a[w] = d * (float)(s & 15); c[w] = -(dm * (float)(s >> 4)); }
    } break;
    case T_Q3_K: {
        int8_t sc[16]; float d = h2f(b + 108); unpack_q3k_scales(b + 96, sc);
        for (w = 0; w < 256; w++) { float dl = d * (float)(sc[w >> 4] - 32); a[w] = dl; c[w] = -4.0f * dl; }
    } break;
    case T_Q4_K: case T_Q5_K: {
        float d = h2f(b), dm = h2f(b + 2);
        for (int j = 0; j < 8; j++) {
            int sc, m; scale_min_k4(j, b + 4, &sc, &m);
            float aa = d * (float)sc, cc = -(dm * (float)m);
            for (w = 32 * j; w < 32 * j + 32; w++) { a[w] = aa; c[w] = cc; }
        }
    } break;
    case T_Q6_K: {
        float d = h2f(b + 208);
        for (w = 0; w < 256; w++) { float dl = d * (float)(int8_t)b[192 + (w >> 4)]; a[w] = dl; c[w] = -32.0f * dl; }
    } break;
    case T_IQ4_XS: {
        float d = h2f(b); uint32_t sh = (uint32_t)b[2] | ((uint32_t)b[3] << 8);
        for (int ib = 0; ib < 8; ib++) {
            int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            for (w = 32 * ib; w < 32 * ib + 32; w++) { a[w] = dl; c[w] = 0.0f; }
        }
    } break;
    case T_IQ2_XXS: case T_IQ3_XXS: {                /* a = step of the 32-weight sub-block; its 4 bits sit above the signs */
        float d = h2f(b), f = (t == T_IQ2_XXS) ? 0.25f : 0.5f;
        for (int s = 0; s < 8; s++) {
            float db = d * (0.5f + (float)((t == T_IQ2_XXS ? b[2 + 8 * s + 7] : b[66 + 4 * s + 3]) >> 4)) * f;
            for (w = 32 * s; w < 32 * s + 32; w++) { a[w] = db; c[w] = 0.0f; }
        }
    } break;
    case T_IQ2_XS: case T_IQ2_S: {                   /* a = step of the 16-weight sub-block */
        float d = h2f(b); const uint8_t *sc = b + (t == T_IQ2_XS ? 66 : 74);
        for (int s = 0; s < 16; s++) {
            float db = d * (0.5f + (float)((sc[s / 2] >> (4 * (s & 1))) & 15)) * 0.25f;
            for (w = 16 * s; w < 16 * s + 16; w++) { a[w] = db; c[w] = 0.0f; }
        }
    } break;
    case T_IQ1_S: {                                  /* a = step of the 32-weight sub-block: d * (2 * 3-bit multiplier + 1) */
        float d = h2f(b);
        for (int s = 0; s < 8; s++) {
            float dl = d * (float)(2 * ((b[35 + 2 * s] >> 4) & 7) + 1);
            for (w = 32 * s; w < 32 * s + 32; w++) { a[w] = dl; c[w] = 0.0f; }
        }
    } break;
    case T_IQ1_M: {                                  /* 16-weight sub-blocks; the fp16 d is the top nibbles of the four scale words */
        uint8_t db[2] = {(uint8_t)((b[49] >> 4) | (b[51] & 0xF0)), (uint8_t)((b[53] >> 4) | (b[55] & 0xF0))}; float d = h2f(db);
        for (int s = 0; s < 16; s++) {
            unsigned u = (unsigned)b[48 + 2 * (s / 4)] | ((unsigned)b[49 + 2 * (s / 4)] << 8);
            float dl = d * (float)(2 * ((u >> (3 * (s % 4))) & 7) + 1);
            for (w = 16 * s; w < 16 * s + 16; w++) { a[w] = dl; c[w] = 0.0f; }
        }
    } break;
    case T_IQ3_S: case T_IQ3_S_R: {                  /* a = step of the 32-weight sub-block */
        float d = h2f(b);
        for (int s = 0; s < 8; s++) {
            float db = d * (1.0f + 2.0f * (float)((b[106 + s / 2] >> (4 * (s & 1))) & 15));
            for (w = 32 * s; w < 32 * s + 32; w++) { a[w] = db; c[w] = 0.0f; }
        }
    } break;
    }
}

static int16_t LUT3[4096];
static int lut_ready = 0;
static void lut3(void) {                            /* nearest grid row to every point of the 8^4 odd lattice */
    if (lut_ready) return;
    for (int key = 0; key < 4096; key++) {
        int v[4] = {2 * (key & 7) + 1, 2 * ((key >> 3) & 7) + 1, 2 * ((key >> 6) & 7) + 1, 2 * ((key >> 9) & 7) + 1};
        int best = 0, bd = 1 << 30;
        for (int i = 0; i < 512; i++) {
            int dd = 0;
            for (int j = 0; j < 4; j++) { int e = v[j] - GQ_IQ3S_GRID[i][j]; dd += e * e; }
            if (dd < bd) { bd = dd; best = i; }
        }
        LUT3[key] = (int16_t)best;
    }
    lut_ready = 1;
}

static void kv_tables(void);
EXPORT void gq_init(void) { lut3(); kv_tables(); }               /* call once before any threads start */

static int16_t clampi(float x, int lo, int hi) {
    if (!(x == x)) return (int16_t)(lo > 0 ? lo : (hi < 0 ? hi : 0));
    if (x < (float)lo) return (int16_t)lo;
    if (x > (float)hi) return (int16_t)hi;
    return (int16_t)x;
}

static int pred_x8(const float *ref, const float *a, const float *c, int n, int lo, int hi, int16_t *p);
static void predict(int t, const uint8_t *b, const float *ref, int16_t *p) {
    float a[256], c[256]; int bs, wpb, nc, lo, hi, w;
    tinfo(t, &bs, &wpb, &nc, &lo, &hi); law(t, b, a, c);
    if (t == T_IQ4_NL || t == T_IQ4_XS) {
        for (w = 0; w < wpb; w++) {
            int best = 0; float be = INFINITY;
            for (int k = 0; k < 16; k++) { float e = fabsf(ref[w] - a[w] * KV4[k]); if (e < be) { be = e; best = k; } }
            p[w] = (int16_t)best;
        }
        return;
    }
    if (t == T_IQ3_S) {
        lut3();
        for (w = 0; w < 256; w++) p[w] = ref[w] < 0.0f;
        for (int k = 0; k < 64; k++) {
            int key = 0;
            for (int j = 0; j < 4; j++) {
                float s = a[4 * k + j], x = (s != 0.0f) ? fabsf(ref[4 * k + j]) / s : 0.0f;
                int L = clampi(rintf((x - 1.0f) * 0.5f), 0, 7);
                key |= L << (3 * j);
            }
            p[256 + k] = LUT3[key];
        }
        return;
    }
    if (!(wpb & 7) && !pred_x8(ref, a, c, wpb, lo, hi, p)) return;   /* the loop below, 8 weights at once */
    for (w = 0; w < wpb; w++) {
        float x = (a[w] != 0.0f) ? rintf((ref[w] - c[w]) / a[w]) : 0.0f;
        p[w] = clampi(x, lo, hi);
    }
}

/* ---------------------------------------------------------------- codebook types: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS
 * (and IQ3_S once more, as id T_IQ3_S_R, for new containers). A block is: one fp16 scale, a 4-bit multiplier for each
 * sub-block, a sign for every weight (in three of the types 7 stored signs for 8 weights: the 8th makes the number of
 * negatives even), and for each group of 4 or 8 weights the index of a row of a fixed codebook of magnitudes.
 * Codes of a block, in this order:
 *   sign codes   stored sign XOR predicted sign. Predicted: the sign of the reference; where the parity rule holds
 *                and the reference has an odd number of negatives in the 8, the weight of smallest magnitude is
 *                flipped (what ggml's quantiser does, without its importance weights).
 *   rank codes   one for each group. With the block's own step and the STORED signs, the group of the reference
 *                becomes a point y, kept in fixed point (1/16 or 1/64 of a codebook unit, |y| < 8192 units); it is rounded to the
 *                lattice of the codebook's levels, and a table gives the K codebook rows nearest to that lattice
 *                point. The code is the rank of the stored row among those K by squared distance to y (ties: table
 *                order), or K + row when it is not among them. Distances are integers (four table lookups a row),
 *                so the order of operations cannot change a rank.
 * Measured on real files (unsloth/Qwen3.5-0.8B-GGUF): the stored row is
 * the nearest for 82-92 % of the groups and among the 4 nearest for 98.7-99.9 %, so a rank costs 0.5-1.0 bit where
 * the index field costs 8-10. Any block bytes are rebuilt exactly: the codes are a bijection given the reference. */
typedef struct { int t, gw, ng, nlev, par, K; const unsigned char *grid; float lev[8]; int16_t *lut; uint8_t *sub; int mid[8], lfp[8], fp; } cbk;
static cbk CB[] = {
    {T_IQ2_XXS, 8, 256, 3, 1, 32, &GQ_IQ2XXS_GRID[0][0], {8, 25, 43}, 0},
    {T_IQ2_XS, 8, 512, 3, 1, 32, &GQ_IQ2XS_GRID[0][0], {8, 25, 43}, 0},
    {T_IQ2_S, 8, 1024, 3, 0, 32, &GQ_IQ2S_GRID[0][0], {8, 25, 43}, 0},
    {T_IQ3_XXS, 4, 256, 8, 1, 16, &GQ_IQ3XXS_GRID[0][0], {4, 12, 20, 28, 36, 44, 52, 62}, 0},
    {T_IQ3_S_R, 4, 512, 8, 0, 16, &GQ_IQ3S_GRID[0][0], {1, 3, 5, 7, 9, 11, 13, 15}, 0},
    {T_IQ1_S, 8, 2048, 3, 2, 64, &GQ_IQ1S_GRID[0][0], {0, 1, 2}, 0},      /* par 2 / 3: signed rows, a shift a sub-block / a group */
    {T_IQ1_M, 8, 2048, 3, 3, 64, &GQ_IQ1S_GRID[0][0], {0, 1, 2}, 0},
};
static cbk *cb_of(int t) {
    for (size_t i = 0; i < sizeof CB / sizeof CB[0]; i++) if (CB[i].t == t) return &CB[i];
    return 0;
}

/* lattice point (one level a weight) -> its K nearest codebook rows, nearest first, ties by row number. Integers. */
static int cb_prepare(cbk *k) {
    if (k->lut) return 0;
    int nk = 1, K = k->K, gw = k->gw;
    for (int j = 0; j < gw; j++) nk *= k->nlev;
    k->fp = (k->lev[k->nlev - 1] < 16.0f) ? 64 : 16;                 /* fixed-point units a codebook unit: the top level stays under 1024 */
    int16_t *lut = (int16_t *)malloc((size_t)nk * (size_t)K * sizeof(int16_t));
    uint8_t *sub = (uint8_t *)malloc((size_t)k->ng * 4);            /* a row as four table keys: a level, or a pair of levels */
    if (!lut || !sub) { free(lut); free(sub); return -1; }
    for (int l = 0; l < k->nlev; l++) { k->lfp[l] = k->fp * (int)k->lev[l]; if (l + 1 < k->nlev) k->mid[l] = (k->fp / 2) * ((int)k->lev[l] + (int)k->lev[l + 1]); }
    for (int i = 0; i < k->ng; i++) {
        int li[8];
        for (int j = 0; j < gw; j++) {
            li[j] = -1;
            for (int l = 0; l < k->nlev; l++) if ((int)k->lev[l] == (int)k->grid[(size_t)i * gw + j]) li[j] = l;
            if (li[j] < 0) { free(lut); free(sub); return -1; }      /* a codebook value that is not one of the levels */
        }
        for (int q = 0; q < 4; q++) sub[4 * i + q] = (uint8_t)(gw == 4 ? li[q] : li[2 * q] + k->nlev * li[2 * q + 1]);
    }
    for (int key = 0; key < nk; key++) {
        int v[8], bd[64], m = 0, x = key; int16_t *bi = lut + (size_t)key * K;
        for (int j = 0; j < gw; j++) { v[j] = (int)k->lev[x % k->nlev]; x /= k->nlev; }
        for (int i = 0; i < k->ng; i++) {
            const unsigned char *g = k->grid + (size_t)i * gw; int dd = 0, p;
            for (int j = 0; j < gw; j++) { int e = v[j] - (int)g[j]; dd += e * e; }
            if (m == K) { if (dd >= bd[K - 1]) continue; p = K - 1; } else p = m++;
            while (p > 0 && bd[p - 1] > dd) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; }
            bd[p] = dd; bi[p] = (int16_t)i;
        }
    }
    k->sub = sub; k->lut = lut;
    return 0;
}

EXPORT int gq_cb_prepare(int t) {                    /* call once for a codebook type before any threads use it */
    cbk *k = cb_of(t);
    return k ? cb_prepare(k) : 0;
}

static uint32_t rd32(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }
static void wr32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }
static void sign7(unsigned si, uint8_t *neg) {       /* 7 stored signs -> 8: the last one makes the count even */
    unsigned par = 0;
    for (int j = 0; j < 7; j++) { neg[j] = (uint8_t)((si >> j) & 1); par ^= (si >> j) & 1; }
    neg[7] = (uint8_t)par;
}
static unsigned pack7(const uint8_t *neg) { unsigned si = 0; for (int j = 0; j < 7; j++) si |= (unsigned)(neg[j] & 1) << j; return si; }

/* the stored sign of each of the 256 weights (1 = negative) and the codebook row of each group */
static void cb_get(const cbk *k, const uint8_t *b, uint8_t *neg, int *idx) {
    int g, w, j;
    switch (k->t) {
    case T_IQ2_XXS: case T_IQ3_XXS:
        for (int s = 0; s < 8; s++) {
            uint32_t aux = rd32(k->t == T_IQ2_XXS ? b + 2 + 8 * s + 4 : b + 66 + 4 * s);
            for (int q = 0; q < 4; q++) sign7((aux >> (7 * q)) & 127, neg + 8 * (4 * s + q));
            if (k->t == T_IQ2_XXS) for (int q = 0; q < 4; q++) idx[4 * s + q] = b[2 + 8 * s + q];
        }
        if (k->t == T_IQ3_XXS) for (g = 0; g < 64; g++) idx[g] = b[2 + g];
        break;
    case T_IQ2_XS:
        for (g = 0; g < 32; g++) {
            unsigned v = (unsigned)b[2 + 2 * g] | ((unsigned)b[3 + 2 * g] << 8);
            idx[g] = (int)(v & 511); sign7(v >> 9, neg + 8 * g);
        }
        break;
    case T_IQ2_S:
        for (g = 0; g < 32; g++) {
            idx[g] = (int)b[2 + g] | (((b[66 + (g >> 2)] >> (2 * (g & 3))) & 3) << 8);
            for (j = 0; j < 8; j++) neg[8 * g + j] = (uint8_t)((b[34 + g] >> j) & 1);
        }
        break;
    default:                                         /* T_IQ3_S_R */
        for (w = 0; w < 256; w++) neg[w] = (uint8_t)((b[74 + (w >> 3)] >> (w & 7)) & 1);
        for (g = 0; g < 64; g++) idx[g] = (int)b[2 + g] | (((b[66 + (g >> 3)] >> (g & 7)) & 1) << 8);
    }
}

/* inverse of cb_get; the sub-block multipliers (the law) are already in the block and are kept */
static void cb_put(const cbk *k, uint8_t *b, const uint8_t *neg, const int *idx) {
    int g, w, j;
    switch (k->t) {
    case T_IQ2_XXS: case T_IQ3_XXS:
        for (int s = 0; s < 8; s++) {
            uint8_t *p = (k->t == T_IQ2_XXS) ? b + 2 + 8 * s + 4 : b + 66 + 4 * s;
            uint32_t aux = rd32(p) & 0xF0000000u;
            for (int q = 0; q < 4; q++) aux |= (uint32_t)pack7(neg + 8 * (4 * s + q)) << (7 * q);
            wr32(p, aux);
            if (k->t == T_IQ2_XXS) for (int q = 0; q < 4; q++) b[2 + 8 * s + q] = (uint8_t)idx[4 * s + q];
        }
        if (k->t == T_IQ3_XXS) for (g = 0; g < 64; g++) b[2 + g] = (uint8_t)idx[g];
        break;
    case T_IQ2_XS:
        for (g = 0; g < 32; g++) {
            unsigned v = ((unsigned)idx[g] & 511) | (pack7(neg + 8 * g) << 9);
            b[2 + 2 * g] = (uint8_t)v; b[3 + 2 * g] = (uint8_t)(v >> 8);
        }
        break;
    case T_IQ2_S:
        memset(b + 66, 0, 8);
        for (g = 0; g < 32; g++) {
            unsigned sg = 0;
            for (j = 0; j < 8; j++) sg |= (unsigned)(neg[8 * g + j] & 1) << j;
            b[2 + g] = (uint8_t)(idx[g] & 255); b[34 + g] = (uint8_t)sg;
            b[66 + (g >> 2)] |= (uint8_t)(((idx[g] >> 8) & 3) << (2 * (g & 3)));
        }
        break;
    default:                                         /* T_IQ3_S_R */
        memset(b + 66, 0, 8); memset(b + 74, 0, 32);
        for (w = 0; w < 256; w++) b[74 + (w >> 3)] |= (uint8_t)((neg[w] & 1) << (w & 7));
        for (g = 0; g < 64; g++) { b[2 + g] = (uint8_t)(idx[g] & 255); b[66 + (g >> 3)] |= (uint8_t)(((idx[g] >> 8) & 1) << (g & 7)); }
    }
}

static void cb_psign(const cbk *k, const float *ref, uint8_t *pn) {
    for (int w = 0; w < 256; w++) pn[w] = ref[w] < 0.0f;
    if (!k->par) return;
    for (int g = 0; g < 32; g++) {
        const float *x = ref + 8 * g; int nn = 0, im = 0;
        for (int j = 0; j < 8; j++) nn += pn[8 * g + j];
        if (!(nn & 1)) continue;
        float mn = x[0] * x[0];
        for (int j = 1; j < 8; j++) { float ax = x[j] * x[j]; if (ax < mn) { mn = ax; im = j; } }
        pn[8 * g + im] ^= 1;
    }
}

/* the group as a fixed-point point y (1/fp of a codebook unit), the candidate rows of its lattice point, and the
 * tables T that give the squared distance from y to any codebook row as four lookups (CBD) */
static const int16_t *cb_point(const cbk *k, const float *ref, const uint8_t *neg, float db, int32_t T[4][9]) {
    int key = 0, mul = 1, yf[8], nlev = k->nlev; float inv = (db != 0.0f) ? 1.0f / db : 0.0f, fp = (float)k->fp, lim = 8176.0f / fp;
    for (int j = 0; j < k->gw; j++) {
        float v = neg[j] ? -ref[j] : ref[j], t = v * inv;
        if (!(t == t)) t = 0.0f;                                     /* not a number -> 0 */
        if (t > lim) t = lim;
        if (t < -lim) t = -lim;
        yf[j] = (int)rintf(t * fp);
        int L = 0;
        for (int l = 0; l + 1 < nlev; l++) L += yf[j] > k->mid[l];
        key += L * mul; mul *= nlev;
    }
    if (k->gw == 4) {
        for (int j = 0; j < 4; j++) for (int l = 0; l < nlev; l++) { int e = yf[j] - k->lfp[l]; T[j][l] = e * e; }
    } else {
        for (int q = 0; q < 4; q++) {
            int32_t a[3], b[3];
            for (int l = 0; l < 3; l++) { int e = yf[2 * q] - k->lfp[l], g = yf[2 * q + 1] - k->lfp[l]; a[l] = e * e; b[l] = g * g; }
            for (int y = 0; y < 3; y++) for (int x = 0; x < 3; x++) T[q][x + 3 * y] = a[x] + b[y];
        }
    }
    return k->lut + (size_t)key * (size_t)k->K;
}
#define CBD(k, T, row) (T[0][(k)->sub[4 * (row)]] + T[1][(k)->sub[4 * (row) + 1]] + T[2][(k)->sub[4 * (row) + 2]] + T[3][(k)->sub[4 * (row) + 3]])

static int64_t cb_encode1(const cbk *k, const uint8_t *b, const float *ref, int16_t *res) {
    uint8_t neg[256], pn[256]; int idx[64]; float a[256], c[256]; int32_t T[4][9];
    int gw = k->gw, K = k->K, ngr = 256 / gw, nsg = k->par ? 224 : 256, g, j, i; int64_t z = 0;
    cb_get(k, b, neg, idx); cb_psign(k, ref, pn); law(k->t, b, a, c);
    if (k->par) { for (g = 0; g < 32; g++) for (j = 0; j < 7; j++) res[7 * g + j] = (int16_t)(neg[8 * g + j] ^ pn[8 * g + j]); }
    else for (j = 0; j < 256; j++) res[j] = (int16_t)(neg[j] ^ pn[j]);
    for (g = 0; g < ngr; g++) {
        const int16_t *cand = cb_point(k, ref + g * gw, neg + g * gw, a[g * gw], T); int pos = -1, r = 0;
        for (i = 0; i < K; i++) if (cand[i] == idx[g]) { pos = i; break; }
        if (pos < 0) { res[nsg + g] = (int16_t)(K + idx[g]); continue; }
        int32_t da = CBD(k, T, cand[pos]);
        for (i = 0; i < pos; i++) r += CBD(k, T, cand[i]) <= da;
        for (i = pos + 1; i < K; i++) r += CBD(k, T, cand[i]) < da;
        res[nsg + g] = (int16_t)r;
    }
    for (j = 0; j < nsg + ngr; j++) z += res[j] == 0;
    return z;
}

static int cb_decode1(const cbk *k, uint8_t *b, const float *ref, const int16_t *res) {
    uint8_t neg[256], pn[256]; int idx[64]; float a[256], c[256]; int32_t T[4][9], dc[32];
    int gw = k->gw, K = k->K, ngr = 256 / gw, nsg = k->par ? 224 : 256, g, j, i;
    cb_psign(k, ref, pn); law(k->t, b, a, c);
    for (j = 0; j < nsg; j++) if (res[j] & ~1) return -1;
    if (k->par) for (g = 0; g < 32; g++) {
        unsigned par = 0;
        for (j = 0; j < 7; j++) { neg[8 * g + j] = (uint8_t)(pn[8 * g + j] ^ res[7 * g + j]); par ^= neg[8 * g + j]; }
        neg[8 * g + 7] = (uint8_t)par;
    } else for (j = 0; j < 256; j++) neg[j] = (uint8_t)(pn[j] ^ res[j]);
    for (g = 0; g < ngr; g++) {
        int code = res[nsg + g];
        if (code < 0 || code >= K + k->ng) return -1;
        if (code >= K) { idx[g] = code - K; continue; }
        const int16_t *cand = cb_point(k, ref + g * gw, neg + g * gw, a[g * gw], T); int pick = 0;
        for (i = 0; i < K; i++) dc[i] = CBD(k, T, cand[i]);
        if (code == 0) { for (i = 1; i < K; i++) if (dc[i] < dc[pick]) pick = i; }
        else for (pick = 0; pick < K; pick++) {
            int r = 0;
            for (i = 0; i < K; i++) if (i != pick) r += (dc[i] < dc[pick]) || (dc[i] == dc[pick] && i < pick);
            if (r == code) break;
        }
        if (pick >= K) return -1;
        idx[g] = cand[pick];
    }
    cb_put(k, b, neg, idx);
    return 0;
}

static void cb_dequant1(const cbk *k, const uint8_t *b, float *y) {
    uint8_t neg[256]; int idx[64]; float a[256], c[256];
    cb_get(k, b, neg, idx); law(k->t, b, a, c);
    for (int w = 0; w < 256; w++) {
        float v = a[w] * (float)k->grid[(size_t)idx[w / k->gw] * (size_t)k->gw + (size_t)(w % k->gw)];
        y[w] = neg[w] ? -v : v;
    }
}

/* ---------------------------------------------------------------- IQ1_S and IQ1_M: the rows of the codebook are signed
 * (8 values in -1, 0, 1; the table keeps them + 1) and a weight is step * (row value + shift), shift = +-1/8 for a
 * whole 32-weight sub-block (IQ1_S) or for one group of 8 (IQ1_M). Codes of a block: one shift code for each unit
 * (stored shift XOR predicted shift), then one rank code for each group, as for the other codebook types.
 * Predicted shift: the one that leaves the smaller squared rounding error of the unit on the lattice -1, 0, 1
 * (integers, 1/64 of a step; a tie predicts +1/8). The rank uses the STORED shift. */
static int iq1_fix(float x, float inv) {             /* x / step in 1/64, bounded; not a number -> 0 */
    float t = x * inv;
    if (!(t == t)) t = 0.0f;
    if (t > 127.0f) t = 127.0f;
    if (t < -127.0f) t = -127.0f;
    return (int)rintf(t * 64.0f);
}

static void iq1_get(const cbk *k, const uint8_t *b, uint8_t *dn, int *idx) {       /* shift sign (1 = -1/8) and row of each group */
    if (k->t == T_IQ1_S) {
        for (int s = 0; s < 8; s++) {
            unsigned qh = (unsigned)b[34 + 2 * s] | ((unsigned)b[35 + 2 * s] << 8);
            for (int q = 0; q < 4; q++) { idx[4 * s + q] = (int)b[2 + 4 * s + q] | (int)(((qh >> (3 * q)) & 7) << 8); dn[4 * s + q] = (uint8_t)(qh >> 15); }
        }
    } else {
        for (int g = 0; g < 32; g++) {
            unsigned nib = (b[32 + (g >> 1)] >> (4 * (g & 1))) & 15;
            idx[g] = (int)b[g] | (int)((nib & 7) << 8); dn[g] = (uint8_t)(nib >> 3);
        }
    }
}

static void iq1_put(const cbk *k, uint8_t *b, const uint8_t *dn, const int *idx) {  /* the multipliers (the law) are kept */
    if (k->t == T_IQ1_S) {
        for (int s = 0; s < 8; s++) {
            unsigned qh = ((unsigned)(b[35 + 2 * s] & 0x70) << 8) | ((unsigned)(dn[4 * s] & 1) << 15);
            for (int q = 0; q < 4; q++) { qh |= (unsigned)((idx[4 * s + q] >> 8) & 7) << (3 * q); b[2 + 4 * s + q] = (uint8_t)(idx[4 * s + q] & 255); }
            b[34 + 2 * s] = (uint8_t)qh; b[35 + 2 * s] = (uint8_t)(qh >> 8);
        }
    } else {
        for (int g = 0; g < 32; g++) b[g] = (uint8_t)(idx[g] & 255);
        for (int i = 0; i < 16; i++) {
            unsigned lo = (unsigned)((idx[2 * i] >> 8) & 7) | ((unsigned)(dn[2 * i] & 1) << 3), hi = (unsigned)((idx[2 * i + 1] >> 8) & 7) | ((unsigned)(dn[2 * i + 1] & 1) << 3);
            b[32 + i] = (uint8_t)(lo | (hi << 4));
        }
    }
}

static void iq1_pshift(const cbk *k, const float *ref, const float *a, uint8_t *pd) {   /* predicted shift sign of each group */
    int un = (k->t == T_IQ1_S) ? 32 : 8;
    for (int u = 0; u < 256 / un; u++) {
        int64_t ep = 0, em = 0;
        for (int w = u * un; w < u * un + un; w++) {
            int y = iq1_fix(ref[w], (a[w] != 0.0f) ? 1.0f / a[w] : 0.0f);
            for (int sgn = 0; sgn < 2; sgn++) {
                int t = y + (sgn ? 8 : -8), e0 = t + 64, e2 = t - 64; int64_t e = (int64_t)t * t, x0 = (int64_t)e0 * e0, x2 = (int64_t)e2 * e2;
                if (x0 < e) e = x0;
                if (x2 < e) e = x2;
                if (sgn) em += e; else ep += e;
            }
        }
        for (int g = u * un / 8; g < (u * un + un) / 8; g++) pd[g] = (uint8_t)(em < ep);
    }
}

/* the group, shifted, as a fixed-point point on levels 0, 64, 128; candidate rows and distance tables as in cb_point */
static const int16_t *iq1_point(const cbk *k, const float *ref, float db, int dneg, int32_t T[4][9]) {
    int key = 0, mul = 1, yf[8]; float inv = (db != 0.0f) ? 1.0f / db : 0.0f;
    for (int j = 0; j < 8; j++) {
        yf[j] = iq1_fix(ref[j], inv) + (dneg ? 8 : -8) + 64;
        key += ((yf[j] > k->mid[0]) + (yf[j] > k->mid[1])) * mul; mul *= 3;
    }
    for (int q = 0; q < 4; q++) {
        int32_t a[3], b[3];
        for (int l = 0; l < 3; l++) { int e = yf[2 * q] - k->lfp[l], g = yf[2 * q + 1] - k->lfp[l]; a[l] = e * e; b[l] = g * g; }
        for (int y = 0; y < 3; y++) for (int x = 0; x < 3; x++) T[q][x + 3 * y] = a[x] + b[y];
    }
    return k->lut + (size_t)key * (size_t)k->K;
}

static int64_t iq1_encode1(const cbk *k, const uint8_t *b, const float *ref, int16_t *res) {
    uint8_t dn[32], pd[32]; int idx[32]; float a[256], c[256]; int32_t T[4][9];
    int K = k->K, nsg = (k->t == T_IQ1_S) ? 8 : 32, g, i; int64_t z = 0;
    iq1_get(k, b, dn, idx); law(k->t, b, a, c); iq1_pshift(k, ref, a, pd);
    for (g = 0; g < nsg; g++) { int u = (nsg == 8) ? 4 * g : g; res[g] = (int16_t)(dn[u] ^ pd[u]); }
    for (g = 0; g < 32; g++) {
        const int16_t *cand = iq1_point(k, ref + 8 * g, a[8 * g], dn[g], T); int pos = -1, r = 0;
        for (i = 0; i < K; i++) if (cand[i] == idx[g]) { pos = i; break; }
        if (pos < 0) { res[nsg + g] = (int16_t)(K + idx[g]); continue; }
        int32_t da = CBD(k, T, cand[pos]);
        for (i = 0; i < pos; i++) r += CBD(k, T, cand[i]) <= da;
        for (i = pos + 1; i < K; i++) r += CBD(k, T, cand[i]) < da;
        res[nsg + g] = (int16_t)r;
    }
    for (g = 0; g < nsg + 32; g++) z += res[g] == 0;
    return z;
}

static int iq1_decode1(const cbk *k, uint8_t *b, const float *ref, const int16_t *res) {
    uint8_t dn[32], pd[32]; int idx[32]; float a[256], c[256]; int32_t T[4][9], dc[64];
    int K = k->K, nsg = (k->t == T_IQ1_S) ? 8 : 32, g, i;
    law(k->t, b, a, c); iq1_pshift(k, ref, a, pd);
    for (g = 0; g < nsg; g++) if (res[g] & ~1) return -1;
    for (g = 0; g < 32; g++) { int u = (nsg == 8) ? g / 4 : g, pu = (nsg == 8) ? 4 * (g / 4) : g; dn[g] = (uint8_t)(pd[pu] ^ res[u]); }
    for (g = 0; g < 32; g++) {
        int code = res[nsg + g], pick = 0;
        if (code < 0 || code >= K + k->ng) return -1;
        if (code >= K) { idx[g] = code - K; continue; }
        const int16_t *cand = iq1_point(k, ref + 8 * g, a[8 * g], dn[g], T);
        for (i = 0; i < K; i++) dc[i] = CBD(k, T, cand[i]);
        if (code == 0) { for (i = 1; i < K; i++) if (dc[i] < dc[pick]) pick = i; }
        else for (pick = 0; pick < K; pick++) {
            int r = 0;
            for (i = 0; i < K; i++) if (i != pick) r += (dc[i] < dc[pick]) || (dc[i] == dc[pick] && i < pick);
            if (r == code) break;
        }
        if (pick >= K) return -1;
        idx[g] = cand[pick];
    }
    iq1_put(k, b, dn, idx);
    return 0;
}

static void iq1_dequant1(const cbk *k, const uint8_t *b, float *y) {
    uint8_t dn[32]; int idx[32]; float a[256], c[256];
    iq1_get(k, b, dn, idx); law(k->t, b, a, c);
    for (int w = 0; w < 256; w++)
        y[w] = a[w] * ((float)((int)k->grid[(size_t)idx[w / 8] * 8 + (size_t)(w % 8)] - 1) + (dn[w / 8] ? -0.125f : 0.125f));
}

/* ---- codes as the quantiser itself computed them (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 without an importance matrix).
 * ggml rounds with its UNROUNDED scale (d = max / -8 ..., id = 1 / d) and stores d as fp16; `predict` above divides by
 * the stored fp16 value, which moves a weight across a rounding boundary now and then (measured on a static file:
 * 0.14 % of Q5_0 and 0.29 % of Q5_1 codes). When the scale recomputed from the reference gives exactly the stored
 * fp16 law, the block's codes are computed ggml's way; otherwise by `predict`. cq: bit 63 switches this on, bit 62
 * says the build fused x * id + c (the other bits are unused here). */
static uint16_t f2h(float f);
static void predict_q(int t, const uint8_t *b, const float *ref, int16_t *p, uint64_t cq) {
    int w;
    if (!(cq >> 63)) { predict(t, b, ref, p); return; }
#define QF(a, bb, c) (((cq >> 62) & 1) ? __builtin_fmaf((a), (bb), (c)) : (a) * (bb) + (c))
    switch (t) {
    case T_Q8_0: {
        float amax = 0.0f, d, id;
        for (w = 0; w < 32; w++) { float v = fabsf(ref[w]); if (v > amax) amax = v; }
        d = amax / 127.0f; id = d != 0.0f ? 1.0f / d : 0.0f;
        if (f2h(d) != (uint16_t)(b[0] | (b[1] << 8))) break;
        for (w = 0; w < 32; w++) { float r = roundf(ref[w] * id); p[w] = (int16_t)(r < -128.0f ? -128 : (r > 127.0f ? 127 : (int)r)); }
        return;
    }
    case T_Q4_0: case T_Q5_0: {
        float amax = 0.0f, max = 0.0f, d, id, half = (t == T_Q4_0) ? 8.5f : 16.5f; int top = (t == T_Q4_0) ? 15 : 31;
        for (w = 0; w < 32; w++) { float v = ref[w]; if (amax < fabsf(v)) { amax = fabsf(v); max = v; } }
        d = max / ((t == T_Q4_0) ? -8.0f : -16.0f); id = d != 0.0f ? 1.0f / d : 0.0f;
        if (f2h(d) != (uint16_t)(b[0] | (b[1] << 8))) break;
        for (w = 0; w < 32; w++) {
            float x0 = QF(ref[w], id, half); int xi = (x0 >= -128.0f && x0 < 128.0f) ? (int)(int8_t)x0 : 0;
            p[w] = (int16_t)((xi < top ? xi : top) & top);
        }
        return;
    }
    case T_Q4_1: case T_Q5_1: {
        float mn = 3.402823466e38f, mx = -3.402823466e38f, d, id; int top = (t == T_Q4_1) ? 15 : 31;
        for (w = 0; w < 32; w++) { float v = ref[w]; if (v < mn) mn = v; if (v > mx) mx = v; }
        d = (mx - mn) / (float)top; id = d != 0.0f ? 1.0f / d : 0.0f;
        if (f2h(d) != (uint16_t)(b[0] | (b[1] << 8)) || f2h(mn) != (uint16_t)(b[2] | (b[3] << 8))) break;
        for (w = 0; w < 32; w++) {
            float x0 = QF(ref[w] - mn, id, 0.5f); int xi = (x0 >= 0.0f && x0 < 256.0f) ? (int)x0 : 0;
            p[w] = (int16_t)(t == T_Q4_1 ? (xi < 15 ? xi : 15) : (xi & 31));
        }
        return;
    }
    default: break;
    }
#undef QF
    predict(t, b, ref, p);
}

EXPORT int64_t gq_encode_q(int t, const uint8_t *blocks, int64_t nblk, const float *ref, int16_t *res, uint64_t cq) {
    int bs, wpb, nc, lo, hi; int16_t q[320], p[320]; int64_t zeros = 0;
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi) || cb_of(t)) return -1;
    for (int64_t i = 0; i < nblk; i++) {
        get_codes(t, blocks + i * bs, q); predict_q(t, blocks + i * bs, ref + i * wpb, p, cq);
        for (int k = 0; k < nc; k++) { int16_t r = (int16_t)(q[k] - p[k]); res[i * nc + k] = r; zeros += (r == 0); }
    }
    return zeros;
}

EXPORT int gq_decode_q(int t, uint8_t *blocks, int64_t nblk, const float *ref, const int16_t *res, uint64_t cq) {
    int bs, wpb, nc, lo, hi; int16_t q[320], p[320];
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi) || cb_of(t)) return -1;
    for (int64_t i = 0; i < nblk; i++) {
        predict_q(t, blocks + i * bs, ref + i * wpb, p, cq);
        for (int k = 0; k < nc; k++) q[k] = (int16_t)(p[k] + res[i * nc + k]);
        put_codes(t, q, blocks + i * bs);
    }
    return 0;
}

EXPORT int64_t gq_encode(int t, const uint8_t *blocks, int64_t nblk, const float *ref, int16_t *res) {
    int bs, wpb, nc, lo, hi; int16_t q[320], p[320];
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    int64_t zeros = 0; cbk *k = cb_of(t);
    if (k) {
        if (cb_prepare(k)) return -1;
        for (int64_t i = 0; i < nblk; i++) zeros += (k->par >= 2 ? iq1_encode1 : cb_encode1)(k, blocks + i * bs, ref + i * wpb, res + i * nc);
        return zeros;
    }
    for (int64_t i = 0; i < nblk; i++) {
        get_codes(t, blocks + i * bs, q); predict(t, blocks + i * bs, ref + i * wpb, p);
        for (int k = 0; k < nc; k++) { int16_t r = (int16_t)(q[k] - p[k]); res[i * nc + k] = r; zeros += (r == 0); }
    }
    return zeros;
}

EXPORT int gq_decode(int t, uint8_t *blocks, int64_t nblk, const float *ref, const int16_t *res) {
    int bs, wpb, nc, lo, hi; int16_t q[320], p[320]; cbk *k = cb_of(t);
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    if (k) {                                         /* -1: a code no encoder writes (damaged container) */
        if (cb_prepare(k)) return -1;
        for (int64_t i = 0; i < nblk; i++) if ((k->par >= 2 ? iq1_decode1 : cb_decode1)(k, blocks + i * bs, ref + i * wpb, res + i * nc)) return -1;
        return 0;
    }
    for (int64_t i = 0; i < nblk; i++) {
        predict(t, blocks + i * bs, ref + i * wpb, p);
        for (int k = 0; k < nc; k++) q[k] = (int16_t)(p[k] + res[i * nc + k]);
        put_codes(t, q, blocks + i * bs);
    }
    return 0;
}

EXPORT int gq_dequant(int t, const uint8_t *blocks, int64_t nblk, float *out) {
    int bs, wpb, nc, lo, hi; int16_t q[320]; float a[256], c[256]; cbk *k = cb_of(t);
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    if (k) { for (int64_t i = 0; i < nblk; i++) (k->par >= 2 ? iq1_dequant1 : cb_dequant1)(k, blocks + i * bs, out + i * wpb); return 0; }
    for (int64_t i = 0; i < nblk; i++) {
        const uint8_t *b = blocks + i * bs; float *y = out + i * wpb;
        get_codes(t, b, q); law(t, b, a, c);
        if (t == T_IQ4_NL || t == T_IQ4_XS) for (int w = 0; w < wpb; w++) y[w] = a[w] * KV4[q[w]];
        else if (t == T_IQ3_S)
            for (int w = 0; w < 256; w++) {
                float v = a[w] * (float)GQ_IQ3S_GRID[q[256 + (w >> 2)]][w & 3];
                y[w] = q[w] ? -v : v;
            }
        else for (int w = 0; w < wpb; w++) y[w] = a[w] * (float)q[w] + c[w];
    }
    return 0;
}

/* ---------------------------------------------------------------- the block law, predicted from the reference
 * Until now every quant's law bytes (d, dmin, the 6-bit scales and mins) were stored as they are, and with the codes
 * down to ~0.08 bits the law became ~86 % of what a quant costs. llama.cpp's law is not a min/max of the block (that
 * was measured worse): it is the weighted search of ggml-quants.c. So run that same search on the REFERENCE values and
 * store only the difference. A wrong prediction costs size, never exactness: the same function runs on both sides.
 * Canonical law integers (uint16 each, per block):
 *   Q8_0 / Q4_0 / Q5_0   [d]                              (fp16 bit pattern)
 *   Q4_1 / Q5_1          [d, m]
 *   Q4_K / Q5_K          [d, dmin, 8 scales, 8 mins]      (6-bit integers)
 *   Q6_K                 [d, 16 scales + 128]             (int8 scales)
 *   Q2_K                 [d, dmin, 16 scales, 16 mins]    (4-bit integers)
 *   Q3_K                 [d, 16 scales + 32]              (6-bit integers)
 * Other types return 0 and keep their law bytes as they are. Plain IEEE single operations in a fixed order. */
static int nlaw(int t) {
    switch (t) {
    case T_Q8_0: case T_Q4_0: case T_Q5_0: return 1;
    case T_Q4_1: case T_Q5_1: return 2;
    case T_Q4_K: case T_Q5_K: return 18;
    case T_Q6_K: case T_Q3_K: return 17;
    case T_Q2_K: return 34;
    case T_IQ4_NL: return 1;                         /* [d] */
    case T_IQ4_XS: return 9;                         /* [d, 8 sub-block scales + 32] (6-bit integers) */
    default: return 0;
    }
}

EXPORT int gq_nlaw(int t) { return nlaw(t); }

/* float32 -> fp16 bits, round to nearest even (ggml's conversion) */
static uint16_t f2h(float f) {
    uint32_t x, sign, mag, e, m, tt, r, half; int sh;
    memcpy(&x, &f, 4); sign = (x & 0x80000000u) >> 16; mag = x & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return (uint16_t)(sign | 0x7E00u);                  /* NaN -> one quiet NaN */
    if (mag >= 0x47800000u) return (uint16_t)(sign | 0x7C00u);                 /* >= 65536 -> inf */
    if ((mag >> 23) < 102) return (uint16_t)sign;                              /* < 2^-25 -> +-0 */
    if (mag < 0x38800000u) {                                                   /* subnormal half */
        sh = 126 - (int)(mag >> 23); m = (mag & 0x007FFFFFu) | 0x00800000u;
        tt = m >> sh; r = m & ((1u << sh) - 1u); half = 1u << (sh - 1);
        if (r > half || (r == half && (tt & 1))) tt++;
        return (uint16_t)(sign | tt);
    }
    e = (mag >> 23) - 112; m = mag & 0x007FFFFFu;
    tt = (e << 10) | (m >> 13); r = m & 0x1FFFu;
    if (r > 0x1000u || (r == 0x1000u && (tt & 1))) tt++;
    return (uint16_t)(sign | tt);
}

static float h2fv(uint16_t h) {                                                /* the half in a canonical law integer */
    uint8_t b[2]; b[0] = (uint8_t)h; b[1] = (uint8_t)(h >> 8); return h2f(b);
}

/* ggml's nearest_int: round half to even through the magic constant */
static int near_int(float fval) {
    float val = fval + 12582912.0f; int32_t i;
    memcpy(&i, &val, 4);
    return (int)((i & 0x007fffff) - 0x00400000);
}

static void put_scale_min_k4(uint8_t *q, const int *ls, const int *lm) {       /* 12 bytes, llama.cpp's packing */
    int j; memset(q, 0, 12);
    for (j = 0; j < 8; j++) {
        int s = ls[j] & 63, m = lm[j] & 63;
        if (j < 4) { q[j] = (uint8_t)s; q[j + 4] = (uint8_t)m; }
        else {
            q[j + 4] = (uint8_t)((s & 0xF) | ((m & 0xF) << 4));
            q[j - 4] |= (uint8_t)((s >> 4) << 6);
            q[j] |= (uint8_t)((m >> 4) << 6);
        }
    }
}

static void put_q3k_scales(uint8_t *q, const int *sc) {                        /* 12 bytes, llama.cpp's packing */
    int j; memset(q, 0, 12);
    for (j = 0; j < 16; j++) {
        int l = sc[j] & 63;
        if (j < 8) q[j] = (uint8_t)(l & 0xF);
        else q[j - 8] |= (uint8_t)((l & 0xF) << 4);
        q[j % 4 + 8] |= (uint8_t)((l >> 4) << (2 * (j / 4)));
    }
}

static void law_get(int t, const uint8_t *b, uint16_t *v) {
    int j;
    switch (t) {
    case T_Q8_0: case T_Q4_0: case T_Q5_0: v[0] = (uint16_t)(b[0] | (b[1] << 8)); break;
    case T_Q4_1: case T_Q5_1: v[0] = (uint16_t)(b[0] | (b[1] << 8)); v[1] = (uint16_t)(b[2] | (b[3] << 8)); break;
    case T_Q4_K: case T_Q5_K:
        v[0] = (uint16_t)(b[0] | (b[1] << 8)); v[1] = (uint16_t)(b[2] | (b[3] << 8));
        for (j = 0; j < 8; j++) { int sc, m; scale_min_k4(j, b + 4, &sc, &m); v[2 + j] = (uint16_t)sc; v[10 + j] = (uint16_t)m; }
        break;
    case T_Q6_K:
        v[0] = (uint16_t)(b[208] | (b[209] << 8));
        for (j = 0; j < 16; j++) v[1 + j] = (uint16_t)((int)(int8_t)b[192 + j] + 128);
        break;
    case T_Q2_K:
        v[0] = (uint16_t)(b[80] | (b[81] << 8)); v[1] = (uint16_t)(b[82] | (b[83] << 8));
        for (j = 0; j < 16; j++) { v[2 + j] = (uint16_t)(b[j] & 15); v[18 + j] = (uint16_t)(b[j] >> 4); }
        break;
    case T_Q3_K: {
        int8_t sc[16]; unpack_q3k_scales(b + 96, sc);
        v[0] = (uint16_t)(b[108] | (b[109] << 8));
        for (j = 0; j < 16; j++) v[1 + j] = (uint16_t)(sc[j] & 63);     /* the stored 6-bit field is the scale + 32 */
    } break;
    case T_IQ4_NL: v[0] = (uint16_t)(b[0] | (b[1] << 8)); break;
    case T_IQ4_XS: {
        unsigned sh = (unsigned)b[2] | ((unsigned)b[3] << 8);
        v[0] = (uint16_t)(b[0] | (b[1] << 8));
        for (j = 0; j < 8; j++) v[1 + j] = (uint16_t)(((b[4 + j / 2] >> (4 * (j & 1))) & 15) | (((sh >> (2 * j)) & 3) << 4));
    } break;
    default: break;
    }
}

static void law_put(int t, uint8_t *b, const uint16_t *v) {
    int j;
    switch (t) {
    case T_Q8_0: case T_Q4_0: case T_Q5_0: b[0] = (uint8_t)v[0]; b[1] = (uint8_t)(v[0] >> 8); break;
    case T_Q4_1: case T_Q5_1:
        b[0] = (uint8_t)v[0]; b[1] = (uint8_t)(v[0] >> 8); b[2] = (uint8_t)v[1]; b[3] = (uint8_t)(v[1] >> 8); break;
    case T_Q4_K: case T_Q5_K: {
        int ls[8], lm[8];
        b[0] = (uint8_t)v[0]; b[1] = (uint8_t)(v[0] >> 8); b[2] = (uint8_t)v[1]; b[3] = (uint8_t)(v[1] >> 8);
        for (j = 0; j < 8; j++) { ls[j] = v[2 + j] & 63; lm[j] = v[10 + j] & 63; }
        put_scale_min_k4(b + 4, ls, lm);
    } break;
    case T_Q6_K:
        b[208] = (uint8_t)v[0]; b[209] = (uint8_t)(v[0] >> 8);
        for (j = 0; j < 16; j++) b[192 + j] = (uint8_t)((int)v[1 + j] - 128);
        break;
    case T_Q2_K:
        b[80] = (uint8_t)v[0]; b[81] = (uint8_t)(v[0] >> 8); b[82] = (uint8_t)v[1]; b[83] = (uint8_t)(v[1] >> 8);
        for (j = 0; j < 16; j++) b[j] = (uint8_t)((v[2 + j] & 15) | ((v[18 + j] & 15) << 4));
        break;
    case T_Q3_K: {
        int sc[16];
        b[108] = (uint8_t)v[0]; b[109] = (uint8_t)(v[0] >> 8);
        for (j = 0; j < 16; j++) sc[j] = (int)v[1 + j] & 63;
        put_q3k_scales(b + 96, sc);
    } break;
    case T_IQ4_NL: b[0] = (uint8_t)v[0]; b[1] = (uint8_t)(v[0] >> 8); break;
    case T_IQ4_XS: {
        unsigned sh = 0;
        b[0] = (uint8_t)v[0]; b[1] = (uint8_t)(v[0] >> 8); b[4] = b[5] = b[6] = b[7] = 0;
        for (j = 0; j < 8; j++) { b[4 + j / 2] |= (uint8_t)((v[1 + j] & 15) << (4 * (j & 1))); sh |= (unsigned)((v[1 + j] >> 4) & 3) << (2 * j); }
        b[2] = (uint8_t)sh; b[3] = (uint8_t)(sh >> 8);
    } break;
    default: break;
    }
}

/* ggml-quants.c make_qkx2_quants: the scale and min of one sub-block by a weighted search */
static float make_qkx2(int n, int nmax, const float *x, const float *w, float *the_min,
                       float rmin, float rdelta, int nstep, int use_mad) {
    float min = x[0], max = x[0], sum_w = w[0], sum_x = w[0] * x[0], iscale, scale, best_mad = 0.0f;
    int i, is;
    uint8_t L[32], Laux[32];
    for (i = 1; i < n; i++) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        sum_w += w[i]; sum_x += w[i] * x[i];
    }
    if (min > 0.0f) min = 0.0f;
    if (max == min) { *the_min = -min; return 0.0f; }
    iscale = (float)nmax / (max - min); scale = 1.0f / iscale;
    for (i = 0; i < n; i++) {
        int l = near_int(iscale * (x[i] - min));
        float diff;
        l = l < 0 ? 0 : (l > nmax ? nmax : l); L[i] = (uint8_t)l;
        diff = scale * (float)L[i] + min - x[i];
        diff = use_mad ? fabsf(diff) : diff * diff;
        best_mad += w[i] * diff;
    }
    if (nstep < 1) { *the_min = -min; return scale; }
    for (is = 0; is <= nstep; is++) {
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f, D;
        iscale = (rmin + rdelta * (float)is + (float)nmax) / (max - min);
        for (i = 0; i < n; i++) {
            int l = near_int(iscale * (x[i] - min));
            l = l < 0 ? 0 : (l > nmax ? nmax : l); Laux[i] = (uint8_t)l;
            sum_l += w[i] * (float)l; sum_l2 += w[i] * (float)l * (float)l; sum_xl += w[i] * (float)l * x[i];
        }
        D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.0f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D, mad = 0.0f;
            if (this_min > 0.0f) { this_min = 0.0f; this_scale = sum_xl / sum_l2; }
            for (i = 0; i < n; i++) {
                float diff = this_scale * (float)Laux[i] + this_min - x[i];
                diff = use_mad ? fabsf(diff) : diff * diff;
                mad += w[i] * diff;
            }
            if (mad < best_mad) {
                for (i = 0; i < n; i++) L[i] = Laux[i];
                best_mad = mad; scale = this_scale; min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

/* The search of make_qkx2 / z_qkx2 for the 8 sub-blocks of one Q4_K / Q5_K block at once: sub-block j is lane j of
 * an AVX2 register. Every lane does the operations of the scalar code in the scalar order (no reassociation; a fused
 * product only where fz says the scalar code fuses it), so each lane gives the scalar result bit for bit. The scalar
 * skip of a step whose integers equal the step before is taken only when all 8 lanes repeat; a lane that repeats while
 * another does not is computed again, which gives the result it had (see z_qkx2). Checked against the scalar code in
 * tests/test_ggufq_x8.py. Returns -1 where AVX2 is not available or the lanes are switched off (gq_simd): the caller
 * then runs the scalar search. */
static int x8_mode = -1;                                         /* -1 not probed, 0 scalar, 1 lanes */
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define X8_LANES 1
#include <immintrin.h>
#include <cpuid.h>
static int x8_cpu(void) {                                        /* AVX2 + FMA, and the OS saves the AVX registers */
    unsigned a, b, c, d, lo, hi;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1u << 12)) || !(c & (1u << 27)) || !(c & (1u << 28))) return 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0)); (void)hi;
    if ((lo & 6) != 6) return 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    return (int)((b >> 5) & 1);
}
#define X8T __attribute__((target("avx2,fma")))
#elif defined(__aarch64__) && !defined(__ARM_BIG_ENDIAN) && (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12))
#define X8_LANES 1
#include "x8_neon.h"                                             /* the same code on pairs of NEON registers */
static int x8_cpu(void) { return 1; }
#define X8T
#endif
#ifdef X8_LANES
#define ZB8(k) ((fz >> (k)) & 1)
X8T static inline __m256 x8fa(int f, __m256 a, __m256 b, __m256 c) { return f ? _mm256_fmadd_ps(a, b, c) : _mm256_add_ps(_mm256_mul_ps(a, b), c); }
X8T static inline __m256i x8ni(int f, __m256 a, __m256 b) {    /* nearest_int(a * b) */
    __m256 k = _mm256_set1_ps(12582912.0f), v = f ? _mm256_fmadd_ps(a, b, k) : _mm256_add_ps(_mm256_mul_ps(a, b), k);
    return _mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(v), _mm256_set1_epi32(0x007fffff)), _mm256_set1_epi32(0x00400000));
}
X8T static inline __m256 x8dif(int fl, int fr, __m256 a, __m256 b, __m256 c, __m256 d) {   /* a * b - c * d */
    if (fl) return _mm256_fmsub_ps(a, b, _mm256_mul_ps(c, d));
    if (fr) return _mm256_fnmadd_ps(c, d, _mm256_mul_ps(a, b));
    return _mm256_sub_ps(_mm256_mul_ps(a, b), _mm256_mul_ps(c, d));
}
X8T static inline __attribute__((always_inline)) int qkx_x8_n(uint64_t fz, const int n, int nmax, const float *x, const float *w, float *scales, float *mins, float rmin, float rdelta, int nstep, int mad_) {
    __m256 X[32], W[32], mn, mx, sw, sx, mn0, rng, isc, scale, best, zero = _mm256_setzero_ps(), sign = _mm256_set1_ps(-0.0f), fnmax = _mm256_set1_ps((float)nmax);
    __m256i L[32], P[32], inmax = _mm256_set1_epi32(nmax), izero = _mm256_setzero_si256();
    __m256 degen; int i, is;
    for (i = 0; i < n; i++) {                                   /* lane j = weight i of sub-block j */
        X[i] = _mm256_set_ps(x[7 * n + i], x[6 * n + i], x[5 * n + i], x[4 * n + i], x[3 * n + i], x[2 * n + i], x[n + i], x[i]);
        W[i] = _mm256_set_ps(w[7 * n + i], w[6 * n + i], w[5 * n + i], w[4 * n + i], w[3 * n + i], w[2 * n + i], w[n + i], w[i]);
    }
    mn = X[0]; mx = X[0]; sw = W[0]; sx = _mm256_mul_ps(W[0], X[0]);
    for (i = 1; i < n; i++) {
        mn = _mm256_min_ps(X[i], mn); mx = _mm256_max_ps(X[i], mx);  /* x < min ? x : min, x > max ? x : max */
        sw = _mm256_add_ps(sw, W[i]); sx = x8fa(ZB8(2), W[i], X[i], sx);
    }
    mn = _mm256_blendv_ps(mn, zero, _mm256_cmp_ps(mn, zero, _CMP_GT_OQ));
    mn0 = mn; degen = _mm256_cmp_ps(mx, mn, _CMP_LE_OQ);
    rng = _mm256_sub_ps(mx, mn); isc = _mm256_div_ps(fnmax, rng); scale = _mm256_div_ps(_mm256_set1_ps(1.0f), isc); best = zero;
    for (i = 0; i < n; i++) {
        __m256i l = x8ni(ZB8(3), isc, _mm256_sub_ps(X[i], mn)); __m256 d;
        l = _mm256_min_epi32(_mm256_max_epi32(l, izero), inmax);
        d = _mm256_sub_ps(x8fa(ZB8(4), scale, _mm256_cvtepi32_ps(l), mn), X[i]);
        d = mad_ ? _mm256_andnot_ps(sign, d) : _mm256_mul_ps(d, d);
        best = x8fa(ZB8(5), W[i], d, best);
    }
    for (is = 0; is <= nstep; is++) {
        float t = ZB8(6) ? __builtin_fmaf(rdelta, (float)is, rmin) : rdelta * (float)is + rmin;
        __m256 sl = zero, sl2 = zero, sxl = zero, D, dpos, ts, tm, mpos, mad = zero, take;
        rng = _mm256_sub_ps(mx, mn); isc = _mm256_div_ps(_mm256_set1_ps(t + (float)nmax), rng);
        for (i = 0; i < n; i++) {
            __m256 dv = _mm256_sub_ps(X[i], mn);
            if (ZB8(40)) {
                __m256 v = _mm256_mul_ps(isc, dv), pos = _mm256_cmp_ps(v, zero, _CMP_GT_OQ);
                v = _mm256_min_ps(v, fnmax);                     /* v > nmax ? nmax : v */
                L[i] = _mm256_and_si256(x8ni(0, v, _mm256_set1_ps(1.0f)), _mm256_castps_si256(pos));
            } else L[i] = _mm256_min_epi32(_mm256_max_epi32(x8ni(ZB8(7), isc, dv), izero), inmax);
        }
        if (is > 0) {
            __m256i eq = _mm256_cmpeq_epi32(L[0], P[0]);
            for (i = 1; i < n; i++) eq = _mm256_and_si256(eq, _mm256_cmpeq_epi32(L[i], P[i]));
            if (_mm256_movemask_epi8(eq) == -1) continue;
        }
        for (i = 0; i < n; i++) P[i] = L[i];
        for (i = 0; i < n; i++) {
            __m256 lf = _mm256_cvtepi32_ps(L[i]), wl = _mm256_mul_ps(W[i], lf);
            sl = x8fa(ZB8(8), W[i], lf, sl); sl2 = x8fa(ZB8(9), wl, lf, sl2); sxl = x8fa(ZB8(10), wl, X[i], sxl);
        }
        D = x8dif(ZB8(11), ZB8(12), sw, sl2, sl, sl);
        dpos = _mm256_cmp_ps(D, zero, _CMP_GT_OQ);
        if (!_mm256_movemask_ps(dpos)) continue;
        ts = _mm256_div_ps(x8dif(ZB8(13), ZB8(14), sw, sxl, sx, sl), D); tm = _mm256_div_ps(x8dif(ZB8(15), ZB8(16), sl2, sx, sl, sxl), D);
        mpos = _mm256_cmp_ps(tm, zero, _CMP_GT_OQ);
        tm = _mm256_blendv_ps(tm, zero, mpos); ts = _mm256_blendv_ps(ts, _mm256_div_ps(sxl, sl2), mpos);
        for (i = 0; i < n; i++) {
            __m256 d = _mm256_sub_ps(x8fa(ZB8(17), ts, _mm256_cvtepi32_ps(L[i]), tm), X[i]);
            d = mad_ ? _mm256_andnot_ps(sign, d) : _mm256_mul_ps(d, d);
            mad = x8fa(ZB8(18), W[i], d, mad);
        }
        take = _mm256_and_ps(dpos, _mm256_cmp_ps(mad, best, _CMP_LT_OQ));
        best = _mm256_blendv_ps(best, mad, take); scale = _mm256_blendv_ps(scale, ts, take); mn = _mm256_blendv_ps(mn, tm, take);
    }
    scale = _mm256_blendv_ps(scale, zero, degen); mn = _mm256_blendv_ps(mn, mn0, degen);
    _mm256_storeu_ps(scales, scale); _mm256_storeu_ps(mins, _mm256_xor_ps(mn, sign));   /* the_min = -min */
    return 0;
}
X8T static int qkx_x8_avx2(uint64_t fz, int nmax, const float *x, const float *w, float *scales, float *mins, float rmin, float rdelta, int nstep, int mad_) { return qkx_x8_n(fz, 32, nmax, x, w, scales, mins, rmin, rdelta, nstep, mad_); }
X8T static int qkx_x8_16(uint64_t fz, int nmax, const float *x, const float *w, float *scales, float *mins, float rmin, float rdelta, int nstep, int mad_) { return qkx_x8_n(fz, 16, nmax, x, w, scales, mins, rmin, rdelta, nstep, mad_); }
static int qkx_x8(uint64_t fz, int nmax, const float *x, const float *w, float *scales, float *mins, float rmin, float rdelta, int nstep, int mad_) {
    if (x8_mode < 0) x8_mode = x8_cpu();
    if (!x8_mode) return -1;
    return qkx_x8_avx2(fz, nmax, x, w, scales, mins, rmin, rdelta, nstep, mad_);
}
/* predict's code loop on 8 lanes: (ref - c) / a, rounded to nearest even (rintf in the default mode), 0 where a == 0,
 * then clampi. The same IEEE single operations on each weight, so the same codes (tests/test_ggufq_x8.py). */
X8T static void pred_x8_avx2(const float *ref, const float *a, const float *c, int n, int lo, int hi, int16_t *p) {
    const __m256 zero = _mm256_setzero_ps(), flo = _mm256_set1_ps((float)lo), fhi = _mm256_set1_ps((float)hi);
    const __m256i nanv = _mm256_set1_epi32(lo > 0 ? lo : (hi < 0 ? hi : 0));
    for (int w = 0; w < n; w += 8) {
        __m256 A = _mm256_loadu_ps(a + w);
        __m256 x = _mm256_round_ps(_mm256_div_ps(_mm256_sub_ps(_mm256_loadu_ps(ref + w), _mm256_loadu_ps(c + w)), A), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        x = _mm256_and_ps(x, _mm256_cmp_ps(A, zero, _CMP_NEQ_UQ));           /* a != 0 as C has it: true for NaN */
        __m256 isn = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
        __m256 v = _mm256_min_ps(_mm256_max_ps(x, flo), fhi);               /* NaN lanes are replaced below */
        __m256i q = _mm256_blendv_epi8(_mm256_cvttps_epi32(v), nanv, _mm256_castps_si256(isn));
        _mm_storeu_si128((__m128i *)(p + w), _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1)));
    }
}
static int pred_x8(const float *ref, const float *a, const float *c, int n, int lo, int hi, int16_t *p) {
    if (x8_mode < 0) x8_mode = x8_cpu();
    if (x8_mode != 1) return -1;
    pred_x8_avx2(ref, a, c, n, lo, hi, p);
    return 0;
}
/* make_qx_quants (z_qx with L == NULL; make_qx2 is z_qx with fz = 0, no qw, weights x^2, statement for statement) for
 * 8 Q6_K sub-blocks of 16 at once, sub-block j = lane j, the scalar operations in the scalar order. */
X8T static void qx_x8_avx2(uint64_t fz, int nmax, const float *x, const float *qw, int wx2, float *out) {
    __m256 X[16], WW[16], amax = _mm256_setzero_ps(), mx = _mm256_setzero_ps(), zero = _mm256_setzero_ps(), sign = _mm256_set1_ps(-0.0f);
    __m256 isc, sumlx = zero, suml2 = zero, scale, best, degen;
    __m256i lo = _mm256_set1_epi32(-nmax), hi = _mm256_set1_epi32(nmax - 1);
    int i, is;
    for (i = 0; i < 16; i++) {
        X[i] = _mm256_set_ps(x[112 + i], x[96 + i], x[80 + i], x[64 + i], x[48 + i], x[32 + i], x[16 + i], x[i]);
        if (qw) WW[i] = _mm256_set_ps(qw[112 + i], qw[96 + i], qw[80 + i], qw[64 + i], qw[48 + i], qw[32 + i], qw[16 + i], qw[i]);
        else WW[i] = wx2 ? _mm256_mul_ps(X[i], X[i]) : _mm256_set1_ps(1.0f);
    }
    for (i = 0; i < 16; i++) {                                   /* if (ax > amax) { amax = ax; max = x; } */
        __m256 ax = _mm256_andnot_ps(sign, X[i]), gt = _mm256_cmp_ps(ax, amax, _CMP_GT_OQ);
        amax = _mm256_blendv_ps(amax, ax, gt); mx = _mm256_blendv_ps(mx, X[i], gt);
    }
    degen = _mm256_cmp_ps(amax, _mm256_set1_ps(1e-15f), _CMP_LT_OQ);
    isc = _mm256_div_ps(_mm256_set1_ps(-(float)nmax), mx);
    for (i = 0; i < 16; i++) {
        __m256 lf = _mm256_cvtepi32_ps(_mm256_min_epi32(_mm256_max_epi32(x8ni(ZB8(48), isc, X[i]), lo), hi));
        sumlx = x8fa(ZB8(49), _mm256_mul_ps(WW[i], X[i]), lf, sumlx); suml2 = x8fa(ZB8(50), _mm256_mul_ps(WW[i], lf), lf, suml2);
    }
    scale = _mm256_blendv_ps(zero, _mm256_div_ps(sumlx, suml2), _mm256_cmp_ps(suml2, zero, _CMP_NEQ_UQ));
    best = _mm256_mul_ps(scale, sumlx);
    for (is = -9; is <= 9; is++) {
        float t; __m256 take;
        if (is == 0) continue;
        t = ZB8(51) ? __builtin_fmaf(0.1f, (float)is, (float)nmax) : 0.1f * (float)is + (float)nmax;
        isc = _mm256_div_ps(_mm256_set1_ps(-t), mx); sumlx = suml2 = zero;
        for (i = 0; i < 16; i++) {
            __m256 lf = _mm256_cvtepi32_ps(_mm256_min_epi32(_mm256_max_epi32(x8ni(ZB8(52), isc, X[i]), lo), hi));
            sumlx = x8fa(ZB8(53), _mm256_mul_ps(WW[i], X[i]), lf, sumlx); suml2 = x8fa(ZB8(54), _mm256_mul_ps(WW[i], lf), lf, suml2);
        }
        take = _mm256_and_ps(_mm256_cmp_ps(suml2, zero, _CMP_GT_OQ), _mm256_cmp_ps(_mm256_mul_ps(sumlx, sumlx), _mm256_mul_ps(best, suml2), _CMP_GT_OQ));
        if (!_mm256_movemask_ps(take)) continue;
        { __m256 ns = _mm256_div_ps(sumlx, suml2); scale = _mm256_blendv_ps(scale, ns, take); best = _mm256_blendv_ps(best, _mm256_mul_ps(ns, sumlx), take); }
    }
    _mm256_storeu_ps(out, _mm256_blendv_ps(scale, zero, degen));
}
/* the 16 sub-block scales of a Q6_K block: 0, or -1 (lanes off / no AVX2: the caller searches scalar) */
static int q2k_x8(uint64_t fz, const float *x, const float *w, float *scales, float *mins, float rmin, float rdelta, int nstep, int mad_) {      /* Q2_K: 16 sub-blocks of 16 weights, levels 0..3 */
    if (x8_mode < 0) x8_mode = x8_cpu();
    if (!x8_mode) return -1;
    qkx_x8_16(fz, 3, x, w, scales, mins, rmin, rdelta, nstep, mad_); qkx_x8_16(fz, 3, x + 128, w + 128, scales + 8, mins + 8, rmin, rdelta, nstep, mad_);
    return 0;
}
static int q3k_x8(uint64_t fz, const float *x, const float *w, float *out) {       /* Q3_K with weights: 16 sub-blocks of 16, levels -4..3 */
    if (x8_mode < 0) x8_mode = x8_cpu();
    if (!x8_mode) return -1;
    qx_x8_avx2(fz, 4, x, w, 0, out); qx_x8_avx2(fz, 4, x + 128, w + 128, 0, out + 8);
    return 0;
}
static int qx16_x8(uint64_t fz, const float *x, const float *qw, int wx2, float *out) {
    if (x8_mode < 0) x8_mode = x8_cpu();
    if (!x8_mode) return -1;
    qx_x8_avx2(fz, 32, x, qw, wx2, out); qx_x8_avx2(fz, 32, x + 128, qw ? qw + 128 : 0, wx2, out + 8);
    return 0;
}
#undef ZB8
#else
static int qkx_x8(uint64_t fz, int nmax, const float *x, const float *w, float *scales, float *mins, float rmin, float rdelta, int nstep, int mad_) {
    (void)fz; (void)nmax; (void)x; (void)w; (void)scales; (void)mins; (void)rmin; (void)rdelta; (void)nstep; (void)mad_; x8_mode = 0; return -1;
}
static int q2k_x8(uint64_t fz, const float *x, const float *w, float *scales, float *mins, float rmin, float rdelta, int nstep, int mad_) { (void)fz; (void)x; (void)w; (void)scales; (void)mins; (void)rmin; (void)rdelta; (void)nstep; (void)mad_; return -1; }
static int q3k_x8(uint64_t fz, const float *x, const float *w, float *out) { (void)fz; (void)x; (void)w; (void)out; return -1; }
static int qx16_x8(uint64_t fz, const float *x, const float *qw, int wx2, float *out) { (void)fz; (void)x; (void)qw; (void)wx2; (void)out; x8_mode = 0; return -1; }
/* no lanes on this processor: predict() takes its plain loop (the same codes; the lanes only reproduce it) */
static int pred_x8(const float *ref, const float *a, const float *c, int n, int lo, int hi, int16_t *p) {
    (void)ref; (void)a; (void)c; (void)n; (void)lo; (void)hi; (void)p; return -1;
}
#endif
/* mode -1: ask; 0: scalar search; 1: lanes where the processor has them. Returns the mode in force. */
EXPORT int gq_simd(int mode) {
    float x[256] = {0}, w[256] = {0}, s[8], m[8];
    if (mode >= 0) x8_mode = mode ? -1 : 0;
    if (x8_mode < 0) qkx_x8(0, 15, x, w, s, m, -1.0f, 0.1f, 0, 0);
    return x8_mode;
}

/* ggml-quants.c make_qx_quants with rmse_type 1 (the weight is x*x); the scale only */
static float make_qx2(int n, int nmax, const float *x, int steps) {
    float max = 0.0f, amax = 0.0f, iscale, sumlx = 0.0f, suml2 = 0.0f, scale, best;
    int i, is;
    for (i = 0; i < n; i++) { float ax = fabsf(x[i]); if (ax > amax) { amax = ax; max = x[i]; } }
    if (amax < 1e-15f) return 0.0f;
    iscale = -(float)nmax / max;
    for (i = 0; i < n; i++) {
        int l = near_int(iscale * x[i]);
        float ww = x[i] * x[i];
        l = l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l);
        sumlx += ww * x[i] * (float)l; suml2 += ww * (float)l * (float)l;
    }
    scale = suml2 != 0.0f ? sumlx / suml2 : 0.0f;
    best = scale * sumlx;
    for (is = -steps; is <= steps; is++) {
        if (is == 0) continue;
        iscale = -((float)nmax + 0.1f * (float)is) / max;
        sumlx = suml2 = 0.0f;
        for (i = 0; i < n; i++) {
            int l = near_int(iscale * x[i]);
            float ww = x[i] * x[i];
            l = l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l);
            sumlx += ww * x[i] * (float)l; suml2 += ww * (float)l * (float)l;
        }
        if (suml2 > 0.0f && sumlx * sumlx > best * suml2) { scale = sumlx / suml2; best = scale * sumlx; }
    }
    return scale;
}

static float make_qx(int n, int nmax, const float *x) { return make_qx2(n, nmax, x, 9); }

/* ggml-quants.c make_q3_quants with do_rmse (Q3_K's sub-block scale): a greedy refinement of each code */
static float make_q3(int n, int nmax, const float *x, int tries) {
    float max = 0.0f, amax = 0.0f, iscale, sumlx = 0.0f, suml2 = 0.0f;
    int L[16], i, itry;
    for (i = 0; i < n; i++) { float ax = fabsf(x[i]); if (ax > amax) { amax = ax; max = x[i]; } }
    if (amax < 1e-15f) return 0.0f;
    iscale = -(float)nmax / max;
    for (i = 0; i < n; i++) {
        int l = near_int(iscale * x[i]);
        float ww = x[i] * x[i];
        l = l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l); L[i] = l;
        sumlx += ww * x[i] * (float)l; suml2 += ww * (float)l * (float)l;
    }
    for (itry = 0; itry < tries; itry++) {
        int changed = 0;
        for (i = 0; i < n; i++) {
            float ww = x[i] * x[i], slx = sumlx - ww * x[i] * (float)L[i], sl2;
            int nl;
            if (!(slx > 0.0f)) continue;
            sl2 = suml2 - ww * (float)L[i] * (float)L[i];
            nl = near_int(x[i] * sl2 / slx);
            nl = nl < -nmax ? -nmax : (nl > nmax - 1 ? nmax - 1 : nl);
            if (nl == L[i]) continue;
            slx += ww * x[i] * (float)nl; sl2 += ww * (float)nl * (float)nl;
            if (sl2 > 0.0f && slx * slx * suml2 > sumlx * sumlx * sl2) {
                L[i] = nl; sumlx = slx; suml2 = sl2; changed++;
            }
        }
        if (!changed) break;
    }
    return suml2 != 0.0f ? sumlx / suml2 : 0.0f;
}

static float make_q3_quants(int n, int nmax, const float *x) { return make_q3(n, nmax, x, 5); }

/* The sub-block scales (and mins) the search finds for `x`, before they are quantised against the block's d. Shared by
 * the plain prediction and the conditional one below. -> how many sub-blocks, 0 for a type without them. */
static void iq4_law(int t, const float *x, const float *qw, int usew, uint64_t fz, uint16_t *v, float *sm);

static int sub_scales(int t, const float *x, float *scales, float *mins) {
    int i, j;
    switch (t) {
    case T_IQ4_XS: {
        uint16_t v[9]; float sm[32];
        iq4_law(t, x, 0, 0, 0, v, sm);
        for (j = 0; j < 8; j++) { scales[j] = sm[j]; mins[j] = 0.0f; }
        return 8;
    }
    case T_Q4_K: case T_Q5_K: {
        int nmax = (t == T_Q4_K) ? 15 : 31, nstep = (t == T_Q4_K) ? 20 : 15;
        float rmin = (t == T_Q4_K) ? -1.0f : -0.5f, w[32];
        for (j = 0; j < 8; j++) {
            float sum_x2 = 0.0f, av_x;
            for (i = 0; i < 32; i++) sum_x2 += x[32 * j + i] * x[32 * j + i];
            av_x = sqrtf(sum_x2 / 32.0f);
            for (i = 0; i < 32; i++) w[i] = av_x + fabsf(x[32 * j + i]);
            scales[j] = make_qkx2(32, nmax, x + 32 * j, w, &mins[j], rmin, 0.1f, nstep, 0);
        }
        return 8;
    }
    case T_Q2_K: {
        float w[16];
        for (j = 0; j < 16; j++) {
            for (i = 0; i < 16; i++) w[i] = fabsf(x[16 * j + i]);
            scales[j] = make_qkx2(16, 3, x + 16 * j, w, &mins[j], -0.5f, 0.1f, 15, 1);
        }
        return 16;
    }
    case T_Q6_K:
        if (qx16_x8(0, x, 0, 1, scales)) for (j = 0; j < 16; j++) scales[j] = make_qx(16, 32, x + 16 * j);
        for (j = 0; j < 16; j++) mins[j] = 0.0f;
        return 16;
    case T_Q3_K:
        for (j = 0; j < 16; j++) { scales[j] = make_q3_quants(16, 4, x + 16 * j); mins[j] = 0.0f; }
        return 16;
    default: return 0;
    }
}

/* The scale integers predicted from the reference but quantised against the FILE'S OWN d (and dmin), which v already
 * holds. Measured on real Hub files 2026-12-01: with d predicted too, one bit of difference in d moves every scale of
 * the block, and the law of a Q6_K file then had to be stored as it is (3.09 % of the file) although 99.9 % of the
 * fields were right wherever d happened to match. Conditioned on the stored d there is nothing left to pay. */
static void law_cond_sm(int t, int ns, const float *scales, const float *mins, uint16_t *v) {
    float d, dm;
    int j;
    if (!ns) return;
    d = h2fv(v[0]);
    switch (t) {
    case T_Q4_K: case T_Q5_K: case T_Q2_K: {
        int hi = (t == T_Q2_K) ? 15 : 63, off = (t == T_Q2_K) ? 18 : 10;
        dm = h2fv(v[1]);
        if (!(d > 0.0f) || !(d == d) || !(dm == dm)) return;
        for (j = 0; j < ns; j++) {
            int a = near_int(scales[j] / d);
            v[2 + j] = (uint16_t)(a > hi ? hi : (a < 0 ? 0 : a));
            if (dm > 0.0f) {
                int b2 = near_int(mins[j] / dm);
                v[off + j] = (uint16_t)(b2 > hi ? hi : (b2 < 0 ? 0 : b2));
            } else v[off + j] = 0;
        }
    } break;
    case T_Q6_K: {
        if (!(d != 0.0f) || !(d == d)) return;
        for (j = 0; j < 16; j++) {
            int l = near_int(scales[j] / d);
            v[1 + j] = (uint16_t)((l > 127 ? 127 : (l < -128 ? -128 : l)) + 128);
        }
    } break;
    case T_Q3_K: {
        if (!(d != 0.0f) || !(d == d)) return;
        for (j = 0; j < 16; j++) {
            int l = near_int(scales[j] / d);
            v[1 + j] = (uint16_t)((l < -32 ? -32 : (l > 31 ? 31 : l)) + 32);
        }
    } break;
    case T_IQ4_XS: {
        if (!(d != 0.0f) || !(d == d)) return;
        for (j = 0; j < 8; j++) {
            int l = near_int(scales[j] / d);
            v[1 + j] = (uint16_t)((l < -32 ? -32 : (l > 31 ? 31 : l)) + 32);
        }
    } break;
    default: break;
    }
}

static void law_cond(int t, const float *x, uint16_t *v) {
    float scales[16], mins[16];
    law_cond_sm(t, sub_scales(t, x, scales, mins), scales, mins, v);
}

static void law_pred(int t, const float *x, uint16_t *v) {
    int i, j;
    switch (t) {
    case T_Q8_0: {
        float amax = 0.0f;
        for (i = 0; i < 32; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
        v[0] = f2h(amax / 127.0f);
    } break;
    case T_Q4_0: case T_Q5_0: {
        float max = 0.0f, amax = 0.0f;
        for (i = 0; i < 32; i++) { float a = fabsf(x[i]); if (amax < a) { amax = a; max = x[i]; } }
        v[0] = f2h(max / (t == T_Q4_0 ? -8.0f : -16.0f));
    } break;
    case T_Q4_1: case T_Q5_1: {
        float mn = x[0], mx = x[0];
        for (i = 1; i < 32; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
        v[0] = f2h((mx - mn) / (t == T_Q4_1 ? 15.0f : 31.0f)); v[1] = f2h(mn);
    } break;
    case T_Q4_K: case T_Q5_K: {
        int nmax = (t == T_Q4_K) ? 15 : 31, nstep = (t == T_Q4_K) ? 20 : 15;
        float rmin = (t == T_Q4_K) ? -1.0f : -0.5f;
        float scales[8], mins[8], w[32], max_scale = 0.0f, max_min = 0.0f, inv_scale, inv_min;
        int ls[8], lm[8];
        float w8[256];
        for (j = 0; j < 8; j++) {
            float sum_x2 = 0.0f, av_x;
            for (i = 0; i < 32; i++) sum_x2 += x[32 * j + i] * x[32 * j + i];
            av_x = sqrtf(sum_x2 / 32.0f);
            for (i = 0; i < 32; i++) w8[32 * j + i] = av_x + fabsf(x[32 * j + i]);
        }
        if (qkx_x8(0, nmax, x, w8, scales, mins, rmin, 0.1f, nstep, 0))
            for (j = 0; j < 8; j++) { for (i = 0; i < 32; i++) w[i] = w8[32 * j + i]; scales[j] = make_qkx2(32, nmax, x + 32 * j, w, &mins[j], rmin, 0.1f, nstep, 0); }
        for (j = 0; j < 8; j++) {
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
        inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
        for (j = 0; j < 8; j++) {
            int a = near_int(inv_scale * scales[j]), b2 = near_int(inv_min * mins[j]);
            ls[j] = a > 63 ? 63 : (a < 0 ? 0 : a); lm[j] = b2 > 63 ? 63 : (b2 < 0 ? 0 : b2);
        }
        v[0] = f2h(max_scale / 63.0f); v[1] = f2h(max_min / 63.0f);
        for (j = 0; j < 8; j++) { v[2 + j] = (uint16_t)ls[j]; v[10 + j] = (uint16_t)lm[j]; }
    } break;
    case T_Q6_K: {
        float scales[16], max_scale = 0.0f, max_abs = 0.0f, iscale;
        float q6[16]; int q6v = !qx16_x8(0, x, 0, 1, q6);
        for (j = 0; j < 16; j++) {
            float s = q6v ? q6[j] : make_qx(16, 32, x + 16 * j), a = fabsf(s);
            scales[j] = s;
            if (a > max_abs) { max_abs = a; max_scale = s; }
        }
        if (max_abs < 1e-15f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 128; break; }
        iscale = -128.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = near_int(iscale * scales[j]);
            if (l > 127) l = 127;
            if (l < -128) l = -128;
            v[1 + j] = (uint16_t)(l + 128);
        }
    } break;
    case T_Q2_K: {
        float scales[16], mins[16], w[16], max_scale = 0.0f, max_min = 0.0f;
        for (j = 0; j < 16; j++) {
            for (i = 0; i < 16; i++) w[i] = fabsf(x[16 * j + i]);
            scales[j] = make_qkx2(16, 3, x + 16 * j, w, &mins[j], -0.5f, 0.1f, 15, 1);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        v[0] = f2h(max_scale > 0.0f ? max_scale / 15.0f : 0.0f);
        v[1] = f2h(max_min > 0.0f ? max_min / 15.0f : 0.0f);
        for (j = 0; j < 16; j++) {
            int a = max_scale > 0.0f ? near_int(15.0f / max_scale * scales[j]) : 0;
            int b2 = max_min > 0.0f ? near_int(15.0f / max_min * mins[j]) : 0;
            v[2 + j] = (uint16_t)(a > 15 ? 15 : (a < 0 ? 0 : a));
            v[18 + j] = (uint16_t)(b2 > 15 ? 15 : (b2 < 0 ? 0 : b2));
        }
    } break;
    case T_Q3_K: {
        float scales[16], max_scale = 0.0f, amax = 0.0f, iscale;
        for (j = 0; j < 16; j++) {
            float s = make_q3_quants(16, 4, x + 16 * j), a = fabsf(s);
            scales[j] = s;
            if (a > amax) { amax = a; max_scale = s; }
        }
        if (max_scale == 0.0f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 32; break; }
        iscale = -32.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = near_int(iscale * scales[j]);
            l = l < -32 ? -32 : (l > 31 ? 31 : l);
            v[1 + j] = (uint16_t)(l + 32);
        }
    } break;
    case T_IQ4_NL: case T_IQ4_XS: { float sm2[32]; iq4_law(t, x, 0, 0, 0, v, sm2); } break;
    default: break;
    }
}

/* law_pred with the search results kept: the same statements, the arrays are the caller's */
static void law_pred_sm(int t, const float *x, uint16_t *v, float *sm) {
    float *scales = sm, *mins = sm + 16;
    int i, j;
    for (i = 0; i < 32; i++) sm[i] = 0.0f;
    switch (t) {
    case T_Q8_0: {
        float amax = 0.0f;
        for (i = 0; i < 32; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
        v[0] = f2h(amax / 127.0f);
    } break;
    case T_Q4_0: case T_Q5_0: {
        float max = 0.0f, amax = 0.0f;
        for (i = 0; i < 32; i++) { float a = fabsf(x[i]); if (amax < a) { amax = a; max = x[i]; } }
        v[0] = f2h(max / (t == T_Q4_0 ? -8.0f : -16.0f));
    } break;
    case T_Q4_1: case T_Q5_1: {
        float mn = x[0], mx = x[0];
        for (i = 1; i < 32; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
        v[0] = f2h((mx - mn) / (t == T_Q4_1 ? 15.0f : 31.0f)); v[1] = f2h(mn);
    } break;
    case T_Q4_K: case T_Q5_K: {
        int nmax = (t == T_Q4_K) ? 15 : 31, nstep = (t == T_Q4_K) ? 20 : 15;
        float rmin = (t == T_Q4_K) ? -1.0f : -0.5f;
        float w[32], max_scale = 0.0f, max_min = 0.0f, inv_scale, inv_min;
        int ls[8], lm[8];
        float w8[256];
        for (j = 0; j < 8; j++) {
            float sum_x2 = 0.0f, av_x;
            for (i = 0; i < 32; i++) sum_x2 += x[32 * j + i] * x[32 * j + i];
            av_x = sqrtf(sum_x2 / 32.0f);
            for (i = 0; i < 32; i++) w8[32 * j + i] = av_x + fabsf(x[32 * j + i]);
        }
        if (qkx_x8(0, nmax, x, w8, scales, mins, rmin, 0.1f, nstep, 0))
            for (j = 0; j < 8; j++) { for (i = 0; i < 32; i++) w[i] = w8[32 * j + i]; scales[j] = make_qkx2(32, nmax, x + 32 * j, w, &mins[j], rmin, 0.1f, nstep, 0); }
        for (j = 0; j < 8; j++) {
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
        inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
        for (j = 0; j < 8; j++) {
            int a = near_int(inv_scale * scales[j]), b2 = near_int(inv_min * mins[j]);
            ls[j] = a > 63 ? 63 : (a < 0 ? 0 : a); lm[j] = b2 > 63 ? 63 : (b2 < 0 ? 0 : b2);
        }
        v[0] = f2h(max_scale / 63.0f); v[1] = f2h(max_min / 63.0f);
        for (j = 0; j < 8; j++) { v[2 + j] = (uint16_t)ls[j]; v[10 + j] = (uint16_t)lm[j]; }
    } break;
    case T_Q6_K: {
        float max_scale = 0.0f, max_abs = 0.0f, iscale;
        float q6[16]; int q6v = !qx16_x8(0, x, 0, 1, q6);
        for (j = 0; j < 16; j++) {
            float s = q6v ? q6[j] : make_qx(16, 32, x + 16 * j), a = fabsf(s);
            scales[j] = s;
            if (a > max_abs) { max_abs = a; max_scale = s; }
        }
        if (max_abs < 1e-15f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 128; break; }
        iscale = -128.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = near_int(iscale * scales[j]);
            if (l > 127) l = 127;
            if (l < -128) l = -128;
            v[1 + j] = (uint16_t)(l + 128);
        }
    } break;
    case T_Q2_K: {
        float w[16], max_scale = 0.0f, max_min = 0.0f;
        for (j = 0; j < 16; j++) {
            for (i = 0; i < 16; i++) w[i] = fabsf(x[16 * j + i]);
            scales[j] = make_qkx2(16, 3, x + 16 * j, w, &mins[j], -0.5f, 0.1f, 15, 1);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        v[0] = f2h(max_scale > 0.0f ? max_scale / 15.0f : 0.0f);
        v[1] = f2h(max_min > 0.0f ? max_min / 15.0f : 0.0f);
        for (j = 0; j < 16; j++) {
            int a = max_scale > 0.0f ? near_int(15.0f / max_scale * scales[j]) : 0;
            int b2 = max_min > 0.0f ? near_int(15.0f / max_min * mins[j]) : 0;
            v[2 + j] = (uint16_t)(a > 15 ? 15 : (a < 0 ? 0 : a));
            v[18 + j] = (uint16_t)(b2 > 15 ? 15 : (b2 < 0 ? 0 : b2));
        }
    } break;
    case T_Q3_K: {
        float max_scale = 0.0f, amax = 0.0f, iscale;
        for (j = 0; j < 16; j++) {
            float s = make_q3_quants(16, 4, x + 16 * j), a = fabsf(s);
            scales[j] = s;
            if (a > amax) { amax = a; max_scale = s; }
        }
        if (max_scale == 0.0f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 32; break; }
        iscale = -32.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = near_int(iscale * scales[j]);
            l = l < -32 ? -32 : (l > 31 ? 31 : l);
            v[1 + j] = (uint16_t)(l + 32);
        }
    } break;
    case T_IQ4_NL: case T_IQ4_XS: iq4_law(t, x, 0, 0, 0, v, sm); break;
    default: break;
    }
}

/* The same statements with every search cut down to its starting point: one pass a sub-block instead of about
 * forty. What the search then changes is left to the stored difference. */
static void law_cheap_sm(int t, const float *x, uint16_t *v, float *sm) {
    float *scales = sm, *mins = sm + 16;
    int i, j;
    for (i = 0; i < 32; i++) sm[i] = 0.0f;
    switch (t) {
    case T_Q8_0: {
        float amax = 0.0f;
        for (i = 0; i < 32; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
        v[0] = f2h(amax / 127.0f);
    } break;
    case T_Q4_0: case T_Q5_0: {
        float max = 0.0f, amax = 0.0f;
        for (i = 0; i < 32; i++) { float a = fabsf(x[i]); if (amax < a) { amax = a; max = x[i]; } }
        v[0] = f2h(max / (t == T_Q4_0 ? -8.0f : -16.0f));
    } break;
    case T_Q4_1: case T_Q5_1: {
        float mn = x[0], mx = x[0];
        for (i = 1; i < 32; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
        v[0] = f2h((mx - mn) / (t == T_Q4_1 ? 15.0f : 31.0f)); v[1] = f2h(mn);
    } break;
    case T_Q4_K: case T_Q5_K: {
        int nmax = (t == T_Q4_K) ? 15 : 31, nstep = (t == T_Q4_K) ? 20 : 15;
        float rmin = (t == T_Q4_K) ? -1.0f : -0.5f;
        float w[32], max_scale = 0.0f, max_min = 0.0f, inv_scale, inv_min;
        int ls[8], lm[8];
        for (j = 0; j < 8; j++) {
            float sum_x2 = 0.0f, av_x;
            for (i = 0; i < 32; i++) sum_x2 += x[32 * j + i] * x[32 * j + i];
            av_x = sqrtf(sum_x2 / 32.0f);
            for (i = 0; i < 32; i++) w[i] = av_x + fabsf(x[32 * j + i]);
            scales[j] = make_qkx2(32, nmax, x + 32 * j, w, &mins[j], rmin, 0.1f, 0, 0);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
        inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
        for (j = 0; j < 8; j++) {
            int a = near_int(inv_scale * scales[j]), b2 = near_int(inv_min * mins[j]);
            ls[j] = a > 63 ? 63 : (a < 0 ? 0 : a); lm[j] = b2 > 63 ? 63 : (b2 < 0 ? 0 : b2);
        }
        v[0] = f2h(max_scale / 63.0f); v[1] = f2h(max_min / 63.0f);
        for (j = 0; j < 8; j++) { v[2 + j] = (uint16_t)ls[j]; v[10 + j] = (uint16_t)lm[j]; }
    } break;
    case T_Q6_K: {
        float max_scale = 0.0f, max_abs = 0.0f, iscale;
        for (j = 0; j < 16; j++) {
            float s = make_qx2(16, 32, x + 16 * j, 0), a = fabsf(s);
            scales[j] = s;
            if (a > max_abs) { max_abs = a; max_scale = s; }
        }
        if (max_abs < 1e-15f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 128; break; }
        iscale = -128.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = near_int(iscale * scales[j]);
            if (l > 127) l = 127;
            if (l < -128) l = -128;
            v[1 + j] = (uint16_t)(l + 128);
        }
    } break;
    case T_Q2_K: {
        float w[16], max_scale = 0.0f, max_min = 0.0f;
        for (j = 0; j < 16; j++) {
            for (i = 0; i < 16; i++) w[i] = fabsf(x[16 * j + i]);
            scales[j] = make_qkx2(16, 3, x + 16 * j, w, &mins[j], -0.5f, 0.1f, 0, 1);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        v[0] = f2h(max_scale > 0.0f ? max_scale / 15.0f : 0.0f);
        v[1] = f2h(max_min > 0.0f ? max_min / 15.0f : 0.0f);
        for (j = 0; j < 16; j++) {
            int a = max_scale > 0.0f ? near_int(15.0f / max_scale * scales[j]) : 0;
            int b2 = max_min > 0.0f ? near_int(15.0f / max_min * mins[j]) : 0;
            v[2 + j] = (uint16_t)(a > 15 ? 15 : (a < 0 ? 0 : a));
            v[18 + j] = (uint16_t)(b2 > 15 ? 15 : (b2 < 0 ? 0 : b2));
        }
    } break;
    case T_Q3_K: {
        float max_scale = 0.0f, amax = 0.0f, iscale;
        for (j = 0; j < 16; j++) {
            float s = make_q3(16, 4, x + 16 * j, 0), a = fabsf(s);
            scales[j] = s;
            if (a > amax) { amax = a; max_scale = s; }
        }
        if (max_scale == 0.0f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 32; break; }
        iscale = -32.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = near_int(iscale * scales[j]);
            l = l < -32 ? -32 : (l > 31 ? 31 : l);
            v[1 + j] = (uint16_t)(l + 32);
        }
    } break;
    case T_IQ4_NL: case T_IQ4_XS: iq4_law(t, x, 0, 0, 0, v, sm); break;     /* the search of these types is 16 passes: no cheaper form */
    default: break;
    }
}

/* ---------------------------------------------------------------- the law of an importance-matrix quant
 * With an importance matrix ggml runs another search than the one above (ggml-quants.c, quantize_row_*_impl):
 *   Q4_K / Q5_K  weights qw[column] * sqrt(sigma2 + x^2), sigma2 = 2 * sum(x^2) / 256 over the block; the sub-block
 *                search make_qkx3 with (-0.9, 0.05, 36 steps); the block scale and the 6-bit integers from
 *                make_qp_quants, a weighted fit with the sub-block weight sums.
 *   Q6_K         make_qx_quants with the weights qw[column] alone.
 * qw: one importance value for each weight of the block (the matrix row tiled along the tensor), or NULL = all equal.
 * Same outputs as law_pred_sm: the canonical law integers and the sub-block scales / mins for law_cond_sm. */
/* ---- the same searches as a build with fused multiply-adds computes them. ggml is usually compiled with contraction
 * allowed, and then a * b + c is ONE rounding wherever the compiler chose to fuse - also inside nearest_int, whose first
 * step is an addition. Which products are fused depends on the compiler, so the set is DATA: a 64-bit mask `fz`, one
 * bit a site (below), kept in the container for each tensor. fz = 0 is plain arithmetic. Every fused operation is
 * written out (__builtin_fmaf): this file compiles with contraction off and gives the same bits with every compiler.
 * Measured on real importance-matrix files : the whole Q4_K law of a block
 * is reproduced for 95.1 % of the blocks with fz = 0 and 99.99 % with the mask found by search (FZ_GCC below).
 * Sites: 0 sum(x^2) of the block; 1 sigma2 + x^2 under the root; make_qkx3: 2 sum_x, 3 nearest_int of the first
 * rounding, 4 scale*L+min, 5 the error sum, 6 rmin+rdelta*is, 7 nearest_int in the step loop, 8 sum_l, 9 sum_l2,
 * 10 sum_xl, 11/12 D (left / right product), 13/14 the scale numerator, 15/16 the min numerator, 17 scale*L+min of a
 * step, 18 its error sum; make_qp_quants: 19 first nearest_int, 20 x-scale*L, 21 its error sum, 22 0.1*is+nmax,
 * 23 nearest_int of a step, 24 x-scale*l, 25 its error sum, 26 final nearest_int, 27 sumlx, 28 suml2, 29/30 the two
 * leave-one-out sums, 31/32 their updates; 40 the step loop in master's form (v > 0 ? nearest_int(min(v, nmax)) : 0);
 * 41 21 steps instead of 36 (older releases); make_qx_quants: 48 first nearest_int, 49 sumlx, 50 suml2,
 * 51 nmax+0.1*is, 52 nearest_int of a step, 53 sumlx, 54 suml2 of a step, 55 nearest_int when the integers are kept;
 * 58 nearest_int of the Q6_K scale integers; IQ4: 59 the sum of w*q*x, 60 the sum of w*q*q, 61 nearest_int of an
 * IQ4_XS scale; the plain search (law_pred_fz): 33 the sum of x^2 of a sub-block, 34 / 35 nearest_int of a scale / a min. */
#define ZB(k) ((fz >> (k)) & 1)
#define FA(k, a, b, c) (ZB(k) ? __builtin_fmaf((a), (b), (c)) : (a) * (b) + (c))         /* a * b + c */
#define FS(k, a, b, c) (ZB(k) ? __builtin_fmaf(-(a), (b), (c)) : (c) - (a) * (b))        /* c - a * b */
static int zni(uint64_t fz, int k, float a, float b) {                                    /* nearest_int(a * b) */
    float val = ZB(k) ? __builtin_fmaf(a, b, 12582912.0f) : a * b + 12582912.0f; int i;
    memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}
static float zdif(uint64_t fz, int kl, int kr, float a, float b, float c, float d) {      /* a * b - c * d */
    if (ZB(kl)) return __builtin_fmaf(a, b, -(c * d));
    if (ZB(kr)) return __builtin_fmaf(-c, d, a * b);
    return a * b - c * d;
}

static float z_qkx2(uint64_t fz, int n, int nmax, const float *x, const float *w, float *the_min, float rmin, float rdelta, int nstep, int mad_, uint8_t *Lout) {
    float min = x[0], max = x[0], sum_w = w[0], sum_x = w[0] * x[0], iscale, scale, best_mad = 0.0f;
    int i, is; uint8_t Laux[32], Lprev[32];
    for (i = 1; i < n; i++) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        sum_w += w[i]; sum_x = FA(2, w[i], x[i], sum_x);
    }
    if (min > 0.0f) min = 0.0f;
    if (max <= min) { if (Lout) memset(Lout, 0, (size_t)n); *the_min = -min; return 0.0f; }
    iscale = (float)nmax / (max - min); scale = 1.0f / iscale;
    for (i = 0; i < n; i++) {
        int l = zni(fz, 3, iscale, x[i] - min); float diff;
        l = l < 0 ? 0 : (l > nmax ? nmax : l);
        if (Lout) Lout[i] = (uint8_t)l;
        diff = FA(4, scale, (float)l, min) - x[i]; diff = mad_ ? fabsf(diff) : diff * diff; best_mad = FA(5, w[i], diff, best_mad);
    }
    for (is = 0; is <= nstep; is++) {
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f, D;
        iscale = (FA(6, rdelta, (float)is, rmin) + (float)nmax) / (max - min);
        for (i = 0; i < n; i++) {
            int l;
            if (ZB(40)) { float v = iscale * (x[i] - min); if (v > 0.0f) { if (v > (float)nmax) v = (float)nmax; l = near_int(v); } else l = 0; }
            else { l = zni(fz, 7, iscale, x[i] - min); l = l < 0 ? 0 : (l > nmax ? nmax : l); }
            Laux[i] = (uint8_t)l;
        }
        /* the same integers as the step before give the same sums, the same fit and the same error: it was either taken
         * (then the error is not below itself) or refused (then it is refused again). Skipping changes no result. */
        if (is > 0 && memcmp(Laux, Lprev, (size_t)n) == 0) continue;
        memcpy(Lprev, Laux, (size_t)n);
        for (i = 0; i < n; i++) {
            float l = (float)Laux[i], wl = w[i] * l;
            sum_l = FA(8, w[i], l, sum_l); sum_l2 = FA(9, wl, l, sum_l2); sum_xl = FA(10, wl, x[i], sum_xl);
        }
        D = zdif(fz, 11, 12, sum_w, sum_l2, sum_l, sum_l);
        if (D > 0.0f) {
            float this_scale = zdif(fz, 13, 14, sum_w, sum_xl, sum_x, sum_l) / D, this_min = zdif(fz, 15, 16, sum_l2, sum_x, sum_l, sum_xl) / D, mad = 0.0f;
            if (this_min > 0.0f) { this_min = 0.0f; this_scale = sum_xl / sum_l2; }
            for (i = 0; i < n; i++) { float diff = FA(17, this_scale, (float)Laux[i], this_min) - x[i]; diff = mad_ ? fabsf(diff) : diff * diff; mad = FA(18, w[i], diff, mad); }
            if (mad < best_mad) { best_mad = mad; scale = this_scale; min = this_min; if (Lout) memcpy(Lout, Laux, (size_t)n); }
        }
    }
    *the_min = -min;
    return scale;
}
static float z_qkx(uint64_t fz, int n, int nmax, const float *x, const float *w, float *the_min, float rmin, float rdelta, int nstep, int mad_) {
    return z_qkx2(fz, n, nmax, x, w, the_min, rmin, rdelta, nstep, mad_, 0);
}

static float z_qp(uint64_t fz, int n, int nmax, const float *x, int *L, const float *w) {
    float max = 0.0f, iscale, scale, best_mse = 0.0f, sumlx = 0.0f, suml2 = 0.0f;
    int i, is, itry;
    for (i = 0; i < n; i++) if (x[i] > max) max = x[i];
    if (max < 1e-15f) { for (i = 0; i < n; i++) L[i] = 0; return 0.0f; }
    iscale = (float)nmax / max;
    for (i = 0; i < n; i++) L[i] = zni(fz, 19, iscale, x[i]);
    scale = 1.0f / iscale;
    for (i = 0; i < n; i++) { float diff = FS(20, scale, (float)L[i], x[i]); best_mse = FA(21, w[i] * diff, diff, best_mse); }
    for (is = -4; is <= 4; is++) {
        float iscale_is, scale_is, mse = 0.0f;
        if (is == 0) continue;
        iscale_is = FA(22, 0.1f, (float)is, (float)nmax) / max; scale_is = 1.0f / iscale_is;
        for (i = 0; i < n; i++) {
            int l = zni(fz, 23, iscale_is, x[i]); float diff;
            if (l > nmax) l = nmax;
            diff = FS(24, scale_is, (float)l, x[i]); mse = FA(25, w[i] * diff, diff, mse);
        }
        if (mse < best_mse) { best_mse = mse; iscale = iscale_is; }
    }
    for (i = 0; i < n; i++) {
        int l = zni(fz, 26, iscale, x[i]);
        if (l > nmax) l = nmax;
        L[i] = l; sumlx = FA(27, w[i] * x[i], (float)l, sumlx); suml2 = FA(28, w[i] * (float)l, (float)l, suml2);
    }
    for (itry = 0; itry < 5; itry++) {
        int n_changed = 0;
        for (i = 0; i < n; i++) {
            float slx = FS(29, w[i] * x[i], (float)L[i], sumlx), sl2 = FS(30, w[i] * (float)L[i], (float)L[i], suml2);
            if (slx > 0.0f && sl2 > 0.0f) {
                int new_l = near_int(x[i] * sl2 / slx);
                if (new_l > nmax) new_l = nmax;
                if (new_l != L[i]) {
                    slx = FA(31, w[i] * x[i], (float)new_l, slx); sl2 = FA(32, w[i] * (float)new_l, (float)new_l, sl2);
                    if (slx * slx * suml2 > sumlx * sumlx * sl2) { L[i] = new_l; sumlx = slx; suml2 = sl2; n_changed++; }
                }
            }
        }
        if (!n_changed) break;
    }
    return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
}

static float z_qx(uint64_t fz, int n, int nmax, const float *x, const float *qw, int *L, int wx2) {   /* make_qx_quants(rmse_type 1, qw); wx2: no qw -> x^2 */
    float max = 0.0f, amax = 0.0f, iscale, sumlx = 0.0f, suml2 = 0.0f, scale, best;
    int i, is;
    for (i = 0; i < n; i++) { float ax = fabsf(x[i]); if (ax > amax) { amax = ax; max = x[i]; } }
    if (amax < 1e-15f) { if (L) for (i = 0; i < n; i++) L[i] = 0; return 0.0f; }
    iscale = -(float)nmax / max;
    for (i = 0; i < n; i++) {
        int l = zni(fz, 48, iscale, x[i]); float ww = qw ? qw[i] : (wx2 ? x[i] * x[i] : 1.0f);
        l = l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l);
        if (L) L[i] = l + nmax;
        sumlx = FA(49, ww * x[i], (float)l, sumlx); suml2 = FA(50, ww * (float)l, (float)l, suml2);
    }
    scale = suml2 != 0.0f ? sumlx / suml2 : 0.0f;
    best = scale * sumlx;
    for (is = -9; is <= 9; is++) {
        if (is == 0) continue;
        iscale = -FA(51, 0.1f, (float)is, (float)nmax) / max;
        sumlx = suml2 = 0.0f;
        for (i = 0; i < n; i++) {
            int l = zni(fz, 52, iscale, x[i]); float ww = qw ? qw[i] : (wx2 ? x[i] * x[i] : 1.0f);
            l = l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l);
            sumlx = FA(53, ww * x[i], (float)l, sumlx); suml2 = FA(54, ww * (float)l, (float)l, suml2);
        }
        if (suml2 > 0.0f && sumlx * sumlx > best * suml2) {
            if (L) for (i = 0; i < n; i++) { int l = zni(fz, 55, iscale, x[i]); L[i] = nmax + (l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l)); }
            scale = sumlx / suml2; best = scale * sumlx;
        }
    }
    return scale;
}

/* quantize_row_iq4_nl_impl: the scale of one 32-weight block. A first guess from the largest weight, then (ntry >= 0)
 * 2 * ntry + 1 other inverse scales; each is judged by the weighted fit of the 16 table values. Sites: 59 the sum of
 * w*q*x, 60 the sum of w*q*q. */
static float z_iq4(uint64_t fz, const float *xb, const float *w, int ntry) {
    float mid[15], amax = 0.0f, max = 0.0f, d, best, idt, sqx = 0.0f, sq2 = 0.0f;
    int j, k, t;
    for (k = 0; k < 15; k++) mid[k] = 0.5f * (KV4[k] + KV4[k + 1]);
    for (j = 0; j < 32; j++) { float ax = fabsf(xb[j]); if (ax > amax) { amax = ax; max = xb[j]; } }
    if (amax < 1e-15f) return 0.0f;
    d = ntry > 0 ? -max / KV4[0] : max / KV4[0];
    idt = 1.0f / d;
    for (j = 0; j < 32; j++) {
        float xv = idt * xb[j], q, wq; int l = 15;
        for (k = 0; k < 15; k++) l -= xv < mid[k];
        q = KV4[l]; wq = w[j] * q;
        sqx = FA(59, wq, xb[j], sqx); sq2 = FA(60, wq, q, sq2);
    }
    d = sq2 > 0.0f ? sqx / sq2 : 0.0f; best = d * sqx;
    for (t = 1; t < (ntry >= 0 ? 2 * ntry + 2 : 1); t++) {
        idt = ((float)(t - 1 - ntry) + KV4[0]) / max; sqx = sq2 = 0.0f;
        for (j = 0; j < 32; j++) {
            float xv = idt * xb[j], q, wq; int l = 15;
            for (k = 0; k < 15; k++) l -= xv < mid[k];
            q = KV4[l]; wq = w[j] * q;
            sqx = FA(59, wq, xb[j], sqx); sq2 = FA(60, wq, q, sq2);
        }
        if (sq2 > 0.0f && sqx * sqx > best * sq2) { d = sqx / sq2; best = d * sqx; }
    }
    return d;
}

/* IQ4 on AVX2 lanes: the 16 scale trials of z_iq4 at once, one a lane, each lane doing the scalar operations in the scalar
 * order (so the same bits), and the codes of a run of weights 8 at a time. The table value comes from a 4-step binary
 * search in registers. -1: no lanes here, the caller runs the scalar code. */
#ifdef X8T
static float KVLO[8], KVHI[8], KV_M2[8], KV_M1[8], KV_M0[8], KV_K1[8], KV_K2[8], KV_K0[8]; static float KV_M7, KV_K7;
static void kv_tables(void) {
    float mid[15];
    for (int k = 0; k < 15; k++) mid[k] = 0.5f * (KV4[k] + KV4[k + 1]);
    KV_M7 = mid[7]; KV_K7 = KV4[8];
    for (int i = 0; i < 8; i++) {
        KVLO[i] = KV4[2 * i]; KVHI[i] = KV4[2 * i + 1];
        KV_M2[i] = mid[(i & 1) * 8 + 3]; KV_M1[i] = mid[(i & 3) * 4 + 1]; KV_M0[i] = mid[i * 2];
        KV_K2[i] = KV4[(i & 1) * 8 + 4]; KV_K1[i] = KV4[(i & 3) * 4 + 2]; KV_K0[i] = KV4[i * 2 + 1];
    }
}
/* i = 2 i + !(x < t[i]) , three times from !(x < m7): the three high bits of the number of table entries not above x */
#define KVSTEP(i, x, t) _mm256_sub_epi32(_mm256_add_epi32(i, i), _mm256_castps_si256(_mm256_cmp_ps(x, _mm256_permutevar8x32_ps(t, i), _CMP_NLT_UQ)))
X8T static float z_iq4_x8(uint64_t fz, const float *xb, const float *w) {
    float amax = 0.0f, max = 0.0f, d, best, ids[16], sx[16], s2[16]; const int f59 = (int)((fz >> 59) & 1), f60 = (int)((fz >> 60) & 1);
    const __m256 m7 = _mm256_set1_ps(KV_M7), t2 = _mm256_loadu_ps(KV_M2), t1 = _mm256_loadu_ps(KV_M1), t0 = _mm256_loadu_ps(KV_M0), lo = _mm256_loadu_ps(KVLO), hi = _mm256_loadu_ps(KVHI);
    __m256 id0, id1, a0 = _mm256_setzero_ps(), a1 = a0, b0 = a0, b1 = a0;
    for (int j = 0; j < 32; j++) { float ax = fabsf(xb[j]); if (ax > amax) { amax = ax; max = xb[j]; } }
    if (amax < 1e-15f) return 0.0f;
    d = -max / KV4[0]; ids[0] = 1.0f / d;
    for (int t = 1; t < 16; t++) ids[t] = ((float)(t - 8) + KV4[0]) / max;
    id0 = _mm256_loadu_ps(ids); id1 = _mm256_loadu_ps(ids + 8);
    for (int j = 0; j < 32; j++) {
        __m256 x = _mm256_set1_ps(xb[j]), ww = _mm256_set1_ps(w[j]), v0 = _mm256_mul_ps(id0, x), v1 = _mm256_mul_ps(id1, x), q0, q1, p0, p1;
        __m256i i0 = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cmp_ps(v0, m7, _CMP_NLT_UQ)), 31), i1 = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cmp_ps(v1, m7, _CMP_NLT_UQ)), 31);
        i0 = KVSTEP(i0, v0, t2); i1 = KVSTEP(i1, v1, t2); i0 = KVSTEP(i0, v0, t1); i1 = KVSTEP(i1, v1, t1);
        q0 = _mm256_blendv_ps(_mm256_permutevar8x32_ps(lo, i0), _mm256_permutevar8x32_ps(hi, i0), _mm256_cmp_ps(v0, _mm256_permutevar8x32_ps(t0, i0), _CMP_NLT_UQ));
        q1 = _mm256_blendv_ps(_mm256_permutevar8x32_ps(lo, i1), _mm256_permutevar8x32_ps(hi, i1), _mm256_cmp_ps(v1, _mm256_permutevar8x32_ps(t0, i1), _CMP_NLT_UQ));
        p0 = _mm256_mul_ps(ww, q0); p1 = _mm256_mul_ps(ww, q1);
        a0 = x8fa(f59, p0, x, a0); a1 = x8fa(f59, p1, x, a1); b0 = x8fa(f60, p0, q0, b0); b1 = x8fa(f60, p1, q1, b1);
    }
    _mm256_storeu_ps(sx, a0); _mm256_storeu_ps(sx + 8, a1); _mm256_storeu_ps(s2, b0); _mm256_storeu_ps(s2 + 8, b1);
    d = s2[0] > 0.0f ? sx[0] / s2[0] : 0.0f; best = d * sx[0];
    for (int t = 1; t < 16; t++) if (s2[t] > 0.0f && sx[t] * sx[t] > best * s2[t]) { d = sx[t] / s2[t]; best = d * sx[t]; }
    return d;
}
X8T static void iq4_codes_x8(const float *x, float id, uint8_t *L) {             /* iq4_bi(id * x) of 32 weights */
    const __m256 k7 = _mm256_set1_ps(KV_K7), t2 = _mm256_loadu_ps(KV_K2), t1 = _mm256_loadu_ps(KV_K1), t0 = _mm256_loadu_ps(KV_K0), lo = _mm256_loadu_ps(KVLO), hi = _mm256_loadu_ps(KVHI), idv = _mm256_set1_ps(id);
    const __m256i one = _mm256_set1_epi32(1), c15 = _mm256_set1_epi32(15); __m256i r[4];
    for (int g = 0; g < 4; g++) {
        __m256 v = _mm256_mul_ps(idv, _mm256_loadu_ps(x + 8 * g)), below, above, odd; __m256i i = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cmp_ps(v, k7, _CMP_NLT_UQ)), 31), m, up;
        i = KVSTEP(i, v, t2); i = KVSTEP(i, v, t1); odd = _mm256_cmp_ps(v, _mm256_permutevar8x32_ps(t0, i), _CMP_NLT_UQ);
        m = _mm256_sub_epi32(_mm256_add_epi32(i, i), _mm256_castps_si256(odd));  /* the last table value not above v (0 if all are) */
        below = _mm256_blendv_ps(_mm256_permutevar8x32_ps(lo, i), _mm256_permutevar8x32_ps(hi, i), odd);
        above = _mm256_blendv_ps(_mm256_permutevar8x32_ps(hi, i), _mm256_permutevar8x32_ps(lo, _mm256_min_epi32(_mm256_add_epi32(i, one), _mm256_set1_epi32(7))), odd);
        up = _mm256_castps_si256(_mm256_cmp_ps(_mm256_sub_ps(v, below), _mm256_sub_ps(above, v), _CMP_NLT_UQ));     /* not nearer to the lower one: the upper */
        up = _mm256_andnot_si256(_mm256_castps_si256(_mm256_cmp_ps(v, _mm256_set1_ps(-127.0f), _CMP_LE_OQ)), up);
        r[g] = _mm256_min_epi32(_mm256_sub_epi32(m, up), c15);
    }
    r[0] = _mm256_packs_epi32(r[0], r[1]); r[2] = _mm256_packs_epi32(r[2], r[3]);
    _mm256_storeu_si256((__m256i *)L, _mm256_permutevar8x32_epi32(_mm256_packus_epi16(r[0], r[2]), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
}
static int iq4_x8(uint64_t fz, const float *xb, const float *w, float *d) { if (x8_mode < 0) x8_mode = x8_cpu(); if (!x8_mode) return -1; *d = z_iq4_x8(fz, xb, w); return 0; }
static int iq4_cx8(const float *x, float id, uint8_t *L) { if (x8_mode < 0) x8_mode = x8_cpu(); if (!x8_mode) return -1; iq4_codes_x8(x, id, L); return 0; }
#else
static void kv_tables(void) { }
static int iq4_x8(uint64_t fz, const float *xb, const float *w, float *d) { (void)fz; (void)xb; (void)w; (void)d; return -1; }
static int iq4_cx8(const float *x, float id, uint8_t *L) { (void)x; (void)id; (void)L; return -1; }
#endif

/* the law of an IQ4_NL block ([d]) or an IQ4_XS block ([d, 8 scales + 32]) as ggml's quantiser writes it.
 * usew 0: no importance matrix - the same search with weights x^2 (measured on a static file: a first-guess-only
 * form reproduced 40 % of the IQ4_NL blocks, the search 99.9 %+).
 * usew 1: weights qw * sqrt(sigma2 + x^2), sigma2 = 2 * sum(x^2) / n over the block. Site 61: nearest_int of a scale. */
static void iq4_law(int t, const float *x, const float *qw, int usew, uint64_t fz, uint16_t *v, float *sm) {
    int nsb = (t == T_IQ4_NL) ? 1 : 8, n = 32 * nsb, ntry = 7, ib, j;   /* llama-quantize always searches (ntry 7); the first-guess-only form is ggml's row test function */
    float sigma2 = 0.0f, w[32], scales[8], max_scale = 0.0f, amax_scale = 0.0f, d, id;
    for (j = 0; j < 32; j++) sm[j] = 0.0f;
    if (usew) { for (j = 0; j < n; j++) sigma2 = FA(0, x[j], x[j], sigma2); sigma2 *= 2.0f / (float)n; }
    for (ib = 0; ib < nsb; ib++) {
        const float *xb = x + 32 * ib; float a;
        if (usew) for (j = 0; j < 32; j++) w[j] = (qw ? qw[32 * ib + j] : 1.0f) * sqrtf(FA(1, xb[j], xb[j], sigma2));
        else for (j = 0; j < 32; j++) w[j] = xb[j] * xb[j];
        if (iq4_x8(fz, xb, w, &scales[ib])) scales[ib] = z_iq4(fz, xb, w, ntry);
        sm[ib] = scales[ib];
        a = fabsf(scales[ib]);
        if (a > amax_scale) { amax_scale = a; max_scale = scales[ib]; }
    }
    if (nsb == 1) { v[0] = f2h(scales[0]); return; }
    d = -max_scale / 32.0f; v[0] = f2h(d); id = d != 0.0f ? 1.0f / d : 0.0f;
    for (ib = 0; ib < 8; ib++) {
        int l = zni(fz, 61, id, scales[ib]);
        v[1 + ib] = (uint16_t)((l < -32 ? -32 : (l > 31 ? 31 : l)) + 32);
    }
}

static int law_pred_w(int t, const float *x, const float *qw, uint64_t fz, uint16_t *v, float *sm) {
    float *scales = sm, *mins = sm + 16;
    int i, j;
    for (i = 0; i < 32; i++) sm[i] = 0.0f;
    switch (t) {
    case T_IQ4_NL: case T_IQ4_XS: iq4_law(t, x, qw, 1, fz, v, sm); return 0;
    case T_Q4_K: case T_Q5_K: {
        int nmax = (t == T_Q4_K) ? 15 : 31, Ls[8], Lm[8];
        float w[32], sw[8], sum_x2 = 0.0f, sigma2, d_block, m_block;
        for (i = 0; i < 256; i++) sum_x2 = FA(0, x[i], x[i], sum_x2);
        sigma2 = 2.0f * sum_x2 / 256.0f;
        float w8[256];
        for (j = 0; j < 8; j++) {
            float sumw = 0.0f;
            for (i = 0; i < 32; i++) w8[32 * j + i] = (qw ? qw[32 * j + i] : 1.0f) * sqrtf(FA(1, x[32 * j + i], x[32 * j + i], sigma2));
            for (i = 0; i < 32; i++) sumw += w8[32 * j + i];
            sw[j] = sumw;
        }
        if (qkx_x8(fz, nmax, x, w8, scales, mins, -0.9f, 0.05f, ZB(41) ? 21 : 36, 0))
            for (j = 0; j < 8; j++) { for (i = 0; i < 32; i++) w[i] = w8[32 * j + i]; scales[j] = z_qkx(fz, 32, nmax, x + 32 * j, w, &mins[j], -0.9f, 0.05f, ZB(41) ? 21 : 36, 0); }
        d_block = z_qp(fz, 8, 63, scales, Ls, sw); m_block = z_qp(fz, 8, 63, mins, Lm, sw);
        v[0] = f2h(d_block); v[1] = f2h(m_block);
        for (j = 0; j < 8; j++) { v[2 + j] = (uint16_t)(Ls[j] < 0 ? 0 : (Ls[j] > 63 ? 63 : Ls[j])); v[10 + j] = (uint16_t)(Lm[j] < 0 ? 0 : (Lm[j] > 63 ? 63 : Lm[j])); }
    } return 0;
    case T_Q6_K: {
        float max_scale = 0.0f, max_abs = 0.0f, iscale;
        float q6[16]; int q6v = !qx16_x8(fz, x, qw, 0, q6);
        for (j = 0; j < 16; j++) {
            float s2 = q6v ? q6[j] : z_qx(fz, 16, 32, x + 16 * j, qw ? qw + 16 * j : 0, 0, 0), a = fabsf(s2);
            scales[j] = s2;
            if (a > max_abs) { max_abs = a; max_scale = s2; }
        }
        if (max_abs < 1e-15f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 128; return 0; }
        iscale = -128.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = zni(fz, 58, iscale, scales[j]);
            if (l > 127) l = 127;
            if (l < -128) l = -128;
            v[1 + j] = (uint16_t)(l + 128);
        }
    } return 0;
    case T_Q2_K: {                                   /* sigma2 = sum(x^2) / 256 here (no factor 2); 4-bit scales and mins from make_qp_quants */
        int Ls[16], Lm[16], j8; float w[256], sw[16], sum_x2 = 0.0f, sigma2, dm, mm;
        for (i = 0; i < 256; i++) sum_x2 = FA(0, x[i], x[i], sum_x2);
        sigma2 = sum_x2 / 256.0f;
        for (j = 0; j < 16; j++) {
            float sumw = 0.0f;
            for (i = 0; i < 16; i++) w[16 * j + i] = (qw ? qw[16 * j + i] : 1.0f) * sqrtf(FA(1, x[16 * j + i], x[16 * j + i], sigma2));
            for (i = 0; i < 16; i++) sumw += w[16 * j + i];
            sw[j] = sumw;
        }
        if (q2k_x8(fz, x, w, scales, mins, -0.9f, 0.05f, ZB(41) ? 21 : 36, 0))
            for (j8 = 0; j8 < 16; j8++) scales[j8] = z_qkx(fz, 16, 3, x + 16 * j8, w + 16 * j8, &mins[j8], -0.9f, 0.05f, ZB(41) ? 21 : 36, 0);
        dm = z_qp(fz, 16, 15, scales, Ls, sw); mm = z_qp(fz, 16, 15, mins, Lm, sw);
        v[0] = f2h(dm); v[1] = f2h(mm);
        for (j = 0; j < 16; j++) { v[2 + j] = (uint16_t)(Ls[j] < 0 ? 0 : (Ls[j] > 15 ? 15 : Ls[j])); v[18 + j] = (uint16_t)(Lm[j] < 0 ? 0 : (Lm[j] > 15 ? 15 : Lm[j])); }
    } return 0;
    case T_Q3_K: {                                   /* sub-block scales and the block scale both from make_qx_quants with weights */
        int Ls[16]; float w[256], sw[16], sum_x2 = 0.0f, sigma2, d_block;
        for (i = 0; i < 256; i++) sum_x2 = FA(0, x[i], x[i], sum_x2);
        sigma2 = 2.0f * sum_x2 / 256.0f;
        for (j = 0; j < 16; j++) {
            float sumw = 0.0f;
            for (i = 0; i < 16; i++) w[16 * j + i] = (qw ? qw[16 * j + i] : 1.0f) * sqrtf(FA(1, x[16 * j + i], x[16 * j + i], sigma2));
            for (i = 0; i < 16; i++) sumw += w[16 * j + i];
            sw[j] = sumw;
        }
        if (q3k_x8(fz, x, w, scales)) for (j = 0; j < 16; j++) scales[j] = z_qx(fz, 16, 4, x + 16 * j, w + 16 * j, 0, 0);
        d_block = z_qx(fz, 16, 32, scales, sw, Ls, 0);
        v[0] = f2h(d_block);
        for (j = 0; j < 16; j++) v[1 + j] = (uint16_t)(Ls[j] < 0 ? 0 : (Ls[j] > 63 ? 63 : Ls[j]));
    } return 0;
    default: return -1;
    }
}

/* ---- Q4_0 / Q5_0 / Q4_1 / Q5_1 made WITH an importance matrix (quantize_row_q4_0_impl ...): one search a block of 32
 * with weights qw * sqrt(sigma2 + x^2), where sigma2 = sum(x^2) / columns over the whole ROW of the tensor; the codes are
 * the integers of that search (they are not re-rounded against the stored fp16 scale). Q4_0 / Q5_0: make_qx_quants
 * (8 / 16 levels a side); Q4_1 / Q5_1: make_qkx3 (-0.9, 0.05, 36 steps). -> the law integers, and the codes in L. */
EXPORT int gq_rowsig(const float *ref, int64_t nrows, int64_t ne0, uint64_t fz, float *out) {
    for (int64_t r = 0; r < nrows; r++) {
        const float *x = ref + r * ne0; float sum_x2 = 0.0f;
        for (int64_t j = 0; j < ne0; j++) sum_x2 = FA(0, x[j], x[j], sum_x2);
        out[r] = sum_x2 / (float)ne0;
    }
    return 0;
}

static int w32_search(int t, const float *xb, const float *qw, float sigma2, uint64_t fz, uint16_t *v, int16_t *L) {
    float w[32], d, mn; int Li[32], j; uint8_t Lu[32];
    for (j = 0; j < 32; j++) w[j] = (qw ? qw[j] : 1.0f) * sqrtf(FA(1, xb[j], xb[j], sigma2));
    switch (t) {
    case T_Q4_0: case T_Q5_0:
        d = z_qx(fz, 32, t == T_Q4_0 ? 8 : 16, xb, w, Li, 0); v[0] = f2h(d);
        for (j = 0; j < 32; j++) L[j] = (int16_t)Li[j];
        return 0;
    case T_Q4_1: case T_Q5_1:
        d = z_qkx2(fz, 32, t == T_Q4_1 ? 15 : 31, xb, w, &mn, -0.9f, 0.05f, 36, 0, Lu); v[0] = f2h(d); v[1] = f2h(-mn);
        for (j = 0; j < 32; j++) L[j] = (int16_t)Lu[j];
        return 0;
    default: return -1;
    }
}

/* the law of each block; sig: sigma2 of the row each block lies in */
EXPORT int gq_lawpred_w32(int t, const float *ref, int64_t nblk, const float *qw, const float *sig, uint64_t fz, uint16_t *out) {
    int nl = nlaw(t); int16_t L[32];
    if (t != T_Q4_0 && t != T_Q5_0 && t != T_Q4_1 && t != T_Q5_1) return -1;
    for (int64_t i = 0; i < nblk; i++) if (w32_search(t, ref + i * 32, qw ? qw + i * 32 : 0, sig[i], fz, out + i * nl, L)) return -1;
    return 0;
}

/* codes: where the search reproduces the block's stored law, its own integers are the prediction; elsewhere `predict` */
static void w32_predict(int t, const uint8_t *b, const float *ref, const float *qw, float sig, uint64_t fz, int16_t *p) {
    uint16_t v[2] = {0, 0}, a[2] = {0, 0}; int16_t L[32]; int nl = nlaw(t), hi = (t == T_Q4_0 || t == T_Q4_1) ? 15 : 31, j;
    w32_search(t, ref, qw, sig, fz, v, L); law_get(t, b, a);
    if (v[0] == a[0] && (nl < 2 || v[1] == a[1])) { for (j = 0; j < 32; j++) p[j] = (int16_t)(L[j] < 0 ? 0 : (L[j] > hi ? hi : L[j])); return; }
    predict(t, b, ref, p);
}

EXPORT int64_t gq_encode_w32(int t, const uint8_t *blocks, int64_t nblk, const float *ref, const float *qw, const float *sig, uint64_t fz, int16_t *res) {
    int bs, wpb, nc, lo, hi; int16_t q[32], p[32]; int64_t zeros = 0;
    if ((t != T_Q4_0 && t != T_Q5_0 && t != T_Q4_1 && t != T_Q5_1) || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (int64_t i = 0; i < nblk; i++) {
        get_codes(t, blocks + i * bs, q); w32_predict(t, blocks + i * bs, ref + i * 32, qw ? qw + i * 32 : 0, sig[i], fz, p);
        for (int k = 0; k < 32; k++) { int16_t r = (int16_t)(q[k] - p[k]); res[i * 32 + k] = r; zeros += (r == 0); }
    }
    return zeros;
}

EXPORT int gq_decode_w32(int t, uint8_t *blocks, int64_t nblk, const float *ref, const float *qw, const float *sig, uint64_t fz, const int16_t *res) {
    int bs, wpb, nc, lo, hi; int16_t q[32], p[32];
    if ((t != T_Q4_0 && t != T_Q5_0 && t != T_Q4_1 && t != T_Q5_1) || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (int64_t i = 0; i < nblk; i++) {
        w32_predict(t, blocks + i * bs, ref + i * 32, qw ? qw + i * 32 : 0, sig[i], fz, p);
        for (int k = 0; k < 32; k++) q[k] = (int16_t)(p[k] + res[i * 32 + k]);
        put_codes(t, q, blocks + i * bs);
    }
    return 0;
}

/* The plain search (no importance matrix) as a build with fused products computes it: the same routines, the same
 * sites, plus 33 the sum of x^2 of a Q4_K / Q5_K sub-block, 34 / 35 nearest_int of a scale / a min against the block
 * maximum. Measured on a static file (mradermacher/Qwen2.5-Coder-0.5B-Instruct-GGUF against its f16): without the
 * fused products the whole law of a block is right for 93.4 % (Q4_K), 69.6 % (Q5_K), 99.8 % (Q6_K) of the blocks.
 * -1: this type has no fused form here (the caller uses the plain search). */
static int law_pred_fz(int t, const float *x, uint64_t fz, uint16_t *v, float *sm) {
    float *scales = sm, *mins = sm + 16;
    int i, j;
    for (i = 0; i < 32; i++) sm[i] = 0.0f;
    switch (t) {
    case T_IQ4_NL: case T_IQ4_XS: iq4_law(t, x, 0, 0, fz, v, sm); return 0;
    case T_Q4_K: case T_Q5_K: {
        int nmax = (t == T_Q4_K) ? 15 : 31, nstep = (t == T_Q4_K) ? 20 : 15;
        float rmin = (t == T_Q4_K) ? -1.0f : -0.5f, w[32], max_scale = 0.0f, max_min = 0.0f, inv_scale, inv_min;
        float w8[256];
        for (j = 0; j < 8; j++) {
            float sum_x2 = 0.0f, av_x;
            for (i = 0; i < 32; i++) sum_x2 = FA(33, x[32 * j + i], x[32 * j + i], sum_x2);
            av_x = sqrtf(sum_x2 / 32.0f);
            for (i = 0; i < 32; i++) w8[32 * j + i] = av_x + fabsf(x[32 * j + i]);
        }
        if (qkx_x8(fz, nmax, x, w8, scales, mins, rmin, 0.1f, nstep, 0))
            for (j = 0; j < 8; j++) { for (i = 0; i < 32; i++) w[i] = w8[32 * j + i]; scales[j] = z_qkx(fz, 32, nmax, x + 32 * j, w, &mins[j], rmin, 0.1f, nstep, 0); }
        for (j = 0; j < 8; j++) {
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f; inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
        v[0] = f2h(max_scale / 63.0f); v[1] = f2h(max_min / 63.0f);
        for (j = 0; j < 8; j++) {
            int a = zni(fz, 34, inv_scale, scales[j]), b2 = zni(fz, 35, inv_min, mins[j]);
            v[2 + j] = (uint16_t)(a > 63 ? 63 : (a < 0 ? 0 : a)); v[10 + j] = (uint16_t)(b2 > 63 ? 63 : (b2 < 0 ? 0 : b2));
        }
    } return 0;
    case T_Q6_K: {
        float max_scale = 0.0f, max_abs = 0.0f, iscale;
        float q6[16]; int q6v = !qx16_x8(fz, x, 0, 1, q6);
        for (j = 0; j < 16; j++) {
            float s2 = q6v ? q6[j] : z_qx(fz, 16, 32, x + 16 * j, 0, 0, 1), a = fabsf(s2);
            scales[j] = s2;
            if (a > max_abs) { max_abs = a; max_scale = s2; }
        }
        if (max_abs < 1e-15f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 128; return 0; }
        iscale = -128.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = zni(fz, 58, iscale, scales[j]);
            if (l > 127) l = 127;
            if (l < -128) l = -128;
            v[1 + j] = (uint16_t)(l + 128);
        }
    } return 0;
    case T_Q2_K: {
        float w[256], max_scale = 0.0f, max_min = 0.0f; int lanes;
        for (i = 0; i < 256; i++) w[i] = fabsf(x[i]);
        lanes = !q2k_x8(fz, x, w, scales, mins, -0.5f, 0.1f, 15, 1);
        for (j = 0; j < 16; j++) {
            if (!lanes) scales[j] = z_qkx(fz, 16, 3, x + 16 * j, w + 16 * j, &mins[j], -0.5f, 0.1f, 15, 1);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        v[0] = f2h(max_scale > 0.0f ? max_scale / 15.0f : 0.0f);
        v[1] = f2h(max_min > 0.0f ? max_min / 15.0f : 0.0f);
        for (j = 0; j < 16; j++) {
            int a = max_scale > 0.0f ? zni(fz, 34, 15.0f / max_scale, scales[j]) : 0;
            int b2 = max_min > 0.0f ? zni(fz, 35, 15.0f / max_min, mins[j]) : 0;
            v[2 + j] = (uint16_t)(a > 15 ? 15 : (a < 0 ? 0 : a));
            v[18 + j] = (uint16_t)(b2 > 15 ? 15 : (b2 < 0 ? 0 : b2));
        }
    } return 0;
    default: return -1;
    }
}

EXPORT int gq_lawpred_fz(int t, const float *ref, int64_t nblk, uint64_t fz, uint16_t *out, float *sm) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi) || !nl) return -1;
    for (i = 0; i < nblk; i++) if (law_pred_fz(t, ref + i * wpb, fz, out + i * nl, sm + i * 32)) return -1;
    return 0;
}

/* fz: which products a build of ggml with contraction fused (the sites above); 0 = none */
EXPORT int gq_lawpred_w(int t, const float *ref, int64_t nblk, const float *qw, uint64_t fz, uint16_t *out, float *sm) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi) || !nl) return -1;
    for (i = 0; i < nblk; i++) if (law_pred_w(t, ref + i * wpb, qw ? qw + i * wpb : 0, fz, out + i * nl, sm + i * 32)) return -1;
    return 0;
}

/* bf16 -> float32: the 16 bits become the upper half */
EXPORT void gq_bf16(const uint8_t *src, int64_t n, float *out) {
    for (int64_t i = 0; i < n; i++) { uint16_t h; uint32_t u; memcpy(&h, src + 2 * i, 2); u = (uint32_t)h << 16; memcpy(out + i, &u, 4); }
}
EXPORT int gq_lawget(int t, const uint8_t *blocks, int64_t nblk, uint16_t *out) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (!nl || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (i = 0; i < nblk; i++) law_get(t, blocks + i * bs, out + i * nl);
    return 0;
}

EXPORT int gq_lawput(int t, uint8_t *blocks, int64_t nblk, const uint16_t *in) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (!nl || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (i = 0; i < nblk; i++) law_put(t, blocks + i * bs, in + i * nl);
    return 0;
}

EXPORT int gq_lawpred(int t, const float *ref, int64_t nblk, uint16_t *out) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (!nl || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (i = 0; i < nblk; i++) law_pred(t, ref + i * wpb, out + i * nl);
    return 0;
}

/* The same as gq_lawpred, and also the sub-block scales and mins the search found: sm holds 32 floats a block
 * (16 scales, 16 mins). gq_lawcond2 then needs no second search. law_pred_sm is law_pred statement for statement,
 * with the two arrays owned by the caller, so the law is the same bit for bit (checked in tests/test_ggufq_c.py). */
EXPORT int gq_lawpred2(int t, const float *ref, int64_t nblk, uint16_t *out, float *sm) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (!nl || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (i = 0; i < nblk; i++) law_pred_sm(t, ref + i * wpb, out + i * nl, sm + i * 32);
    return 0;
}

/* the cheap prediction: the law from the starting point of every search, and those starting scales / mins in sm */
EXPORT int gq_lawcheap2(int t, const float *ref, int64_t nblk, uint16_t *out, float *sm) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (!nl || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (i = 0; i < nblk; i++) law_cheap_sm(t, ref + i * wpb, out + i * nl, sm + i * 32);
    return 0;
}

/* in/out as gq_lawcond, from the stored search results instead of the reference values */
EXPORT int gq_lawcond2(int t, const float *sm, int64_t nblk, uint16_t *v) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t), ns; int64_t i;
    if (!nl || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    ns = (t == T_Q4_K || t == T_Q5_K) ? 8 : (t == T_Q2_K || t == T_Q6_K || t == T_Q3_K) ? 16 : 0;
    for (i = 0; i < nblk; i++) law_cond_sm(t, ns, sm + i * 32, sm + i * 32 + 16, v + i * nl);
    return 0;
}

/* in/out: every block's d (and dmin) must already be the file's own; the scale integers are filled in */
EXPORT int gq_lawcond(int t, const float *ref, int64_t nblk, uint16_t *v) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (!nl || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (i = 0; i < nblk; i++) law_cond(t, ref + i * wpb, v + i * nl);
    return 0;
}

EXPORT int gq_nhead(int t) {                      /* how many law integers come before the scales (d, dmin) */
    switch (t) {
    case T_Q4_K: case T_Q5_K: case T_Q2_K: return 2;
    case T_Q6_K: case T_Q3_K: case T_IQ4_XS: return 1;
    default: return nlaw(t);
    }
}

/* signed 16-bit residuals -> folded 16-bit (r << 1) ^ (r >> 15); st: zeros, values of size one, the largest folded value */
EXPORT int gq_zig(const int16_t *src, size_t n, uint16_t *dst, uint64_t *st)
{
    uint64_t z0 = 0, z1 = 0; unsigned mx = 0;
    for (size_t i = 0; i < n; i++) {
        int r = src[i]; unsigned z = (((unsigned)r << 1) ^ (unsigned)(r >> 31)) & 0xFFFFu;
        dst[i] = (uint16_t)z; z0 += z == 0; z1 += (z - 1u) < 2u; if (z > mx) mx = z;
    }
    st[0] = z0; st[1] = z1; st[2] = mx; return 0;
}

/* folded residuals (8- or 16-bit) -> signed 16-bit: (z >> 1) ^ -(z & 1) */
EXPORT int gq_unzig(const void *src, int wide, size_t n, int16_t *dst)
{
    if (wide) { const uint16_t *s = (const uint16_t *)src; for (size_t i = 0; i < n; i++) { unsigned z = s[i]; dst[i] = (int16_t)((z >> 1) ^ (0u - (z & 1))); } }
    else { const uint8_t *s = (const uint8_t *)src; for (size_t i = 0; i < n; i++) { unsigned z = s[i]; dst[i] = (int16_t)((z >> 1) ^ (0u - (z & 1))); } }
    return 0;
}

/* ================= exact re-quantisation of the codebook types =========================================================
 * ggml's quantize_row_iq2_xxs_impl / iq2_xs_impl / iq2_s_impl / iq3_xxs_impl / iq3_s_impl (ggml-quants.c), one routine
 * with the differences of the five as parameters. Given the float tensor, the importance weights (or none, for the
 * types ggml quantises without) and the build's fused products, it gives the block bytes the quantiser wrote.
 * Every block is computed from its own 256 weights alone (no state passes from block to block), so the result does
 * not depend on how the work is split among threads.
 *   fz   the shared sites (0: sum x^2, 1: sigma2 + x^2, 19-32: make_qp_quants)
 *   gz   the sites of these routines: 0 is*step + c, 1-2 rounding in the scale loop, 3-4 neighbour distance,
 *        5-6 sums in the loop, 7-8 rounding of the last pass, 9-10 its sums, 11-12 rounding of the sub-block scales,
 *        13-14 the no-matrix weight of IQ2_S (x*x fused / 0.25*sigma2 fused)
 * make_qp_quants keeps its levels in unsigned bytes while one weight of a group can be negative after the parity
 * flip: a level of -1 is read back as 255 there. z_qp8 does the same (0.2 % of IQ2_XXS blocks depend on it). */
typedef struct { int t, gw, ng, sb, kmax, par, s2, mode, isn, nwant; float step, eps, fudge; int bits; int8_t *g; int *map; uint16_t *nb; int8_t *nq; uint32_t *qpos; int nmax; size_t nnb, nnq; uint8_t *pl; uint32_t *plpos; } cbx;
static cbx CX[] = {       /* mode 0: last pass over every group when scale > 0; 1: only groups off the grid; 2: every group when any is off */
    {T_IQ2_XXS, 8, 256, 32, 3, 1, 1, 0, 6, 2, 0.1f, 1e-15f, 1.0f, 2, 0, 0, 0},
    {T_IQ2_XS, 8, 512, 16, 3, 1, 1, 1, 9, 2, 0.1f, 1e-15f, 1.0f, 2, 0, 0, 0},
    {T_IQ2_S, 8, 1024, 16, 3, 0, 2, 1, 9, 1, 0.1f, 1e-8f, 0.9875f, 2, 0, 0, 0},
    {T_IQ3_XXS, 4, 256, 32, 8, 1, 2, 1, 15, 2, 0.2f, 1e-8f, 1.0125f, 3, 0, 0, 0},
    {T_IQ3_S, 4, 512, 32, 8, 0, 2, 2, 9, 3, 0.2f, 0.0f, 1.033f, 3, 0, 0, 0},
    {T_IQ1_S, 8, 2048, 32, 3, 0, 2, 9, 0, 3, 0.0f, 1e-12f, 1.125f, 2, 0, 0, 0},       /* mode 9: the routines of cx1_block; only the tables are shared */
    {T_IQ1_M, 8, 2048, 16, 3, 0, 2, 9, 0, 3, 0.0f, 1e-7f, 1.1125f, 2, 0, 0, 0},
};
static cbx *cx_of(int t) {
    if (t == T_IQ3_S_R) t = T_IQ3_S;
    for (size_t i = 0; i < sizeof CX / sizeof CX[0]; i++) if (CX[i].t == t) return &CX[i];
    return 0;
}
static int cx_prepare(cbx *c) {                      /* the quantiser's tables: levels of every row, lattice point -> row or neighbour list */
    cbk *k = cb_of(c->t == T_IQ3_S ? T_IQ3_S_R : c->t); int gw = c->gw, ng = c->ng, bits = c->bits, ms = 1 << (bits * gw), lm = (1 << bits) - 1;
    int8_t *g; int *map, *dist; uint16_t *nb = 0; size_t cap = 0, cnt = 0;
    if (c->map) return 0;
    if (!k) return -1;
    g = (int8_t *)malloc((size_t)ng * gw); map = (int *)malloc((size_t)ms * sizeof(int)); dist = (int *)malloc((size_t)ng * sizeof(int));
    if (!g || !map || !dist) { free(g); free(map); free(dist); return -1; }
    for (int r = 0; r < ng; r++) for (int i = 0; i < gw; i++) {
        int v = k->grid[r * gw + i], l = 0;
        for (int j = 0; j < k->nlev; j++) if ((int)k->lev[j] == v) l = j;
        g[r * gw + i] = (int8_t)(2 * l + 1);
    }
    for (int i = 0; i < ms; i++) map[i] = -1;
    for (int r = 0; r < ng; r++) { int idx = 0; for (int i = 0; i < gw; i++) idx |= ((g[r * gw + i] - 1) / 2) << (bits * i); map[idx] = r; }
    for (int p = 0; p < ms; p++) {
        int pos[8], ok = 1, dprev = -1; size_t start;
        if (map[p] >= 0) continue;
        for (int i = 0; i < gw; i++) { int l = (p >> (bits * i)) & lm; if (l >= c->kmax) ok = 0; pos[i] = 2 * l + 1; }
        if (!ok) continue;                           /* a level the quantiser never rounds to: the point is never asked for */
        for (int r = 0; r < ng; r++) { int d = 0; for (int i = 0; i < gw; i++) { int e = g[r * gw + i] - pos[i]; d += e * e; } dist[r] = d; }
        if (cnt + (size_t)ng + 1 > cap) { size_t nc = cap ? 2 * cap : ((size_t)1 << 16); uint16_t *q; while (nc < cnt + (size_t)ng + 1) nc *= 2; q = (uint16_t *)realloc(nb, nc * sizeof(uint16_t)); if (!q) { free(nb); free(g); free(map); free(dist); return -1; } nb = q; cap = nc; }
        start = cnt++;
        for (int ring = 0; ring < c->nwant; ring++) {    /* rows in order of (distance, index), the first nwant distinct distances */
            int dmin = -1;
            for (int r = 0; r < ng; r++) if (dist[r] > dprev && (dmin < 0 || dist[r] < dmin)) dmin = dist[r];
            if (dmin < 0) break;
            for (int r = 0; r < ng; r++) if (dist[r] == dmin) nb[cnt++] = (uint16_t)r;
            dprev = dmin;
        }
        nb[start] = (uint16_t)(cnt - start - 1); map[p] = -(int)(start + 1);
    }
    {                                                /* the neighbours' levels once more, one weight position after another, for cx_best */
        size_t tot = 0, a = 0, at = 0; int8_t *nq; uint32_t *qpos;
        while (a < cnt) { tot += (size_t)nb[a] * gw; if (nb[a] > c->nmax) c->nmax = nb[a]; a += (size_t)nb[a] + 1; }
        nq = (int8_t *)calloc(tot + 16, 1); qpos = (uint32_t *)malloc((cnt + 1) * sizeof(uint32_t));
        if (!nq || !qpos || tot > 0xffffffffu) { free(nq); free(qpos); free(nb); free(g); free(map); free(dist); return -1; }
        for (a = 0; a < cnt; a += (size_t)nb[a] + 1) {
            int n = nb[a]; qpos[a] = (uint32_t)at;
            for (int i = 0; i < gw; i++) for (int j = 0; j < n; j++) nq[at++] = g[(size_t)nb[a + 1 + j] * gw + i];
        }
        c->nq = nq; c->qpos = qpos; c->nnb = cnt; c->nnq = tot;
#ifdef X8T
        {                                            /* and as 4 planes of byte codes for cx_near_x8: two 2-bit levels or one 3-bit level a byte, 32 neighbours a step */
            size_t need = 0; uint8_t *pl; uint32_t *pp;
            for (a = 0; a < cnt; a += (size_t)nb[a] + 1) need += (size_t)4 * ((nb[a] + 31u) & ~31u);
            pl = (uint8_t *)malloc(need + 1); pp = (uint32_t *)malloc((cnt + 1) * sizeof(uint32_t)); at = 0;
            if (!pl || !pp || need > 0xffffffffu) { free(pl); free(pp); pl = 0; pp = 0; }      /* without it the plain search runs */
            else for (a = 0; a < cnt; a += (size_t)nb[a] + 1) {
                int n = nb[a], np = (n + 31) & ~31; pp[a] = (uint32_t)at;
                for (int k = 0; k < 4; k++) for (int j = 0; j < np; j++) {
                    const int8_t *r = g + (size_t)nb[a + 1 + (j < n ? j : 0)] * gw;
                    pl[at++] = (uint8_t)(gw == 8 ? ((r[2 * k] - 1) / 2) | (((r[2 * k + 1] - 1) / 2) << 2) : (r[k] - 1) / 2);
                }
            }
            c->pl = pl; c->plpos = pp;
        }
#endif
    }
    free(dist); c->g = g; c->nb = nb; c->map = map;
    return 0;
}
/* the prepared tables of a codebook type, for a copy on a GPU (mlcodec/_ggufq_gpu.py): pointers and element counts of
   g (int8), map (int), nb (uint16), nq (int8), qpos (uint32); nmax. -1 if the type has none or is not prepared */
EXPORT int gq_cbx_tables(int t, void **p, int64_t *n, int *nmax) {
    cbx *c = cx_of(t);
    if (!c || !c->map) return -1;
    p[0] = c->g; n[0] = (int64_t)c->ng * c->gw; p[1] = c->map; n[1] = (int64_t)1 << (c->bits * c->gw);
    p[2] = c->nb; n[2] = (int64_t)c->nnb; p[3] = c->nq; n[3] = (int64_t)c->nnq + 1; p[4] = c->qpos; n[4] = (int64_t)c->nnb + 1;
    *nmax = c->nmax; return 0;
}
EXPORT int gq_cbx_prepare(int t) { cbx *c = cx_of(t); return (t == T_IQ4_NL || t == T_IQ4_XS) ? 0 : c ? cx_prepare(c) : -1; }     /* call once for a type before any threads use it */

static float z_qp8(uint64_t fz, int n, int nmax, const float *x, const float *w) {     /* make_qp_quants with its unsigned-byte levels */
    float max = 0.0f, iscale, scale, best_mse = 0.0f, sumlx = 0.0f, suml2 = 0.0f; uint8_t L[32];
    int i, is, itry;
    for (i = 0; i < n; i++) if (x[i] > max) max = x[i];
    if (!(max != 0.0f)) return 0.0f;
    iscale = (float)nmax / max;
    for (i = 0; i < n; i++) L[i] = (uint8_t)zni(fz, 19, iscale, x[i]);
    scale = 1.0f / iscale;
    for (i = 0; i < n; i++) { float diff = FS(20, scale, (float)L[i], x[i]); best_mse = FA(21, w[i] * diff, diff, best_mse); }
    for (is = -4; is <= 4; is++) {
        float iscale_is, scale_is, mse = 0.0f;
        if (is == 0) continue;
        iscale_is = FA(22, 0.1f, (float)is, (float)nmax) / max; scale_is = 1.0f / iscale_is;
        for (i = 0; i < n; i++) {
            int l = zni(fz, 23, iscale_is, x[i]); float diff;
            if (l > nmax) l = nmax;
            diff = FS(24, scale_is, (float)l, x[i]); mse = FA(25, w[i] * diff, diff, mse);
        }
        if (mse < best_mse) { best_mse = mse; iscale = iscale_is; }
    }
    for (i = 0; i < n; i++) {
        int l = zni(fz, 26, iscale, x[i]);
        if (l > nmax) l = nmax;
        L[i] = (uint8_t)l; sumlx = FA(27, w[i] * x[i], (float)l, sumlx); suml2 = FA(28, w[i] * (float)l, (float)l, suml2);
    }
    for (itry = 0; itry < 5; itry++) {
        int n_changed = 0;
        for (i = 0; i < n; i++) {
            float slx = FS(29, w[i] * x[i], (float)L[i], sumlx), sl2 = FS(30, w[i] * (float)L[i], (float)L[i], suml2);
            if (slx > 0.0f && sl2 > 0.0f) {
                int new_l = near_int(x[i] * sl2 / slx);
                if (new_l > nmax) new_l = nmax;
                if (new_l != (int)L[i]) {
                    slx = FA(31, w[i] * x[i], (float)new_l, slx); sl2 = FA(32, w[i] * (float)new_l, (float)new_l, sl2);
                    if (slx * slx * suml2 > sumlx * sumlx * sl2) { L[i] = (uint8_t)new_l; sumlx = slx; suml2 = sl2; n_changed++; }
                }
            }
        }
        if (!n_changed) break;
    }
    return sumlx / suml2;
}
#define GB(k) ((gz >> (k)) & 1)
#define GA(k, a, b, c) (GB(k) ? __builtin_fmaf((a), (b), (c)) : (a) * (b) + (c))
static int cx_ni(uint64_t gz, int k1, float id, float xv) {      /* nearest_int(0.5f * (id * xv - 1)) */
    float t = GB(k1) ? __builtin_fmaf(id, xv, -1.0f) : id * xv - 1.0f, val = GB(k1 + 1) ? __builtin_fmaf(0.5f, t, 12582912.0f) : 0.5f * t + 12582912.0f; int32_t i;
    memcpy(&i, &val, 4); return (int)((i & 0x007fffff) - 0x00400000);
}
typedef struct { int start[8], nmax, hmode; int8_t *hint; double *Q, *P, *sc; } cxs;      /* hmode 1: record the winning candidate of each sub-block in hint, 2: evaluate only that one */      /* scratch of one call: per group, the lattice point whose coefficients are held */
static float cx_d2(const cbx *c, uint64_t gz, int row, const float *xval, const float *w, float scale) {      /* one neighbour's distance, as ggml adds it up */
    const int8_t *pg = c->g + (size_t)row * c->gw; float d2 = 0.0f;
    for (int i = 0; i < c->gw; i++) { float q = (float)pg[i], diff = GB(3) ? __builtin_fmaf(scale, q, -xval[i]) : scale * q - xval[i]; d2 = GA(4, w[i] * diff, diff, d2); }
    return d2;
}
/* iq2/iq3_find_best_neighbour: the neighbour of smallest d2 = sum w (scale q - x)^2 in float, the first one on a tie.
 * Fast path: d2 = scale^2 Q - 2 scale P + const with Q = sum w q^2 and P = sum w q x, which do not depend on the scale;
 * they are kept (in double) for the group's current lattice point, so a new scale costs one multiply-add a neighbour.
 * The float d2 of the routine differs from the exact one by at most 2^-20 S, S = sum w (scale qmax + |x|)^2 (three
 * rounded operations a term on numbers no larger than S). Neighbours more than 2^-14 S above the smallest exact value
 * can therefore neither win nor tie in float; if one neighbour is left it is the answer, otherwise the float search
 * runs among those left, in list order. Outside the range where that bound holds the plain search runs. */
static void cx_best(const cbx *c, uint64_t gz, int start, const float *xval, const float *w, float scale, int8_t *L, cxs *sx, int k) {
    const uint16_t *nb = c->nb + start; const int8_t *q8 = c->nq + c->qpos[start]; int n = nb[0], gi = nb[1], gw = c->gw, done = 0;
    if (sx && !GB(62)) {
        double *Q = sx->Q + (size_t)k * sx->nmax, *P = sx->P + (size_t)k * sx->nmax, *sc = sx->sc, s = (double)scale, qm = (double)(2 * c->kmax - 1), S = 0.0;
        for (int i = 0; i < gw; i++) { double a = s * qm + fabs((double)xval[i]); S += fabs((double)w[i]) * a * a; }
        if (s > 1e-30 && s < 1e30 && S > 1e-18 && S < 1e30) {
            double m = 1.7e308; int cnt = 0, jm = 0;
            if (sx->start[k] != start) {
                for (int j = 0; j < n; j++) { Q[j] = 0.0; P[j] = 0.0; }
                for (int i = 0; i < gw; i++) {
                    const int8_t *qi = q8 + (size_t)i * n; double wi = (double)w[i], wx = wi * (double)xval[i];
                    for (int j = 0; j < n; j++) { double q = (double)qi[j]; Q[j] += wi * q * q; P[j] += wx * q; }
                }
                sx->start[k] = start;
            }
            for (int j = 0; j < n; j++) { double a = s * (s * Q[j] - 2.0 * P[j]); sc[j] = a; if (a < m) { m = a; jm = j; } }
            m += S * 0x1p-14;
            for (int j = 0; j < n; j++) cnt += sc[j] <= m;
            if (cnt == 1) gi = nb[jm + 1];
            else {
                float best = 3.402823466e38f;
                for (int j = 0; j < n; j++) if (sc[j] <= m) { float d2 = cx_d2(c, gz, nb[j + 1], xval, w, scale); if (d2 < best) { best = d2; gi = nb[j + 1]; } }
            }
            done = 1;
        }
    }
    if (!done) {
        int f3 = (int)GB(3), f4 = (int)GB(4); float d2[1024], best = 3.402823466e38f;   /* a list is never longer than the codebook (1024 rows at most) */
        for (int j = 0; j < n; j++) d2[j] = 0.0f;
        for (int i = 0; i < gw; i++) {               /* for every neighbour: d2 += w[i] * diff * diff, i = 0, 1, ... as ggml adds them */
            const int8_t *qi = q8 + (size_t)i * n; float xi = xval[i], wi = w[i];
            if (f3 && f4) for (int j = 0; j < n; j++) { float diff = __builtin_fmaf(scale, (float)qi[j], -xi); d2[j] = __builtin_fmaf(wi * diff, diff, d2[j]); }
            else if (f3) for (int j = 0; j < n; j++) { float diff = __builtin_fmaf(scale, (float)qi[j], -xi); d2[j] = wi * diff * diff + d2[j]; }
            else if (f4) for (int j = 0; j < n; j++) { float diff = scale * (float)qi[j] - xi; d2[j] = __builtin_fmaf(wi * diff, diff, d2[j]); }
            else for (int j = 0; j < n; j++) { float diff = scale * (float)qi[j] - xi; d2[j] = wi * diff * diff + d2[j]; }
        }
        for (int j = 0; j < n; j++) if (d2[j] < best) { best = d2[j]; gi = nb[j + 1]; }
    }
    for (int i = 0; i < gw; i++) L[i] = (int8_t)((c->g[(size_t)gi * gw + i] - 1) / 2);
}
static void cx_round(uint64_t gz, int k1, float id, const float *xv, int n, int top, int8_t *L) {    /* clamp(nearest_int(0.5f * (id * x - 1)), 0, top), n weights */
    if (GB(k1) && GB(k1 + 1)) for (int i = 0; i < n; i++) {
        float v = __builtin_fmaf(0.5f, __builtin_fmaf(id, xv[i], -1.0f), 12582912.0f); int32_t b;
        memcpy(&b, &v, 4); b = (b & 0x007fffff) - 0x00400000; L[i] = (int8_t)(b < 0 ? 0 : (b > top ? top : b));
    }
    else for (int i = 0; i < n; i++) { int l = cx_ni(gz, k1, id, xv[i]); L[i] = (int8_t)(l < 0 ? 0 : (l > top ? top : l)); }
}
#ifdef X8T
/* the short lists (16 neighbours at most): ggml's float distance itself, 8 neighbours a register; the first smallest one */
X8T static int cx_short_x8(const cbx *c, uint64_t gz, int start, const float *xval, const float *w, float scale) {
    const uint16_t *nb = c->nb + start; const int8_t *q8 = c->nq + c->qpos[start]; const int n = nb[0], gw = c->gw, f3 = (int)GB(3), f4 = (int)GB(4);
    __m256 a = _mm256_setzero_ps(), b = a, sc = _mm256_set1_ps(scale), m; unsigned k, live = (1u << n) - 1u;
    for (int i = 0; i < gw; i++) {
        __m128i raw = _mm_loadu_si128((const __m128i *)(q8 + (size_t)i * n)); __m256 x = _mm256_set1_ps(xval[i]), ww = _mm256_set1_ps(w[i]), q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw)), d;
        d = f3 ? _mm256_fmsub_ps(sc, q, x) : _mm256_sub_ps(_mm256_mul_ps(sc, q), x); a = x8fa(f4, _mm256_mul_ps(ww, d), d, a);
        if (n > 8) {
            q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(raw, 8)));
            d = f3 ? _mm256_fmsub_ps(sc, q, x) : _mm256_sub_ps(_mm256_mul_ps(sc, q), x); b = x8fa(f4, _mm256_mul_ps(ww, d), d, b);
        }
    }
    {   const __m256i ix = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7); const __m256 big = _mm256_set1_ps(3.402823466e38f); __m128 h;      /* lanes past the list never win */
        a = _mm256_blendv_ps(big, a, _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(n), ix))); b = _mm256_blendv_ps(big, b, _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(n - 8), ix)));
        if (_mm256_movemask_ps(_mm256_cmp_ps(a, b, _CMP_UNORD_Q))) return -1;
        m = _mm256_min_ps(a, b); h = _mm_min_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1)); h = _mm_min_ps(h, _mm_movehl_ps(h, h)); h = _mm_min_ss(h, _mm_shuffle_ps(h, h, 1));
        if (!(_mm_cvtss_f32(h) < 3.402823466e38f)) return -1;
        m = _mm256_broadcastss_ps(h);
    }
    k = ((unsigned)_mm256_movemask_ps(_mm256_cmp_ps(a, m, _CMP_EQ_OQ)) | ((unsigned)_mm256_movemask_ps(_mm256_cmp_ps(b, m, _CMP_EQ_OQ)) << 8)) & live;
    return k ? nb[1 + __builtin_ctz(k)] : -1;
}
/* cx_best by table look-up. The levels are 2 or 3 bits, so w (scale q - x)^2 takes at most 8 values a weight; four tables of 16
 * (two weights of an IQ2 group, one of an IQ3 group), less their minimum and scaled to 16 bits in all, are added up for 32
 * neighbours at a time with byte shuffles. A sum is at most 4 units (one rounding down a table) and 2^-20 S below the exact
 * value, S as in cx_best, and ggml's float d2 is within 2^-20 S of it: neighbours more than 5 units + 2^-17 S above the
 * smallest sum can neither win nor tie. If one is left it is the answer, otherwise ggml's own float distance decides
 * among those left, in list order. -> the row, or -1 where the bound is not known to hold (the caller runs cx_best). */
X8T static int cx_near_x8(const cbx *c, uint64_t gz, int start, const float *xval, const float *w, float scale) {
    const uint16_t *nb = c->nb + start; int n = nb[0], np = (n + 31) & ~31, gw = c->gw; const uint8_t *pl = c->pl + c->plpos[start];
    float S, f, R; __m128 T[4][4]; __m256i lo[4], hi[4], mn = _mm256_set1_epi16(-1), thr; uint16_t sums[1024 + 32]; unsigned m, u;
    const __m256 sg = _mm256_set1_ps(-0.0f);
    if (n <= 16) return cx_short_x8(c, gz, start, xval, w, scale);
    if (!(scale > 1e-15f && scale < 1e15f)) return -1;
    if (gw == 8) {
        __m256 x = _mm256_loadu_ps(xval), ww = _mm256_loadu_ps(w), a = _mm256_add_ps(_mm256_set1_ps(scale * 5.0f), _mm256_andnot_ps(sg, x)), sv = _mm256_mul_ps(ww, _mm256_mul_ps(a, a)), D[3], mi, mx, t0, t1, t2; __m128 h;
        for (int l = 0; l < 3; l++) { __m256 d = _mm256_sub_ps(_mm256_set1_ps(scale * (float)(2 * l + 1)), x); D[l] = _mm256_mul_ps(_mm256_mul_ps(ww, d), d); }
        mi = _mm256_min_ps(D[0], _mm256_min_ps(D[1], D[2])); mx = _mm256_max_ps(D[0], _mm256_max_ps(D[1], D[2]));
        h = _mm_add_ps(_mm256_castps256_ps128(sv), _mm256_extractf128_ps(sv, 1)); h = _mm_hadd_ps(h, h); S = _mm_cvtss_f32(_mm_hadd_ps(h, h));
        mx = _mm256_sub_ps(mx, mi); h = _mm_add_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1)); h = _mm_hadd_ps(h, h); R = _mm_cvtss_f32(_mm_hadd_ps(h, h));
        t0 = _mm256_sub_ps(D[0], mi); t1 = _mm256_sub_ps(D[1], mi); t2 = _mm256_sub_ps(D[2], mi);
        if (!(S > 1e-18f && S < 1e30f && R > 1e-25f)) return -1;
        f = 64000.0f / R;
        {   __m256 F = _mm256_set1_ps(f), p0, p1, p2, p3; t0 = _mm256_mul_ps(t0, F); t1 = _mm256_mul_ps(t1, F); t2 = _mm256_mul_ps(t2, F);
            p0 = _mm256_unpacklo_ps(t0, t1); p1 = _mm256_unpackhi_ps(t0, t1); p2 = _mm256_unpacklo_ps(t2, t2); p3 = _mm256_unpackhi_ps(t2, t2);
            {   __m256 r0 = _mm256_shuffle_ps(p0, p2, 0x44), r1 = _mm256_shuffle_ps(p0, p2, 0xee), r2 = _mm256_shuffle_ps(p1, p3, 0x44), r3 = _mm256_shuffle_ps(p1, p3, 0xee);   /* r_i: weights i and 4 + i, levels 0 1 2 2 */
                __m128 a0[4] = {_mm256_castps256_ps128(r0), _mm256_castps256_ps128(r2), _mm256_extractf128_ps(r0, 1), _mm256_extractf128_ps(r2, 1)};
                __m128 a1[4] = {_mm256_castps256_ps128(r1), _mm256_castps256_ps128(r3), _mm256_extractf128_ps(r1, 1), _mm256_extractf128_ps(r3, 1)};
                for (int k = 0; k < 4; k++) {
                    T[k][0] = _mm_add_ps(a0[k], _mm_shuffle_ps(a1[k], a1[k], 0x00)); T[k][1] = _mm_add_ps(a0[k], _mm_shuffle_ps(a1[k], a1[k], 0x55));
                    T[k][2] = _mm_add_ps(a0[k], _mm_shuffle_ps(a1[k], a1[k], 0xaa)); T[k][3] = T[k][2];
                }
            }
        }
    } else {
        const __m256 q = _mm256_setr_ps(1, 3, 5, 7, 9, 11, 13, 15); __m256 D[4]; S = R = 0.0f;
        for (int k = 0; k < 4; k++) {
            __m256 d = _mm256_sub_ps(_mm256_mul_ps(_mm256_set1_ps(scale), q), _mm256_set1_ps(xval[k])), v = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(w[k]), d), d); float a = scale * 15.0f + fabsf(xval[k]);
            __m128 l = _mm_min_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)), h = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); float mi, mx;
            l = _mm_min_ps(l, _mm_movehl_ps(l, l)); h = _mm_max_ps(h, _mm_movehl_ps(h, h)); mi = _mm_cvtss_f32(_mm_min_ss(l, _mm_shuffle_ps(l, l, 1))); mx = _mm_cvtss_f32(_mm_max_ss(h, _mm_shuffle_ps(h, h, 1)));
            S += w[k] * a * a; R += mx - mi; D[k] = _mm256_sub_ps(v, _mm256_set1_ps(mi));
        }
        if (!(S > 1e-18f && S < 1e30f && R > 1e-25f)) return -1;
        f = 64000.0f / R;
        for (int k = 0; k < 4; k++) { __m256 v = _mm256_mul_ps(D[k], _mm256_set1_ps(f)); T[k][0] = T[k][2] = _mm256_castps256_ps128(v); T[k][1] = T[k][3] = _mm256_extractf128_ps(v, 1); }
    }
    for (int k = 0; k < 4; k++) {
        const __m128i ff = _mm_set1_epi16(255), a = _mm_packus_epi32(_mm_cvttps_epi32(T[k][0]), _mm_cvttps_epi32(T[k][1])), b = _mm_packus_epi32(_mm_cvttps_epi32(T[k][2]), _mm_cvttps_epi32(T[k][3]));
        lo[k] = _mm256_broadcastsi128_si256(_mm_packus_epi16(_mm_and_si128(a, ff), _mm_and_si128(b, ff)));
        hi[k] = _mm256_broadcastsi128_si256(_mm_packus_epi16(_mm_srli_epi16(a, 8), _mm_srli_epi16(b, 8)));
    }
    for (int j = 0; j < np; j += 32) {
        __m256i A = _mm256_setzero_si256(), B = A;
        for (int k = 0; k < 4; k++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(pl + (size_t)k * np + j)), l = _mm256_shuffle_epi8(lo[k], q), h = _mm256_shuffle_epi8(hi[k], q);
            A = _mm256_adds_epu16(A, _mm256_unpacklo_epi8(l, h)); B = _mm256_adds_epu16(B, _mm256_unpackhi_epi8(l, h));
        }
        _mm256_storeu_si256((__m256i *)(sums + j), A); _mm256_storeu_si256((__m256i *)(sums + j + 16), B); mn = _mm256_min_epu16(mn, _mm256_min_epu16(A, B));
    }
    m = (unsigned)_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_min_epu16(_mm256_castsi256_si128(mn), _mm256_extracti128_si256(mn, 1)))) & 0xffff;
    {   float e = S * f * 0x1p-17f; if (!(e < 30000.0f)) return -1; u = m + 6u + (unsigned)e; if (u > 65535u) return -1; }
    thr = _mm256_set1_epi16((short)u);
    {   int cnt = 0, first = -1, gi = -1; float best = 3.402823466e38f;
        for (int j = 0; j < np; j += 32) {
            __m256i A = _mm256_loadu_si256((const __m256i *)(sums + j)), B = _mm256_loadu_si256((const __m256i *)(sums + j + 16));
            unsigned k = (unsigned)_mm256_movemask_epi8(_mm256_packs_epi16(_mm256_cmpeq_epi16(_mm256_min_epu16(A, thr), A), _mm256_cmpeq_epi16(_mm256_min_epu16(B, thr), B)));
            if (n - j < 32) k &= (1u << (n - j)) - 1u;
            while (k) {
                int r = nb[1 + j + __builtin_ctz(k)]; k &= k - 1;
                if (!cnt++) { first = r; continue; }
                if (cnt == 2) { best = cx_d2(c, gz, first, xval, w, scale); if (best < 3.402823466e38f) gi = first; else best = 3.402823466e38f; }
                { float d2 = cx_d2(c, gz, r, xval, w, scale); if (d2 < best) { best = d2; gi = r; } }
            }
        }
        return cnt == 1 ? first : gi;
    }
}
/* every scale candidate of a sub-block at once: rounding, lattice index and the two sums with one candidate a lane, each lane in the
 * scalar order. The winner is picked as cx_block picks it. -> 0; -1 where cx_near_x8 gave up: the caller runs the plain loop */
X8T static int cx_cands_x8(const cbx *c, uint64_t gz, int is0, int nc, float c0, float den, const float *xval, const float *weight, const float *waux, float *best, float *scale, int *wis, int8_t *L, uint8_t *on) {
    const int sb = c->sb, gw = c->gw, ngr = sb / gw, bits = c->bits, f1 = (int)GB(1), f2 = (int)GB(2), f5 = (int)GB(5), f6 = (int)GB(6);
    float ids[32], sx[32], s2[32]; int32_t li[32][32], ui[8][32]; int row[32][8]; uint8_t of[32];
    const __m256 one = _mm256_set1_ps(1.0f), half = _mm256_set1_ps(0.5f), mag = _mm256_set1_ps(12582912.0f);
    const __m256i mk = _mm256_set1_epi32(0x007fffff), bias = _mm256_set1_epi32(0x00400000), top = _mm256_set1_epi32(c->kmax - 1), z = _mm256_setzero_si256();
    for (int k = 0; k < nc; k++) ids[k] = GA(0, (float)(is0 + k), c->step, c0) / den;
    for (int k = nc; k & 7; k++) ids[k] = ids[nc - 1];
    for (int h = 0; h < nc; h += 8) {
        __m256 id = _mm256_loadu_ps(ids + h);
        for (int g = 0; g < ngr; g++) {
            __m256i u = z;
            for (int i = 0; i < gw; i++) {
                __m256 x = _mm256_set1_ps(xval[gw * g + i]), t = f1 ? _mm256_fmsub_ps(id, x, one) : _mm256_sub_ps(_mm256_mul_ps(id, x), one), v = f2 ? _mm256_fmadd_ps(half, t, mag) : _mm256_add_ps(_mm256_mul_ps(half, t), mag);
                __m256i l = _mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(v), mk), bias); l = _mm256_min_epi32(_mm256_max_epi32(l, z), top);
                _mm256_storeu_si256((__m256i *)(li[gw * g + i] + h), l); u = _mm256_or_si256(u, _mm256_slli_epi32(l, bits * i));
            }
            _mm256_storeu_si256((__m256i *)(ui[g] + h), u);
        }
    }
    for (int k = 0; k < nc; k++) {
        float sc = 1.0f / ids[k]; of[k] = 0;
        for (int g = 0; g < ngr; g++) {
            int r = c->map[ui[g][k]];
            if (r < 0) {
                const int8_t *pg; r = cx_near_x8(c, gz, -r - 1, xval + gw * g, waux + gw * g, sc); if (r < 0) return -1;
                of[k] |= (uint8_t)(1 << g); pg = c->g + (size_t)r * gw;
                for (int i = 0; i < gw; i++) li[gw * g + i][k] = (pg[i] - 1) >> 1;
            }
            row[k][g] = r;
        }
    }
    for (int h = 0; h < nc; h += 8) {
        __m256 a = _mm256_setzero_ps(), b = a;
        for (int i = 0; i < sb; i++) {
            __m256i l = _mm256_loadu_si256((const __m256i *)(li[i] + h)); __m256 q = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_add_epi32(l, l), _mm256_set1_epi32(1))), w = _mm256_set1_ps(weight[i]);
            a = x8fa(f5, _mm256_mul_ps(w, _mm256_set1_ps(xval[i])), q, a); b = x8fa(f6, _mm256_mul_ps(w, q), q, b);
        }
        _mm256_storeu_ps(sx + h, a); _mm256_storeu_ps(s2 + h, b);
    }
    for (int k = 0, won = -1; k <= nc; k++) {
        if (k == nc) {
            if (won >= 0) { *wis = is0 + won; for (int g = 0; g < ngr; g++) { on[g] = (uint8_t)!((of[won] >> g) & 1); for (int i = 0; i < gw; i++) L[gw * g + i] = (int8_t)((c->g[(size_t)row[won][g] * gw + i] - 1) >> 1); } }
            break;
        }
        if (k && of[k] == of[k - 1] && !memcmp(row[k], row[k - 1], (size_t)ngr * sizeof(int))) continue;      /* the candidate of the step before */
        if (s2[k] > 0 && sx[k] * sx[k] > *best * s2[k]) { won = k; *scale = sx[k] / s2[k]; *best = *scale * sx[k]; }
    }
    return 0;
}
/* one scale of a sub-block: the weights rounded at the inverse scale idf, groups off the grid moved to the neighbour row at scale
 * sc, and the two sums. keep: groups not to touch (their levels stay as they are in L), off: which groups were off the grid.
 * k: the first of the build's sites for the rounding (k, k + 1), ks for the sums (ks, ks + 1). -> 0; -1: the caller runs the plain code */
X8T static int cx_fit_x8(const cbx *c, uint64_t gz, int k, int ks, float idf, float sc, const uint8_t *keep, const float *xval, const float *weight, const float *waux, int8_t *L, uint8_t *off, float *oqx, float *oq2) {
    const int sb = c->sb, gw = c->gw, ngr = sb / gw, bits = c->bits, f7 = (int)GB(k), f8 = (int)GB(k + 1), fx = (int)GB(ks), fq = (int)GB(ks + 1); int32_t li[32]; float qf[32], wx[32], wq[32], sumqx = 0.0f, sumq2 = 0.0f;
    const __m256 one = _mm256_set1_ps(1.0f), half = _mm256_set1_ps(0.5f), mag = _mm256_set1_ps(12582912.0f), id = _mm256_set1_ps(idf);
    const __m256i mk = _mm256_set1_epi32(0x007fffff), bias = _mm256_set1_epi32(0x00400000), top = _mm256_set1_epi32(c->kmax - 1), z = _mm256_setzero_si256();
    for (int i = 0; i < sb; i += 8) {
        __m256 x = _mm256_loadu_ps(xval + i), t = f7 ? _mm256_fmsub_ps(id, x, one) : _mm256_sub_ps(_mm256_mul_ps(id, x), one), v = f8 ? _mm256_fmadd_ps(half, t, mag) : _mm256_add_ps(_mm256_mul_ps(half, t), mag);
        __m256i l = _mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(v), mk), bias); _mm256_storeu_si256((__m256i *)(li + i), _mm256_min_epi32(_mm256_max_epi32(l, z), top));
    }
    for (int g = 0; g < ngr; g++) {
        int u = 0, r; const int8_t *pg;
        if (keep && keep[g]) continue;
        for (int i = 0; i < gw; i++) u |= li[gw * g + i] << (bits * i);
        r = c->map[u]; if (off) off[g] = (uint8_t)(r < 0);
        if (r < 0) { r = cx_near_x8(c, gz, -r - 1, xval + gw * g, waux + gw * g, sc); if (r < 0) return -1; }
        pg = c->g + (size_t)r * gw; for (int i = 0; i < gw; i++) L[gw * g + i] = (int8_t)((pg[i] - 1) >> 1);
    }
    for (int i = 0; i < sb; i += 8) {
        __m256i l = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(L + i))); __m256 q = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_add_epi32(l, l), _mm256_set1_epi32(1))), w = _mm256_loadu_ps(weight + i);
        _mm256_storeu_ps(qf + i, q); _mm256_storeu_ps(wx + i, _mm256_mul_ps(w, _mm256_loadu_ps(xval + i))); _mm256_storeu_ps(wq + i, _mm256_mul_ps(w, q));
    }
    if (fx && fq) for (int i = 0; i < sb; i++) { sumqx = __builtin_fmaf(wx[i], qf[i], sumqx); sumq2 = __builtin_fmaf(wq[i], qf[i], sumq2); }
    else for (int i = 0; i < sb; i++) { sumqx = GA(ks, wx[i], qf[i], sumqx); sumq2 = GA(ks + 1, wq[i], qf[i], sumq2); }
    *oqx = sumqx; *oq2 = sumq2;
    return 0;
}
/* the last pass of a sub-block at its scale: the groups that need it rounded again, the scale refitted */
static int cx_last_x8(const cbx *c, uint64_t gz, const uint8_t *on, const float *xval, const float *weight, const float *waux, float *scale, int8_t *L) {
    float a, b;
    if (cx_fit_x8(c, gz, 7, 9, 1.0f / *scale, *scale, c->mode == 1 ? on : 0, xval, weight, waux, L, 0, &a, &b)) return -1;
    if (b > 0) *scale = a / b;
    return 0;
}
/* the start of a sub-block: weights (with an importance matrix), their roots, |x| and the sign bits a group of 8 */
X8T static void cx_prep_x8(uint64_t fz, int par, int sb, const float *xb, const float *qw, float sigma2, float *weight, float *waux, float *xval, uint8_t *bs) {
    const __m256 zero = _mm256_setzero_ps(), s2 = _mm256_set1_ps(sigma2), sign = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < sb; i += 8) {
        __m256 x = _mm256_loadu_ps(xb + i), w = _mm256_mul_ps(_mm256_loadu_ps(qw + i), _mm256_sqrt_ps(x8fa((int)ZB(1), x, x, s2))), neg = _mm256_cmp_ps(x, zero, _CMP_NGE_UQ); unsigned s = (unsigned)_mm256_movemask_ps(neg);
        _mm256_storeu_ps(weight + i, w); _mm256_storeu_ps(waux + i, _mm256_sqrt_ps(w)); _mm256_storeu_ps(xval + i, _mm256_xor_ps(x, _mm256_and_ps(neg, sign)));
        if (par) {
            if (__builtin_popcount(s) & 1) {
                float ax[8]; int m = 0; _mm256_storeu_ps(ax, _mm256_mul_ps(_mm256_mul_ps(w, x), x));
                for (int k = 1; k < 8; k++) if (ax[k] < ax[m]) m = k;
                if (ax[0] != ax[0]) m = 0;
                xval[i + m] = -xval[i + m]; s ^= 1u << m;
            }
            s &= 127;
        }
        bs[i / 8] = (uint8_t)s;
    }
}
static int cx_prep(uint64_t fz, int par, int sb, const float *xb, const float *qw, float sigma2, float *weight, float *waux, float *xval, uint8_t *bs) {
    if (x8_mode < 0) x8_mode = x8_cpu();
    if (!x8_mode || !qw) return -1;
    cx_prep_x8(fz, par, sb, xb, qw, sigma2, weight, waux, xval, bs); return 0;
}
/* z_qp8 with the 8 other inverse scales a lane each, and the refinement's candidate levels 8 weights at a time: the sums only
 * change when a level does, so 8 weights whose levels all stay are skipped together, otherwise they take the scalar steps */
X8T static float z_qp8_x8(uint64_t fz, int n, int nmax, const float *x, const float *w) {
    float max = 0.0f, iscale, best, sumlx = 0.0f, suml2 = 0.0f, t[8], ms[8], wx[32], lf[32], a[32], b[32]; uint8_t L[32]; int32_t li[32]; const float fn = (float)nmax;
    const int f23 = (int)ZB(23), f24 = (int)ZB(24), f25 = (int)ZB(25), f29 = (int)ZB(29), f30 = (int)ZB(30); const __m256i top = _mm256_set1_epi32(nmax);
    for (int i = 0; i < n; i++) if (x[i] > max) max = x[i];
    if (!(max != 0.0f)) return 0.0f;
    iscale = fn / max;
    {   float sc = 1.0f / iscale; best = 0.0f;
        for (int i = 0; i < n; i += 8) {
            __m256 X = _mm256_loadu_ps(x + i), l = _mm256_cvtepi32_ps(_mm256_and_si256(x8ni((int)ZB(19), _mm256_set1_ps(iscale), X), _mm256_set1_epi32(255)));
            __m256 d = ZB(20) ? _mm256_fnmadd_ps(_mm256_set1_ps(sc), l, X) : _mm256_sub_ps(X, _mm256_mul_ps(_mm256_set1_ps(sc), l));
            _mm256_storeu_ps(a + i, _mm256_mul_ps(_mm256_loadu_ps(w + i), d)); _mm256_storeu_ps(b + i, d);
        }
        for (int i = 0; i < n; i++) best = FA(21, a[i], b[i], best);
    }
    for (int k = 0, is = -4; is <= 4; is++) if (is) t[k++] = FA(22, 0.1f, (float)is, fn) / max;
    {   __m256 is8 = _mm256_loadu_ps(t), sc = _mm256_div_ps(_mm256_set1_ps(1.0f), is8), m = _mm256_setzero_ps();
        for (int i = 0; i < n; i++) {
            __m256 X = _mm256_set1_ps(x[i]), l = _mm256_cvtepi32_ps(_mm256_min_epi32(x8ni(f23, is8, X), top)), d = f24 ? _mm256_fnmadd_ps(sc, l, X) : _mm256_sub_ps(X, _mm256_mul_ps(sc, l));
            m = x8fa(f25, _mm256_mul_ps(_mm256_set1_ps(w[i]), d), d, m);
        }
        _mm256_storeu_ps(ms, m);
    }
    for (int k = 0; k < 8; k++) if (ms[k] < best) { best = ms[k]; iscale = t[k]; }
    for (int i = 0; i < n; i += 8) {
        __m256 X = _mm256_loadu_ps(x + i), W = _mm256_loadu_ps(w + i), f; __m256i l = _mm256_min_epi32(x8ni((int)ZB(26), _mm256_set1_ps(iscale), X), top);
        f = _mm256_cvtepi32_ps(l); _mm256_storeu_si256((__m256i *)(li + i), l); _mm256_storeu_ps(lf + i, f); _mm256_storeu_ps(wx + i, _mm256_mul_ps(W, X)); _mm256_storeu_ps(a + i, _mm256_mul_ps(W, f));
    }
    for (int i = 0; i < n; i++) { L[i] = (uint8_t)li[i]; sumlx = FA(27, wx[i], lf[i], sumlx); suml2 = FA(28, a[i], lf[i], suml2); }
    for (int itry = 0; itry < 5; itry++) {
        int changed = 0;
        for (int g = 0; g < n; g += 8) {
            __m256 l = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(L + g)))), A = _mm256_loadu_ps(wx + g), B = _mm256_mul_ps(_mm256_loadu_ps(w + g), l), sx = _mm256_set1_ps(sumlx), s2 = _mm256_set1_ps(suml2), v;
            __m256i nl; int differ;
            sx = f29 ? _mm256_fnmadd_ps(A, l, sx) : _mm256_sub_ps(sx, _mm256_mul_ps(A, l)); s2 = f30 ? _mm256_fnmadd_ps(B, l, s2) : _mm256_sub_ps(s2, _mm256_mul_ps(B, l));
            v = _mm256_add_ps(_mm256_div_ps(_mm256_mul_ps(_mm256_loadu_ps(x + g), s2), sx), _mm256_set1_ps(12582912.0f));
            nl = _mm256_min_epi32(_mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(v), _mm256_set1_epi32(0x007fffff)), _mm256_set1_epi32(0x00400000)), top);
            differ = 255 ^ _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(nl, _mm256_cvttps_epi32(l))));
            if (!differ) continue;
            for (int i = g + __builtin_ctz((unsigned)differ); i < g + 8; i++) {      /* those before it stay whatever happens here */
                float slx = FS(29, wx[i], (float)L[i], sumlx), sl2 = FS(30, w[i] * (float)L[i], (float)L[i], suml2);
                if (slx > 0.0f && sl2 > 0.0f) {
                    int new_l = near_int(x[i] * sl2 / slx);
                    if (new_l > nmax) new_l = nmax;
                    if (new_l != (int)L[i]) {
                        slx = FA(31, wx[i], (float)new_l, slx); sl2 = FA(32, w[i] * (float)new_l, (float)new_l, sl2);
                        if (slx * slx * suml2 > sumlx * sumlx * sl2) { L[i] = (uint8_t)new_l; sumlx = slx; suml2 = sl2; changed++; }
                    }
                }
            }
        }
        if (!changed) break;
    }
    return sumlx / suml2;
}
static int cx_last(const cbx *c, uint64_t gz, const uint8_t *on, const float *xval, const float *weight, const float *waux, float *scale, int8_t *L) {
    if (x8_mode < 0) x8_mode = x8_cpu();
    if (!x8_mode || !c->pl || GB(62)) return -1;
    return cx_last_x8(c, gz, on, xval, weight, waux, scale, L);
}
static float cx_qp8(uint64_t fz, int n, int nmax, const float *x, const float *w) {
    if (x8_mode < 0) x8_mode = x8_cpu();
    return x8_mode ? z_qp8_x8(fz, n, nmax, x, w) : z_qp8(fz, n, nmax, x, w);
}
static int cx_cands(const cbx *c, uint64_t gz, int is0, int nc, float c0, float den, const float *xval, const float *weight, const float *waux, float *best, float *scale, int *wis, int8_t *L, uint8_t *on) {
    if (x8_mode < 0) x8_mode = x8_cpu();
    if (!x8_mode || !c->pl || GB(62)) return -1;
    if (nc == 1) {                                               /* a hint names the candidate */
        float id = GA(0, (float)is0, c->step, c0) / den, a, b; int8_t l[32]; uint8_t off[8];
        if (cx_fit_x8(c, gz, 1, 5, id, 1.0f / id, 0, xval, weight, waux, l, off, &a, &b)) return -1;
        if (b > 0 && a * a > *best * b) { *wis = is0; *scale = a / b; *best = *scale * a; memcpy(L, l, (size_t)c->sb); for (int g = 0; g < c->sb / c->gw; g++) on[g] = (uint8_t)!off[g]; }
        return 0;
    }
    return cx_cands_x8(c, gz, is0, nc, c0, den, xval, weight, waux, best, scale, wis, L, on);
}
#else
static int cx_cands(const cbx *c, uint64_t gz, int is0, int nc, float c0, float den, const float *xval, const float *weight, const float *waux, float *best, float *scale, int *wis, int8_t *L, uint8_t *on) {
    (void)c; (void)gz; (void)is0; (void)nc; (void)c0; (void)den; (void)xval; (void)weight; (void)waux; (void)best; (void)scale; (void)wis; (void)L; (void)on; return -1;
}
static int cx_last(const cbx *c, uint64_t gz, const uint8_t *on, const float *xval, const float *weight, const float *waux, float *scale, int8_t *L) { (void)c; (void)gz; (void)on; (void)xval; (void)weight; (void)waux; (void)scale; (void)L; return -1; }
static float cx_qp8(uint64_t fz, int n, int nmax, const float *x, const float *w) { return z_qp8(fz, n, nmax, x, w); }
static int cx_prep(uint64_t fz, int par, int sb, const float *xb, const float *qw, float sigma2, float *weight, float *waux, float *xval, uint8_t *bs) { (void)fz; (void)par; (void)sb; (void)xb; (void)qw; (void)sigma2; (void)weight; (void)waux; (void)xval; (void)bs; return -1; }
#endif
static void cx_block(const cbx *c, const float *xbl, const float *qwb, uint64_t fz, uint64_t gz, uint8_t *y, cxs *sx) {
    const int t = c->t, gw = c->gw, sb = c->sb, kmax = c->kmax, bits = c->bits, nsb = 256 / sb, ngr = sb / gw, nsg = sb / 8;
    float scales[16], weight[32], xval[32], waux[32], max_scale = 0.0f, sumx2 = 0.0f, sigma2; int8_t L[32], Laux[32], Lprev[32]; uint8_t bs[4], on[8], onaux[8], onprev[8], tmp[112];
    uint8_t *qsp, *sgp;                              /* IQ3_S: where the next sub-block's rows and signs go */
    memset(tmp, 0, sizeof tmp); memset(L, 0, sizeof L); memset(on, 0, sizeof on);
    qsp = tmp + 2; sgp = tmp + 74;
    for (int i = 0; i < 256; i++) sumx2 = FA(0, xbl[i], xbl[i], sumx2);
    sigma2 = c->s2 == 2 ? 2.0f * sumx2 / 256.0f : sumx2 / 256.0f;
    for (int ib = 0; ib < nsb; ib++) {
        const float *xb = xbl + sb * ib; float max, scale, den, best = 0.0f; int noff = 0, c0 = 2 * kmax - 1;
        if (sx) for (int k = 0; k < 8; k++) sx->start[k] = -1;       /* new weights: no coefficients held */
        if (cx_prep(fz, c->par, sb, xb, qwb ? qwb + sb * ib : 0, sigma2, weight, waux, xval, bs)) {
        if (qwb) { const float *qw = qwb + sb * ib; for (int i = 0; i < sb; i++) weight[i] = qw[i] * sqrtf(FA(1, xb[i], xb[i], sigma2)); }
        else if (t == T_IQ2_S) { float q4 = 0.25f * sigma2; for (int i = 0; i < sb; i++) weight[i] = GB(13) ? __builtin_fmaf(xb[i], xb[i], q4) : GB(14) ? __builtin_fmaf(0.25f, sigma2, xb[i] * xb[i]) : q4 + xb[i] * xb[i]; }
        else for (int i = 0; i < sb; i++) weight[i] = xb[i] * xb[i];
        for (int i = 0; i < sb; i++) waux[i] = sqrtf(weight[i]);
        for (int k = 0; k < nsg; k++) {
            int nflip = 0; uint8_t s = 0;
            for (int i = 0; i < 8; i++) { if (xb[8 * k + i] >= 0) xval[8 * k + i] = xb[8 * k + i]; else { xval[8 * k + i] = -xb[8 * k + i]; nflip++; s |= (uint8_t)(1 << i); } }
            if (c->par && (nflip & 1)) {
                int imin = 0; float min = weight[8 * k] * xb[8 * k] * xb[8 * k];
                for (int i = 1; i < 8; i++) { float ax = weight[8 * k + i] * xb[8 * k + i] * xb[8 * k + i]; if (ax < min) { min = ax; imin = i; } }
                xval[8 * k + imin] = -xval[8 * k + imin]; s ^= (uint8_t)(1 << imin);
            }
            bs[k] = c->par ? (uint8_t)(s & 127) : s;
        }
        }
        max = xval[0]; for (int i = 1; i < sb; i++) if (xval[i] > max) max = xval[i];
        if (c->eps > 0.0f ? max < c->eps : !(max != 0.0f)) { scales[ib] = 0.0f; if (t != T_IQ2_S && t != T_IQ3_S) memset(L, 0, sizeof L); continue; }
        if (c->mode == 0) {
            scale = cx_qp8(fz, sb, kmax + 1, xval, weight); den = scale * (float)kmax;
            if (!(den > 0.0f)) { scales[ib] = 0.0f; memset(L, 0, sizeof L); continue; }
        } else { scale = max / (float)c0; den = max; for (int k = 0; k < ngr; k++) on[k] = (uint8_t)(t != T_IQ3_S); }
        int wis = -99, is0 = -c->isn, is1 = c->isn;
        if (sx && sx->hmode == 2) { int hv = sx->hint[ib]; if (hv == -99) { is0 = 1; is1 = 0; } else is0 = is1 = hv; }
        if (is1 < is0 || cx_cands(c, gz, is0, is1 - is0 + 1, (float)c0, den, xval, weight, waux, &best, &scale, &wis, L, on)) for (int is = is0; is <= is1; is++) {
            float id = GA(0, (float)is, c->step, (float)c0) / den, this_scale = 1.0f / id, sumqx = 0.0f, sumq2 = 0.0f;
            cx_round(gz, 1, id, xval, sb, kmax - 1, Laux);
            for (int k = 0; k < ngr; k++) {
                int u = 0;
                for (int i = 0; i < gw; i++) u |= Laux[gw * k + i] << (bits * i);
                onaux[k] = 1;
                if (c->map[u] < 0) { onaux[k] = 0; cx_best(c, gz, -c->map[u] - 1, xval + gw * k, waux + gw * k, this_scale, Laux + gw * k, sx, k); }
            }
            if (is > is0 && !memcmp(Laux, Lprev, (size_t)sb) && !memcmp(onaux, onprev, (size_t)ngr)) continue;   /* the candidate of the step before, on and off the grid alike: same sums, same answer */
            memcpy(Lprev, Laux, (size_t)sb); memcpy(onprev, onaux, (size_t)ngr);
            for (int i = 0; i < sb; i++) { float w = weight[i], q = (float)(2 * Laux[i] + 1); sumqx = GA(5, w * xval[i], q, sumqx); sumq2 = GA(6, w * q, q, sumq2); }
            if (sumq2 > 0 && sumqx * sumqx > best * sumq2) { wis = is; scale = sumqx / sumq2; best = scale * sumqx; memcpy(L, Laux, (size_t)sb); memcpy(on, onaux, (size_t)ngr); }
        }
        if (sx && sx->hmode == 1) sx->hint[ib] = (int8_t)wis;
        for (int k = 0; k < ngr; k++) if (!on[k]) noff++;
        if (scale > 0 && (c->mode == 0 || noff > 0) && cx_last(c, gz, on, xval, weight, waux, &scale, L)) {
            float id = 1.0f / scale, sumqx = 0.0f, sumq2 = 0.0f;
            for (int k = 0; k < ngr; k++) {
                int u = 0; int8_t l8[8];
                if (c->mode == 1 && on[k]) continue;
                cx_round(gz, 7, id, xval + gw * k, gw, kmax - 1, l8);
                for (int i = 0; i < gw; i++) u |= l8[i] << (bits * i);
                if (c->map[u] < 0) cx_best(c, gz, -c->map[u] - 1, xval + gw * k, waux + gw * k, scale, L + gw * k, sx, k);
                else memcpy(L + gw * k, l8, (size_t)gw);
            }
            for (int i = 0; i < sb; i++) { float w = weight[i], q = (float)(2 * L[i] + 1); sumqx = GA(9, w * xval[i], q, sumqx); sumq2 = GA(10, w * q, q, sumq2); }
            if (sumq2 > 0) scale = sumqx / sumq2;
        }
        if (scale < 0) { scale = -scale; for (int k = 0; k < nsg; k++) bs[k] = c->par ? (uint8_t)((~bs[k]) & 127) : (uint8_t)~bs[k]; }
        for (int k = 0; k < ngr; k++) {
            int u = 0, gi;
            for (int i = 0; i < gw; i++) u |= L[gw * k + i] << (bits * i);
            gi = c->map[u]; if (gi < 0) gi = 0;
            switch (t) {
            case T_IQ2_XXS: tmp[2 + 8 * ib + k] = (uint8_t)gi; break;                                    /* q2[2 * ib] |= gi << 8 * k */
            case T_IQ2_XS: { unsigned v = (unsigned)gi | ((unsigned)bs[k] << 9); tmp[2 + 2 * (2 * ib + k)] = (uint8_t)v; tmp[3 + 2 * (2 * ib + k)] = (uint8_t)(v >> 8); } break;
            case T_IQ2_S: { int i8 = 2 * ib + k; tmp[2 + i8] = (uint8_t)gi; tmp[66 + i8 / 4] |= (uint8_t)((gi >> 8) << (2 * (i8 % 4))); tmp[2 + 32 + i8] = bs[k]; } break;
            case T_IQ3_XXS: tmp[2 + 8 * ib + k] = (uint8_t)gi; break;
            default: qsp[k] = (uint8_t)gi; tmp[66 + (ib * 8 + k) / 8] |= (uint8_t)((gi >> 8) << ((ib * 8 + k) % 8)); break;   /* IQ3_S */
            }
        }
        if (t == T_IQ2_XXS) wr32(tmp + 6 + 8 * ib, (uint32_t)bs[0] | ((uint32_t)bs[1] << 7) | ((uint32_t)bs[2] << 14) | ((uint32_t)bs[3] << 21));
        else if (t == T_IQ3_XXS) wr32(tmp + 66 + 4 * ib, (uint32_t)bs[0] | ((uint32_t)bs[1] << 7) | ((uint32_t)bs[2] << 14) | ((uint32_t)bs[3] << 21));
        else if (t == T_IQ3_S) { qsp += 8; for (int k = 0; k < 4; k++) sgp[k] = bs[k]; sgp += 4; }
        scales[ib] = scale; if (scale > max_scale) max_scale = scale;
    }
    if (!(max_scale != 0.0f)) {                       /* ggml clears the rows of these three; IQ2_S and IQ3_S keep what was written */
        if (t == T_IQ2_XXS || t == T_IQ2_XS) memset(tmp + 2, 0, 64);
        else if (t == T_IQ3_XXS) memset(tmp + 2, 0, 96);
    } else {
        float d = max_scale / 31.0f, id = 1.0f / d; uint16_t h = f2h(d * c->fudge);
        tmp[0] = (uint8_t)h; tmp[1] = (uint8_t)(h >> 8);
        for (int ib = 0; ib < nsb; ib++) {
            int l = cx_ni(gz, 11, id, scales[ib]); l = l < 0 ? 0 : (l > 15 ? 15 : l);
            switch (t) {
            case T_IQ2_XXS: tmp[2 + 8 * ib + 7] |= (uint8_t)(l << 4); break;
            case T_IQ2_XS: tmp[66 + ib / 2] |= (uint8_t)(l << (4 * (ib & 1))); break;
            case T_IQ2_S: tmp[74 + ib / 2] |= (uint8_t)(l << (4 * (ib & 1))); break;
            case T_IQ3_XXS: tmp[66 + 4 * ib + 3] |= (uint8_t)(l << 4); break;
            default: tmp[106 + ib / 2] |= (uint8_t)(l << (4 * (ib & 1))); break;
            }
        }
    }
    memcpy(y, tmp, (size_t)(t == T_IQ2_XXS ? 66 : t == T_IQ2_XS ? 74 : t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : 110));
}
/* ---- IQ1_S and IQ1_M (quantize_row_iq1_s_impl, quantize_row_iq1_m_impl). A sub-block of 32 (16) weights is sorted; every
 * split of the sorted list into three runs (levels -1, 0, +1) is scored for the shift +1/8 and -1/8 (IQ1_M: for the four
 * combinations of a shift a half), the best split gives the levels; groups that are not codebook rows take a neighbour row;
 * the scale is refitted. gz sites of these routines: 16 the prefix sums, 17 / 18 the split's sum q x (17: the first
 * product fused into the second, the third into that; 18: the second into the first), 19 / 20 the same for sum q^2,
 * 21-22 the neighbour distance, 23-24 the refit sums, 25-26 the rounding of the sub-block scales, 27-28 the running
 * sums of IQ1_M, 29-30 its last refit. ggml sorts with qsort and compares the values only; equal values are kept in
 * their first order here (what glibc's merge sort does). */
static void cx1_sort(const float *xb, int n, int *idx) {             /* ascending, equal values in index order */
    for (int j = 0; j < n; j++) { int k = j; while (k > 0 && xb[idx[k - 1]] > xb[j]) { idx[k] = idx[k - 1]; k--; } idx[k] = j; }
}
static int cx1_best(const cbx *c, uint64_t gz, int start, const float *xb, const float *w, float scale, const float *xx, int8_t *L) {   /* iq1_find_best_neighbour2 */
    const uint16_t *nb = c->nb + start; int n = nb[0], gi = nb[1]; float best = 3.402823466e38f;
    for (int j = 1; j <= n; j++) {
        const int8_t *pg = c->g + (size_t)nb[j] * 8; float d2 = 0.0f;
        for (int i = 0; i < 8; i++) { float q = xx[(pg[i] - 1) / 2], diff = GB(21) ? __builtin_fmaf(scale, q, -xb[i]) : scale * q - xb[i]; d2 = GA(22, w[i] * diff, diff, d2); }
        if (d2 < best) { best = d2; gi = nb[j]; }
    }
    for (int i = 0; i < 8; i++) L[i] = (int8_t)((c->g[(size_t)gi * 8 + i] - 1) / 2);
    return gi;
}
static float cx1_e3(uint64_t gz, int k, float a, float x0, float b, float x1, float cc, float x2) {      /* a x0 + b x1 + cc x2, as the build adds it */
    if (GB(k)) return __builtin_fmaf(cc, x2, __builtin_fmaf(a, x0, b * x1));
    if (GB(k + 1)) return __builtin_fmaf(cc, x2, __builtin_fmaf(b, x1, a * x0));
    return a * x0 + b * x1 + cc * x2;
}
/* The two loops of cx1_block that cost the time, on lanes. The scores of the splits are computed 8 (IQ1_S) or all together
 * (IQ1_M) and then compared one after another in ggml's order; a batch none of whose scores beats the best so far is
 * skipped whole. The float operations of a score are the scalar ones in the scalar order. */
#ifdef X8T
X8T static inline __m256 x8e3(int f, int g, __m256 a, __m256 x0, __m256 b, __m256 x1, __m256 c, __m256 x2) {      /* cx1_e3 */
    if (f) return _mm256_fmadd_ps(c, x2, _mm256_fmadd_ps(a, x0, _mm256_mul_ps(b, x1)));
    if (g) return _mm256_fmadd_ps(c, x2, _mm256_fmadd_ps(b, x1, _mm256_mul_ps(a, x0)));
    return _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(a, x0), _mm256_mul_ps(b, x1)), _mm256_mul_ps(c, x2));
}
X8T static void cx1_split_s(uint64_t gz, const float *sumx, const float *sumw, const float *x_p, const float *x_m, float *best, float *scale, int *b1, int *b2, int *bk) {      /* 32 weights; sumx, sumw: 33 values and room for 40 */
    const int g17 = (int)GB(17), g18 = (int)GB(18), g19 = (int)GB(19), g20 = (int)GB(20); const __m256 zero = _mm256_setzero_ps(); __m256 X[2][3];
    const __m256 ex = _mm256_set1_ps(sumx[32]), ew = _mm256_set1_ps(sumw[32]);
    for (int l = 0; l < 3; l++) { X[0][l] = _mm256_set1_ps(x_p[l]); X[1][l] = _mm256_set1_ps(x_m[l]); }
    for (int i1 = 0; i1 <= 32; i1++) {
        const __m256 a = _mm256_set1_ps(sumx[i1] - sumx[0]), aw = _mm256_set1_ps(sumw[i1] - sumw[0]), sx1 = _mm256_set1_ps(sumx[i1]), sw1 = _mm256_set1_ps(sumw[i1]);
        for (int i2 = i1; i2 <= 32; i2 += 8) {
            __m256 px = _mm256_loadu_ps(sumx + i2), pw = _mm256_loadu_ps(sumw + i2), b = _mm256_sub_ps(px, sx1), cc = _mm256_sub_ps(ex, px), bw = _mm256_sub_ps(pw, sw1), cw = _mm256_sub_ps(ew, pw), vb = _mm256_set1_ps(*best), qx[2], q2[2]; int hit = 0;
            for (int h = 0; h < 2; h++) {
                const __m256 *x = X[h];
                qx[h] = x8e3(g17, g18, a, x[0], b, x[1], cc, x[2]);
                q2[h] = x8e3(g19, g20, _mm256_mul_ps(aw, x[0]), x[0], _mm256_mul_ps(bw, x[1]), x[1], _mm256_mul_ps(cw, x[2]), x[2]);
                hit |= _mm256_movemask_ps(_mm256_and_ps(_mm256_cmp_ps(q2[h], zero, _CMP_GT_OQ), _mm256_cmp_ps(_mm256_mul_ps(qx[h], qx[h]), _mm256_mul_ps(vb, q2[h]), _CMP_GT_OQ)));
            }
            if (33 - i2 < 8) hit &= (1 << (33 - i2)) - 1;
            if (hit) {
                float fx[2][8], f2[2][8];
                for (int h = 0; h < 2; h++) { _mm256_storeu_ps(fx[h], qx[h]); _mm256_storeu_ps(f2[h], q2[h]); }
                for (int j = __builtin_ctz((unsigned)hit); j < 8 && i2 + j <= 32; j++) for (int h = 0; h < 2; h++) {
                    float x = fx[h][j], q = f2[h][j];
                    if (q > 0 && x * x > *best * q) { *scale = x / q; *best = *scale * x; *b1 = i1; *b2 = i2 + j; *bk = h ? -1 : 1; }
                }
            }
        }
    }
}
X8T static void cx1_split_m(uint64_t gz, const float *xb, const float *weight, const int *idx, const float *x_p, const float *x_m, float *best, float *scale, int *b1, int *b2, int *bk) {      /* 16 weights, 4 shift combinations */
    const int g27 = (int)GB(27), g28 = (int)GB(28); __m256 WX[3][16], XS[3][16], X[16]; float ax[18][4], a2[18][4], rx[17][18][4], r2[17][18][4];
    for (int l = 0; l < 3; l++) {
        const __m128 lo = _mm_setr_ps(x_p[l], x_p[l], x_m[l], x_m[l]), hi = _mm_setr_ps(x_p[l], x_m[l], x_p[l], x_m[l]);
        for (int j = 0; j < 16; j++) { __m128 v = idx[j] < 8 ? lo : hi; XS[l][j] = _mm256_broadcast_ps(&v); WX[l][j] = _mm256_mul_ps(_mm256_set1_ps(weight[idx[j]]), XS[l][j]); }
    }
    for (int j = 0; j < 16; j++) X[j] = _mm256_set1_ps(xb[idx[j]]);
    memset(ax, 0, sizeof ax); memset(a2, 0, sizeof a2);          /* ax[i1]: runs 1 and 2 of the split that starts run 2 at i1 */
    {   __m128 x = _mm_setzero_ps(), q = x;                      /* run 1 of i1 = 0, 1, ...: one weight more each */
        for (int i1 = 1; i1 <= 16; i1++) {
            int j = i1 - 1; __m256 wx = WX[0][j], t = x8fa(g27, wx, X[j], _mm256_castps128_ps256(x)), u = x8fa(g28, wx, XS[0][j], _mm256_castps128_ps256(q));
            x = _mm256_castps256_ps128(t); q = _mm256_castps256_ps128(u); _mm_storeu_ps(ax[i1], x); _mm_storeu_ps(a2[i1], q);
        }
    }
    for (int i2 = 0; i2 <= 16; i2++) {                           /* two i1 a register, 8 of them together */
        if (i2) for (int i1 = 0; i1 < i2; i1 += 2) {             /* run 2 grows by one weight for every i1 < i2 (a spare lane at i1 = i2 is put back) */
            float kx[4], k2[4]; __m256 wx = WX[1][i2 - 1]; if (i1 + 1 == i2) { memcpy(kx, ax[i2], 16); memcpy(k2, a2[i2], 16); }
            _mm256_storeu_ps(ax[i1], x8fa(g27, wx, X[i2 - 1], _mm256_loadu_ps(ax[i1]))); _mm256_storeu_ps(a2[i1], x8fa(g28, wx, XS[1][i2 - 1], _mm256_loadu_ps(a2[i1])));
            if (i1 + 1 == i2) { memcpy(ax[i2], kx, 16); memcpy(a2[i2], k2, 16); }
        }
        for (int i1 = 0; i1 <= i2; i1 += 8) {
            __m256 x[4], q[4]; int m = (i2 - i1) / 2 + 1; if (m > 4) m = 4;
            for (int k = 0; k < m; k++) { x[k] = _mm256_loadu_ps(ax[i1 + 2 * k]); q[k] = _mm256_loadu_ps(a2[i1 + 2 * k]); }
            for (int j = i2; j < 16; j++) { const __m256 wx = WX[2][j], xs = XS[2][j], xj = X[j]; for (int k = 0; k < m; k++) { x[k] = x8fa(g27, wx, xj, x[k]); q[k] = x8fa(g28, wx, xs, q[k]); } }
            for (int k = 0; k < m; k++) for (int e = 0; e < 2; e++) if (i1 + 2 * k + e <= i2) {
                _mm_storeu_ps(rx[i1 + 2 * k + e][i2], e ? _mm256_extractf128_ps(x[k], 1) : _mm256_castps256_ps128(x[k])); _mm_storeu_ps(r2[i1 + 2 * k + e][i2], e ? _mm256_extractf128_ps(q[k], 1) : _mm256_castps256_ps128(q[k]));
            }
        }
    }
    for (int i1 = 0; i1 <= 16; i1++) for (int i2 = i1; i2 <= 16; i2++) {
        __m128 x = _mm_loadu_ps(rx[i1][i2]), q = _mm_loadu_ps(r2[i1][i2]);
        if (!_mm_movemask_ps(_mm_and_ps(_mm_cmpgt_ps(q, _mm_setzero_ps()), _mm_cmpgt_ps(_mm_mul_ps(x, x), _mm_mul_ps(_mm_set1_ps(*best), q))))) continue;
        for (int k = 0; k < 4; k++) { float a = rx[i1][i2][k], b = r2[i1][i2][k]; if (b > 0 && a * a > *best * b) { *scale = a / b; *best = *scale * a; *b1 = i1; *b2 = i2; *bk = k; } }
    }
}
X8T static int cx1_near_x8(const cbx *c, uint64_t gz, int start, const float *xb, const float *w, float scale, const float *xx) {      /* the row cx1_best takes */
    const uint16_t *nb = c->nb + start; const int8_t *q8 = c->nq + c->qpos[start]; const int n = nb[0], g21 = (int)GB(21), g22 = (int)GB(22); int gi = nb[1]; float best = 3.402823466e38f;
    const __m256 lut = _mm256_setr_ps(xx[0], xx[1], xx[2], 0, 0, 0, 0, 0), sc = _mm256_set1_ps(scale); __m256 xv[8], wv[8];
    for (int i = 0; i < 8; i++) { xv[i] = _mm256_set1_ps(xb[i]); wv[i] = _mm256_set1_ps(w[i]); }
    for (int j = 0; j < n; j += 8) {
        __m256 d2 = _mm256_setzero_ps(); int hit;
        for (int i = 0; i < 8; i++) {
            __m256 q = _mm256_permutevar8x32_ps(lut, _mm256_srli_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q8 + (size_t)i * n + j))), 1));
            __m256 d = g21 ? _mm256_fmsub_ps(sc, q, xv[i]) : _mm256_sub_ps(_mm256_mul_ps(sc, q), xv[i]); d2 = x8fa(g22, _mm256_mul_ps(wv[i], d), d, d2);
        }
        hit = _mm256_movemask_ps(_mm256_cmp_ps(d2, _mm256_set1_ps(best), _CMP_LT_OQ)); if (n - j < 8) hit &= (1 << (n - j)) - 1;
        if (hit) { float f[8]; _mm256_storeu_ps(f, d2); for (; hit; hit &= hit - 1) { int k = __builtin_ctz((unsigned)hit); if (f[k] < best) { best = f[k]; gi = nb[1 + j + k]; } } }
    }
    return gi;
}
static int cx1_split(int isS, uint64_t gz, const float *sumx, const float *sumw, const float *xb, const float *weight, const int *idx, const float *x_p, const float *x_m, float *best, float *scale, int *b1, int *b2, int *bk) {
    if (x8_mode < 0) x8_mode = x8_cpu();
    if (!x8_mode) return -1;
    if (isS) cx1_split_s(gz, sumx, sumw, x_p, x_m, best, scale, b1, b2, bk); else cx1_split_m(gz, xb, weight, idx, x_p, x_m, best, scale, b1, b2, bk);
    return 0;
}
static int cx1_near(const cbx *c, uint64_t gz, int start, const float *xb, const float *w, float scale, const float *xx) {
    if (x8_mode < 0) x8_mode = x8_cpu();
    return x8_mode ? cx1_near_x8(c, gz, start, xb, w, scale, xx) : -1;
}
#else
static int cx1_split(int isS, uint64_t gz, const float *sumx, const float *sumw, const float *xb, const float *weight, const int *idx, const float *x_p, const float *x_m, float *best, float *scale, int *b1, int *b2, int *bk) {
    (void)isS; (void)gz; (void)sumx; (void)sumw; (void)xb; (void)weight; (void)idx; (void)x_p; (void)x_m; (void)best; (void)scale; (void)b1; (void)b2; (void)bk; return -1;
}
static int cx1_near(const cbx *c, uint64_t gz, int start, const float *xb, const float *w, float scale, const float *xx) { (void)c; (void)gz; (void)start; (void)xb; (void)w; (void)scale; (void)xx; return -1; }
#endif
static void cx1_weights(const float *xb, const float *qw, int n, float sigma2, uint64_t fz, float *weight) {
    if (qw) for (int i = 0; i < n; i++) weight[i] = qw[i] * sqrtf(FA(1, xb[i], xb[i], sigma2));
    else for (int i = 0; i < n; i++) weight[i] = xb[i] * xb[i];
}
static void cx1_block(const cbx *c, const float *xbl, const float *qwb, uint64_t fz, uint64_t gz, uint8_t *y) {
    const int isS = c->t == T_IQ1_S, sb = c->sb, nsb = 256 / sb, ngr = sb / 8; const float D = 0.125f;
    const float x_p[3] = {-1.0f + D, D, 1.0f + D}, x_m[3] = {-1.0f - D, -D, 1.0f - D}; static const uint8_t masks[4] = {0x00, 0x80, 0x08, 0x88};
    float scales[16], weight[32], sumx[40] = {0}, sumw[40] = {0}, max_scale = 0.0f, sumx2 = 0.0f, sigma2; int8_t L[32]; int idx[32], shifts[16], index[4]; uint8_t tmp[56];
    uint8_t *qs = tmp + (isS ? 2 : 0), *qh = tmp + (isS ? 34 : 32);
    memset(tmp, 0, sizeof tmp); memset(shifts, 0, sizeof shifts);
    for (int i = 0; i < 256; i++) sumx2 = FA(0, xbl[i], xbl[i], sumx2);
    sigma2 = 2.0f * sumx2 / 256.0f;
    for (int ib = 0; ib < nsb; ib++) {
        const float *xb = xbl + sb * ib, *xx; float max, scale, best_score = -1.175494351e-38f; int bi1 = -1, bi2 = -1, bk = isS ? 0 : -1, all_on = 1;
        cx1_weights(xb, qwb ? qwb + sb * ib : 0, sb, sigma2, fz, weight);
        max = fabsf(xb[0]); for (int i = 1; i < sb; i++) { float a = fabsf(xb[i]); if (a > max) max = a; }
        if (max < c->eps) { scales[ib] = 0.0f; continue; }
        scale = max; cx1_sort(xb, sb, idx);
        if (isS) {
            sumx[0] = sumw[0] = 0.0f;
            for (int j = 0; j < sb; j++) { int i = idx[j]; sumx[j + 1] = GA(16, weight[i], xb[i], sumx[j]); sumw[j + 1] = sumw[j] + weight[i]; }
            if (cx1_split(1, gz, sumx, sumw, xb, weight, idx, x_p, x_m, &best_score, &scale, &bi1, &bi2, &bk)) for (int i1 = 0; i1 <= sb; i1++) for (int i2 = i1; i2 <= sb; i2++) {
                float a = sumx[i1] - sumx[0], b = sumx[i2] - sumx[i1], cc = sumx[sb] - sumx[i2], aw = sumw[i1] - sumw[0], bw = sumw[i2] - sumw[i1], cw = sumw[sb] - sumw[i2];
                for (int sh = 1; sh >= -1; sh -= 2) {
                    const float *xs = sh == 1 ? x_p : x_m;
                    float sumqx = cx1_e3(gz, 17, a, xs[0], b, xs[1], cc, xs[2]), sumq2 = cx1_e3(gz, 19, aw * xs[0], xs[0], bw * xs[1], xs[1], cw * xs[2], xs[2]);
                    if (sumq2 > 0 && sumqx * sumqx > best_score * sumq2) { scale = sumqx / sumq2; best_score = scale * sumqx; bi1 = i1; bi2 = i2; bk = sh; }
                }
            }
        } else if (cx1_split(0, gz, sumx, sumw, xb, weight, idx, x_p, x_m, &best_score, &scale, &bi1, &bi2, &bk)) {
            for (int i1 = 0; i1 <= sb; i1++) {
                float q1x[4] = {0, 0, 0, 0}, q12[4] = {0, 0, 0, 0}, q2x[4], q22[4];
                for (int j = 0; j < i1; j++) {       /* run 1, level -1: the same for every i2 */
                    int i = idx[j]; float w = weight[i];
                    for (int k = 0; k < 4; k++) { float xs = ((i < 8 ? k < 2 : (k & 1) == 0) ? x_p : x_m)[0]; q1x[k] = GA(27, w * xs, xb[i], q1x[k]); q12[k] = GA(28, w * xs, xs, q12[k]); }
                }
                memcpy(q2x, q1x, sizeof q2x); memcpy(q22, q12, sizeof q22);
                for (int i2 = i1; i2 <= sb; i2++) {
                    float sx[4], s2[4];
                    if (i2 > i1) {                   /* run 2 grows by one weight, level 0 */
                        int i = idx[i2 - 1]; float w = weight[i];
                        for (int k = 0; k < 4; k++) { float xs = ((i < 8 ? k < 2 : (k & 1) == 0) ? x_p : x_m)[1]; q2x[k] = GA(27, w * xs, xb[i], q2x[k]); q22[k] = GA(28, w * xs, xs, q22[k]); }
                    }
                    memcpy(sx, q2x, sizeof sx); memcpy(s2, q22, sizeof s2);
                    for (int j = i2; j < sb; j++) {  /* run 3, level +1 */
                        int i = idx[j]; float w = weight[i];
                        for (int k = 0; k < 4; k++) { float xs = ((i < 8 ? k < 2 : (k & 1) == 0) ? x_p : x_m)[2]; sx[k] = GA(27, w * xs, xb[i], sx[k]); s2[k] = GA(28, w * xs, xs, s2[k]); }
                    }
                    for (int k = 0; k < 4; k++) if (s2[k] > 0 && sx[k] * sx[k] > best_score * s2[k]) { scale = sx[k] / s2[k]; best_score = scale * sx[k]; bi1 = i1; bi2 = i2; bk = k; }
                }
            }
        }
        if (bi1 < 0) { scales[ib] = 0.0f; continue; }                /* no split scored above zero: ggml reads outside its buffer here */
        for (int j = 0; j < bi1; j++) L[idx[j]] = 0;
        for (int j = bi1; j < bi2; j++) L[idx[j]] = 1;
        for (int j = bi2; j < sb; j++) L[idx[j]] = 2;
        if (scale < 0) { for (int j = 0; j < sb; j++) L[j] = (int8_t)(2 - L[j]); scale = -scale; bk = isS ? -bk : 3 - bk; }
        for (int k = 0; k < ngr; k++) {
            int u = 0, gi;
            xx = isS ? (bk == 1 ? x_p : x_m) : ((k == 0 ? bk < 2 : (bk & 1) == 0) ? x_p : x_m);
            for (int j = 0; j < 8; j++) u |= L[8 * k + j] << (2 * j);
            gi = c->map[u];
            if (gi < 0) { all_on = 0; int at = -gi - 1; gi = cx1_near(c, gz, at, xb + 8 * k, weight + 8 * k, scale, xx); if (gi < 0) gi = cx1_best(c, gz, at, xb + 8 * k, weight + 8 * k, scale, xx, L + 8 * k); }
            index[k] = gi;
        }
        if (!all_on) {
            float sumqx = 0.0f, sumq2 = 0.0f;
            for (int k = 0; k < ngr; k++) {
                const int8_t *pg = c->g + (size_t)index[k] * 8;
                xx = isS ? (bk == 1 ? x_p : x_m) : ((k == 0 ? bk < 2 : (bk & 1) == 0) ? x_p : x_m);
                for (int j = 0; j < 8; j++) { float w = weight[8 * k + j], q = xx[(pg[j] - 1) / 2]; sumqx = GA(23, w * q, xb[8 * k + j], sumqx); sumq2 = GA(24, w * q, q, sumq2); }
            }
            if (sumqx > 0 && sumq2 > 0) scale = sumqx / sumq2;
        }
        if (isS) {
            unsigned h = 0;
            for (int k = 0; k < 4; k++) { qs[4 * ib + k] = (uint8_t)index[k]; h |= (unsigned)(index[k] >> 8) << (3 * k); }
            qh[2 * ib] = (uint8_t)h; qh[2 * ib + 1] = (uint8_t)(h >> 8);
        } else { qs[2 * ib] = (uint8_t)index[0]; qs[2 * ib + 1] = (uint8_t)index[1]; qh[ib] = (uint8_t)((index[0] >> 8) | ((index[1] >> 8) << 4)); }
        scales[ib] = scale; shifts[ib] = bk; if (scale > max_scale) max_scale = scale;
    }
    if (max_scale != 0.0f) {
        float d = max_scale / 15.0f, id = 1.0f / d;
        if (isS) {
            uint16_t h = f2h(d * c->fudge);
            tmp[0] = (uint8_t)h; tmp[1] = (uint8_t)(h >> 8);
            for (int ib = 0; ib < 8; ib++) { int l = cx_ni(gz, 25, id, scales[ib]); l = l < 0 ? 0 : (l > 7 ? 7 : l); if (shifts[ib] == -1) l |= 8; qh[2 * ib + 1] |= (uint8_t)(l << 4); }
        } else {
            float sumqx = 0.0f, sumq2 = 0.0f; unsigned sc[4] = {0, 0, 0, 0}; uint16_t h;
            for (int ib = 0; ib < 16; ib++) {
                const float *xb = xbl + 16 * ib; int l = cx_ni(gz, 25, id, scales[ib]), sh = shifts[ib] < 0 ? 0 : shifts[ib]; l = l < 0 ? 0 : (l > 7 ? 7 : l);
                sc[ib / 4] |= (unsigned)l << (3 * (ib % 4)); qh[ib] |= masks[sh];
                cx1_weights(xb, qwb ? qwb + 16 * ib : 0, 16, sigma2, fz, weight);
                for (int k = 0; k < 2; k++) {
                    const float *xx = (k == 0 ? sh < 2 : (sh & 1) == 0) ? x_p : x_m; const int8_t *pg = c->g + (size_t)(qs[2 * ib + k] + ((qh[ib] << (8 - 4 * k)) & 0x700)) * 8;
                    for (int j = 0; j < 8; j++) { float w = weight[8 * k + j], q = xx[(pg[j] - 1) / 2] * (float)(2 * l + 1); sumqx = GA(29, w * q, xb[8 * k + j], sumqx); sumq2 = GA(30, w * q, q, sumq2); }
                }
            }
            if (sumq2 > 0) d = sumqx / sumq2;
            h = f2h(d * c->fudge);
            sc[0] |= (unsigned)(h & 0x000f) << 12; sc[1] |= (unsigned)(h & 0x00f0) << 8; sc[2] |= (unsigned)(h & 0x0f00) << 4; sc[3] |= (unsigned)(h & 0xf000);
            for (int i = 0; i < 4; i++) { tmp[48 + 2 * i] = (uint8_t)sc[i]; tmp[49 + 2 * i] = (uint8_t)(sc[i] >> 8); }
        }
    }
    memcpy(y, tmp, (size_t)(isS ? 50 : 56));
}
/* ---- IQ4_NL and IQ4_XS whole (quantize_row_iq4_nl_impl): the law of iq4_law, then every code as the quantiser rounds it -
 * the table value nearest to x / (d * l), with d the search's unrounded scale (the file keeps fp16(d)) and l the
 * sub-block's 6-bit multiplier (IQ4_NL: x / scale). */
static int iq4_bi(float x) {                         /* best_index_int8(16, kvalues_iq4nl, x) */
    int ml = 0, mu = 15;
    if (x <= KV4[0]) return 0;
    if (x >= KV4[15]) return 15;
    while (mu - ml > 1) { int mav = (ml + mu) / 2; if (x < KV4[mav]) mu = mav; else ml = mav; }
    return x - KV4[mu - 1] < KV4[mu] - x ? mu - 1 : mu;
}
static void iq4_block(int t, const float *x, const float *qw, uint64_t fz, uint8_t *y) {
    int nsb = (t == T_IQ4_NL) ? 1 : 8, ib, j; uint16_t v[9]; float sm[32]; uint8_t L[256], *qs = y + (nsb == 1 ? 2 : 8);
    iq4_law(t, x, qw, qw != 0, fz, v, sm);           /* sm: the unrounded scale of each 32-weight block */
    memset(y, 0, (size_t)(nsb == 1 ? 18 : 136));
    y[0] = (uint8_t)v[0]; y[1] = (uint8_t)(v[0] >> 8);
    if (nsb == 1) {
        float id = sm[0] != 0.0f ? 1.0f / sm[0] : 0.0f;
        if (iq4_cx8(x, id, L)) for (j = 0; j < 32; j++) L[j] = (uint8_t)iq4_bi(id * x[j]);
    } else {
        float max_scale = 0.0f, amax = 0.0f, d, id; unsigned sh = 0;
        for (ib = 0; ib < 8; ib++) { float a = fabsf(sm[ib]); if (a > amax) { amax = a; max_scale = sm[ib]; } }
        d = -max_scale / 32.0f; id = d != 0.0f ? 1.0f / d : 0.0f;
        for (ib = 0; ib < 8; ib++) {
            int l = zni(fz, 61, id, sm[ib]); float dl, idl;
            l = l < -32 ? -32 : (l > 31 ? 31 : l);
            dl = d * (float)l; idl = dl != 0.0f ? 1.0f / dl : 0.0f;
            if (iq4_cx8(x + 32 * ib, idl, L + 32 * ib)) for (j = 0; j < 32; j++) L[32 * ib + j] = (uint8_t)iq4_bi(idl * x[32 * ib + j]);
            l += 32;
            y[4 + ib / 2] |= (uint8_t)((l & 15) << (4 * (ib & 1))); sh |= (unsigned)(l >> 4) << (2 * ib);
        }
        y[2] = (uint8_t)sh; y[3] = (uint8_t)(sh >> 8);
    }
    for (ib = 0; ib < nsb; ib++) for (j = 0; j < 16; j++) qs[16 * ib + j] = (uint8_t)(L[32 * ib + j] | (L[32 * ib + 16 + j] << 4));
}
/* -> 0, or -1 for a type this routine does not cover (or one ggml does not quantise without a matrix). qw NULL: no matrix */
EXPORT int gq_cbx_requant(int t, const float *ref, int64_t nblk, const float *qw, uint64_t fz, uint64_t gz, uint8_t *out) {
    cbx *c = cx_of(t); int bsz; cxs sx, *sp = 0; double *buf;
    if (t == T_IQ4_NL) { for (int64_t b = 0; b < nblk; b++) iq4_block(t, ref + b * 32, qw ? qw + b * 32 : 0, fz, out + b * 18); return 0; }      /* 32 weights a block */
    if (t == T_IQ4_XS) { for (int64_t b = 0; b < nblk; b++) iq4_block(t, ref + b * 256, qw ? qw + b * 256 : 0, fz, out + b * 136); return 0; }
    if (!c || !c->map) return -1;
    if (!qw && (c->t == T_IQ2_XXS || c->t == T_IQ2_XS || c->t == T_IQ1_S)) return -1;
    if (c->mode == 9) {
        bsz = c->t == T_IQ1_S ? 50 : 56;
        for (int64_t b = 0; b < nblk; b++) cx1_block(c, ref + b * 256, qw ? qw + b * 256 : 0, fz, gz, out + b * bsz);
        return 0;
    }
    bsz = c->t == T_IQ2_XXS ? 66 : c->t == T_IQ2_XS ? 74 : c->t == T_IQ2_S ? 82 : c->t == T_IQ3_XXS ? 98 : 110;
    buf = (double *)malloc((size_t)17 * (size_t)(c->nmax + 1) * sizeof(double));          /* without it the plain search runs: same bytes, slower */
    if (buf) { memset(&sx, 0, sizeof sx); sx.nmax = c->nmax + 1; sx.Q = buf; sx.P = buf + (size_t)8 * sx.nmax; sx.sc = buf + (size_t)16 * sx.nmax; sp = &sx; }
    for (int64_t b = 0; b < nblk; b++) cx_block(c, ref + b * 256, qw ? qw + b * 256 : 0, fz, gz, out + b * bsz, sp);
    free(buf);
    return 0;
}

/* gq_cbx_requant for the IQ2 / IQ3 types with a rebuild hint: one int8 a sub-block (nblk x 256 / sub-block weights), the
   scale candidate that won the search (-99: none). hmode 1 runs the whole search and records the hints; hmode 2
   evaluates only the recorded candidate. Same bytes when the hints come from hmode 1 on the same input and build
   (gguf_repo.pack checks it on every tensor before it stores them). */
EXPORT int gq_cbx_requant_h(int t, const float *ref, int64_t nblk, const float *qw, uint64_t fz, uint64_t gz, uint8_t *out, int8_t *hint, int hmode) {
    cbx *c = cx_of(t); int bsz, nsb; cxs sx; double *buf;
    if (!c || !c->map || c->mode == 9 || (hmode != 1 && hmode != 2)) return -1;
    if (c->t != T_IQ2_XXS && c->t != T_IQ2_XS && c->t != T_IQ2_S && c->t != T_IQ3_XXS && c->t != T_IQ3_S) return -1;
    bsz = c->t == T_IQ2_XXS ? 66 : c->t == T_IQ2_XS ? 74 : c->t == T_IQ2_S ? 82 : c->t == T_IQ3_XXS ? 98 : 110; nsb = 256 / c->sb;
    buf = (double *)malloc((size_t)17 * (size_t)(c->nmax + 1) * sizeof(double)); if (!buf) return -2;
    memset(&sx, 0, sizeof sx); sx.nmax = c->nmax + 1; sx.Q = buf; sx.P = buf + (size_t)8 * sx.nmax; sx.sc = buf + (size_t)16 * sx.nmax; sx.hmode = hmode;
    if (hmode == 1) memset(hint, -99, (size_t)nblk * (size_t)nsb);
    for (int64_t b = 0; b < nblk; b++) { sx.hint = hint + b * nsb; cx_block(c, ref + b * 256, qw ? qw + b * 256 : 0, fz, gz, out + b * bsz, &sx); }
    free(buf); return 0;
}
