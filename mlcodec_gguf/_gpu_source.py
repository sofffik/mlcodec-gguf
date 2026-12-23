"""The CUDA source of mlcodec-gguf's GPU restore (_ggufq_gpu), made from src_c/ggufq.c. Standard library only: build_lib.py
runs it without the package (no numpy at build time) and writes the result to mlcodec_gguf/_lib/ggufq_gpu.cu, which a wheel
carries in place of the C source."""
import os, re

ENTRY = ("law_pred_sm", "law_cheap_sm", "law_pred_fz", "law_pred_w", "predict", "predict_q", "put_codes", "law_put", "tinfo", "nlaw", "get_codes", "law", "law_cond_sm", "cx_of", "cx_block", "cx1_block", "iq4_block")
STUB = {"qkx_x8": "static int qkx_x8(uint64_t fz, int nmax, const float *x, const float *w, float *scales, float *mins, float rmin, float rdelta, int nstep, int mad_) { return -1; }",
        "qx16_x8": "static int qx16_x8(uint64_t fz, const float *x, const float *qw, int wx2, float *out) { return -1; }",
        "pred_x8": "static int pred_x8(const float *ref, const float *a, const float *c, int n, int lo, int hi, int16_t *p) { return -1; }",
        "kv_tables": "static void kv_tables(void) { }",
        "iq4_x8": "static int iq4_x8(uint64_t fz, const float *xb, const float *w, float *d) { return -1; }",
        "iq4_cx8": "static int iq4_cx8(const float *x, float id, uint8_t *L) { return -1; }",
        "cx_cands": "static int cx_cands(const cbx *c, uint64_t gz, int is0, int nc, float c0, float den, const float *xval, const float *weight, const float *waux, float *best, float *scale, int *wis, int8_t *L, uint8_t *on) { return -1; }",
        "cx_last": "static int cx_last(const cbx *c, uint64_t gz, const uint8_t *on, const float *xval, const float *weight, const float *waux, float *scale, int8_t *L) { return -1; }",
        "cx_qp8": "static float cx_qp8(uint64_t fz, int n, int nmax, const float *x, const float *w) { return z_qp8(fz, n, nmax, x, w); }",
        "cx_prep": "static int cx_prep(uint64_t fz, int par, int sb, const float *xb, const float *qw, float sigma2, float *weight, float *waux, float *xval, uint8_t *bs) { return -1; }",
        "q2k_x8": "static int q2k_x8(uint64_t fz, const float *x, const float *w, float *scales, float *mins, float rmin, float rdelta, int nstep, int mad_) { return -1; }",
        "q3k_x8": "static int q3k_x8(uint64_t fz, const float *x, const float *w, float *out) { return -1; }",
        "cx1_split": "static int cx1_split(int isS, uint64_t gz, const float *sumx, const float *sumw, const float *xb, const float *weight, const int *idx, const float *x_p, const float *x_m, float *best, float *scale, int *b1, int *b2, int *bk) { return -1; }",
        "cx1_near": "static int cx1_near(const cbx *c, uint64_t gz, int start, const float *xb, const float *w, float scale, const float *xx) { return -1; }",
        "hk_next": "static uint8_t *hk_next(void) { return 0; }",
        "lut3": "static void lut3(void) { }"}
PRELUDE = r"""typedef unsigned char uint8_t; typedef signed char int8_t; typedef unsigned short uint16_t; typedef short int16_t;
typedef unsigned int uint32_t; typedef int int32_t; typedef long long int64_t; typedef unsigned long long uint64_t; typedef unsigned long long size_t_;
#define __builtin_fmaf fmaf
#define static static __device__
#define EXPORT
#define INFINITY __int_as_float(0x7f800000)
__device__ static void *memcpy_(void *d, const void *s, unsigned long long n) { for (unsigned long long i = 0; i < n; i++) ((char *)d)[i] = ((const char *)s)[i]; return d; }
__device__ static int memcmp_(const void *a, const void *b, unsigned long long n) { for (unsigned long long i = 0; i < n; i++) { int d = ((const unsigned char *)a)[i] - ((const unsigned char *)b)[i]; if (d) return d; } return 0; }
__device__ static void *memset_(void *d, int v, unsigned long long n) { for (unsigned long long i = 0; i < n; i++) ((char *)d)[i] = (char)v; return d; }
#define memcpy memcpy_
#define memcmp memcmp_
#define memset memset_
#define size_t size_t_
__device__ unsigned short LUT3[4096];      /* IQ3_S is not decoded here */
"""
KERNELS = r"""
#undef static
extern "C" __global__ void k_law(int kind, int t, const float *ref, const float *qw, long long n, unsigned long long fz, int nl, unsigned short *out, float *sm, int *err) {
    long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x; float s[32]; int r = 0; const float *x;
    if (b >= n) return;
    x = ref + b * 256;
    if (kind == 0) law_pred_sm(t, x, out + b * nl, s);
    else if (kind == 1) law_cheap_sm(t, x, out + b * nl, s);
    else if (kind == 2) r = law_pred_fz(t, x, fz, out + b * nl, s);
    else r = law_pred_w(t, x, qw ? qw + b * 256 : 0, fz, out + b * nl, s);
    if (r) atomicAdd(err, 1);
    if (sm) for (int i = 0; i < 32; i++) sm[b * 32 + i] = s[i];
}
/* folded residuals (uint8 or uint16, (z >> 1) ^ -(z & 1)) -> codes = prediction + residual, written into the blocks */
extern "C" __global__ void k_dec(int t, unsigned char *blocks, long long n, const float *ref, const void *z, int wide, unsigned long long cq, int *err) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; int bs, wpb, nc, lo, hi; int16_t q[320], p[320];
    if (i >= n) return;
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi)) { atomicAdd(err, 1); return; }
    unsigned char *b = blocks + i * bs;
    if (cq) predict_q(t, b, ref + i * wpb, p, cq); else predict(t, b, ref + i * wpb, p);
    for (int k = 0; k < nc; k++) {
        unsigned zz = wide ? ((const unsigned short *)z)[i * nc + k] : ((const unsigned char *)z)[i * nc + k];
        q[k] = (int16_t)(p[k] + (int16_t)((zz >> 1) ^ (0u - (zz & 1))));
    }
    put_codes(t, q, b);
}
/* a whole predicted block at once: the law search on the reference, the stored law difference dl added (where d / dmin
 * was not predicted right, the scales are re-derived against the file's own d: _lawfull), the law bytes written, then
 * the codes from the prediction + the folded residuals z. = gguf_repo's CPU path statement for statement. */
extern "C" __global__ void k_full(int kind, int t, const float *ref, const float *qw, long long n, unsigned long long fz, int nl, int nh,
                                  const unsigned short *dl, unsigned char *blocks, const void *z, int wide, unsigned long long cq, int *err) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; int bs, wpb, nc, lo, hi, r = 0, ns, mis = 0;
    uint16_t pr[64], v[64]; float s[32]; int16_t q[320], p[320];
    if (i >= n) return;
    if (nl > 64 || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) { atomicAdd(err, 1); return; }
    const float *x = ref + i * 256; const unsigned short *d = dl + i * nl; unsigned char *b = blocks + i * bs;
    if (kind == 0) law_pred_sm(t, x, pr, s);
    else if (kind == 1) law_cheap_sm(t, x, pr, s);
    else if (kind == 2) r = law_pred_fz(t, x, fz, pr, s);
    else r = law_pred_w(t, x, qw ? qw + i * 256 : 0, fz, pr, s);
    if (r) { atomicAdd(err, 1); return; }
    for (int j = 0; j < nh; j++) if (d[j]) mis = 1;
    if (nh < nl && mis) {
        ns = (t == T_Q4_K || t == T_Q5_K) ? 8 : (t == T_Q2_K || t == T_Q6_K || t == T_Q3_K) ? 16 : 0;
        for (int j = 0; j < nl; j++) v[j] = j < nh ? (uint16_t)(pr[j] + d[j]) : pr[j];
        law_cond_sm(t, ns, s, s + 16, v);
        for (int j = nh; j < nl; j++) pr[j] = v[j];
    }
    for (int j = 0; j < nl; j++) v[j] = (uint16_t)(pr[j] + d[j]);
    law_put(t, b, v);
    if (cq) predict_q(t, b, x, p, cq); else predict(t, b, x, p);
    for (int k = 0; k < nc; k++) {
        unsigned zz = wide ? ((const unsigned short *)z)[i * nc + k] : ((const unsigned char *)z)[i * nc + k];
        q[k] = (int16_t)(p[k] + (int16_t)((zz >> 1) ^ (0u - (zz & 1))));
    }
    put_codes(t, q, b);
}
/* the float values of quant blocks (gq_dequant without the codebook types): a reference that is itself a quant file */
extern "C" __global__ void k_deq(int t, const unsigned char *blocks, long long n, float *out, int *err) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; int bs, wpb, nc, lo, hi; int16_t q[320]; float a[256], c[256];
    if (i >= n) return;
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi) || t == T_IQ4_NL || t == T_IQ4_XS || t == T_IQ3_S) { atomicAdd(err, 1); return; }
    const unsigned char *b = blocks + i * bs; float *y = out + i * wpb;
    get_codes(t, b, q); law(t, b, a, c);
    for (int w = 0; w < wpb; w++) y[w] = a[w] * (float)q[w] + c[w];
}
/* bf16 / f16 bits -> float32 (exact) */
extern "C" __global__ void k_h2f(const unsigned short *h, long long n, int bf, float *out) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned v = h[i];
    if (bf) { out[i] = __uint_as_float(v << 16); return; }
    unsigned s = (v & 0x8000u) << 16, e = (v >> 10) & 31u, m = v & 1023u;    /* numpy's half -> float, bit for bit */
    if (e == 0) { float f = (float)m * 5.9604644775390625e-8f; out[i] = m ? (s ? -f : f) : __uint_as_float(s); }
    else out[i] = __uint_as_float(s | (e == 31 ? 0x7f800000u : (e + 112u) << 23) | (m << 13));
}
/* the codebook types re-quantised whole (gq_cbx_requant / gq_cbx_requant_h): first the tables the C library prepared,
 * copied here, are hung into this device's copy of CX (once a type), then one thread a block. gz bit 62 takes cx_best's
 * plain search (no per-call scratch of doubles): the same bytes as its fast path, as the tests check. */
extern "C" __global__ void k_cxinit(int t, signed char *g, int *map, unsigned short *nb, signed char *nq, unsigned int *qpos, int nmax) {
    cbx *c = cx_of(t);
    if (blockIdx.x || threadIdx.x || !c) return;
    c->g = (int8_t *)g; c->map = map; c->nb = (uint16_t *)nb; c->nq = (int8_t *)nq; c->qpos = (uint32_t *)qpos; c->nmax = nmax;
}
extern "C" __global__ void k_requant(int t, const float *ref, long long n, const float *qw, unsigned long long fz, unsigned long long gz,
                                     unsigned char *out, signed char *hint, int hmode, int *err) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (t == T_IQ4_NL || t == T_IQ4_XS) {
        int w = t == T_IQ4_NL ? 32 : 256, bs = t == T_IQ4_NL ? 18 : 136;
        iq4_block(t, ref + i * w, qw ? qw + i * w : 0, fz, out + i * bs); return;
    }
    cbx *c = cx_of(t);
    if (!c || !c->map) { atomicAdd(err, 1); return; }
    if (c->mode == 9) { int bs = c->t == T_IQ1_S ? 50 : 56; cx1_block(c, ref + i * 256, qw ? qw + i * 256 : 0, fz, gz, out + i * bs); return; }
    int bs = c->t == T_IQ2_XXS ? 66 : c->t == T_IQ2_XS ? 74 : c->t == T_IQ2_S ? 82 : c->t == T_IQ3_XXS ? 98 : 110, nsb = 256 / c->sb;
    cxs sx; memset(&sx, 0, sizeof sx); sx.hmode = hmode; sx.hint = hint ? (int8_t *)hint + i * nsb : 0;
    cx_block(c, ref + i * 256, qw ? qw + i * 256 : 0, fz, gz | (1ull << 62), out + i * bs, hmode ? &sx : 0);
}
"""


def gpu_source(c_path=None):
    """the CUDA source: the functions ENTRY needs, taken from src_c/ggufq.c, + the kernels. In a source checkout it is
    made from src_c/ggufq.c; an installed package has no C source and reads mlcodec_gguf/_lib/ggufq_gpu.cu (build_lib.py)"""
    here = os.path.dirname(os.path.abspath(__file__))
    p = c_path or os.path.join(here, "..", "src_c", "ggufq.c")
    if not os.path.exists(p):
        with open(os.path.join(here, "_lib", "ggufq_gpu.cu")) as f: return f.read()
    with open(p) as f: s = f.read().replace("\r\n", "\n")
    funcs, order = {}, []
    for m in re.finditer(r"^(static [^\n;=]*?\b(\w+)\s*\([^;{]*?\)\s*\{)", s, re.M):
        name, depth, i = m.group(2), 0, m.end() - 1
        while True:
            if s[i] == "{": depth += 1
            elif s[i] == "}":
                depth -= 1
                if not depth: break
            i += 1
        if name not in funcs: funcs[name] = s[m.start():i + 1]; order.append(name)
    tables = {}
    for m in re.finditer(r"^static (?:const )?[^\n(]*?\b(\w+)\s*(\[[^\]]*\])+\s*=\s*\{", s, re.M):   # CX (cbx): its table pointers are set on the GPU (k_cxinit)
        tables[m.group(1)] = s[m.start():s.index("};", m.end()) + 2]
    need, todo, ident = set(), list(ENTRY), re.compile(r"\b([A-Za-z_]\w*)\b")
    while todo:
        n = todo.pop()
        if n in need: continue
        need.add(n)
        for t in set(ident.findall(STUB.get(n) or funcs.get(n) or tables.get(n, ""))):
            if t != n and (t in funcs or t in tables or t in STUB): todo.append(t)
    macros = "\n".join(l for l in s.split("\n") if re.match(r"#define (ZB|FA|FS|ZB8|GB|GA)\b", l))
    types = "\n".join(m.group(0) for m in re.finditer(r"^typedef struct \{[^}]*\} (?:cbx|cxs);", s, re.M))
    enums = "\n".join(m.group(0) for m in re.finditer(r"^enum\s*\{[^}]*\};", s, re.M | re.S))
    body = [tables[n] for n in tables if n in need]
    body += [re.match(r"(static [^{]*?)\{", STUB.get(n) or funcs[n], re.S).group(1).strip() + ";" for n in order if n in need]
    body += [STUB.get(n) or funcs[n] for n in order if n in need]
    body += [STUB[n] for n in STUB if n in need and n not in funcs]
    return "// generated by mlcodec/_ggufq_gpu.py gpu_source() from src_c/ggufq.c - do not edit\n" + PRELUDE + enums + "\n" + types + "\n" + macros + "\n" + "\n".join(body) + "\n" + KERNELS
