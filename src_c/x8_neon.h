/* Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
 *
 * The AVX2 / FMA operations ggufq.c uses, on 64-bit ARM: a 256-bit register is a pair of NEON registers, the 128-bit half
 * being AVX2's lane, so the per-lane operations (unpack, pack, byte shuffle) carry over half by half. Every float operation
 * is the same IEEE single operation (fused exactly where the AVX2 one is). Differences that do not matter to ggufq.c, which
 * never relies on them: the payload of a NaN, the integer of a float outside int32, the upper half after a widening cast. */
#ifndef X8_NEON_H
#define X8_NEON_H
#include <arm_neon.h>
#define XI static inline __attribute__((always_inline, unused))
typedef float32x4_t __m128; typedef int32x4_t __m128i;
typedef struct { float32x4_t l, h; } __m256;
typedef struct { int32x4_t l, h; } __m256i;
#define U8(x) vreinterpretq_u8_s32(x)
#define U16(x) vreinterpretq_u16_s32(x)
#define S16(x) vreinterpretq_s16_s32(x)
#define U32(x) vreinterpretq_u32_s32(x)
#define FU8(x) vreinterpretq_s32_u8(x)
#define FU16(x) vreinterpretq_s32_u16(x)
#define FS16(x) vreinterpretq_s32_s16(x)
#define FU32(x) vreinterpretq_s32_u32(x)
#define FI(x) vreinterpretq_s32_f32(x)
#define IF(x) vreinterpretq_f32_s32(x)
#define UF(x) vreinterpretq_f32_u32(x)
#define P2(l_, h_) (__m256){(l_), (h_)}
#define I2(l_, h_) (__m256i){(l_), (h_)}

/* 128 bits, float */
XI __m128 _mm_setzero_ps(void) { return vdupq_n_f32(0.0f); }
XI __m128 _mm_set1_ps(float a) { return vdupq_n_f32(a); }
XI __m128 _mm_setr_ps(float a, float b, float c, float d) { const float v[4] = {a, b, c, d}; return vld1q_f32(v); }
XI __m128 _mm_loadu_ps(const float *p) { return vld1q_f32(p); }
XI void _mm_storeu_ps(float *p, __m128 a) { vst1q_f32(p, a); }
XI __m128 _mm_add_ps(__m128 a, __m128 b) { return vaddq_f32(a, b); }
XI __m128 _mm_mul_ps(__m128 a, __m128 b) { return vmulq_f32(a, b); }
XI __m128 _mm_min_ps(__m128 a, __m128 b) { return vbslq_f32(vcltq_f32(a, b), a, b); }      /* a < b ? a : b, as MINPS */
XI __m128 _mm_max_ps(__m128 a, __m128 b) { return vbslq_f32(vcgtq_f32(a, b), a, b); }
XI __m128 _mm_min_ss(__m128 a, __m128 b) { return vsetq_lane_f32(vgetq_lane_f32(_mm_min_ps(a, b), 0), a, 0); }
XI __m128 _mm_max_ss(__m128 a, __m128 b) { return vsetq_lane_f32(vgetq_lane_f32(_mm_max_ps(a, b), 0), a, 0); }
XI __m128 _mm_hadd_ps(__m128 a, __m128 b) { return vpaddq_f32(a, b); }
XI __m128 _mm_movehl_ps(__m128 a, __m128 b) { return vcombine_f32(vget_high_f32(b), vget_high_f32(a)); }
XI float _mm_cvtss_f32(__m128 a) { return vgetq_lane_f32(a, 0); }
XI __m128 _mm_cmpgt_ps(__m128 a, __m128 b) { return UF(vcgtq_f32(a, b)); }
XI __m128 _mm_and_ps(__m128 a, __m128 b) { return IF(vandq_s32(FI(a), FI(b))); }
XI int _mm_movemask_ps(__m128 a) { static const uint32_t w[4] = {1, 2, 4, 8}; return (int)vaddvq_u32(vmulq_u32(vshrq_n_u32(vreinterpretq_u32_f32(a), 31), vld1q_u32(w))); }
#define _mm_shuffle_ps(a, b, k) __builtin_shufflevector((a), (b), (k) & 3, ((k) >> 2) & 3, 4 + (((k) >> 4) & 3), 4 + (((k) >> 6) & 3))
XI __m128i _mm_cvttps_epi32(__m128 a) { return vcvtq_s32_f32(a); }

/* 128 bits, integer */
XI __m128i _mm_loadu_si128(const __m128i *p) { return FU8(vld1q_u8((const uint8_t *)p)); }
XI __m128i _mm_loadl_epi64(const __m128i *p) { return FU8(vcombine_u8(vld1_u8((const uint8_t *)p), vdup_n_u8(0))); }
XI void _mm_storeu_si128(__m128i *p, __m128i a) { vst1q_u8((uint8_t *)p, U8(a)); }
XI __m128i _mm_set1_epi16(short a) { return FS16(vdupq_n_s16(a)); }
XI __m128i _mm_and_si128(__m128i a, __m128i b) { return vandq_s32(a, b); }
#define _mm_srli_epi16(a, n) FU16(vshrq_n_u16(U16(a), (n)))
#define _mm_srli_si128(a, n) FU8(vextq_u8(U8(a), vdupq_n_u8(0), (n)))
XI __m128i _mm_packs_epi32(__m128i a, __m128i b) { return FS16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b))); }
XI __m128i _mm_packus_epi32(__m128i a, __m128i b) { return FU16(vcombine_u16(vqmovun_s32(a), vqmovun_s32(b))); }
XI __m128i _mm_packs_epi16(__m128i a, __m128i b) { return vreinterpretq_s32_s8(vcombine_s8(vqmovn_s16(S16(a)), vqmovn_s16(S16(b)))); }
XI __m128i _mm_packus_epi16(__m128i a, __m128i b) { return FU8(vcombine_u8(vqmovun_s16(S16(a)), vqmovun_s16(S16(b)))); }
XI __m128i _mm_min_epu16(__m128i a, __m128i b) { return FU16(vminq_u16(U16(a), U16(b))); }
XI __m128i _mm_minpos_epu16(__m128i a) { return FU16(vsetq_lane_u16(vminvq_u16(U16(a)), vdupq_n_u16(0), 0)); }      /* the minimum only, not its place */
XI int _mm_cvtsi128_si32(__m128i a) { return vgetq_lane_s32(a, 0); }

/* 256 bits, float */
XI __m256 _mm256_setzero_ps(void) { return P2(vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)); }
XI __m256 _mm256_set1_ps(float a) { return P2(vdupq_n_f32(a), vdupq_n_f32(a)); }
XI __m256 _mm256_setr_ps(float a, float b, float c, float d, float e, float f, float g, float h) { return P2(_mm_setr_ps(a, b, c, d), _mm_setr_ps(e, f, g, h)); }
XI __m256 _mm256_set_ps(float h, float g, float f, float e, float d, float c, float b, float a) { return P2(_mm_setr_ps(a, b, c, d), _mm_setr_ps(e, f, g, h)); }
XI __m256 _mm256_loadu_ps(const float *p) { return P2(vld1q_f32(p), vld1q_f32(p + 4)); }
XI void _mm256_storeu_ps(float *p, __m256 a) { vst1q_f32(p, a.l); vst1q_f32(p + 4, a.h); }
XI __m256 _mm256_broadcast_ps(const __m128 *p) { return P2(*p, *p); }
XI __m256 _mm256_broadcastss_ps(__m128 a) { return P2(vdupq_laneq_f32(a, 0), vdupq_laneq_f32(a, 0)); }
XI __m128 _mm256_castps256_ps128(__m256 a) { return a.l; }
XI __m256 _mm256_castps128_ps256(__m128 a) { return P2(a, vdupq_n_f32(0.0f)); }
#define _mm256_extractf128_ps(a, k) ((k) ? (a).h : (a).l)
XI __m256 _mm256_add_ps(__m256 a, __m256 b) { return P2(vaddq_f32(a.l, b.l), vaddq_f32(a.h, b.h)); }
XI __m256 _mm256_sub_ps(__m256 a, __m256 b) { return P2(vsubq_f32(a.l, b.l), vsubq_f32(a.h, b.h)); }
XI __m256 _mm256_mul_ps(__m256 a, __m256 b) { return P2(vmulq_f32(a.l, b.l), vmulq_f32(a.h, b.h)); }
XI __m256 _mm256_div_ps(__m256 a, __m256 b) { return P2(vdivq_f32(a.l, b.l), vdivq_f32(a.h, b.h)); }
XI __m256 _mm256_sqrt_ps(__m256 a) { return P2(vsqrtq_f32(a.l), vsqrtq_f32(a.h)); }
XI __m256 _mm256_min_ps(__m256 a, __m256 b) { return P2(_mm_min_ps(a.l, b.l), _mm_min_ps(a.h, b.h)); }
XI __m256 _mm256_max_ps(__m256 a, __m256 b) { return P2(_mm_max_ps(a.l, b.l), _mm_max_ps(a.h, b.h)); }
XI __m256 _mm256_fmadd_ps(__m256 a, __m256 b, __m256 c) { return P2(vfmaq_f32(c.l, a.l, b.l), vfmaq_f32(c.h, a.h, b.h)); }                         /* a b + c */
XI __m256 _mm256_fmsub_ps(__m256 a, __m256 b, __m256 c) { return P2(vfmaq_f32(vnegq_f32(c.l), a.l, b.l), vfmaq_f32(vnegq_f32(c.h), a.h, b.h)); }   /* a b - c */
XI __m256 _mm256_fnmadd_ps(__m256 a, __m256 b, __m256 c) { return P2(vfmsq_f32(c.l, a.l, b.l), vfmsq_f32(c.h, a.h, b.h)); }                        /* c - a b */
XI __m256 _mm256_and_ps(__m256 a, __m256 b) { return P2(IF(vandq_s32(FI(a.l), FI(b.l))), IF(vandq_s32(FI(a.h), FI(b.h)))); }
XI __m256 _mm256_andnot_ps(__m256 a, __m256 b) { return P2(IF(vbicq_s32(FI(b.l), FI(a.l))), IF(vbicq_s32(FI(b.h), FI(a.h)))); }                    /* ~a & b */
XI __m256 _mm256_xor_ps(__m256 a, __m256 b) { return P2(IF(veorq_s32(FI(a.l), FI(b.l))), IF(veorq_s32(FI(a.h), FI(b.h)))); }
XI float32x4_t x8_bl(float32x4_t a, float32x4_t b, float32x4_t m) { return vbslq_f32(U32(vshrq_n_s32(FI(m), 31)), b, a); }
XI __m256 _mm256_blendv_ps(__m256 a, __m256 b, __m256 m) { return P2(x8_bl(a.l, b.l, m.l), x8_bl(a.h, b.h, m.h)); }                                /* the sign of m chooses b */
XI int _mm256_movemask_ps(__m256 a) { return _mm_movemask_ps(a.l) | (_mm_movemask_ps(a.h) << 4); }
enum { _CMP_EQ_OQ, _CMP_LT_OQ, _CMP_LE_OQ, _CMP_GT_OQ, _CMP_GE_OQ, _CMP_NLT_UQ, _CMP_NGE_UQ, _CMP_NEQ_UQ, _CMP_UNORD_Q };
XI uint32x4_t x8_cmp(float32x4_t a, float32x4_t b, int k) {
    switch (k) {
    case _CMP_EQ_OQ: return vceqq_f32(a, b);
    case _CMP_LT_OQ: return vcltq_f32(a, b);
    case _CMP_LE_OQ: return vcleq_f32(a, b);
    case _CMP_GT_OQ: return vcgtq_f32(a, b);
    case _CMP_GE_OQ: return vcgeq_f32(a, b);
    case _CMP_NLT_UQ: return vmvnq_u32(vcltq_f32(a, b));         /* true for a NaN, as "not less than" */
    case _CMP_NGE_UQ: return vmvnq_u32(vcgeq_f32(a, b));
    case _CMP_NEQ_UQ: return vmvnq_u32(vceqq_f32(a, b));
    default: return vmvnq_u32(vandq_u32(vceqq_f32(a, a), vceqq_f32(b, b)));
    }
}
XI __m256 _mm256_cmp_ps(__m256 a, __m256 b, int k) { return P2(UF(x8_cmp(a.l, b.l, k)), UF(x8_cmp(a.h, b.h, k))); }
#define _MM_FROUND_TO_NEAREST_INT 0
#define _MM_FROUND_NO_EXC 0
XI __m256 _mm256_round_ps(__m256 a, int k) { (void)k; return P2(vrndnq_f32(a.l), vrndnq_f32(a.h)); }                                               /* to nearest, ties to even */
#define _mm256_shuffle_ps(a, b, k) P2(_mm_shuffle_ps((a).l, (b).l, k), _mm_shuffle_ps((a).h, (b).h, k))
XI __m256 _mm256_unpacklo_ps(__m256 a, __m256 b) { return P2(vzip1q_f32(a.l, b.l), vzip1q_f32(a.h, b.h)); }
XI __m256 _mm256_unpackhi_ps(__m256 a, __m256 b) { return P2(vzip2q_f32(a.l, b.l), vzip2q_f32(a.h, b.h)); }
XI __m256i _mm256_castps_si256(__m256 a) { return I2(FI(a.l), FI(a.h)); }
XI __m256 _mm256_castsi256_ps(__m256i a) { return P2(IF(a.l), IF(a.h)); }
XI __m256 _mm256_cvtepi32_ps(__m256i a) { return P2(vcvtq_f32_s32(a.l), vcvtq_f32_s32(a.h)); }
XI __m256i _mm256_cvttps_epi32(__m256 a) { return I2(vcvtq_s32_f32(a.l), vcvtq_s32_f32(a.h)); }

/* 256 bits, integer */
XI __m256i _mm256_setzero_si256(void) { return I2(vdupq_n_s32(0), vdupq_n_s32(0)); }
XI __m256i _mm256_set1_epi32(int a) { return I2(vdupq_n_s32(a), vdupq_n_s32(a)); }
XI __m256i _mm256_set1_epi16(short a) { return I2(_mm_set1_epi16(a), _mm_set1_epi16(a)); }
XI __m256i _mm256_setr_epi32(int a, int b, int c, int d, int e, int f, int g, int h) { const int32_t v[8] = {a, b, c, d, e, f, g, h}; return I2(vld1q_s32(v), vld1q_s32(v + 4)); }
XI __m256i _mm256_loadu_si256(const __m256i *p) { return I2(FU8(vld1q_u8((const uint8_t *)p)), FU8(vld1q_u8((const uint8_t *)p + 16))); }
XI void _mm256_storeu_si256(__m256i *p, __m256i a) { vst1q_u8((uint8_t *)p, U8(a.l)); vst1q_u8((uint8_t *)p + 16, U8(a.h)); }
XI __m128i _mm256_castsi256_si128(__m256i a) { return a.l; }
#define _mm256_extracti128_si256(a, k) ((k) ? (a).h : (a).l)
XI __m256i _mm256_broadcastsi128_si256(__m128i a) { return I2(a, a); }
XI __m256i _mm256_add_epi32(__m256i a, __m256i b) { return I2(vaddq_s32(a.l, b.l), vaddq_s32(a.h, b.h)); }
XI __m256i _mm256_sub_epi32(__m256i a, __m256i b) { return I2(vsubq_s32(a.l, b.l), vsubq_s32(a.h, b.h)); }
XI __m256i _mm256_min_epi32(__m256i a, __m256i b) { return I2(vminq_s32(a.l, b.l), vminq_s32(a.h, b.h)); }
XI __m256i _mm256_max_epi32(__m256i a, __m256i b) { return I2(vmaxq_s32(a.l, b.l), vmaxq_s32(a.h, b.h)); }
XI __m256i _mm256_and_si256(__m256i a, __m256i b) { return I2(vandq_s32(a.l, b.l), vandq_s32(a.h, b.h)); }
XI __m256i _mm256_andnot_si256(__m256i a, __m256i b) { return I2(vbicq_s32(b.l, a.l), vbicq_s32(b.h, a.h)); }
XI __m256i _mm256_or_si256(__m256i a, __m256i b) { return I2(vorrq_s32(a.l, b.l), vorrq_s32(a.h, b.h)); }
XI __m256i _mm256_cmpeq_epi32(__m256i a, __m256i b) { return I2(FU32(vceqq_s32(a.l, b.l)), FU32(vceqq_s32(a.h, b.h))); }
XI __m256i _mm256_cmpgt_epi32(__m256i a, __m256i b) { return I2(FU32(vcgtq_s32(a.l, b.l)), FU32(vcgtq_s32(a.h, b.h))); }
XI __m256i _mm256_cmpeq_epi16(__m256i a, __m256i b) { return I2(FU16(vceqq_s16(S16(a.l), S16(b.l))), FU16(vceqq_s16(S16(a.h), S16(b.h)))); }
XI __m256i _mm256_slli_epi32(__m256i a, int n) { int32x4_t s = vdupq_n_s32(n); return I2(vshlq_s32(a.l, s), vshlq_s32(a.h, s)); }
#define _mm256_srli_epi32(a, n) x8_srl((a), (n))
XI __m256i x8_srl(__m256i a, int n) { int32x4_t s = vdupq_n_s32(-n); return I2(FU32(vshlq_u32(U32(a.l), s)), FU32(vshlq_u32(U32(a.h), s))); }
XI __m256i _mm256_adds_epu16(__m256i a, __m256i b) { return I2(FU16(vqaddq_u16(U16(a.l), U16(b.l))), FU16(vqaddq_u16(U16(a.h), U16(b.h)))); }
XI __m256i _mm256_min_epu16(__m256i a, __m256i b) { return I2(_mm_min_epu16(a.l, b.l), _mm_min_epu16(a.h, b.h)); }
XI __m256i _mm256_unpacklo_epi8(__m256i a, __m256i b) { return I2(FU8(vzip1q_u8(U8(a.l), U8(b.l))), FU8(vzip1q_u8(U8(a.h), U8(b.h)))); }
XI __m256i _mm256_unpackhi_epi8(__m256i a, __m256i b) { return I2(FU8(vzip2q_u8(U8(a.l), U8(b.l))), FU8(vzip2q_u8(U8(a.h), U8(b.h)))); }
XI __m256i _mm256_packs_epi32(__m256i a, __m256i b) { return I2(_mm_packs_epi32(a.l, b.l), _mm_packs_epi32(a.h, b.h)); }
XI __m256i _mm256_packs_epi16(__m256i a, __m256i b) { return I2(_mm_packs_epi16(a.l, b.l), _mm_packs_epi16(a.h, b.h)); }
XI __m256i _mm256_packus_epi16(__m256i a, __m256i b) { return I2(_mm_packus_epi16(a.l, b.l), _mm_packus_epi16(a.h, b.h)); }
XI int32x4_t x8_tbl(int32x4_t t, int32x4_t i) { return FU8(vqtbl1q_u8(U8(t), vandq_u8(U8(i), vdupq_n_u8(0x8f)))); }
XI __m256i _mm256_shuffle_epi8(__m256i t, __m256i i) { return I2(x8_tbl(t.l, i.l), x8_tbl(t.h, i.h)); }
XI __m256i _mm256_blendv_epi8(__m256i a, __m256i b, __m256i m) {
    return I2(FU8(vbslq_u8(vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_s32(m.l), 7)), U8(b.l), U8(a.l))), FU8(vbslq_u8(vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_s32(m.h), 7)), U8(b.h), U8(a.h))));
}
XI int x8_mm8(int32x4_t a) {
    static const uint8_t w[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    uint8x16_t v = vandq_u8(vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_s32(a), 7)), vld1q_u8(w)); return vaddv_u8(vget_low_u8(v)) | (vaddv_u8(vget_high_u8(v)) << 8);
}
XI int _mm256_movemask_epi8(__m256i a) { return (int)((unsigned)x8_mm8(a.l) | ((unsigned)x8_mm8(a.h) << 16)); }
XI __m256i _mm256_cvtepi8_epi32(__m128i a) { int16x8_t v = vmovl_s8(vget_low_s8(vreinterpretq_s8_s32(a))); return I2(vmovl_s16(vget_low_s16(v)), vmovl_s16(vget_high_s16(v))); }
XI __m256i _mm256_cvtepu8_epi32(__m128i a) { uint16x8_t v = vmovl_u8(vget_low_u8(U8(a))); return I2(FU32(vmovl_u16(vget_low_u16(v))), FU32(vmovl_u16(vget_high_u16(v)))); }
XI uint8x16_t x8_pi(int32x4_t i) { return U8(vaddq_s32(vmulq_s32(vandq_s32(i, vdupq_n_s32(7)), vdupq_n_s32(0x04040404)), vdupq_n_s32(0x03020100))); }      /* element -> its four bytes */
XI __m256i _mm256_permutevar8x32_epi32(__m256i t, __m256i i) { uint8x16x2_t v = {{U8(t.l), U8(t.h)}}; return I2(FU8(vqtbl2q_u8(v, x8_pi(i.l))), FU8(vqtbl2q_u8(v, x8_pi(i.h)))); }
XI __m256 _mm256_permutevar8x32_ps(__m256 t, __m256i i) { return _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(_mm256_castps_si256(t), i)); }
#undef IF
#undef UF
#undef FI
#endif
