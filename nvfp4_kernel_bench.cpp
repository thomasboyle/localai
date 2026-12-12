// Standalone A/B for the AVX2 NVFP4 x Q8_0 microkernel. Not part of the build.
#include <cmath>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

typedef uint16_t ggml_half;

#define QK8_0 32
struct block_q8_0 {
    ggml_half d;
    int8_t qs[QK8_0];
};

#define QK_NVFP4 64
struct block_nvfp4 {
    uint8_t d[4];
    uint8_t qs[32];
};

static const int8_t kvalues_fp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};
// kvalues_fp4 + 12, so maddubs(u, a) - 12*a == v*a
static const int8_t kvalues_fp4_u12[16] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

// Identity stand-in for the UE4M3 table: the bench compares kernels, not the table.
static float ue4m3[256];

static inline float fp16_to_f32(ggml_half h) {
    __m128i x = _mm_cvtsi32_si128(h);
    __m128 y = _mm_cvtph_ps(x);
    return _mm_cvtss_f32(y);
}

static inline ggml_half f32_to_fp16(float f) {
    __m128 y = _mm_set_ss(f);
    __m128i x = _mm_cvtps_ph(y, 0);
    return (ggml_half) _mm_cvtsi128_si32(x);
}

static inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline __m256i mul_add_epi8(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}

static inline __m256i bias_corr(const __m256i y) {
    const __m256i pair = _mm256_maddubs_epi16(_mm256_set1_epi8(1), y);
    return _mm256_add_epi16(_mm256_slli_epi16(pair, 3), _mm256_slli_epi16(pair, 2));
}

static inline __m256 scales_02(float d0, float d2) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(d0)), _mm_set1_ps(d2), 1);
}

static float dot_scalar(int nb, const block_nvfp4 * x, const block_q8_0 * y) {
    float sumf = 0.f;
    for (int ib = 0; ib < nb; ++ib) {
        for (int s = 0; s < 4; ++s) {
            const float d = ue4m3[x[ib].d[s]];
            const int q8b = s / 2;
            const int q8o = (s % 2) * 16;
            const float dy = fp16_to_f32(y[2 * ib + q8b].d);
            int sumi = 0;
            for (int j = 0; j < 8; ++j) {
                const uint8_t qv = x[ib].qs[s * 8 + j];
                sumi += y[2 * ib + q8b].qs[q8o + j] * kvalues_fp4[qv & 0xf];
                sumi += y[2 * ib + q8b].qs[q8o + j + 8] * kvalues_fp4[qv >> 4];
            }
            sumf += dy * d * (float) sumi;
        }
    }
    return sumf;
}

// Current production GEMV body, one row.
static float dot_old(int nb, const block_nvfp4 * x, const block_q8_0 * y) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m256i bits = _mm256_loadu_si256((const __m256i *) x[ib].qs);
        const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
        const __m256i hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
        const __m256i q02 = _mm256_unpacklo_epi64(lo, hi);
        const __m256i q13 = _mm256_unpackhi_epi64(lo, hi);
        const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[2 * ib].qs);
        const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[2 * ib + 1].qs);
        const __m256i y02 = _mm256_permute2x128_si256(y0, y1, 0x20);
        const __m256i y13 = _mm256_permute2x128_si256(y0, y1, 0x31);
        const __m256i p02 = _mm256_madd_epi16(mul_add_epi8(q02, y02), one);
        const __m256i p13 = _mm256_madd_epi16(mul_add_epi8(q13, y13), one);
        const __m256 yd = scales_02(fp16_to_f32(y[2 * ib].d), fp16_to_f32(y[2 * ib + 1].d));
        const __m256 xd02 = scales_02(ue4m3[x[ib].d[0]], ue4m3[x[ib].d[2]]);
        const __m256 xd13 = scales_02(ue4m3[x[ib].d[1]], ue4m3[x[ib].d[3]]);
        const __m256 t = _mm256_fmadd_ps(xd02, _mm256_cvtepi32_ps(p02), _mm256_mul_ps(xd13, _mm256_cvtepi32_ps(p13)));
        acc = _mm256_fmadd_ps(yd, t, acc);
    }
    return hsum8(acc);
}

static float dot_new(int nb, const block_nvfp4 * x, const block_q8_0 * y) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4_u12));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m256i bits = _mm256_loadu_si256((const __m256i *) x[ib].qs);
        const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
        const __m256i hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
        const __m256i u02 = _mm256_unpacklo_epi64(lo, hi);
        const __m256i u13 = _mm256_unpackhi_epi64(lo, hi);
        const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[2 * ib].qs);
        const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[2 * ib + 1].qs);
        const __m256i y02 = _mm256_permute2x128_si256(y0, y1, 0x20);
        const __m256i y13 = _mm256_permute2x128_si256(y0, y1, 0x31);
        const __m256i p02 = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(u02, y02), bias_corr(y02)), one);
        const __m256i p13 = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(u13, y13), bias_corr(y13)), one);
        const __m256 yd = scales_02(fp16_to_f32(y[2 * ib].d), fp16_to_f32(y[2 * ib + 1].d));
        const __m256 xd02 = scales_02(ue4m3[x[ib].d[0]], ue4m3[x[ib].d[2]]);
        const __m256 xd13 = scales_02(ue4m3[x[ib].d[1]], ue4m3[x[ib].d[3]]);
        const __m256 t = _mm256_fmadd_ps(xd02, _mm256_cvtepi32_ps(p02), _mm256_mul_ps(xd13, _mm256_cvtepi32_ps(p13)));
        acc = _mm256_fmadd_ps(yd, t, acc);
    }
    return hsum8(acc);
}

// 4-row GEMV, old vs new. Returns seconds.
static void gemv4_old(int nb, int nrows, float * dst, const block_nvfp4 * x, const block_q8_0 * y) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi16(1);
    int r = 0;
    for (; r + 4 <= nrows; r += 4) {
        const block_nvfp4 * xr[4] = { x + (r + 0) * nb, x + (r + 1) * nb, x + (r + 2) * nb, x + (r + 3) * nb };
        __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
        for (int ib = 0; ib < nb; ++ib) {
            const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[2 * ib].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[2 * ib + 1].qs);
            const __m256i y02 = _mm256_permute2x128_si256(y0, y1, 0x20);
            const __m256i y13 = _mm256_permute2x128_si256(y0, y1, 0x31);
            const __m256 yd = scales_02(fp16_to_f32(y[2 * ib].d), fp16_to_f32(y[2 * ib + 1].d));
            for (int k = 0; k < 4; ++k) {
                const __m256i bits = _mm256_loadu_si256((const __m256i *) xr[k][ib].qs);
                const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
                const __m256i hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                const __m256i q02 = _mm256_unpacklo_epi64(lo, hi);
                const __m256i q13 = _mm256_unpackhi_epi64(lo, hi);
                const __m256i p02 = _mm256_madd_epi16(mul_add_epi8(q02, y02), one);
                const __m256i p13 = _mm256_madd_epi16(mul_add_epi8(q13, y13), one);
                const __m256 xd02 = scales_02(ue4m3[xr[k][ib].d[0]], ue4m3[xr[k][ib].d[2]]);
                const __m256 xd13 = scales_02(ue4m3[xr[k][ib].d[1]], ue4m3[xr[k][ib].d[3]]);
                const __m256 t = _mm256_fmadd_ps(xd02, _mm256_cvtepi32_ps(p02), _mm256_mul_ps(xd13, _mm256_cvtepi32_ps(p13)));
                acc[k] = _mm256_fmadd_ps(yd, t, acc[k]);
            }
        }
        for (int k = 0; k < 4; ++k) dst[r + k] = hsum8(acc[k]);
    }
}

static void gemv4_new(int nb, int nrows, float * dst, const block_nvfp4 * x, const block_q8_0 * y) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4_u12));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi16(1);
    int r = 0;
    for (; r + 4 <= nrows; r += 4) {
        const block_nvfp4 * xr[4] = { x + (r + 0) * nb, x + (r + 1) * nb, x + (r + 2) * nb, x + (r + 3) * nb };
        __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
        for (int ib = 0; ib < nb; ++ib) {
            const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[2 * ib].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[2 * ib + 1].qs);
            const __m256i y02 = _mm256_permute2x128_si256(y0, y1, 0x20);
            const __m256i y13 = _mm256_permute2x128_si256(y0, y1, 0x31);
            const __m256i c02 = bias_corr(y02);
            const __m256i c13 = bias_corr(y13);
            const __m256 yd = scales_02(fp16_to_f32(y[2 * ib].d), fp16_to_f32(y[2 * ib + 1].d));
            for (int k = 0; k < 4; ++k) {
                const __m256i bits = _mm256_loadu_si256((const __m256i *) xr[k][ib].qs);
                const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
                const __m256i hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                const __m256i u02 = _mm256_unpacklo_epi64(lo, hi);
                const __m256i u13 = _mm256_unpackhi_epi64(lo, hi);
                const __m256i p02 = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(u02, y02), c02), one);
                const __m256i p13 = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(u13, y13), c13), one);
                const __m256 xd02 = scales_02(ue4m3[xr[k][ib].d[0]], ue4m3[xr[k][ib].d[2]]);
                const __m256 xd13 = scales_02(ue4m3[xr[k][ib].d[1]], ue4m3[xr[k][ib].d[3]]);
                const __m256 t = _mm256_fmadd_ps(xd02, _mm256_cvtepi32_ps(p02), _mm256_mul_ps(xd13, _mm256_cvtepi32_ps(p13)));
                acc[k] = _mm256_fmadd_ps(yd, t, acc[k]);
            }
        }
        for (int k = 0; k < 4; ++k) dst[r + k] = hsum8(acc[k]);
    }
}

enum { KTILE = 16 };

static void gemm8_old(int nb, int nrows, int /*ncols*/, float * dst, const block_nvfp4 * x, const block_q8_0 * const * ycols) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi16(1);
    __m256i y02b[KTILE * 8], y13b[KTILE * 8];
    __m256 ydb[KTILE * 8];
    for (int ib0 = 0; ib0 < nb; ib0 += KTILE) {
        const int kb = ib0 + KTILE <= nb ? KTILE : nb - ib0;
        for (int ib = 0; ib < kb; ++ib) {
            for (int c = 0; c < 8; ++c) {
                const block_q8_0 * y = ycols[c] + 2 * (ib0 + ib);
                const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[0].qs);
                const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[1].qs);
                y02b[ib * 8 + c] = _mm256_permute2x128_si256(y0, y1, 0x20);
                y13b[ib * 8 + c] = _mm256_permute2x128_si256(y0, y1, 0x31);
                ydb[ib * 8 + c] = scales_02(fp16_to_f32(y[0].d), fp16_to_f32(y[1].d));
            }
        }
        for (int r = 0; r < nrows; ++r) {
            const block_nvfp4 * xr = x + (size_t) r * nb + ib0;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps(), a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
            for (int ib = 0; ib < kb; ++ib) {
                const __m256i bits = _mm256_loadu_si256((const __m256i *) xr[ib].qs);
                const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
                const __m256i hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                const __m256i q02 = _mm256_unpacklo_epi64(lo, hi);
                const __m256i q13 = _mm256_unpackhi_epi64(lo, hi);
                const __m256i ax02 = _mm256_abs_epi8(q02);
                const __m256i ax13 = _mm256_abs_epi8(q13);
                const __m256 xd02 = scales_02(ue4m3[xr[ib].d[0]], ue4m3[xr[ib].d[2]]);
                const __m256 xd13 = scales_02(ue4m3[xr[ib].d[1]], ue4m3[xr[ib].d[3]]);
#define OLD_C(c, acc) do { \
                const __m256i p02 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax02, _mm256_sign_epi8(y02b[ib * 8 + (c)], q02)), one); \
                const __m256i p13 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax13, _mm256_sign_epi8(y13b[ib * 8 + (c)], q13)), one); \
                const __m256 s = _mm256_fmadd_ps(xd13, _mm256_cvtepi32_ps(p13), _mm256_mul_ps(xd02, _mm256_cvtepi32_ps(p02))); \
                (acc) = _mm256_fmadd_ps(ydb[ib * 8 + (c)], s, (acc)); \
            } while (0)
                OLD_C(0, a0); OLD_C(1, a1); OLD_C(2, a2); OLD_C(3, a3);
                OLD_C(4, a4); OLD_C(5, a5); OLD_C(6, a6); OLD_C(7, a7);
#undef OLD_C
            }
            dst[0 * nrows + r] = (ib0 == 0 ? 0.f : dst[0 * nrows + r]) + hsum8(a0);
            dst[1 * nrows + r] = (ib0 == 0 ? 0.f : dst[1 * nrows + r]) + hsum8(a1);
            dst[2 * nrows + r] = (ib0 == 0 ? 0.f : dst[2 * nrows + r]) + hsum8(a2);
            dst[3 * nrows + r] = (ib0 == 0 ? 0.f : dst[3 * nrows + r]) + hsum8(a3);
            dst[4 * nrows + r] = (ib0 == 0 ? 0.f : dst[4 * nrows + r]) + hsum8(a4);
            dst[5 * nrows + r] = (ib0 == 0 ? 0.f : dst[5 * nrows + r]) + hsum8(a5);
            dst[6 * nrows + r] = (ib0 == 0 ? 0.f : dst[6 * nrows + r]) + hsum8(a6);
            dst[7 * nrows + r] = (ib0 == 0 ? 0.f : dst[7 * nrows + r]) + hsum8(a7);
        }
    }
}

static void gemm8_new(int nb, int nrows, float * dst, const block_nvfp4 * x, const block_q8_0 * const * ycols) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4_u12));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi16(1);
    __m256i y02b[KTILE * 8], y13b[KTILE * 8], c02b[KTILE * 8], c13b[KTILE * 8];
    __m256 ydb[KTILE * 8];
    for (int ib0 = 0; ib0 < nb; ib0 += KTILE) {
        const int kb = ib0 + KTILE <= nb ? KTILE : nb - ib0;
        for (int ib = 0; ib < kb; ++ib) {
            for (int c = 0; c < 8; ++c) {
                const block_q8_0 * y = ycols[c] + 2 * (ib0 + ib);
                const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[0].qs);
                const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[1].qs);
                const __m256i y02 = _mm256_permute2x128_si256(y0, y1, 0x20);
                const __m256i y13 = _mm256_permute2x128_si256(y0, y1, 0x31);
                y02b[ib * 8 + c] = y02;
                y13b[ib * 8 + c] = y13;
                c02b[ib * 8 + c] = bias_corr(y02);
                c13b[ib * 8 + c] = bias_corr(y13);
                ydb[ib * 8 + c] = scales_02(fp16_to_f32(y[0].d), fp16_to_f32(y[1].d));
            }
        }
        for (int r = 0; r < nrows; ++r) {
            const block_nvfp4 * xr = x + (size_t) r * nb + ib0;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps(), a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
            for (int ib = 0; ib < kb; ++ib) {
                const __m256i bits = _mm256_loadu_si256((const __m256i *) xr[ib].qs);
                const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
                const __m256i hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                const __m256i u02 = _mm256_unpacklo_epi64(lo, hi);
                const __m256i u13 = _mm256_unpackhi_epi64(lo, hi);
                const __m256 xd02 = scales_02(ue4m3[xr[ib].d[0]], ue4m3[xr[ib].d[2]]);
                const __m256 xd13 = scales_02(ue4m3[xr[ib].d[1]], ue4m3[xr[ib].d[3]]);
#define NEW_C(c, acc) do { \
                const __m256i p02 = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(u02, y02b[ib * 8 + (c)]), c02b[ib * 8 + (c)]), one); \
                const __m256i p13 = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(u13, y13b[ib * 8 + (c)]), c13b[ib * 8 + (c)]), one); \
                const __m256 s = _mm256_fmadd_ps(xd13, _mm256_cvtepi32_ps(p13), _mm256_mul_ps(xd02, _mm256_cvtepi32_ps(p02))); \
                (acc) = _mm256_fmadd_ps(ydb[ib * 8 + (c)], s, (acc)); \
            } while (0)
                NEW_C(0, a0); NEW_C(1, a1); NEW_C(2, a2); NEW_C(3, a3);
                NEW_C(4, a4); NEW_C(5, a5); NEW_C(6, a6); NEW_C(7, a7);
#undef NEW_C
            }
            dst[0 * nrows + r] = (ib0 == 0 ? 0.f : dst[0 * nrows + r]) + hsum8(a0);
            dst[1 * nrows + r] = (ib0 == 0 ? 0.f : dst[1 * nrows + r]) + hsum8(a1);
            dst[2 * nrows + r] = (ib0 == 0 ? 0.f : dst[2 * nrows + r]) + hsum8(a2);
            dst[3 * nrows + r] = (ib0 == 0 ? 0.f : dst[3 * nrows + r]) + hsum8(a3);
            dst[4 * nrows + r] = (ib0 == 0 ? 0.f : dst[4 * nrows + r]) + hsum8(a4);
            dst[5 * nrows + r] = (ib0 == 0 ? 0.f : dst[5 * nrows + r]) + hsum8(a5);
            dst[6 * nrows + r] = (ib0 == 0 ? 0.f : dst[6 * nrows + r]) + hsum8(a6);
            dst[7 * nrows + r] = (ib0 == 0 ? 0.f : dst[7 * nrows + r]) + hsum8(a7);
        }
    }
}

static inline int hsum4(__m128i v) {
    __m128i s = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

// One cvt per column: integer-reduce each sub-block, then a scalar FMA.
static void gemm8_i32(int nb, int nrows, float * dst, const block_nvfp4 * x, const block_q8_0 * const * ycols) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4_u12));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi16(1);
    __m256i y02b[KTILE * 8], y13b[KTILE * 8], c02b[KTILE * 8], c13b[KTILE * 8];
    float dy0b[KTILE * 8], dy1b[KTILE * 8];
    for (int ib0 = 0; ib0 < nb; ib0 += KTILE) {
        const int kb = ib0 + KTILE <= nb ? KTILE : nb - ib0;
        for (int ib = 0; ib < kb; ++ib) {
            for (int c = 0; c < 8; ++c) {
                const block_q8_0 * y = ycols[c] + 2 * (ib0 + ib);
                const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[0].qs);
                const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[1].qs);
                const __m256i y02 = _mm256_permute2x128_si256(y0, y1, 0x20);
                const __m256i y13 = _mm256_permute2x128_si256(y0, y1, 0x31);
                y02b[ib * 8 + c] = y02;
                y13b[ib * 8 + c] = y13;
                c02b[ib * 8 + c] = bias_corr(y02);
                c13b[ib * 8 + c] = bias_corr(y13);
                dy0b[ib * 8 + c] = fp16_to_f32(y[0].d);
                dy1b[ib * 8 + c] = fp16_to_f32(y[1].d);
            }
        }
        for (int r = 0; r < nrows; ++r) {
            const block_nvfp4 * xr = x + (size_t) r * nb + ib0;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
            for (int ib = 0; ib < kb; ++ib) {
                const __m256i bits = _mm256_loadu_si256((const __m256i *) xr[ib].qs);
                const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
                const __m256i hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                const __m256i u02 = _mm256_unpacklo_epi64(lo, hi);
                const __m256i u13 = _mm256_unpackhi_epi64(lo, hi);
                const float d0 = ue4m3[xr[ib].d[0]];
                const float d1 = ue4m3[xr[ib].d[1]];
                const float d2 = ue4m3[xr[ib].d[2]];
                const float d3 = ue4m3[xr[ib].d[3]];
#define I32_C(c, acc) do { \
                const __m256i p02 = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(u02, y02b[ib * 8 + (c)]), c02b[ib * 8 + (c)]), one); \
                const __m256i p13 = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(u13, y13b[ib * 8 + (c)]), c13b[ib * 8 + (c)]), one); \
                const float s0 = (float) hsum4(_mm256_castsi256_si128(p02)); \
                const float s2 = (float) hsum4(_mm256_extracti128_si256(p02, 1)); \
                const float s1 = (float) hsum4(_mm256_castsi256_si128(p13)); \
                const float s3 = (float) hsum4(_mm256_extracti128_si256(p13, 1)); \
                (acc) += dy0b[ib * 8 + (c)] * (d0 * s0 + d1 * s1) + dy1b[ib * 8 + (c)] * (d2 * s2 + d3 * s3); \
            } while (0)
                I32_C(0, a0); I32_C(1, a1); I32_C(2, a2); I32_C(3, a3);
                I32_C(4, a4); I32_C(5, a5); I32_C(6, a6); I32_C(7, a7);
#undef I32_C
            }
            if (ib0 == 0) {
                dst[0 * nrows + r] = a0; dst[1 * nrows + r] = a1; dst[2 * nrows + r] = a2; dst[3 * nrows + r] = a3;
                dst[4 * nrows + r] = a4; dst[5 * nrows + r] = a5; dst[6 * nrows + r] = a6; dst[7 * nrows + r] = a7;
            } else {
                dst[0 * nrows + r] += a0; dst[1 * nrows + r] += a1; dst[2 * nrows + r] += a2; dst[3 * nrows + r] += a3;
                dst[4 * nrows + r] += a4; dst[5 * nrows + r] += a5; dst[6 * nrows + r] += a6; dst[7 * nrows + r] += a7;
            }
        }
    }
}

// ===== v2 kernels (2026-12-04) =====
// Idea: fold the two sub-block halves with one hadd_epi16 so every column/row needs
// 1 madd + 1 cvt + 1 mul + 1 fma instead of 2 madd + 2 cvt + 1 mul + 2 fma.
// Lane layout after hadd16+madd: [s0 s0 s1 s1 | s2 s2 s3 s3], matching xd_0011 * scales_02(yd0, yd1).
// Bias trick (u = v + 12) keeps the per-column sign_epi8 off ports 0/1; the correction is
// hadd'ed once per tile so it is a single vpsubw per column.
// i16 range: maddubs pair |u*y| <= 2*24*128 = 6144, hadd of two pairs <= 12288 < 32767.

// [d0 d0 d1 d1 | d2 d2 d3 d3] with load-port broadcasts + blends (no port-5 shuffles).
static inline __m256 xd_0011(const uint8_t * d) {
    const __m256 b0 = _mm256_broadcast_ss(&ue4m3[d[0]]);
    const __m256 b1 = _mm256_broadcast_ss(&ue4m3[d[1]]);
    const __m256 b2 = _mm256_broadcast_ss(&ue4m3[d[2]]);
    const __m256 b3 = _mm256_broadcast_ss(&ue4m3[d[3]]);
    return _mm256_blend_ps(_mm256_blend_ps(b0, b1, 0x0C), _mm256_blend_ps(b2, b3, 0xC0), 0xF0);
}

static inline __m256i bias_corr_h(const __m256i y02, const __m256i y13) {
    return _mm256_hadd_epi16(bias_corr(y02), bias_corr(y13));
}

static float dot_v2(int nb, const block_nvfp4 * x, const block_q8_0 * y) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4_u12));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m256i bits = _mm256_loadu_si256((const __m256i *) x[ib].qs);
        const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
        const __m256i hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
        const __m256i u02 = _mm256_unpacklo_epi64(lo, hi);
        const __m256i u13 = _mm256_unpackhi_epi64(lo, hi);
        const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[2 * ib].qs);
        const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[2 * ib + 1].qs);
        const __m256i y02 = _mm256_permute2x128_si256(y0, y1, 0x20);
        const __m256i y13 = _mm256_permute2x128_si256(y0, y1, 0x31);
        const __m256i h = _mm256_sub_epi16(_mm256_hadd_epi16(_mm256_maddubs_epi16(u02, y02), _mm256_maddubs_epi16(u13, y13)),
                                           bias_corr_h(y02, y13));
        const __m256 sc = _mm256_mul_ps(xd_0011(x[ib].d), scales_02(fp16_to_f32(y[2 * ib].d), fp16_to_f32(y[2 * ib + 1].d)));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(h, one)), sc, acc);
    }
    return hsum8(acc);
}

static void gemv4_v2(int nb, int nrows, float * dst, const block_nvfp4 * x, const block_q8_0 * y) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4_u12));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi16(1);
    int r = 0;
    for (; r + 4 <= nrows; r += 4) {
        const block_nvfp4 * xr[4] = { x + (r + 0) * nb, x + (r + 1) * nb, x + (r + 2) * nb, x + (r + 3) * nb };
        __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
        for (int ib = 0; ib < nb; ++ib) {
            const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[2 * ib].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[2 * ib + 1].qs);
            const __m256i y02 = _mm256_permute2x128_si256(y0, y1, 0x20);
            const __m256i y13 = _mm256_permute2x128_si256(y0, y1, 0x31);
            const __m256i hc = bias_corr_h(y02, y13);
            const __m256 yd = scales_02(fp16_to_f32(y[2 * ib].d), fp16_to_f32(y[2 * ib + 1].d));
            for (int k = 0; k < 4; ++k) {
                const __m256i bits = _mm256_loadu_si256((const __m256i *) xr[k][ib].qs);
                const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
                const __m256i hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                const __m256i u02 = _mm256_unpacklo_epi64(lo, hi);
                const __m256i u13 = _mm256_unpackhi_epi64(lo, hi);
                const __m256i h = _mm256_sub_epi16(_mm256_hadd_epi16(_mm256_maddubs_epi16(u02, y02), _mm256_maddubs_epi16(u13, y13)), hc);
                const __m256 sc = _mm256_mul_ps(xd_0011(xr[k][ib].d), yd);
                acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(h, one)), sc, acc[k]);
            }
        }
        for (int k = 0; k < 4; ++k) dst[r + k] = hsum8(acc[k]);
    }
}

static void gemm8_v2(int nb, int nrows, float * dst, const block_nvfp4 * x, const block_q8_0 * const * ycols) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4_u12));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi16(1);
    alignas(32) __m256i y02b[KTILE * 8], y13b[KTILE * 8], hcb[KTILE * 8];
    alignas(32) __m256 ydb[KTILE * 8];
    for (int ib0 = 0; ib0 < nb; ib0 += KTILE) {
        const int kb = ib0 + KTILE <= nb ? KTILE : nb - ib0;
        for (int ib = 0; ib < kb; ++ib) {
            for (int c = 0; c < 8; ++c) {
                const block_q8_0 * y = ycols[c] + 2 * (ib0 + ib);
                const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[0].qs);
                const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[1].qs);
                const __m256i y02 = _mm256_permute2x128_si256(y0, y1, 0x20);
                const __m256i y13 = _mm256_permute2x128_si256(y0, y1, 0x31);
                y02b[ib * 8 + c] = y02;
                y13b[ib * 8 + c] = y13;
                hcb[ib * 8 + c] = bias_corr_h(y02, y13);
                ydb[ib * 8 + c] = scales_02(fp16_to_f32(y[0].d), fp16_to_f32(y[1].d));
            }
        }
        for (int r = 0; r < nrows; ++r) {
            const block_nvfp4 * xr = x + (size_t) r * nb + ib0;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps(), a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
            for (int ib = 0; ib < kb; ++ib) {
                const __m256i bits = _mm256_loadu_si256((const __m256i *) xr[ib].qs);
                const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
                const __m256i hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                const __m256i u02 = _mm256_unpacklo_epi64(lo, hi);
                const __m256i u13 = _mm256_unpackhi_epi64(lo, hi);
                const __m256 xd = xd_0011(xr[ib].d);
                const __m256i * yp02 = y02b + ib * 8;
                const __m256i * yp13 = y13b + ib * 8;
                const __m256i * hcp = hcb + ib * 8;
                const __m256 * ydp = ydb + ib * 8;
#define V2_C(c, acc) do { \
                const __m256i h = _mm256_sub_epi16(_mm256_hadd_epi16(_mm256_maddubs_epi16(u02, yp02[c]), _mm256_maddubs_epi16(u13, yp13[c])), hcp[c]); \
                (acc) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(h, one)), _mm256_mul_ps(xd, ydp[c]), (acc)); \
            } while (0)
                V2_C(0, a0); V2_C(1, a1); V2_C(2, a2); V2_C(3, a3);
                V2_C(4, a4); V2_C(5, a5); V2_C(6, a6); V2_C(7, a7);
#undef V2_C
            }
            dst[0 * nrows + r] = (ib0 == 0 ? 0.f : dst[0 * nrows + r]) + hsum8(a0);
            dst[1 * nrows + r] = (ib0 == 0 ? 0.f : dst[1 * nrows + r]) + hsum8(a1);
            dst[2 * nrows + r] = (ib0 == 0 ? 0.f : dst[2 * nrows + r]) + hsum8(a2);
            dst[3 * nrows + r] = (ib0 == 0 ? 0.f : dst[3 * nrows + r]) + hsum8(a3);
            dst[4 * nrows + r] = (ib0 == 0 ? 0.f : dst[4 * nrows + r]) + hsum8(a4);
            dst[5 * nrows + r] = (ib0 == 0 ? 0.f : dst[5 * nrows + r]) + hsum8(a5);
            dst[6 * nrows + r] = (ib0 == 0 ? 0.f : dst[6 * nrows + r]) + hsum8(a6);
            dst[7 * nrows + r] = (ib0 == 0 ? 0.f : dst[7 * nrows + r]) + hsum8(a7);
        }
    }
}


// ===== v3 kernels: no hadd, no x-side unpack =====
// NVFP4 qs byte s*8+j holds element j (low nibble) and j+8 (high nibble) of sub-block s.
// So lo-nibble bytes are [s0 e0-7 | s1 e0-7 | s2 e0-7 | s3 e0-7] and hi-nibble bytes the same for e8-15.
// Permute y ONCE (per tile / per block shared by rows) into the matching ylo/yhi order; then
// maddubs(lo,ylo) + maddubs(hi,yhi) is a plain vpaddw (port 0/1/5) and madd(one) yields
// [s0 s0 s1 s1 | s2 s2 s3 s3] directly. Per column: 2 maddubs + add + sub + madd + cvt + mul + fma.
static inline void y_lohi(const block_q8_0 * y, __m256i & ylo, __m256i & yhi) {
    const __m256i y0 = _mm256_loadu_si256((const __m256i *) y[0].qs);
    const __m256i y1 = _mm256_loadu_si256((const __m256i *) y[1].qs);
    const __m256i a = _mm256_permute2x128_si256(y0, y1, 0x20); // y0[0..15]  | y1[0..15]
    const __m256i b = _mm256_permute2x128_si256(y0, y1, 0x31); // y0[16..31] | y1[16..31]
    ylo = _mm256_unpacklo_epi64(a, b);
    yhi = _mm256_unpackhi_epi64(a, b);
}

static float dot_v3(int nb, const block_nvfp4 * x, const block_q8_0 * y) {
    // single row: signed table + sign trick (cheaper than bias when nothing is shared)
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int ib = 0;
    for (; ib < nb; ++ib) {
        const __m256i bits = _mm256_loadu_si256((const __m256i *) x[ib].qs);
        const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
        const __m256i hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
        __m256i ylo, yhi;
        y_lohi(y + 2 * ib, ylo, yhi);
        const __m256i h = _mm256_add_epi16(mul_add_epi8(lo, ylo), mul_add_epi8(hi, yhi));
        const __m256 sc = _mm256_mul_ps(xd_0011(x[ib].d), scales_02(fp16_to_f32(y[2 * ib].d), fp16_to_f32(y[2 * ib + 1].d)));
        if (ib & 1) acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(h, one)), sc, acc1);
        else        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(h, one)), sc, acc0);
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

static void gemv4_v3(int nb, int nrows, float * dst, const block_nvfp4 * x, const block_q8_0 * y) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4_u12));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi16(1);
    int r = 0;
    for (; r + 4 <= nrows; r += 4) {
        const block_nvfp4 * xr[4] = { x + (r + 0) * nb, x + (r + 1) * nb, x + (r + 2) * nb, x + (r + 3) * nb };
        __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
        for (int ib = 0; ib < nb; ++ib) {
            __m256i ylo, yhi;
            y_lohi(y + 2 * ib, ylo, yhi);
            const __m256i hc = _mm256_add_epi16(bias_corr(ylo), bias_corr(yhi));
            const __m256 yd = scales_02(fp16_to_f32(y[2 * ib].d), fp16_to_f32(y[2 * ib + 1].d));
            for (int k = 0; k < 4; ++k) {
                const __m256i bits = _mm256_loadu_si256((const __m256i *) xr[k][ib].qs);
                const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
                const __m256i hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                const __m256i h = _mm256_sub_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(lo, ylo), _mm256_maddubs_epi16(hi, yhi)), hc);
                const __m256 sc = _mm256_mul_ps(xd_0011(xr[k][ib].d), yd);
                acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(h, one)), sc, acc[k]);
            }
        }
        for (int k = 0; k < 4; ++k) dst[r + k] = hsum8(acc[k]);
    }
}

static void gemm8_v3(int nb, int nrows, float * dst, const block_nvfp4 * x, const block_q8_0 * const * ycols) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_fp4_u12));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi16(1);
    alignas(32) __m256i ylob[KTILE * 8], yhib[KTILE * 8], hcb[KTILE * 8];
    alignas(32) __m256 ydb[KTILE * 8];
    for (int ib0 = 0; ib0 < nb; ib0 += KTILE) {
        const int kb = ib0 + KTILE <= nb ? KTILE : nb - ib0;
        for (int ib = 0; ib < kb; ++ib) {
            for (int c = 0; c < 8; ++c) {
                const block_q8_0 * y = ycols[c] + 2 * (ib0 + ib);
                __m256i ylo, yhi;
                y_lohi(y, ylo, yhi);
                ylob[ib * 8 + c] = ylo;
                yhib[ib * 8 + c] = yhi;
                hcb[ib * 8 + c] = _mm256_add_epi16(bias_corr(ylo), bias_corr(yhi));
                ydb[ib * 8 + c] = scales_02(fp16_to_f32(y[0].d), fp16_to_f32(y[1].d));
            }
        }
        for (int r = 0; r < nrows; ++r) {
            const block_nvfp4 * xr = x + (size_t) r * nb + ib0;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps(), a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
            for (int ib = 0; ib < kb; ++ib) {
                const __m256i bits = _mm256_loadu_si256((const __m256i *) xr[ib].qs);
                const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
                const __m256i hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                const __m256 xd = xd_0011(xr[ib].d);
                const __m256i * ylp = ylob + ib * 8;
                const __m256i * yhp = yhib + ib * 8;
                const __m256i * hcp = hcb + ib * 8;
                const __m256 * ydp = ydb + ib * 8;
#define V3_C(c, acc) do { \
                const __m256i h = _mm256_sub_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(lo, ylp[c]), _mm256_maddubs_epi16(hi, yhp[c])), hcp[c]); \
                (acc) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(h, one)), _mm256_mul_ps(xd, ydp[c]), (acc)); \
            } while (0)
                V3_C(0, a0); V3_C(1, a1); V3_C(2, a2); V3_C(3, a3);
                V3_C(4, a4); V3_C(5, a5); V3_C(6, a6); V3_C(7, a7);
#undef V3_C
            }
            dst[0 * nrows + r] = (ib0 == 0 ? 0.f : dst[0 * nrows + r]) + hsum8(a0);
            dst[1 * nrows + r] = (ib0 == 0 ? 0.f : dst[1 * nrows + r]) + hsum8(a1);
            dst[2 * nrows + r] = (ib0 == 0 ? 0.f : dst[2 * nrows + r]) + hsum8(a2);
            dst[3 * nrows + r] = (ib0 == 0 ? 0.f : dst[3 * nrows + r]) + hsum8(a3);
            dst[4 * nrows + r] = (ib0 == 0 ? 0.f : dst[4 * nrows + r]) + hsum8(a4);
            dst[5 * nrows + r] = (ib0 == 0 ? 0.f : dst[5 * nrows + r]) + hsum8(a5);
            dst[6 * nrows + r] = (ib0 == 0 ? 0.f : dst[6 * nrows + r]) + hsum8(a6);
            dst[7 * nrows + r] = (ib0 == 0 ? 0.f : dst[7 * nrows + r]) + hsum8(a7);
        }
    }
}

static double now_s() {
    static LARGE_INTEGER f = {};
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double) t.QuadPart / (double) f.QuadPart;
}

// Interleaved best-of-N: every trial runs each kernel once (round-robin), so clock/background
// drift (e.g. a game running) hits all kernels equally. Reports best and median per kernel.
struct Timing { double best, med; };
#include <functional>
#include <vector>
#include <algorithm>
static std::vector<Timing> measure_rr(const std::vector<std::function<void()>> & fns, double min_s = 0.03, int trials = 21) {
    const size_t n = fns.size();
    std::vector<int> iters(n, 1);
    for (size_t k = 0; k < n; ++k) {
        fns[k]();
        for (;;) {
            const double t0 = now_s();
            for (int i = 0; i < iters[k]; ++i) fns[k]();
            const double dt = now_s() - t0;
            if (dt >= min_s / 4) { iters[k] = (int) (iters[k] * (min_s / dt)) + 1; break; }
            iters[k] *= 2;
        }
    }
    std::vector<std::vector<double>> t(n);
    for (int tr = 0; tr < trials; ++tr)
        for (size_t k = 0; k < n; ++k) {
            const double t0 = now_s();
            for (int i = 0; i < iters[k]; ++i) fns[k]();
            t[k].push_back((now_s() - t0) / iters[k]);
        }
    std::vector<Timing> out;
    for (size_t k = 0; k < n; ++k) { std::sort(t[k].begin(), t[k].end()); out.push_back({ t[k][0], t[k][trials / 2] }); }
    return out;
}

struct Job {
    int tid, nth;
    const block_nvfp4 * x;
    const block_q8_0 * const * cols;
    float * dst;
    int nb, nrows, reps, which;
};
static DWORD WINAPI mt_worker(void * p) {
    Job * j = (Job *) p;
    const int rows = j->nrows / j->nth;
    const int r0 = j->tid * rows;
    for (int rep = 0; rep < j->reps; ++rep) {
        // each thread owns its own dst slice: 8 columns x rows, stride = rows
        float * d = j->dst + (size_t) j->tid * 8 * rows;
        if (j->which == 0) gemm8_old(j->nb, rows, 8, d, j->x + (size_t) r0 * j->nb, j->cols);
        else if (j->which == 1) gemm8_new(j->nb, rows, d, j->x + (size_t) r0 * j->nb, j->cols);
        else if (j->which == 2) gemm8_i32(j->nb, rows, d, j->x + (size_t) r0 * j->nb, j->cols);
        else if (j->which == 3) gemm8_v2(j->nb, rows, d, j->x + (size_t) r0 * j->nb, j->cols);
        else gemm8_v3(j->nb, rows, d, j->x + (size_t) r0 * j->nb, j->cols);
    }
    return 0;
}

int main(int argc, char ** argv) {
    for (int i = 0; i < 256; ++i) ue4m3[i] = (float) ((i % 17) + 1) * 0.015625f;

    const int K = 2304;
    const int nb = K / QK_NVFP4;
    const int nrows = 2304;

    block_nvfp4 * x = (block_nvfp4 *) _aligned_malloc((size_t) nrows * nb * sizeof(block_nvfp4), 64);
    block_q8_0 * y = (block_q8_0 *) _aligned_malloc((size_t) 8 * 2 * nb * sizeof(block_q8_0), 64);
    float * dst = (float *) _aligned_malloc((size_t) 8 * nrows * sizeof(float), 64);
    float * gdst = (float *) _aligned_malloc((size_t) nrows * sizeof(float), 64);
    if (!x || !y || !dst || !gdst) return 1;

    srand(1);
    for (size_t i = 0; i < (size_t) nrows * nb; ++i) {
        for (int s = 0; s < 4; ++s) x[i].d[s] = (uint8_t) (rand() & 255);
        for (int j = 0; j < 32; ++j) x[i].qs[j] = (uint8_t) (rand() & 255);
    }
    for (size_t i = 0; i < (size_t) 8 * 2 * nb; ++i) {
        y[i].d = f32_to_fp16(((rand() % 7) + 1) * 0.01f);
        for (int j = 0; j < 32; ++j) y[i].qs[j] = (int8_t) ((rand() % 255) - 127);
    }
    // edge case: a few q8 blocks at the int8 extremes (incl. -128) to exercise i16 headroom
    // q8_0 quantize emits [-127,127]; sign_epi8-based kernels (old/production) are wrong for -128.
    for (int j = 0; j < 32; ++j) { y[0].qs[j] = -127; y[1].qs[j] = 127; y[2].qs[j] = (j & 1) ? 127 : -127; }
    for (int j = 0; j < 32; ++j) { x[0].qs[j] = 0x77; x[nb].qs[j] = 0xFF; x[2 * nb].qs[j] = 0x7F; }

    const block_q8_0 * cols[8];
    for (int c = 0; c < 8; ++c) cols[c] = y + c * 2 * nb;

    // ---- correctness vs scalar reference (64 rows x 8 columns) ----
    const int CR = 64;
    static float ref[8 * 64], o_old[8 * 64], o_new[8 * 64], o_v2[8 * 64], o_v3[8 * 64], o_i32[8 * 64];
    double rms = 0;
    for (int c = 0; c < 8; ++c)
        for (int r = 0; r < CR; ++r) { ref[c * CR + r] = dot_scalar(nb, x + r * nb, cols[c]); rms += (double) ref[c * CR + r] * ref[c * CR + r]; }
    rms = sqrt(rms / (8 * CR));
    gemm8_old(nb, CR, 8, o_old, x, cols);
    gemm8_new(nb, CR, o_new, x, cols);
    gemm8_v2(nb, CR, o_v2, x, cols);
    gemm8_v3(nb, CR, o_v3, x, cols);
    gemm8_i32(nb, CR, o_i32, x, cols);
    auto report = [&](const char * name, const float * o) {
        double mrel = 0, mabs = 0; int bad = 0, neq_old = 0;
        for (int i = 0; i < 8 * CR; ++i) {
            const double e = fabs((double) o[i] - ref[i]);
            const double rel = e / (fabs(ref[i]) + 1e-3 * rms);
            if (rel > mrel) mrel = rel;
            if (e / rms > mabs) mabs = e / rms;
            if (e / rms > 1e-5) bad++;
            if (o[i] != o_old[i]) neq_old++;
        }
        printf("  %-10s max rel vs scalar %.2e  max err/rms %.2e  err/rms>1e-5: %d/%d  bit-diff vs old: %d\n", name, mrel, mabs, bad, 8 * CR, neq_old);
        return bad;
    };
    printf("correctness (K=%d, %d rows x 8 cols, fp32 ref):\n", K, CR);
    int fails = 0;
    fails += report("gemm8_old", o_old);
    fails += report("gemm8_new", o_new);
    fails += report("gemm8_v2", o_v2);
    fails += report("gemm8_v3", o_v3);
    report("gemm8_i32", o_i32);
    {
        static float g_old[64], g_new[64], g_v2[64], d_v2[64], g_v3[64], d_v3[64];
        gemv4_old(nb, CR, g_old, x, cols[0]);
        gemv4_new(nb, CR, g_new, x, cols[0]);
        gemv4_v2(nb, CR, g_v2, x, cols[0]);
        for (int r = 0; r < CR; ++r) d_v2[r] = dot_v2(nb, x + r * nb, cols[0]);
        gemv4_v3(nb, CR, g_v3, x, cols[0]);
        for (int r = 0; r < CR; ++r) d_v3[r] = dot_v3(nb, x + r * nb, cols[0]);
        auto rep1 = [&](const char * name, const float * o) {
            double mrel = 0; int bad = 0;
            for (int r = 0; r < CR; ++r) {
                const double e = fabs((double) o[r] - ref[r]);
                const double rel = e / (fabs(ref[r]) + 1e-3 * rms);
                if (rel > mrel) mrel = rel;
                if (e / rms > 1e-5) bad++;
            }
            printf("  %-10s max rel vs scalar %.2e  err/rms>1e-5: %d/%d\n", name, mrel, bad, CR);
            return bad;
        };
        fails += rep1("gemv4_old", g_old);
        fails += rep1("gemv4_new", g_new);
        fails += rep1("gemv4_v2", g_v2);
        fails += rep1("dot_v2", d_v2);
        fails += rep1("gemv4_v3", g_v3);
        fails += rep1("dot_v3", d_v3);
    }
    printf("correctness: %s\n\n", fails ? "FAIL" : "PASS");

    // ---- single-thread throughput, interleaved round-robin ----
    
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    const double gflop = (double) nrows * 8 * K * 2.0 / 1e9;
    const double gbytes = (double) nrows * nb * 36.0 / 1e9;
    auto print = [&](const char * unit, double work, const char * const * names, const std::vector<Timing> & t) {
        for (size_t k = 0; k < t.size(); ++k)
            printf("%-10s best %7.2f %s  median %7.2f %s   (median vs first: %+5.1f%%)\n", names[k], work / t[k].best, unit,
                   work / t[k].med, unit, (t[0].med / t[k].med - 1.0) * 100.0);
        printf("\n");
    };
    {
        const char * names[] = { "gemm8_old", "gemm8_new", "gemm8_v2", "gemm8_v3" };
        print("GFLOP/s", gflop, names, measure_rr({
            [&] { gemm8_old(nb, nrows, 8, dst, x, cols); },
            [&] { gemm8_new(nb, nrows, dst, x, cols); },
            [&] { gemm8_v2(nb, nrows, dst, x, cols); },
            [&] { gemm8_v3(nb, nrows, dst, x, cols); } }));
    }
    {
        const char * names[] = { "gemv4_old", "gemv4_new", "gemv4_v2", "gemv4_v3", "dot_old", "dot_v2", "dot_v3" };
        print("GB/s", gbytes, names, measure_rr({
            [&] { gemv4_old(nb, nrows, gdst, x, y); },
            [&] { gemv4_new(nb, nrows, gdst, x, y); },
            [&] { gemv4_v2(nb, nrows, gdst, x, y); },
            [&] { gemv4_v3(nb, nrows, gdst, x, y); },
            [&] { for (int r = 0; r < nrows; ++r) gdst[r] = dot_old(nb, x + (size_t) r * nb, y); },
            [&] { for (int r = 0; r < nrows; ++r) gdst[r] = dot_v2(nb, x + (size_t) r * nb, y); },
            [&] { for (int r = 0; r < nrows; ++r) gdst[r] = dot_v3(nb, x + (size_t) r * nb, y); } }));
    }
    
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);

    // ---- 8-thread GEMM: each thread its own row slice + dst slice ----
    const int nth = argc > 1 ? atoi(argv[1]) : 8, mreps = 20;
    float * mdst = (float *) _aligned_malloc((size_t) 8 * nrows * sizeof(float), 64);
    auto run_mt = [&](int which) {
        HANDLE th[16]; Job jobs[16];
        for (int t = 0; t < nth; ++t) {
            jobs[t] = Job{ t, nth, x, cols, mdst, nb, nrows, mreps, which };
            th[t] = CreateThread(nullptr, 0, mt_worker, &jobs[t], 0, nullptr);
        }
        WaitForMultipleObjects(nth, th, TRUE, INFINITE);
        for (int t = 0; t < nth; ++t) CloseHandle(th[t]);
    };
    {
        const char * names[] = { "mt_old", "mt_new", "mt_v2", "mt_v3" };
        printf("%d-thread GEMM:\n", nth);
        print("GFLOP/s", gflop * mreps, names, measure_rr({
            [&] { run_mt(0); }, [&] { run_mt(1); }, [&] { run_mt(3); }, [&] { run_mt(4); } }, 0.1, 7));
    }

    _aligned_free(mdst);
    _aligned_free(x);
    _aligned_free(y);
    _aligned_free(dst);
    _aligned_free(gdst);
    return fails ? 2 : 0;
}
