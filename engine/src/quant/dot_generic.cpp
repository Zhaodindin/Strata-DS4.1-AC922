// src/quant/dot_generic.cpp - the Generic-contract dot products: one weight row against one quantized activation row, plain C++.
//
// Derived from ggml-cpu's `ggml_vec_dot_*_generic` (llama.cpp ggml/src/ggml-cpu/quants.c at 3cf03257f219afbe7334045ff7c6a06ac68c627d,
// Copyright (c) 2023-2026 The ggml authors, MIT; third_party/strata-ggml/LICENSE), ported to C++ and to the layer's signature.  These are the
// layer's scalar REFERENCE: what a build without SIMD gives (ggml's STRATA_ISA_FLOOR=none flavour), and what the self-checks compare against.
// Float accumulation is sequential in block order, exactly as in ggml's `_generic` code.
#define STRATA_QUANT_TABLES
#include "internal.hpp"
#if defined(__POWER9_VECTOR__)
#include <altivec.h>
#endif

#include <cassert>

#include <cstdlib>

#include "registry.hpp"
#include "strata/quant/dot.hpp"

namespace strata::quant {
namespace generic {

#define UNUSED(x) (void) (x)

void dot_q2_0_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int qk = QK2_0;
    const int nb = n / qk;

    assert(n % qk == 0);

    const block_q2_0* STRATA_RESTRICT x = (const block_q2_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d0 = fp16_to_fp32(x[i].d);

        float sumi = 0.0f;

        // group 64: one Q2_0 block (64 weights) maps to two Q8_0 blocks (2 * 32 = 64)
        for (int k = 0; k < 2; k++) {
            const block_q8_0 * STRATA_RESTRICT yb = &y[i * 2 + k];
            const float d1 = fp16_to_fp32(yb->d);
            int sumi_block = 0;

            const uint8_t * STRATA_RESTRICT qs = &x[i].qs[k * 8];
            const int8_t  * STRATA_RESTRICT qy = yb->qs;

            for (int b = 0; b < 8; ++b) {
                const uint8_t byte = qs[b];
                // Extract 4 two-bit values, map {0,1,2,3} -> {-1,0,1,2}
                sumi_block += ((int)((byte >> 0) & 3) - 1) * qy[b*4 + 0];
                sumi_block += ((int)((byte >> 2) & 3) - 1) * qy[b*4 + 1];
                sumi_block += ((int)((byte >> 4) & 3) - 1) * qy[b*4 + 2];
                sumi_block += ((int)((byte >> 6) & 3) - 1) * qy[b*4 + 3];
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void dot_q4_0_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);

    const block_q4_0* STRATA_RESTRICT x = (const block_q4_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F) - 8;
            const int v1 = (x[ib].qs[j] >>   4) - 8;

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += sumi*fp16_to_fp32(x[ib].d)*fp16_to_fp32(y[ib].d);
    }

    *s = sumf;
}

void dot_q4_1_q8_1_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int qk = QK8_1;
    const int nb = n / qk;

    assert(n % qk == 0);

    const block_q4_1* STRATA_RESTRICT x = (const block_q4_1*) vx;
    const block_q8_1* STRATA_RESTRICT y = (const block_q8_1*) vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F);
            const int v1 = (x[ib].qs[j] >>   4);

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (fp16_to_fp32(x[ib].d)*fp16_to_fp32(y[ib].d))*sumi + fp16_to_fp32(x[ib].m)*fp16_to_fp32(y[ib].s);
    }

    *s = sumf;
}

void dot_q5_0_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int qk = QK8_0;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_0);

    const block_q5_0* STRATA_RESTRICT x = (const block_q5_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh & (1u << (j + 0 ))) >> (j + 0 )) << 4;
            const uint8_t xh_1 = ((qh & (1u << (j + 16))) >> (j + 12));

            const int32_t x0 = (int8_t)(((x[ib].qs[j] & 0x0F) | xh_0) - 16);
            const int32_t x1 = (int8_t)(((x[ib].qs[j] >>   4) | xh_1) - 16);

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (fp16_to_fp32(x[ib].d)*fp16_to_fp32(y[ib].d)) * sumi;
    }

    *s = sumf;
}

void dot_q5_1_q8_1_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int qk = QK8_1;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_1);

    const block_q5_1* STRATA_RESTRICT x = (const block_q5_1*) vx;
    const block_q8_1* STRATA_RESTRICT y = (const block_q8_1*) vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;

            const int32_t x0 = (x[ib].qs[j] & 0xF) | xh_0;
            const int32_t x1 = (x[ib].qs[j] >>  4) | xh_1;

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (fp16_to_fp32(x[ib].d)*fp16_to_fp32(y[ib].d))*sumi + fp16_to_fp32(x[ib].m)*fp16_to_fp32(y[ib].s);
    }

    *s = sumf;
}

void dot_q8_0_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);

    const block_q8_0* STRATA_RESTRICT x = (const block_q8_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }

        sumf += sumi*(fp16_to_fp32(x[ib].d)*fp16_to_fp32(y[ib].d));
    }

    *s = sumf;
}

void dot_iq4_nl_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl* STRATA_RESTRICT x = (const block_iq4_nl*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const int nb = n / QK4_NL;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = fp16_to_fp32(y[ib].d)*fp16_to_fp32(x[ib].d);
        int sumi1 = 0, sumi2 = 0;
        for (int j = 0; j < QK4_NL/2; ++j) {
            sumi1 += y[ib].qs[j+       0] * kvalues_iq4nl[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j+QK4_NL/2] * kvalues_iq4nl[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

void dot_mxfp4_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4* STRATA_RESTRICT x = (const block_mxfp4*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const int nb = n / QK_MXFP4;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = fp16_to_fp32(y[ib].d)*e8m0_to_fp32_half(x[ib].e);

        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4/2; ++j) {
            sumi1 += y[ib].qs[j +          0] * kvalues_mxfp4[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK_MXFP4/2] * kvalues_mxfp4[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

void dot_nvfp4_q8_0_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_NVFP4 == 0);

    const block_nvfp4* STRATA_RESTRICT x = (const block_nvfp4*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const int nb = n / QK_NVFP4;

    float sumf = 0;

    for (int ib = 0; ib < nb; ++ib) {
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const float d = ue4m3_to_fp32(x[ib].d[s_idx]);
            const int q8_block = s_idx / 2;
            const int q8_off   = (s_idx % 2) * QK_NVFP4_SUB;
            const float dy = fp16_to_fp32(y[2*ib + q8_block].d);

            int sumi_lo = 0, sumi_hi = 0;
            for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
                const uint8_t qv = x[ib].qs[s_idx*(QK_NVFP4_SUB/2) + j];
                sumi_lo += y[2*ib + q8_block].qs[q8_off + j +               0] * kvalues_mxfp4[qv & 0xf];
                sumi_hi += y[2*ib + q8_block].qs[q8_off + j + QK_NVFP4_SUB/2] * kvalues_mxfp4[qv >>  4];
            }

            sumf += dy * d * (sumi_lo + sumi_hi);
        }
    }
    *s = sumf;
}

void dot_q2_K_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {

    const block_q2_K* STRATA_RESTRICT x = (const block_q2_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;

    float sumf = 0;

    for (int i = 0; i < nb; ++i) {

        const uint8_t * q2 = x[i].qs;
        const  int8_t * q8 = y[i].qs;
        const uint8_t * sc = x[i].scales;

        int summs = 0;
        for (int j = 0; j < 16; ++j) {
            summs += y[i].bsums[j] * (sc[j] >> 4);
        }

        const float dall = y[i].d * fp16_to_fp32(x[i].d);
        const float dmin = y[i].d * fp16_to_fp32(x[i].dmin);

        int isum = 0;
        int is = 0;
        int d;
        for (int k = 0; k < QK_K/128; ++k) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                d = sc[is++] & 0xF;
                int isuml = 0;
                for (int l =  0; l < 16; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                d = sc[is++] & 0xF;
                isuml = 0;
                for (int l = 16; l < 32; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                shift += 2;
                q8 += 32;
            }
            q2 += 32;
        }
        sumf += dall * isum - dmin * summs;
    }
    *s = sumf;
}

void dot_q3_K_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    const block_q3_K* STRATA_RESTRICT x = (const block_q3_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;

    // scalar version
    // This function is written like this so the compiler can manage to vectorize most of it
    // Using -Ofast, GCC and clang manage to produce code that is within a factor of 2 or so from the
    // manually vectorized version above. Every other version I tried would run at least 4 times slower.
    // The ideal situation would be if we could just write the code once, and the compiler would
    // automatically produce the best possible set of machine instructions, instead of us having to manually
    // write vectorized versions for AVX, ARM_NEON, etc.

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    uint32_t auxs[4];
    const int8_t * scales = (const int8_t*)auxs;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * STRATA_RESTRICT q3 = x[i].qs;
        const uint8_t * STRATA_RESTRICT hm = x[i].hmask;
        const  int8_t * STRATA_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * STRATA_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) a[l] = q3[l] & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 2) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 4) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 6) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            q3 += 32;
        }
        a = aux8;

        memcpy(auxs, x[i].scales, 12);
        uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        for (int j = 0; j < QK_K/16; ++j) {
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void dot_q4_K_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_q4_K* STRATA_RESTRICT x = (const block_q4_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * STRATA_RESTRICT q4 = x[i].qs;
        const  int8_t * STRATA_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * STRATA_RESTRICT a = aux8;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            a += 32;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            a += 32; q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void dot_q5_K_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_q5_K* STRATA_RESTRICT x = (const block_q5_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * STRATA_RESTRICT q4 = x[i].qs;
        const uint8_t * STRATA_RESTRICT hm = x[i].qh;
        const  int8_t * STRATA_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * STRATA_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void dot_q6_K_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_q6_K* STRATA_RESTRICT x = (const block_q6_K*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * STRATA_RESTRICT q4 = x[i].ql;
        const uint8_t * STRATA_RESTRICT qh = x[i].qh;
        const  int8_t * STRATA_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * STRATA_RESTRICT a = aux8;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                a[l +  0] = (int8_t)((q4[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                a[l + 32] = (int8_t)((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                a[l + 64] = (int8_t)((q4[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                a[l + 96] = (int8_t)((q4[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            }
            a  += 128;
            q4 += 64;
            qh += 32;
        }
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/16; ++j) {
            int scale = x[i].scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void dot_iq1_s_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const block_iq1_s* STRATA_RESTRICT x = (const block_iq1_s*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;
#if defined(__POWER9_VECTOR__)
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* qs = x[i].qs;
        const uint16_t* qh = x[i].qh;
        const signed char* q8 = (const signed char*) y[i].qs;
        __vector signed int vsumi = vec_splats((signed int) 0);
        int sumi1 = 0;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const int ls = 2 * ((qh[ib] >> 12) & 7) + 1;
            const int delta = (qh[ib] & 0x8000) ? -1 : 1;
            const int o0 = qs[0] | (((qh[ib] >> 0) & 7) << 8);
            const int o1 = qs[1] | (((qh[ib] >> 3) & 7) << 8);
            const int o2 = qs[2] | (((qh[ib] >> 6) & 7) << 8);
            const int o3 = qs[3] | (((qh[ib] >> 9) & 7) << 8);
            const long long v0 = *(const long long*)(iq1s_grid + o0);
            const long long v1 = *(const long long*)(iq1s_grid + o1);
            const long long v2 = *(const long long*)(iq1s_grid + o2);
            const long long v3 = *(const long long*)(iq1s_grid + o3);
            __vector signed long long a01 = { v0, v1 };
            __vector signed long long a23 = { v2, v3 };
            __vector signed char g01 = (__vector signed char) a01;
            __vector signed char g23 = (__vector signed char) a23;
            __vector signed char q01 = vec_xl(0, q8);
            __vector signed char q23 = vec_xl(16, q8);
            q8 += 32;
            qs += 4;
            __vector signed short p01 = vec_add(vec_mule(g01, q01), vec_mulo(g01, q01));
            __vector signed short p23 = vec_add(vec_mule(g23, q23), vec_mulo(g23, q23));
            vsumi = vec_msum(p01, vec_splats((signed short) ls), vsumi);
            vsumi = vec_msum(p23, vec_splats((signed short) ls), vsumi);
            sumi1 += ls * delta * (y[i].bsums[2 * ib] + y[i].bsums[2 * ib + 1]);
        }
        const int sumi = vec_extract(vsumi, 0) + vec_extract(vsumi, 1) + vec_extract(vsumi, 2) + vec_extract(vsumi, 3);
        sumf += fp16_to_fp32(x[i].d) * y[i].d * (sumi + IQ1S_DELTA * sumi1);
    }
    *s = sumf;
#else
    float sumf = 0;
    for (int i = 0; i < nb; i++) {
        const int8_t* q8 = y[i].qs;
        const uint8_t* qs = x[i].qs;
        const uint16_t* qh = x[i].qh;
        int sumi = 0, sumi1 = 0;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const int ls = 2 * ((qh[ib] >> 12) & 7) + 1;
            const int delta = qh[ib] & 0x8000 ? -1 : 1;
            int lsum = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t* grid = (const int8_t*)(iq1s_grid + (qs[l] | (((qh[ib] >> 3 * l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) lsum += q8[j] * grid[j];
                q8 += 8;
            }
            sumi += ls * lsum;
            sumi1 += ls * delta * (y[i].bsums[2 * ib] + y[i].bsums[2 * ib + 1]);
            qs += 4;
        }
        sumf += fp16_to_fp32(x[i].d) * y[i].d * (sumi + IQ1S_DELTA * sumi1);
    }
    *s = sumf;
#endif
}

void dot_iq1_m_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const block_iq1_m* STRATA_RESTRICT x = (const block_iq1_m*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const int nb = n / QK_K;
#if defined(__POWER9_VECTOR__)
    // qh 的 4 字节 -> 8 个小组的符号位选择（小组 g 用 qh[g/2]，
    // 偶数组测 0x08，奇数组测 0x80）
    const __vector unsigned char perm_dup = {0,0,1,1,2,2,3,3, 0,0,1,1,2,2,3,3};
    const __vector unsigned char bit_mask = {0x08,0x80,0x08,0x80,0x08,0x80,0x08,0x80,
                                           0x08,0x80,0x08,0x80,0x08,0x80,0x08,0x80};
    // 把 8 个小组的 delta 各展开成 8 字节（每 16 字节向量覆盖 2 个小组）
    const __vector unsigned char exp0 = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1};
    const __vector unsigned char exp1 = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
    const __vector unsigned char exp2 = {4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5};
    const __vector unsigned char exp3 = {6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7};

    const __vector unsigned char zero8  = vec_splats((unsigned char)0);
    const __vector unsigned char shift3 = vec_splats((unsigned char)3);
    const __vector signed char   pos1   = vec_splats((signed char)1);
    const __vector signed char   neg1   = vec_splats((signed char)-1);

    __vector float vsumf0 = vec_splats(0.0f);
    __vector float vsumf1 = vec_splats(0.0f);
    __vector float vsumf2 = vec_splats(0.0f);
    __vector float vsumf3 = vec_splats(0.0f);

    for (int i = 0; i < nb; ++i) {
        const uint16_t * STRATA_RESTRICT sc = (const uint16_t *)x[i].scales;

        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

        // 0.125 折进块级系数：sum = 0.125 * d * Σ ls*q8*(8*grid+delta_sign)
        __vector float vd = vec_mul(vec_splats(fp16_to_fp32(scale.f16)), vec_splats(y[i].d));
        vd = vec_mul(vd, vec_splats(IQ1M_DELTA));

        __vector signed int vsumi0 = vec_splats((int32_t)0);
        __vector signed int vsumi1 = vec_splats((int32_t)0);
        __vector signed int vsumi2 = vec_splats((int32_t)0);
        __vector signed int vsumi3 = vec_splats((int32_t)0);

        const uint8_t * STRATA_RESTRICT q1 = x[i].qs;
        const uint8_t * STRATA_RESTRICT qh = x[i].qh;
        const int8_t  * STRATA_RESTRICT q8 = y[i].qs;

        for (int j = 0; j < QK_K/32; j += 2) {
            __builtin_prefetch(q1, 0, 1);
            __builtin_prefetch(qh, 0, 1);
            __builtin_prefetch(q8, 0, 1);

            // 8 次查表 = 64 个权重（注意 iq1_m 的高位移位是 <<8 / <<4，
            // 与 iq1_s 的 <<8 / <<5 不同）
            __vector signed long long aux64x2_0 = {*(const int64_t *)(iq1s_grid + (q1[0] | ((qh[0] << 8) & 0x700))), *(const int64_t *)(iq1s_grid + (q1[1] | ((qh[0] << 4) & 0x700)))};
            __vector signed long long aux64x2_1 = {*(const int64_t *)(iq1s_grid + (q1[2] | ((qh[1] << 8) & 0x700))), *(const int64_t *)(iq1s_grid + (q1[3] | ((qh[1] << 4) & 0x700)))};
            __vector signed long long aux64x2_2 = {*(const int64_t *)(iq1s_grid + (q1[4] | ((qh[2] << 8) & 0x700))), *(const int64_t *)(iq1s_grid + (q1[5] | ((qh[2] << 4) & 0x700)))};
            __vector signed long long aux64x2_3 = {*(const int64_t *)(iq1s_grid + (q1[6] | ((qh[3] << 8) & 0x700))), *(const int64_t *)(iq1s_grid + (q1[7] | ((qh[3] << 4) & 0x700)))};

            __vector signed char g0 = (__vector signed char)aux64x2_0;
            __vector signed char g1 = (__vector signed char)aux64x2_1;
            __vector signed char g2 = (__vector signed char)aux64x2_2;
            __vector signed char g3 = (__vector signed char)aux64x2_3;

            // 从 qh[0..3] 提取 8 个小组的 delta 符号（±1）
            __vector unsigned char qh4 = vec_xl_len(qh, 4);
            __vector unsigned char qh8 = vec_perm(qh4, qh4, perm_dup);
            __vector __bool char   neg = vec_cmpne(vec_and(qh8, bit_mask), zero8);
            __vector signed char   d8  = vec_sel(pos1, neg1, neg);

            // w = 8*grid + delta_sign ∈ {-9,-7,-1,1,7,9}
            __vector signed char w0 = vec_add(vec_sl(g0, shift3), vec_perm(d8, d8, exp0));
            __vector signed char w1 = vec_add(vec_sl(g1, shift3), vec_perm(d8, d8, exp1));
            __vector signed char w2 = vec_add(vec_sl(g2, shift3), vec_perm(d8, d8, exp2));
            __vector signed char w3 = vec_add(vec_sl(g3, shift3), vec_perm(d8, d8, exp3));

            q1 += 8;
            qh += 4;

            __vector signed char q8y0 = vec_xl( 0, q8);
            __vector signed char q8y1 = vec_xl(16, q8);
            __vector signed char q8y2 = vec_xl(32, q8);
            __vector signed char q8y3 = vec_xl(48, q8);
            q8 += 64;

            // 相邻两项乘积之和（int16 安全：|w*q8| ≤ 1143）
            __vector signed short qv0 = vec_add(vec_mule(w0, q8y0), vec_mulo(w0, q8y0));
            __vector signed short qv1 = vec_add(vec_mule(w1, q8y1), vec_mulo(w1, q8y1));
            __vector signed short qv2 = vec_add(vec_mule(w2, q8y2), vec_mulo(w2, q8y2));
            __vector signed short qv3 = vec_add(vec_mule(w3, q8y3), vec_mulo(w3, q8y3));

            // 本次迭代覆盖 32 权重组 j（qv0/qv1）与 j+1（qv2/qv3），
            // 两者共用 sc[j/2]，位移分别为 0/3 与 6/9
            const uint16_t ls1 = (uint16_t)(2*((sc[j/2] >> 0) & 0x7) + 1);
            const uint16_t ls2 = (uint16_t)(2*((sc[j/2] >> 3) & 0x7) + 1);
            const uint16_t ls3 = (uint16_t)(2*((sc[j/2] >> 6) & 0x7) + 1);
            const uint16_t ls4 = (uint16_t)(2*((sc[j/2] >> 9) & 0x7) + 1);

            vsumi0 = vec_msum(qv0, vec_splats((signed short)ls1), vsumi0);
            vsumi1 = vec_msum(qv1, vec_splats((signed short)ls2), vsumi1);
            vsumi2 = vec_msum(qv2, vec_splats((signed short)ls3), vsumi2);
            vsumi3 = vec_msum(qv3, vec_splats((signed short)ls4), vsumi3);
        }

        vsumf0 = vec_madd(vec_ctf(vsumi0, 0), vd, vsumf0);
        vsumf1 = vec_madd(vec_ctf(vsumi1, 0), vd, vsumf1);
        vsumf2 = vec_madd(vec_ctf(vsumi2, 0), vd, vsumf2);
        vsumf3 = vec_madd(vec_ctf(vsumi3, 0), vd, vsumf3);
    }

    vsumf0 = vec_add(vsumf0, vsumf2);
    vsumf1 = vec_add(vsumf1, vsumf3);
    vsumf0 = vec_add(vsumf0, vsumf1);

    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 4));
    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 8));

    *s = vec_extract(vsumf0, 0);
#else
    iq1m_scale_t scale;
    int sum1[2], sum2[2], delta[4];
    float sumf = 0;
    for (int i = 0; i < nb; i++) {
        const int8_t*   q8 = y[i].qs;
        const uint8_t*  qs = x[i].qs;
        const uint8_t*  qh = x[i].qh;
        const uint16_t* sc = (const uint16_t*) x[i].scales;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        int sumi1 = 0, sumi2 = 0;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            delta[0] = qh[0] & 0x08 ? -1 : 1;
            delta[1] = qh[0] & 0x80 ? -1 : 1;
            delta[2] = qh[1] & 0x08 ? -1 : 1;
            delta[3] = qh[1] & 0x80 ? -1 : 1;
            sum1[0] = sum1[1] = sum2[0] = sum2[1] = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t* grid = (const int8_t*)(iq1s_grid + (qs[l] | (((uint16_t) qh[l/2] << (8 - 4 * (l % 2))) & 0x700)));
                int lsum1 = 0, lsum2 = 0;
                for (int j = 0; j < 8; ++j) { lsum1 += q8[j] * grid[j]; lsum2 += q8[j]; }
                q8 += 8;
                sum1[l/2] += lsum1;
                sum2[l/2] += lsum2 * delta[l];
            }
            const int ls1 = 2 * ((sc[ib/2] >> (6 * (ib % 2) + 0)) & 7) + 1;
            const int ls2 = 2 * ((sc[ib/2] >> (6 * (ib % 2) + 3)) & 7) + 1;
            sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
            sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
            qs += 4;
            qh += 2;
        }
        sumf += fp16_to_fp32(scale.f16) * y[i].d * (sumi1 + IQ1M_DELTA * sumi2);
    }
    *s = sumf;
#endif
}

void dot_iq2_xxs_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_iq2_xxs* STRATA_RESTRICT x = (const block_iq2_xxs*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint16_t * STRATA_RESTRICT q2 = x[i].qs;
        const int8_t   * STRATA_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(aux32, q2, 2*sizeof(uint32_t));
            q2 += 4;
            const uint32_t ls = 2*(aux32[1] >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> 7*l) & 127];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void dot_iq2_xs_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_iq2_xs* STRATA_RESTRICT x = (const block_iq2_xs*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;

#if defined(__POWER9_VECTOR__)
    // Power9 VSX: 16 signed bytes of the grid at a time; each ib32 = 4 grids x 8 values, first two
    // weighted by ls1, last two by ls2.  Integer sums are exact (same bsum as the scalar loop).
    const __vector unsigned char zero8 = vec_splats((unsigned char) 0);
    const __vector unsigned char bitm16 = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    const uint64_t rep = 0x0101010101010101ull;
    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint16_t* q2 = x[i].qs;
        const uint8_t* sc = x[i].scales;
        const int8_t* q8p = y[i].qs;
        __vector signed int acc = vec_splats((signed int) 0);
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const uint16_t q0 = q2[0], q1 = q2[1], q2v = q2[2], q3 = q2[3];
            const uint64_t g0 = iq2xs_grid[q0 & 511], g1 = iq2xs_grid[q1 & 511];
            const uint64_t g2 = iq2xs_grid[q2v & 511], g3 = iq2xs_grid[q3 & 511];
            const uint8_t s0 = ksigns_iq2xs[q0 >> 9], s1 = ksigns_iq2xs[q1 >> 9];
            const uint8_t s2 = ksigns_iq2xs[q2v >> 9], s3 = ksigns_iq2xs[q3 >> 9];
            __vector unsigned long long gp01 = { g0, g1 };
            __vector unsigned char gu01 = (__vector unsigned char) gp01;
            __vector unsigned long long su01 = { (uint64_t) s0 * rep, (uint64_t) s1 * rep };
            __vector unsigned char sm01 = (__vector unsigned char) su01;
            __vector __bool char neg01 = vec_cmpne(vec_and(sm01, bitm16), zero8);
            __vector unsigned char wu01 = vec_sel(gu01, vec_sub(zero8, gu01), neg01);
            const __vector signed char w01 = (__vector signed char) wu01;
            __vector unsigned long long gp23 = { g2, g3 };
            __vector unsigned char gu23 = (__vector unsigned char) gp23;
            __vector unsigned long long su23 = { (uint64_t) s2 * rep, (uint64_t) s3 * rep };
            __vector unsigned char sm23 = (__vector unsigned char) su23;
            __vector __bool char neg23 = vec_cmpne(vec_and(sm23, bitm16), zero8);
            __vector unsigned char wu23 = vec_sel(gu23, vec_sub(zero8, gu23), neg23);
            const __vector signed char w23 = (__vector signed char) wu23;
            const __vector signed char ql = vec_xl(0, q8p);
            const __vector signed char qh = vec_xl(16, q8p);
            q8p += 32;
            const __vector signed short p01 = vec_add(vec_mule(w01, ql), vec_mulo(w01, ql));
            const __vector signed short p23 = vec_add(vec_mule(w23, qh), vec_mulo(w23, qh));
            const int ls1 = 2 * (sc[ib32] & 0xf) + 1;
            const int ls2 = 2 * (sc[ib32] >> 4) + 1;
            acc = vec_msum(p01, vec_splats((signed short) ls1), acc);
            acc = vec_msum(p23, vec_splats((signed short) ls2), acc);
            q2 += 4;
        }
        const int bsum = vec_extract(acc, 0) + vec_extract(acc, 1) + vec_extract(acc, 2) + vec_extract(acc, 3);
        sumf += d * (float) bsum;
    }
    *s = 0.125f * sumf;
#else
    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint16_t * STRATA_RESTRICT q2 = x[i].qs;
        const uint8_t  * STRATA_RESTRICT sc = x[i].scales;
        const int8_t   * STRATA_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const uint16_t ls1 = 2*(sc[ib32] & 0xf) + 1;
            const uint16_t ls2 = 2*(sc[ib32] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls2;
            q2 += 4;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
#endif
}

void dot_iq2_s_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_iq2_s* STRATA_RESTRICT x = (const block_iq2_s*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;

#if defined(__POWER9_VECTOR__)
    // Power9 VSX: 4 grids (qs byte + 2 high bits from qh) x 8 values per 32 weights, first two
    // weighted by ls1, last two by ls2; sign bytes are the block's signs[] bytes.
    const __vector unsigned char zero8 = vec_splats((unsigned char) 0);
    const __vector unsigned char bitm16 = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    const uint64_t rep = 0x0101010101010101ull;
    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint8_t* qs = x[i].qs;
        const uint8_t* signs = qs + QK_K/8;
        const uint8_t* qh = x[i].qh;
        const uint8_t* sc = x[i].scales;
        const int8_t* q8p = y[i].qs;
        __vector signed int acc = vec_splats((signed int) 0);
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            uint64_t g[4];
            for (int l = 0; l < 4; ++l) {
                const unsigned idx = (unsigned) (qs[l] | (((unsigned) qh[ib32] << (8 - 2*l)) & 0x300));
                g[l] = iq2s_grid[idx];
            }
            const uint8_t s0 = signs[0], s1 = signs[1], s2 = signs[2], s3 = signs[3];
            __vector unsigned long long gp01 = { g[0], g[1] };
            __vector unsigned char gu01 = (__vector unsigned char) gp01;
            __vector unsigned long long su01 = { (uint64_t) s0 * rep, (uint64_t) s1 * rep };
            __vector unsigned char sm01 = (__vector unsigned char) su01;
            __vector __bool char neg01 = vec_cmpne(vec_and(sm01, bitm16), zero8);
            __vector unsigned char wu01 = vec_sel(gu01, vec_sub(zero8, gu01), neg01);
            const __vector signed char w01 = (__vector signed char) wu01;
            __vector unsigned long long gp23 = { g[2], g[3] };
            __vector unsigned char gu23 = (__vector unsigned char) gp23;
            __vector unsigned long long su23 = { (uint64_t) s2 * rep, (uint64_t) s3 * rep };
            __vector unsigned char sm23 = (__vector unsigned char) su23;
            __vector __bool char neg23 = vec_cmpne(vec_and(sm23, bitm16), zero8);
            __vector unsigned char wu23 = vec_sel(gu23, vec_sub(zero8, gu23), neg23);
            const __vector signed char w23 = (__vector signed char) wu23;
            const __vector signed char ql = vec_xl(0, q8p);
            const __vector signed char qh8 = vec_xl(16, q8p);
            q8p += 32;
            const __vector signed short p01 = vec_add(vec_mule(w01, ql), vec_mulo(w01, ql));
            const __vector signed short p23 = vec_add(vec_mule(w23, qh8), vec_mulo(w23, qh8));
            const int ls1 = 1 + 2 * (sc[ib32] & 0xf);
            const int ls2 = 1 + 2 * (sc[ib32] >> 4);
            acc = vec_msum(p01, vec_splats((signed short) ls1), acc);
            acc = vec_msum(p23, vec_splats((signed short) ls2), acc);
            qs += 4;
            signs += 4;
        }
        const int bsum = vec_extract(acc, 0) + vec_extract(acc, 1) + vec_extract(acc, 2) + vec_extract(acc, 3);
        sumf += d * (float) bsum;
    }
    *s = 0.125f * sumf;
#else
    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const int8_t  * q8 = y[i].qs;
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint8_t * signs = qs + QK_K/8;

        int bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            int ls1 = 1 + 2*(x[i].scales[ib32] & 0xf);
            int ls2 = 1 + 2*(x[i].scales[ib32] >>  4);
            int sumi1 = 0, sumi2 = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi1 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi2 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += ls1 * sumi1 + ls2 * sumi2;
            qs += 4;
            signs += 4;
        }

        sumf += d * bsum;
    }

    *s = 0.125f * sumf;
#endif
}

void dot_iq3_xxs_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_iq3_xxs* STRATA_RESTRICT x = (const block_iq3_xxs*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;

    uint32_t aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint8_t * STRATA_RESTRICT q3 = x[i].qs;
        const uint8_t * STRATA_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t  * STRATA_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(&aux32, gas, sizeof(uint32_t)); gas += sizeof(uint32_t);
            const uint32_t ls = 2*(aux32 >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3xxs_grid + q3[2*l+0]);
                const uint8_t * grid2 = (const uint8_t *)(iq3xxs_grid + q3[2*l+1]);
                const uint8_t  signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            q3 += 8;
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.25f * sumf;
}

void dot_iq3_s_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_iq3_s* STRATA_RESTRICT x = (const block_iq3_s*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint8_t * STRATA_RESTRICT qs = x[i].qs;
        const uint8_t * STRATA_RESTRICT qh = x[i].qh;
        const uint8_t * STRATA_RESTRICT signs = x[i].signs;
        const int8_t  * STRATA_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const uint32_t ls1 = 2*(x[i].scales[ib32/2] & 0xf) + 1;
            const uint32_t ls2 = 2*(x[i].scales[ib32/2] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+0] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+0] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+1] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+1] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls2;
        }
        sumf += d * bsum;
    }
    *s = sumf;
}

void dot_iq4_xs_q8_K_generic(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);

    const block_iq4_xs* STRATA_RESTRICT x = (const block_iq4_xs*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float d4d8 = fp16_to_fp32(x[ibl].d) * y[ibl].d;
        uint16_t h = x[ibl].scales_h;
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint8_t ls1 = (x[ibl].scales_l[ib/2] & 0xf) | ((h << 4) & 0x30);
            const uint8_t ls2 = (x[ibl].scales_l[ib/2] >>  4) | ((h << 2) & 0x30);
            h >>= 4;
            const float d1 = d4d8*(ls1 - 32);
            const float d2 = d4d8*(ls2 - 32);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d1 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
            sumi1 = sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d2 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
        }
    }
    *s = sumf;
}

}  // namespace generic

// ---- Power9 VSX multi-token (dot_mt) kernels: decode each weight block once, dot T token rows ----
#if defined(__POWER9_VECTOR__)
namespace ppc_mt {

static inline int hsum_i32x4(__vector signed int v) {
    return vec_extract(v, 0) + vec_extract(v, 1) + vec_extract(v, 2) + vec_extract(v, 3);
}

// ---------------- IQ1_S x Q8_K ----------------
template <int T>
static void iq1_s_row_mt_T(int nb, const block_iq1_s* STRATA_RESTRICT x,
                           const block_q8_K* const* STRATA_RESTRICT ys,
                           float* STRATA_RESTRICT out) {
    float sumf[T];
    for (int t = 0; t < T; ++t) sumf[t] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t* qs = x[i].qs;
        const uint16_t* qh = x[i].qh;
        __vector signed int vsum[T];
        int sumi1[T];
        for (int t = 0; t < T; ++t) {
            vsum[t] = vec_splats((signed int) 0);
            sumi1[t] = 0;
        }
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const int ls = 2 * ((qh[ib] >> 12) & 7) + 1;
            const int delta = (qh[ib] & 0x8000) ? -1 : 1;
            const int o0 = qs[0] | (((qh[ib] >> 0) & 7) << 8);
            const int o1 = qs[1] | (((qh[ib] >> 3) & 7) << 8);
            const int o2 = qs[2] | (((qh[ib] >> 6) & 7) << 8);
            const int o3 = qs[3] | (((qh[ib] >> 9) & 7) << 8);
            const long long v0 = *(const long long*) (iq1s_grid + o0);
            const long long v1 = *(const long long*) (iq1s_grid + o1);
            const long long v2 = *(const long long*) (iq1s_grid + o2);
            const long long v3 = *(const long long*) (iq1s_grid + o3);
            __vector signed long long a01 = { v0, v1 };
            __vector signed long long a23 = { v2, v3 };
            const __vector signed char g01 = (__vector signed char) a01;
            const __vector signed char g23 = (__vector signed char) a23;
            qs += 4;
            const __vector signed short lsv = vec_splats((signed short) ls);
            for (int t = 0; t < T; ++t) {
                const block_q8_K* yt = ys[t] + i;
                const signed char* q8 = (const signed char*) yt->qs + 32 * ib;
                const __vector signed char q01 = vec_xl(0, q8);
                const __vector signed char q23 = vec_xl(16, q8);
                const __vector signed short p01 = vec_add(vec_mule(g01, q01), vec_mulo(g01, q01));
                const __vector signed short p23 = vec_add(vec_mule(g23, q23), vec_mulo(g23, q23));
                vsum[t] = vec_msum(p01, lsv, vsum[t]);
                vsum[t] = vec_msum(p23, lsv, vsum[t]);
                sumi1[t] += ls * delta * ((int) yt->bsums[2 * ib] + (int) yt->bsums[2 * ib + 1]);
            }
        }
        for (int t = 0; t < T; ++t) {
            const block_q8_K* yt = ys[t] + i;
            const int sumi = hsum_i32x4(vsum[t]);
            sumf[t] += fp16_to_fp32(x[i].d) * yt->d * (sumi + IQ1S_DELTA * sumi1[t]);
        }
    }
    for (int t = 0; t < T; ++t) out[t] = sumf[t];
}

template <int T>
static void iq1_s_run_row_mt(int nb, const block_iq1_s* wr, const void* const* acts, int r,
                             float scale, float* const* out) {
    const block_q8_K* ys[T];
    for (int t = 0; t < T; ++t) ys[t] = (const block_q8_K*) acts[t];
    float v[T];
    iq1_s_row_mt_T<T>(nb, wr, ys, v);
    for (int t = 0; t < T; ++t) out[t][r] = v[t] * scale;
}

static void dot_iq1_s_q8_K_mt_p9(int n, const void* w0, size_t row_bytes, const void* const* acts, int nt,
                                 float* const* out, int r0, int r1, float scale) {
    const int nb = n / QK_K;
    const uint8_t* wb = (const uint8_t*) w0;
    for (int r = r0; r < r1; ++r) {
        const block_iq1_s* wr = (const block_iq1_s*) (wb + (size_t) r * row_bytes);
        int t = 0;
        while (t < nt) {
            const int chunk = (nt - t < 8) ? (nt - t) : 8;
            switch (chunk) {
                case 8: iq1_s_run_row_mt<8>(nb, wr, acts + t, r, scale, out + t); break;
                case 7: iq1_s_run_row_mt<7>(nb, wr, acts + t, r, scale, out + t); break;
                case 6: iq1_s_run_row_mt<6>(nb, wr, acts + t, r, scale, out + t); break;
                case 5: iq1_s_run_row_mt<5>(nb, wr, acts + t, r, scale, out + t); break;
                case 4: iq1_s_run_row_mt<4>(nb, wr, acts + t, r, scale, out + t); break;
                case 3: iq1_s_run_row_mt<3>(nb, wr, acts + t, r, scale, out + t); break;
                case 2: iq1_s_run_row_mt<2>(nb, wr, acts + t, r, scale, out + t); break;
                default: iq1_s_run_row_mt<1>(nb, wr, acts + t, r, scale, out + t); break;
            }
            t += chunk;
        }
    }
}

// ---------------- IQ1_M x Q8_K ----------------
template <int T>
static void iq1_m_row_mt_T(int nb, const block_iq1_m* STRATA_RESTRICT x,
                           const block_q8_K* const* STRATA_RESTRICT ys,
                           float* STRATA_RESTRICT out) {
    const __vector unsigned char perm_dup = {0,0,1,1,2,2,3,3, 0,0,1,1,2,2,3,3};
    const __vector unsigned char bit_mask = {0x08,0x80,0x08,0x80,0x08,0x80,0x08,0x80,
                                            0x08,0x80,0x08,0x80,0x08,0x80,0x08,0x80};
    const __vector unsigned char exp0 = {0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1};
    const __vector unsigned char exp1 = {2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
    const __vector unsigned char exp2 = {4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5};
    const __vector unsigned char exp3 = {6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7};
    const __vector unsigned char zero8 = vec_splats((unsigned char) 0);
    const __vector unsigned char shift3 = vec_splats((unsigned char) 3);
    const __vector signed char pos1 = vec_splats((signed char) 1);
    const __vector signed char neg1 = vec_splats((signed char) -1);

    float sumf[T];
    for (int t = 0; t < T; ++t) sumf[t] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint16_t* sc = (const uint16_t*) x[i].scales;
        iq1m_scale_t scale;
        scale.u16 = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        const float dscale = fp16_to_fp32(scale.f16);

        __vector signed int acc[T];
        for (int t = 0; t < T; ++t) acc[t] = vec_splats((signed int) 0);

        const uint8_t* q1 = x[i].qs;
        const uint8_t* qh = x[i].qh;
        for (int j = 0; j < QK_K / 32; j += 2) {
            __vector signed long long aux0 = { *(const int64_t*) (iq1s_grid + (q1[0] | ((qh[0] << 8) & 0x700))),
                                               *(const int64_t*) (iq1s_grid + (q1[1] | ((qh[0] << 4) & 0x700))) };
            __vector signed long long aux1 = { *(const int64_t*) (iq1s_grid + (q1[2] | ((qh[1] << 8) & 0x700))),
                                               *(const int64_t*) (iq1s_grid + (q1[3] | ((qh[1] << 4) & 0x700))) };
            __vector signed long long aux2 = { *(const int64_t*) (iq1s_grid + (q1[4] | ((qh[2] << 8) & 0x700))),
                                               *(const int64_t*) (iq1s_grid + (q1[5] | ((qh[2] << 4) & 0x700))) };
            __vector signed long long aux3 = { *(const int64_t*) (iq1s_grid + (q1[6] | ((qh[3] << 8) & 0x700))),
                                               *(const int64_t*) (iq1s_grid + (q1[7] | ((qh[3] << 4) & 0x700))) };
            const __vector signed char g0 = (__vector signed char) aux0;
            const __vector signed char g1 = (__vector signed char) aux1;
            const __vector signed char g2 = (__vector signed char) aux2;
            const __vector signed char g3 = (__vector signed char) aux3;

            const __vector unsigned char qh4 = vec_xl_len((unsigned char*) qh, 4);
            const __vector unsigned char qh8 = vec_perm(qh4, qh4, perm_dup);
            const __vector __bool char neg = vec_cmpne(vec_and(qh8, bit_mask), zero8);
            const __vector signed char d8 = vec_sel(pos1, neg1, neg);

            const __vector signed char w0 = vec_add(vec_sl(g0, shift3), vec_perm(d8, d8, exp0));
            const __vector signed char w1 = vec_add(vec_sl(g1, shift3), vec_perm(d8, d8, exp1));
            const __vector signed char w2 = vec_add(vec_sl(g2, shift3), vec_perm(d8, d8, exp2));
            const __vector signed char w3 = vec_add(vec_sl(g3, shift3), vec_perm(d8, d8, exp3));
            q1 += 8;
            qh += 4;

            const __vector signed short l1 = vec_splats((signed short) (2 * ((sc[j / 2] >> 0) & 0x7) + 1));
            const __vector signed short l2 = vec_splats((signed short) (2 * ((sc[j / 2] >> 3) & 0x7) + 1));
            const __vector signed short l3 = vec_splats((signed short) (2 * ((sc[j / 2] >> 6) & 0x7) + 1));
            const __vector signed short l4 = vec_splats((signed short) (2 * ((sc[j / 2] >> 9) & 0x7) + 1));

            for (int t = 0; t < T; ++t) {
                const block_q8_K* yt = ys[t] + i;
                const signed char* q8 = (const signed char*) yt->qs + (j / 2) * 64;
                const __vector signed char q0 = vec_xl(0, q8);
                const __vector signed char q1v = vec_xl(16, q8);
                const __vector signed char q2v = vec_xl(32, q8);
                const __vector signed char q3v = vec_xl(48, q8);
                const __vector signed short qv0 = vec_add(vec_mule(w0, q0), vec_mulo(w0, q0));
                const __vector signed short qv1 = vec_add(vec_mule(w1, q1v), vec_mulo(w1, q1v));
                const __vector signed short qv2 = vec_add(vec_mule(w2, q2v), vec_mulo(w2, q2v));
                const __vector signed short qv3 = vec_add(vec_mule(w3, q3v), vec_mulo(w3, q3v));
                acc[t] = vec_msum(qv0, l1, acc[t]);
                acc[t] = vec_msum(qv1, l2, acc[t]);
                acc[t] = vec_msum(qv2, l3, acc[t]);
                acc[t] = vec_msum(qv3, l4, acc[t]);
            }
        }
        for (int t = 0; t < T; ++t) {
            const int total = hsum_i32x4(acc[t]);
            const block_q8_K* yt = ys[t] + i;
            const float d8v = dscale * yt->d;
            sumf[t] += d8v * ((float) total * IQ1M_DELTA);
        }
    }
    for (int t = 0; t < T; ++t) out[t] = sumf[t];
}

template <int T>
static void iq1_m_run_row_mt(int nb, const block_iq1_m* wr, const void* const* acts, int r,
                             float scale, float* const* out) {
    const block_q8_K* ys[T];
    for (int t = 0; t < T; ++t) ys[t] = (const block_q8_K*) acts[t];
    float v[T];
    iq1_m_row_mt_T<T>(nb, wr, ys, v);
    for (int t = 0; t < T; ++t) out[t][r] = v[t] * scale;
}

static void dot_iq1_m_q8_K_mt_p9(int n, const void* w0, size_t row_bytes, const void* const* acts, int nt,
                                 float* const* out, int r0, int r1, float scale) {
    const int nb = n / QK_K;
    const uint8_t* wb = (const uint8_t*) w0;
    for (int r = r0; r < r1; ++r) {
        const block_iq1_m* wr = (const block_iq1_m*) (wb + (size_t) r * row_bytes);
        int t = 0;
        while (t < nt) {
            const int chunk = (nt - t < 8) ? (nt - t) : 8;
            switch (chunk) {
                case 8: iq1_m_run_row_mt<8>(nb, wr, acts + t, r, scale, out + t); break;
                case 7: iq1_m_run_row_mt<7>(nb, wr, acts + t, r, scale, out + t); break;
                case 6: iq1_m_run_row_mt<6>(nb, wr, acts + t, r, scale, out + t); break;
                case 5: iq1_m_run_row_mt<5>(nb, wr, acts + t, r, scale, out + t); break;
                case 4: iq1_m_run_row_mt<4>(nb, wr, acts + t, r, scale, out + t); break;
                case 3: iq1_m_run_row_mt<3>(nb, wr, acts + t, r, scale, out + t); break;
                case 2: iq1_m_run_row_mt<2>(nb, wr, acts + t, r, scale, out + t); break;
                default: iq1_m_run_row_mt<1>(nb, wr, acts + t, r, scale, out + t); break;
            }
            t += chunk;
        }
    }
}


// ---------------- IQ2_XXS x Q8_K ----------------
template <int T>
static void iq2_xxs_row_mt_T(int nb, const block_iq2_xxs* STRATA_RESTRICT x,
                             const block_q8_K* const* STRATA_RESTRICT ys,
                             float* STRATA_RESTRICT out) {
    const __vector unsigned char zero8 = vec_splats((unsigned char) 0);
    const __vector unsigned char bitm16 = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    const uint64_t rep = 0x0101010101010101ull;

    float sumf[T];
    for (int t = 0; t < T; ++t) sumf[t] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        __vector signed int acc[T];
        for (int t = 0; t < T; ++t) acc[t] = vec_splats((signed int) 0);

        const uint8_t* q2b = (const uint8_t*) x[i].qs;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            const uint8_t* qb = q2b + 8 * ib32;
            uint32_t a1;
            std::memcpy(&a1, qb + 4, sizeof(uint32_t));
            const int ls = 2 * (int) (a1 >> 28) + 1;

            const uint64_t g0 = iq2xxs_grid[qb[0]], g1 = iq2xxs_grid[qb[1]];
            const uint64_t g2 = iq2xxs_grid[qb[2]], g3 = iq2xxs_grid[qb[3]];
            const uint8_t s0 = ksigns_iq2xs[(a1 >> 0) & 127];
            const uint8_t s1 = ksigns_iq2xs[(a1 >> 7) & 127];
            const uint8_t s2 = ksigns_iq2xs[(a1 >> 14) & 127];
            const uint8_t s3 = ksigns_iq2xs[(a1 >> 21) & 127];

            __vector unsigned long long gp01 = { g0, g1 };
            __vector unsigned char gu01 = (__vector unsigned char) gp01;
            __vector unsigned long long su01 = { (uint64_t) s0 * rep, (uint64_t) s1 * rep };
            __vector unsigned char sm01 = (__vector unsigned char) su01;
            __vector __bool char neg01 = vec_cmpne(vec_and(sm01, bitm16), zero8);
            __vector unsigned char wu01 = vec_sel(gu01, vec_sub(zero8, gu01), neg01);
            const __vector signed char w01 = (__vector signed char) wu01;

            __vector unsigned long long gp23 = { g2, g3 };
            __vector unsigned char gu23 = (__vector unsigned char) gp23;
            __vector unsigned long long su23 = { (uint64_t) s2 * rep, (uint64_t) s3 * rep };
            __vector unsigned char sm23 = (__vector unsigned char) su23;
            __vector __bool char neg23 = vec_cmpne(vec_and(sm23, bitm16), zero8);
            __vector unsigned char wu23 = vec_sel(gu23, vec_sub(zero8, gu23), neg23);
            const __vector signed char w23 = (__vector signed char) wu23;

            const __vector signed short lsv = vec_splats((signed short) ls);
            for (int t = 0; t < T; ++t) {
                const block_q8_K* yt = ys[t] + i;
                const signed char* q8 = (const signed char*) yt->qs + 32 * ib32;
                const __vector signed char ql = vec_xl(0, q8);
                const __vector signed char qh = vec_xl(16, q8);
                const __vector signed short p01 = vec_add(vec_mule(w01, ql), vec_mulo(w01, ql));
                const __vector signed short p23 = vec_add(vec_mule(w23, qh), vec_mulo(w23, qh));
                acc[t] = vec_msum(p01, lsv, acc[t]);
                acc[t] = vec_msum(p23, lsv, acc[t]);
            }
        }
        for (int t = 0; t < T; ++t) {
            const block_q8_K* yt = ys[t] + i;
            const int bsum = hsum_i32x4(acc[t]);
            sumf[t] += fp16_to_fp32(x[i].d) * yt->d * (float) bsum;
        }
    }
    for (int t = 0; t < T; ++t) out[t] = 0.125f * sumf[t];
}

template <int T>
static void iq2_xxs_run_row_mt(int nb, const block_iq2_xxs* wr, const void* const* acts, int r,
                               float scale, float* const* out) {
    const block_q8_K* ys[T];
    for (int t = 0; t < T; ++t) ys[t] = (const block_q8_K*) acts[t];
    float v[T];
    iq2_xxs_row_mt_T<T>(nb, wr, ys, v);
    for (int t = 0; t < T; ++t) out[t][r] = v[t] * scale;
}

static void dot_iq2_xxs_q8_K_mt_p9(int n, const void* w0, size_t row_bytes, const void* const* acts, int nt,
                                   float* const* out, int r0, int r1, float scale) {
    const int nb = n / QK_K;
    const uint8_t* wb = (const uint8_t*) w0;
    for (int r = r0; r < r1; ++r) {
        const block_iq2_xxs* wr = (const block_iq2_xxs*) (wb + (size_t) r * row_bytes);
        int t = 0;
        while (t < nt) {
            const int chunk = (nt - t < 8) ? (nt - t) : 8;
            switch (chunk) {
                case 8: iq2_xxs_run_row_mt<8>(nb, wr, acts + t, r, scale, out + t); break;
                case 7: iq2_xxs_run_row_mt<7>(nb, wr, acts + t, r, scale, out + t); break;
                case 6: iq2_xxs_run_row_mt<6>(nb, wr, acts + t, r, scale, out + t); break;
                case 5: iq2_xxs_run_row_mt<5>(nb, wr, acts + t, r, scale, out + t); break;
                case 4: iq2_xxs_run_row_mt<4>(nb, wr, acts + t, r, scale, out + t); break;
                case 3: iq2_xxs_run_row_mt<3>(nb, wr, acts + t, r, scale, out + t); break;
                case 2: iq2_xxs_run_row_mt<2>(nb, wr, acts + t, r, scale, out + t); break;
                default: iq2_xxs_run_row_mt<1>(nb, wr, acts + t, r, scale, out + t); break;
            }
            t += chunk;
        }
    }
}

}  // namespace ppc_mt

namespace {
#define ENTRY_MT(T, ACT, NAME) {ppc_mt::dot_##NAME##_mt_p9, Type::T, Type::ACT, Arith::Generic, Isa::Scalar, "ppc_mt_" #NAME}
const DotMtKernel kPpcMt[] = {
    ENTRY_MT(IQ1_S, Q8_K, iq1_s_q8_K),
    ENTRY_MT(IQ1_M, Q8_K, iq1_m_q8_K),
    ENTRY_MT(IQ2_XXS, Q8_K, iq2_xxs_q8_K),
};
#undef ENTRY_MT
}  // namespace

DotMtTable ppc_dot_mt_table() noexcept { return {kPpcMt, (int) (sizeof kPpcMt / sizeof kPpcMt[0])}; }
#endif  // __POWER9_VECTOR__


namespace {
#define ENTRY(T, ACT, NAME) {generic::dot_##NAME##_generic, Type::T, Type::ACT, Arith::Generic, Isa::Scalar, "generic_" #NAME}
const DotKernel kGeneric[] = {
    ENTRY(Q2_0, Q8_0, q2_0_q8_0),   ENTRY(Q4_0, Q8_0, q4_0_q8_0),   ENTRY(Q4_1, Q8_1, q4_1_q8_1),   ENTRY(Q5_0, Q8_0, q5_0_q8_0),
    ENTRY(Q5_1, Q8_1, q5_1_q8_1),   ENTRY(Q8_0, Q8_0, q8_0_q8_0),   ENTRY(IQ4_NL, Q8_0, iq4_nl_q8_0), ENTRY(MXFP4, Q8_0, mxfp4_q8_0),
    ENTRY(NVFP4, Q8_0, nvfp4_q8_0), ENTRY(Q2_K, Q8_K, q2_K_q8_K),   ENTRY(Q3_K, Q8_K, q3_K_q8_K),   ENTRY(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY(Q5_K, Q8_K, q5_K_q8_K),   ENTRY(Q6_K, Q8_K, q6_K_q8_K),   ENTRY(IQ1_S, Q8_K, iq1_s_q8_K),  ENTRY(IQ1_M, Q8_K, iq1_m_q8_K),
    ENTRY(IQ2_XXS, Q8_K, iq2_xxs_q8_K), ENTRY(IQ2_XS, Q8_K, iq2_xs_q8_K), ENTRY(IQ2_S, Q8_K, iq2_s_q8_K), ENTRY(IQ3_XXS, Q8_K, iq3_xxs_q8_K),
    ENTRY(IQ3_S, Q8_K, iq3_s_q8_K), ENTRY(IQ4_XS, Q8_K, iq4_xs_q8_K),
};
#undef ENTRY
}  // namespace

DotTable generic_dot_table() noexcept { return {kGeneric, (int) (sizeof kGeneric / sizeof kGeneric[0])}; }

void dot_ref(Type w, int n, float* s, const void* wrow, const void* act) {
    for (const DotKernel& k : kGeneric)
        if (k.weight == w) {
            k.fn(n, s, wrow, act);
            return;
        }
    std::abort();
}

}  // namespace strata::quant
