/*
 * kome_fixed.c - Pure integer / fixed-point implementation of kome-min.tts
 * Zero <math.h>, zero float/double! Designed for X68000 (68000) & MSX2 (Z80).
 *
 * Key features:
 *  - 3-bit weights (w1/w2) use multiply-free shift-and-add accumulation
 *  - Q10 activations (int16_t), Q12/Q14 weights/scales (int16_t), Q15 FFT
 *  - Configurable output sample rate: 24000 / 15625 (X68k ADPCM) / 12000 / 8000 Hz
 *
 * Build: gcc -O2 -Wall -o kome_fixed.exe src/kome_fixed.c
 * Run:   ./kome_fixed.exe [out.wav] [sample_rate]
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_fixed.h"
#include "lut_fixed.h"

#define MIO_MID_Q12 3187 /* 0.778 * 4096 */

static const char *SYMBOLS[KOME_VOCAB] = {
    "<pad>", "<bos>", "<eos>", "<sp>", "<unk>", "_", "?", "!",
    "a", "i", "u", "e", "o", "A", "I", "U", "E", "O",
    "k", "g", "s", "z", "t", "d", "n", "h", "b", "p", "m", "y", "r", "w",
    "f", "j", "v", "N", "cl", "sh", "ch", "ts",
    "ky", "gy", "hy", "by", "py", "my", "ny", "ry", "fy", "ty", "dy", "kw", "gw",
    "", "", ""
};

static int find_symbol(const char *s) {
    for (int i = 0; i < KOME_VOCAB; i++) {
        if (SYMBOLS[i][0] && strcmp(SYMBOLS[i], s) == 0) return i;
    }
    return 4;
}

/* ---- Integer math helpers (no <math.h>) ---- */

static inline int16_t sat16(int32_t x) {
    if (x > 32767) return 32767;
    if (x < -32768) return -32768;
    return (int16_t)x;
}

static uint32_t isqrt32(uint32_t n) {
    uint32_t res = 0;
    uint32_t bit = 1UL << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

/* sin/cos from 512-entry LUT: idx in 0..511 -> Q15 */
static inline int16_t lut_sin(int idx) { return LUT_SIN512[idx & 511]; }
static inline int16_t lut_cos(int idx) { return LUT_SIN512[(idx + 128) & 511]; }

/* Linearly interpolated sin(2*pi * phase_q24 / 2^24) in Q15 (eliminates Dirichlet spikes) */
static inline int32_t lut_sin_q24(uint32_t phase_q24) {
    uint32_t p = phase_q24 & 0x00FFFFFFUL;
    int idx = (int)(p >> 15);           /* 0..511 */
    int32_t frac = (int32_t)(p & 0x7FFF); /* 0..32767 */
    int32_t s0 = LUT_SIN512[idx];
    int32_t s1 = LUT_SIN512[(idx + 1) & 511];
    return s0 + (((s1 - s0) * frac) >> 15);
}

static inline int32_t lut_cos_q24(uint32_t phase_q24) {
    return lut_sin_q24(phase_q24 + 0x00400000UL); /* +0.25 cycle */
}

/*
 * exp(x_q12) -> returns result in Q(out_q) format (clamped to int32_t).
 * Uses exp(x) = 2^(x / ln2), where 1/ln2 = 1.44269504 = 23637 / 16384.
 */
static int32_t exp_q12_to_q(int32_t x_q12, int out_q) {
    /* Clamp x to [-14.0, +6.0] in Q12 */
    if (x_q12 < -14 * 4096) x_q12 = -14 * 4096;
    if (x_q12 >   6 * 4096) x_q12 =   6 * 4096;
    /* y_q8 = x_q12 * (1/ln2) / 16  => Q8 (1.0 = 256) */
    int32_t y_q8 = (int32_t)(((int64_t)x_q12 * 23637LL) >> 18);
    int32_t ip = y_q8 >> 8; /* arithmetic right shift (floor) */
    int32_t fp = y_q8 & 255;
    uint32_t base = LUT_EXP2_FRAC[fp]; /* Q15 */
    int shift = 15 - out_q - ip;
    if (shift >= 31) return 0;
    if (shift >= 0) return (int32_t)(base >> shift);
    if (shift < -15) return 0x7FFFFFFF;
    return (int32_t)(base << (-shift));
}

/* ---- Fixed-point NN primitives (activations in Q10: 1.0 = 1024) ---- */

static void rms_norm_q10(const int16_t *in, int16_t *out, int n, int d) {
    for (int i = 0; i < n; i++) {
        const int16_t *r = in + i * d;
        int16_t *o = out + i * d;
        uint32_t sum = 0;
        /* Shift right by 2 (Q10 -> Q8) before squaring so sum NEVER overflows uint32_t! */
        for (int j = 0; j < d; j++) {
            int32_t v = r[j] >> 2;
            sum += (uint32_t)(v * v);
        }
        /* mean_sq in Q16; rms in Q8 */
        uint32_t mean_sq = sum / (uint32_t)d + 1;
        uint32_t rms_q8 = isqrt32(mean_sq);
        if (rms_q8 < 1) rms_q8 = 1;
        /* scale in Q12: (256 * 4096) / rms_q8 */
        int32_t inv = (int32_t)(1048576UL / rms_q8);
        for (int j = 0; j < d; j++) {
            o[j] = sat16(((int32_t)r[j] * inv) >> 12);
        }
    }
}

/*
 * Multiply-free 3-bit weight accumulation!
 * q in 0..7 represents signed odd integer w2 = 2*q - 7 in {-7,-5,-3,-1,+1,+3,+5,+7}.
 * Returns x * w2 using only shifts and adds (no hardware multiply needed).
 */
static inline int32_t mul_3bit_odd(int32_t x, uint8_t q) {
    switch (q) {
        case 0: return -((x << 3) - x); /* -7x */
        case 1: return -((x << 2) + x); /* -5x */
        case 2: return -((x << 1) + x); /* -3x */
        case 3: return -x;              /* -1x */
        case 4: return  x;              /* +1x */
        case 5: return  (x << 1) + x;   /* +3x */
        case 6: return  (x << 2) + x;   /* +5x */
        default: return (x << 3) - x;   /* +7x */
    }
}

/*
 * (n, k) [Q10] x (k, m) [3-bit packed + Q14 half-scale per col] -> (n, m) [Q10]
 */
static void matmul_3bit_q10(
    const int16_t *a, int n, int k,
    const uint8_t *wq, const int16_t *ws_q14, int m,
    int16_t *out, int relu
) {
    int32_t acc[KOME_EX]; /* max m is KOME_EX (96) */
    for (int i = 0; i < n; i++) {
        const int16_t *ar = a + i * k;
        int16_t *yr = out + i * m;
        memset(acc, 0, (size_t)m * sizeof(int32_t));
        for (int j = 0; j < k; j++) {
            int32_t xv = ar[j];
            if (xv == 0) continue;
            int base = j * m;
            for (int c = 0; c < m; c += 2) {
                uint8_t byte = wq[(base + c) >> 1];
                acc[c]     += mul_3bit_odd(xv, byte & 0x07);
                acc[c + 1] += mul_3bit_odd(xv, (byte >> 4) & 0x07);
            }
        }
        for (int c = 0; c < m; c++) {
            int32_t v = (int32_t)(((int64_t)acc[c] * (int64_t)ws_q14[c]) >> 14);
            if (relu && v < 0) v = 0;
            yr[c] = sat16(v);
        }
    }
}

/*
 * (n, k) [Q10] x (k, m) [4-bit packed + Q14 half-scale per col] -> (n, m) [Q12]
 */
static void matmul_4bit_to_q12(
    const int16_t *a, int n, int k,
    const uint8_t *wq, const int16_t *ws_q14, int m,
    int16_t *out
) {
    int32_t acc[KOME_OUT];
    for (int i = 0; i < n; i++) {
        const int16_t *ar = a + i * k;
        int16_t *yr = out + i * m;
        memset(acc, 0, (size_t)m * sizeof(int32_t));
        for (int j = 0; j < k; j++) {
            int32_t xv = ar[j];
            if (xv == 0) continue;
            int base = j * m;
            for (int c = 0; c < m; c++) {
                int idx = base + c;
                uint8_t byte = wq[idx >> 1];
                int32_t q = (idx & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
                int32_t w2 = (q << 1) - 15; /* -15..+15 */
                acc[c] += xv * w2;
            }
        }
        for (int c = 0; c < m; c++) {
            /* acc is Q10 * w2, ws is Q14 -> shift by 12 gives Q12 */
            int32_t v = (int32_t)(((int64_t)acc[c] * (int64_t)ws_q14[c]) >> 12);
            yr[c] = sat16(v);
        }
    }
}

static void run_flow_q10(
    const int16_t *g_q12, const int16_t *b_q12,
    const int16_t *dw_q12,
    const uint8_t *w1_q, const int16_t *w1_s,
    const uint8_t *w2_q, const int16_t *w2_s,
    int loops, int16_t *h, int n
) {
    const int d = KOME_D;
    const int ex = KOME_EX;
    int16_t *r = (int16_t *)malloc((size_t)n * d * sizeof(int16_t));
    int16_t *y = (int16_t *)malloc((size_t)n * d * sizeof(int16_t));
    int16_t *a = (int16_t *)malloc((size_t)n * ex * sizeof(int16_t));
    int16_t *z = (int16_t *)malloc((size_t)n * d * sizeof(int16_t));

    for (int t = 0; t < loops; t++) {
        int far = 1 << (t % 3);
        rms_norm_q10(h, r, n, d);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < d; j++) {
                /* r[Q10] * g[Q12] >> 12 -> Q10, + b[Q12] >> 2 -> Q10 */
                int32_t v = (((int32_t)r[i * d + j] * g_q12[t * d + j]) >> 12) + (b_q12[t * d + j] >> 2);
                r[i * d + j] = sat16(v);
            }
        }
        /* Depthwise Conv1D (k=7) */
        for (int i = 0; i < n; i++) {
            int32_t sum[KOME_D];
            memset(sum, 0, sizeof(sum));
            for (int k = 0; k < 7; k++) {
                int s = i + (k - 3) * far;
                if (s < 0 || s >= n) continue;
                const int16_t *src = r + s * d;
                const int16_t *wt = dw_q12 + k * d;
                for (int j = 0; j < d; j++) sum[j] += (int32_t)src[j] * (int32_t)wt[j];
            }
            for (int j = 0; j < d; j++) y[i * d + j] = sat16(sum[j] >> 12);
        }
        matmul_3bit_q10(y, n, d, w1_q, w1_s, ex, a, 1);
        matmul_3bit_q10(a, n, ex, w2_q, w2_s, d, z, 0);
        for (int i = 0; i < n * d; i++) h[i] = sat16((int32_t)h[i] + z[i]);
    }
    rms_norm_q10(h, r, n, d);
    memcpy(h, r, (size_t)n * d * sizeof(int16_t));

    free(r); free(y); free(a); free(z);
}

/* ---- Fixed-point Radix-2 FFT (Q15 / int32_t working arrays) ---- */

static void fft_fixed(int32_t *re, int32_t *im, int n, int scale_per_stage) {
    /* Bit-reversal */
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            int32_t t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    int step_lut = 512 / n; /* LUT_SIN512 has 512 entries */
    for (int h = 1, st = n >> 1; h < n; h <<= 1, st >>= 1) {
        for (int i = 0; i < n; i += (h << 1)) {
            for (int j = 0; j < h; j++) {
                int a = i + j;
                int b = a + h;
                int idx = (j * st * step_lut) & 511;
                int32_t cw = lut_cos(idx);
                int32_t sw = -lut_sin(idx);
                int32_t x = (int32_t)(((int64_t)re[b] * cw - (int64_t)im[b] * sw) >> 15);
                int32_t y = (int32_t)(((int64_t)re[b] * sw + (int64_t)im[b] * cw) >> 15);
                int32_t ra = re[a], ia = im[a];
                if (scale_per_stage) {
                    re[b] = (ra - x) >> 1;
                    im[b] = (ia - y) >> 1;
                    re[a] = (ra + x) >> 1;
                    im[a] = (ia + y) >> 1;
                } else {
                    re[b] = ra - x;
                    im[b] = ia - y;
                    re[a] = ra + x;
                    im[a] = ia + y;
                }
            }
        }
    }
}

/* Simple 32-bit xorshift LFSR for approximate Gaussian noise (sum of 4 uniforms) */
static uint32_t lfsr_next(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

/* Returns approximate N(0, 1) in Q12 (1.0 = 4096) */
static int16_t fast_gauss_q12(uint32_t *st) {
    /* Sum 4 signed 12-bit uniforms in [-2048..+2047]: var = 4 * (4096^2 / 12) => std = 2365.
     * Scale by 4096/2365 ~= 1.732 -> (sum * 14190) >> 13 */
    int32_t s = 0;
    for (int k = 0; k < 4; k++) {
        int32_t u = (int32_t)(lfsr_next(st) & 0xFFF) - 2048;
        s += u;
    }
    return (int16_t)((s * 14190) >> 13);
}

/* ---- Fixed-point vocoder supporting 24000 / 15625 / 12000 / 8000 Hz ---- */

static void shape_filter_fixed(
    const int16_t *src_q12, int len,
    int n_fft, int hop_fft, int sr,
    const int16_t *v_q12, int t_all, int is_noise,
    int32_t *out_q12
) {
    int h = n_fft >> 1;
    int cep_n = is_noise ? 256 : 512;
    int cep_h = cep_n >> 1;
    int hop_frame = (256 * sr + 12000) / 24000;

    int32_t *acc = (int32_t *)calloc((size_t)(len + 2 * n_fft), sizeof(int32_t));
    int32_t *wsum = (int32_t *)calloc((size_t)(len + 2 * n_fft), sizeof(int32_t));
    int32_t a[512], b[512], x[512], y[512];
    int16_t win[512];
    int win_step = 512 / n_fft;
    for (int i = 0; i < n_fft; i++) {
        /* 0.5 - 0.5*cos(2*pi*i/n) in Q14 (0..16384) */
        win[i] = (int16_t)((32768 - lut_cos(i * win_step)) >> 2);
    }

    int pieces = len / hop_fft + 3;
    for (int j = 0; j < pieces; j++) {
        int at = j * hop_fft;
        memset(a, 0, (size_t)cep_n * sizeof(int32_t));
        memset(b, 0, (size_t)cep_n * sizeof(int32_t));

        /* Map piece index j (at target sr) back to original frame index (at 24kHz) */
        if (!is_noise) {
            /* Original voiced piece rate is 2 per frame (hop=128 at 24kHz) */
            int s = (int)(((int64_t)j * hop_fft * 2) / hop_frame);
            if (s > 2 * t_all - 1) s = 2 * t_all - 1;
            int p = s >> 1;
            int q = ((s + 1) >> 1) < (t_all - 1) ? ((s + 1) >> 1) : (t_all - 1);
            for (int i = 0; i < 80; i++) {
                int32_t avg = ((int32_t)v_q12[p * KOME_OUT + 1 + i] + v_q12[q * KOME_OUT + 1 + i]) >> 1;
                a[i] = (avg * LUT_LIFT80[i]) >> 14; /* Q12 */
            }
            for (int i = 0; i < 16; i++) {
                int32_t avg = ((int32_t)v_q12[p * KOME_OUT + 81 + i] + v_q12[q * KOME_OUT + 81 + i]) >> 1;
                a[511 - i] = (avg * LUT_LIFT_P16[i]) >> 14; /* Q12 */
            }
            a[0] += v_q12[p * KOME_OUT + 97 + (s & 1)];
        } else {
            int s = (int)(((int64_t)j * hop_fft * 4) / hop_frame);
            if (s > 4 * t_all - 1) s = 4 * t_all - 1;
            int p = s >> 2;
            for (int i = 0; i < 32; i++) {
                a[i] = ((int32_t)v_q12[p * KOME_OUT + 99 + i] * LUT_LIFT80[i]) >> 14;
            }
            a[0] += v_q12[p * KOME_OUT + 131 + (s & 3)];
        }
        /* Cepstrum FFT without scaling: output stays Q12 */
        fft_fixed(a, b, cep_n, 0);

        /* Windowed source FFT (no scaling -> Q12 * Q14 >> 14 = Q12) */
        for (int i = 0; i < n_fft; i++) {
            int s = at + i;
            if (s >= h && s - h < len) {
                x[i] = ((int32_t)src_q12[s - h] * win[i]) >> 14;
            } else {
                x[i] = 0;
            }
            y[i] = 0;
        }
        fft_fixed(x, y, n_fft, 0);

        /* Spectral multiply: map bin i (0..h at target sr) -> bin k (0..cep_h at 24kHz) */
        for (int i = 0; i <= h; i++) {
            int k = (int)(((int64_t)i * cep_h * sr) / ((int64_t)h * 24000));
            if (k > cep_h) k = cep_h;
            /* Gain g = exp(a[k]) in Q10 (max exp(6) ~= 403 -> fits in int32 easily) */
            int32_t g_q10 = exp_q12_to_q(a[k], 10);
            /* Phase angle b[k] is in radians (Q12): convert to 512-step index:
             * idx = b_q12 * 512 / (2*pi*4096) = b_q12 / 50.26548 ~= (b_q12 * 1304) >> 16 */
            int ph = (int)((b[k] * 1304) >> 16) & 511;
            int32_t c_q10 = (int32_t)(((int64_t)g_q10 * lut_cos(ph)) >> 15);
            int32_t s_q10 = (int32_t)(((int64_t)g_q10 * lut_sin(ph)) >> 15);
            int32_t r = (int32_t)(((int64_t)x[i] * c_q10 - (int64_t)y[i] * s_q10) >> 10);
            int32_t m = (i > 0 && i < h) ? (int32_t)(((int64_t)x[i] * s_q10 + (int64_t)y[i] * c_q10) >> 10) : 0;
            x[i] = r;
            y[i] = -m;
            if (i > 0 && i < h) { x[n_fft - i] = r; y[n_fft - i] = m; }
        }
        /* IFFT with per-stage scaling (divides by n_fft automatically!) */
        fft_fixed(x, y, n_fft, 1);

        for (int i = 0; i < n_fft; i++) {
            acc[at + i]  += (x[i] * win[i]) >> 14;
            wsum[at + i] += ((int32_t)win[i] * win[i]) >> 14;
        }
    }

    for (int i = 0; i < len; i++) {
        int32_t ws = wsum[h + i];
        out_q12[i] = (ws > 0) ? (int32_t)(((int64_t)acc[h + i] << 14) / ws) : 0;
    }

    free(acc);
    free(wsum);
}

static int16_t *vocode_fixed(const int16_t *v_q12, int t_all, int sr, int *out_len) {
    int hop_frame = (256 * sr + 12000) / 24000;
    int len = t_all * hop_frame;
    *out_len = len;

    int16_t *pulse = (int16_t *)malloc((size_t)len * sizeof(int16_t));
    uint32_t phase_q24 = 0; /* 1.0 cycle = 1 << 24 */

    for (int t = 0; t < t_all; t++) {
        /* f0 = 200 * exp(v[t, 0]), clamped to [50, 1100] Hz */
        int32_t e0 = exp_q12_to_q(v_q12[t * KOME_OUT], 10);
        int32_t f0_a = (200 * e0) >> 10;
        if (f0_a < 50) f0_a = 50;
        if (f0_a > 1100) f0_a = 1100;

        int tn = (t + 1 < t_all) ? t + 1 : t_all - 1;
        int32_t e1 = exp_q12_to_q(v_q12[tn * KOME_OUT], 10);
        int32_t f0_b = (200 * e1) >> 10;
        if (f0_b < 50) f0_b = 50;
        if (f0_b > 1100) f0_b = 1100;

        for (int i = 0; i < hop_frame; i++) {
            /* Linear interp of f0 in Q8 */
            int32_t f_q8 = ((f0_a * (hop_frame - i) + f0_b * i) << 8) / hop_frame;
            if (f_q8 < 50 * 256) f_q8 = 50 * 256;
            /* phase += f / sr in Q24 */
            uint32_t dph = (uint32_t)(((uint64_t)f_q8 << 16) / (uint32_t)sr);
            phase_q24 = (phase_q24 + dph) & 0x00FFFFFFUL;

            /* h = 0.47 * sr / f (number of harmonics below Nyquist) */
            int32_t h_q8 = (int32_t)(((int64_t)(sr * 120) << 8) / f_q8); /* 120/256 ~= 0.46875 */
            if (h_q8 < 256) h_q8 = 256;
            int32_t nh = h_q8 >> 8;
            int32_t frac = h_q8 & 255;

            /* Dirichlet kernel: sin((nh+0.5)*th) / (2*sin(th/2)) - 0.5 */
            int32_t d_q15 = lut_sin_q24(phase_q24 >> 1) << 1; /* 2*sin(th/2) in Q15 */
            int32_t s_q12;
            if (d_q15 > -64 && d_q15 < 64) {
                s_q12 = nh << 12;
            } else {
                uint32_t num_ph = (uint32_t)(((uint64_t)phase_q24 * (uint64_t)(2 * nh + 1)) >> 1);
                int32_t num_q15 = lut_sin_q24(num_ph);
                s_q12 = (int32_t)(((int64_t)num_q15 << 12) / d_q15) - 2048;
            }
            /* + (h - nh) * cos((nh+1)*th) */
            uint32_t c_ph = (uint32_t)((uint64_t)phase_q24 * (uint64_t)(nh + 1));
            int32_t extra_q12 = (frac * lut_cos_q24(c_ph)) >> 11;
            int32_t total_q12 = s_q12 + extra_q12;

            /* * sqrt(2 / h) -> sqrt((2 << 24) / h_q8) in Q8 */
            uint32_t norm_q8 = isqrt32((uint32_t)((2ULL << 24) / (uint32_t)h_q8));
            pulse[t * hop_frame + i] = sat16((total_q12 * (int32_t)norm_q8) >> 8);
        }
    }

    int v_fft = (sr >= 20000) ? 512 : 256;
    int v_hop = v_fft >> 2;
    int n_fft = (sr >= 20000) ? 256 : 128;
    int n_hop = n_fft >> 2;

    int32_t *out_q12 = (int32_t *)malloc((size_t)len * sizeof(int32_t));
    shape_filter_fixed(pulse, len, v_fft, v_hop, sr, v_q12, t_all, 0, out_q12);

    int16_t *noise = (int16_t *)malloc((size_t)len * sizeof(int16_t));
    int32_t *hiss_q12 = (int32_t *)malloc((size_t)len * sizeof(int32_t));
    uint32_t rng = 0x12345678UL;
    for (int i = 0; i < len; i++) noise[i] = fast_gauss_q12(&rng);
    shape_filter_fixed(noise, len, n_fft, n_hop, sr, v_q12, t_all, 1, hiss_q12);

    /* Combine and normalize to int16 PCM */
    int32_t peak = 1;
    for (int i = 0; i < len; i++) {
        out_q12[i] += hiss_q12[i];
        int32_t a = out_q12[i] < 0 ? -out_q12[i] : out_q12[i];
        if (a > peak) peak = a;
    }
    int16_t *pcm = (int16_t *)malloc((size_t)len * sizeof(int16_t));
    /* Target peak ~ 30000 */
    int32_t gain_q12 = (30000LL << 12) / peak;
    for (int i = 0; i < len; i++) {
        pcm[i] = sat16((int32_t)(((int64_t)out_q12[i] * gain_q12) >> 12));
    }

    free(pulse); free(out_q12); free(noise); free(hiss_q12);
    return pcm;
}

/* ---- Full fixed-point synthesis ---- */

static void unpack_embed_row_q10(const uint8_t *wq, const int16_t *ws_q14, int row, int d, int16_t *out) {
    int base = row * d;
    int32_t s = ws_q14[row]; /* Q14 half-scale */
    for (int j = 0; j < d; j++) {
        int idx = base + j;
        uint8_t byte = wq[idx >> 1];
        int32_t q = (idx & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
        int32_t w2 = (q << 1) - 15;
        /* w2 * s_q14 >> 4 -> Q10 */
        out[j] = sat16((w2 * s) >> 4);
    }
}

static int16_t *synthesize_fixed(const int *ids, const int *pitch, int n_tok, int sr, int *out_len) {
    const int d = KOME_D;
    int16_t *h = (int16_t *)malloc((size_t)n_tok * d * sizeof(int16_t));
    int16_t tok_r[KOME_D], pit_r[KOME_D];
    for (int i = 0; i < n_tok; i++) {
        unpack_embed_row_q10(W_tok_q, W_tok_s, ids[i], d, tok_r);
        unpack_embed_row_q10(W_pit_q, W_pit_s, pitch[i], d, pit_r);
        for (int j = 0; j < d; j++) {
            h[i * d + j] = sat16((int32_t)tok_r[j] + pit_r[j] + (W_v1[j] >> 2));
        }
    }

    int16_t *e = (int16_t *)malloc((size_t)n_tok * d * sizeof(int16_t));
    rms_norm_q10(h, e, n_tok, d);
    run_flow_q10(W_enc_g, W_enc_b, W_enc_dw_0, W_enc_w1_0_q, W_enc_w1_0_s, W_enc_w2_0_q, W_enc_w2_0_s, KOME_EL, e, n_tok);

    int16_t *u_q12 = (int16_t *)malloc((size_t)n_tok * 2 * sizeof(int16_t));
    matmul_4bit_to_q12(e, n_tok, d, W_dur_q, W_dur_s, 2, u_q12);

    int *durs = (int *)malloc((size_t)n_tok * sizeof(int));
    int total_frames = 0;
    for (int i = 0; i < n_tok; i++) {
        int id = ids[i];
        int on = (id == 1 || id == 2 || id == 4 || id >= 8 || ((int32_t)u_q12[i * 2 + 1] + W_durb[1] > 0));
        int t = 0;
        if (on) {
            int32_t val = (int32_t)u_q12[i * 2] + W_durb[0];
            if (val < 0) val = 0;
            if (val > 6 * 4096) val = 6 * 4096;
            /* expm1(val) in Q8 -> round to int */
            int32_t em1_q8 = exp_q12_to_q(val, 8) - 256;
            t = (em1_q8 + 128) >> 8;
            if (t < 1) t = 1;
            if (t > 127) t = 127;
        }
        durs[i] = t;
        total_frames += t;
    }

    int16_t *x = (int16_t *)malloc((size_t)total_frames * d * sizeof(int16_t));
    int frame = 0;
    for (int i = 0; i < n_tok; i++) {
        int t = durs[i];
        for (int k = 0; k < t; k++) {
            int32_t r_q12 = ((2 * k + 1) * 2048) / t;
            int edge = k < (t - 1 - k) ? k : (t - 1 - k);
            if (edge > 8) edge = 8;
            int32_t f_q12[4] = { r_q12, 4096 - r_q12, LUT_LOG1P_Q12[t], edge * 512 };
            for (int j = 0; j < d; j++) {
                int32_t pos_q10 = 0;
                for (int q = 0; q < 4; q++) pos_q10 += (f_q12[q] * W_pos[q * d + j]) >> 14;
                x[frame * d + j] = sat16((int32_t)e[i * d + j] + (W_v2[j] >> 2) + pos_q10);
            }
            frame++;
        }
    }

    int16_t *dec_h = (int16_t *)malloc((size_t)total_frames * d * sizeof(int16_t));
    rms_norm_q10(x, dec_h, total_frames, d);
    run_flow_q10(W_dec_g, W_dec_b, W_dec_dw_0, W_dec_w1_0_q, W_dec_w1_0_s, W_dec_w2_0_q, W_dec_w2_0_s, KOME_DL, dec_h, total_frames);

    int16_t *v_q12 = (int16_t *)malloc((size_t)total_frames * KOME_OUT * sizeof(int16_t));
    matmul_4bit_to_q12(dec_h, total_frames, d, W_out_q, W_out_s, KOME_OUT, v_q12);
    for (int i = 0; i < total_frames; i++) {
        int16_t *row = v_q12 + i * KOME_OUT;
        for (int k = 0; k < KOME_OUT; k++) {
            int32_t tmp = (int32_t)row[k] + W_outb[k];
            row[k] = sat16(((tmp * W_std[k]) >> 12) + W_mean[k]);
        }
    }

    int16_t *pcm = vocode_fixed(v_q12, total_frames, sr, out_len);
    printf("Fixed-point %d Hz: %d tokens -> %d frames -> %d samples\n", sr, n_tok, total_frames, *out_len);

    free(h); free(e); free(u_q12); free(durs); free(x); free(dec_h); free(v_q12);
    return pcm;
}

static void write_wav_i16(const char *path, const int16_t *pcm, int len, int sr) {
    FILE *fp = fopen(path, "wb");
    if (!fp) { perror(path); exit(1); }
    uint32_t data_size = (uint32_t)len * 2;
    uint32_t riff_size = 36 + data_size;
    uint16_t fmt = 1, ch = 1, bits = 16, align = 2;
    uint32_t fmt_size = 16, sample_rate = (uint32_t)sr, byte_rate = (uint32_t)sr * 2;

    fwrite("RIFF", 1, 4, fp); fwrite(&riff_size, 4, 1, fp); fwrite("WAVE", 1, 4, fp);
    fwrite("fmt ", 1, 4, fp); fwrite(&fmt_size, 4, 1, fp); fwrite(&fmt, 2, 1, fp);
    fwrite(&ch, 2, 1, fp);    fwrite(&sample_rate, 4, 1, fp); fwrite(&byte_rate, 4, 1, fp);
    fwrite(&align, 2, 1, fp); fwrite(&bits, 2, 1, fp);
    fwrite("data", 1, 4, fp); fwrite(&data_size, 4, 1, fp);
    fwrite(pcm, 2, (size_t)len, fp);
    fclose(fp);
    printf("Wrote %s\n", path);
}

static int parse_phonemes(const char *str, int *ids, int *pitch, int max_n) {
    char buf[2048];
    strncpy(buf, str, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    int n = 0;
    ids[n] = find_symbol("<bos>"); pitch[n] = 0; n++;
    char *tok = strtok(buf, " \t\r\n");
    while (tok && n < max_n - 1) {
        char *slash = strchr(tok, '/');
        int p = 0;
        if (slash) { *slash = '\0'; p = atoi(slash + 1); }
        ids[n] = find_symbol(tok);
        pitch[n] = p;
        n++;
        tok = strtok(NULL, " \t\r\n");
    }
    ids[n] = find_symbol("<eos>"); pitch[n] = 0; n++;
    return n;
}

int main(int argc, char **argv) {
    const char *out_path = (argc > 1) ? argv[1] : "out_fixed_15k.wav";
    int sr = (argc > 2) ? atoi(argv[2]) : 15625;
    const char *sample = (argc > 3) ? argv[3] :
        "h/1 a/1 j/2 i/2 m/2 e/2 m/3 a/3 sh/1 I/1 t/1 e/1 _/0 "
        "w/1 a/1 t/2 a/2 sh/2 i/2 w/2 a/2 _/0 "
        "t/1 o/1 t/2 e/2 m/2 o/2 <sp>/0 "
        "ch/1 i/1 i/2 s/2 a/2 n/2 a/2 <sp>/0 "
        "o/1 N/2 s/2 e/2 e/2 g/3 o/3 o/1 s/1 e/1 e/1 d/1 e/1 s/1 U/1";

    int ids[256], pitch[256];
    int n = parse_phonemes(sample, ids, pitch, 256);
    int len = 0;
    int16_t *pcm = synthesize_fixed(ids, pitch, n, sr, &len);
    write_wav_i16(out_path, pcm, len, sr);
    free(pcm);
    return 0;
}
