/*
 * kome_x68k.c - High-speed MC68000 v3 kome-min.tts for SHARP X68000 / Z / Z2
 *
 * v3 Speedups over v2 (target: ~3-5x faster on 10MHz MC68000):
 *  1. Cepstrum FFT cached ONCE per frame (instead of 2.6x voiced + 5.2x noise)
 *  2. 50% overlap-add (hop = N/2, COLA Hann window: 1/2 as many FFT/IFFT calls!)
 *  3. Multiply-free FFT stage 1 (h=1) & stage 2 (h=2) (25% fewer MULS.W in FFT)
 *  4. 16-bit int16_t accumulators in matvec_3bit_q10 (halves 68000 bus traffic!)
 *  5. Incremental phase stepping for Dirichlet kernel (eliminates 334 __mulsi3/frame)
 *  6. Optional -10k (10.417 kHz ADPCM mode 3) for ~1.5x extra speedup
 *
 * Usage on X68000:
 *   kome68k.x                    (short ~1.3s greeting @ 15.625 kHz)
 *   kome68k.x -10k               (short greeting @ 10.417 kHz, fastest!)
 *   kome68k.x -long              (5 sec demo sentence @ 15.625 kHz)
 *   kome68k.x "h/1 a/1 sh/2 i/2" (custom phoneme/pitch string)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __m68k__
#include <x68k/iocs.h>
#endif

#include "model_fixed.h"
#include "model_x68k_w.h"
#include "lut_fixed.h"
#include "yomi_sjis.h"
#include "kana_to_phonemes.h"

#define MAX_TOKENS     96
#define ADPCM_BUF_SIZE 65000

static inline int32_t muls16(int16_t a, int16_t b) {
    return (int32_t)a * (int32_t)b;
}

/* Hardware 32-bit / 16-bit signed divide on MC68000 (avoids __divsi3) */
static inline int16_t divs16(int32_t num, int16_t den) {
#ifdef __m68k__
    int32_t d = num;
    __asm__ ("divs.w %1,%0" : "+d" (d) : "dm" (den));
    return (int16_t)d;
#else
    return (int16_t)(num / den);
#endif
}

static const uint8_t DEC_FAR[KOME_DL]   = { 1, 2, 4, 1, 2, 4, 1, 2 };
static const uint8_t DEC_RAD[KOME_DL]   = { 3, 6, 12, 3, 6, 12, 3, 6 };
static const uint8_t DEC_R_OFF[KOME_DL] = { 0, 7, 20, 45, 52, 65, 90, 97 };
static const uint8_t DEC_H_OFF[KOME_DL] = { 0, 4, 11, 24, 28, 35, 48, 52 };
#define DEC_R_SLOTS 110
#define DEC_H_SLOTS 59
#define DEC_LATENCY 51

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

/* ==========================================================================
 * OKI MSM6258V 4-bit ADPCM Encoder
 * ========================================================================== */
static const int16_t ADPCM_STEP[49] = {
      16,   17,   19,   21,   23,   25,   28,   31,   34,   37,
      41,   45,   50,   55,   60,   66,   73,   80,   88,   97,
     107,  118,  130,  143,  157,  173,  190,  209,  230,  253,
     279,  307,  337,  371,  408,  449,  494,  544,  598,  658,
     724,  796,  876,  963, 1060, 1166, 1282, 1411, 1552
};
static const int8_t ADPCM_DIFF[8] = { -1, -1, -1, -1, 2, 4, 6, 8 };

typedef struct {
    int16_t  est;
    int8_t   step_idx;
    uint8_t  nibble_hi;
    uint8_t  cur_byte;
    uint32_t out_bytes;
    uint8_t  buf[ADPCM_BUF_SIZE];
} AdpcmEnc;

static AdpcmEnc g_adpcm;

static void adpcm_init(AdpcmEnc *e) {
    e->est = 0; e->step_idx = 0; e->nibble_hi = 0; e->cur_byte = 0; e->out_bytes = 0;
}

static void adpcm_push_pcm16(AdpcmEnc *e, const int16_t *pcm, int count) {
    int16_t est = e->est;
    int8_t  sidx = e->step_idx;
    uint8_t hi = e->nibble_hi;
    uint8_t cur = e->cur_byte;
    uint32_t ob = e->out_bytes;
    uint8_t *buf = e->buf;

    for (int i = 0; i < count; i++) {
        if (ob >= ADPCM_BUF_SIZE) break;
        int16_t diff = (pcm[i] >> 4) - est;
        uint8_t code = 0;
        if (diff < 0) { code = 8; diff = -diff; }

        int16_t step = ADPCM_STEP[sidx];
        int16_t delta = step >> 3;
        if (diff >= step) { code |= 4; diff -= step; delta += step; }
        step >>= 1;
        if (diff >= step) { code |= 2; diff -= step; delta += step; }
        step >>= 1;
        if (diff >= step) { code |= 1; delta += step; }

        est = (code & 8) ? (int16_t)(est - delta) : (int16_t)(est + delta);
        if (est > 2047) est = 2047;
        else if (est < -2048) est = -2048;

        sidx = (int8_t)(sidx + ADPCM_DIFF[code & 7]);
        if (sidx < 0) sidx = 0;
        else if (sidx > 48) sidx = 48;

        if (!hi) { cur = code; hi = 1; }
        else { buf[ob++] = (uint8_t)(cur | (code << 4)); hi = 0; }
    }
    e->est = est; e->step_idx = sidx; e->nibble_hi = hi; e->cur_byte = cur; e->out_bytes = ob;
}

/* ==========================================================================
 * Static RAM workspace (~30 KB)
 * ========================================================================== */
typedef struct {
    int16_t enc_out[MAX_TOKENS][KOME_D];
    uint8_t durs[MAX_TOKENS];
    int n_tok;
    int total_frames;

    union {
        int16_t enc_r[MAX_TOKENS][KOME_D];
        struct {
            int16_t r_ring[DEC_R_SLOTS][KOME_D];
            int16_t h_ring[DEC_H_SLOTS][KOME_D];
            uint8_t r_pos[KOME_DL];
            uint8_t h_pos[KOME_DL];
            int pushed;
        } dec;
    } pipe;

    int sr;
    int hop_frame;
    uint32_t phase_q24;
    uint32_t rng_state;

    int16_t v_prev[KOME_OUT];
    int16_t v_curr[KOME_OUT];
    int has_prev;

    /* Cached per-frame spectral filter (computed ONCE per frame!) */
    int16_t v_filt_c[129]; /* Q10 */
    int16_t v_filt_s[129]; /* Q10 */
    int16_t n_filt_c[65];  /* Q10 */
    int16_t n_filt_s[65];  /* Q10 */
    uint8_t v_active;      /* 0 = skip voiced FFT/IFFT on silent frames */
    uint8_t n_active;      /* 0 = skip noise FFT/IFFT this frame */
    uint16_t noise_idx;    /* index into LUT_GAUSS512 */

    /* 50% OLA voiced (256-pt FFT, hop=128, sine window: sin^2+cos^2=1.0) */
    int16_t v_src[256];
    int32_t v_ola[256];
    int v_src_fill;
    int v_ready;

    /* 50% OLA noise (128-pt FFT, hop=64, sine window) */
    int16_t n_src[128];
    int32_t n_ola[128];
    int n_src_fill;
    int n_ready;

    int16_t fft_a[512];
    int16_t fft_b[512];
    int16_t fft_x[256];
    int16_t fft_y[256];
} KomeState;

static KomeState g_state;

static int16_t HANN256[256];
static int16_t HANN128[128];
static uint8_t BIN_MAP_V[129];
static uint8_t BIN_MAP_N[65];
/* Contiguous twiddle pairs (cw, -sw) for FFT stages h=4,8,16,32,64,128 (j=1..h-1) */
static int16_t FFT_TW[256][2];
static int16_t FFT_TW_OFF[8]; /* start index in FFT_TW for h = 4,8,16,32,64,128 */

static inline int16_t sat16(int32_t x) {
    if (x > 32767) return 32767;
    if (x < -32768) return -32768;
    return (int16_t)x;
}

static uint32_t isqrt32(uint32_t n) {
    uint32_t res = 0, bit = 1UL << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0) {
        if (n >= res + bit) { n -= res + bit; res = (res >> 1) + bit; }
        else res >>= 1;
        bit >>= 2;
    }
    return res;
}

static inline int16_t lut_sin(int idx) { return LUT_SIN512[idx & 511]; }
static inline int16_t lut_cos(int idx) { return LUT_SIN512[(idx + 128) & 511]; }

static void init_tables(int sr) {
    /* Sine windows for 50% OLA (analysis * synthesis = sin^2 + cos^2 = 1.0, Q14) */
    for (int i = 0; i < 256; i++) HANN256[i] = (int16_t)(lut_sin(i) >> 1);
    for (int i = 0; i < 128; i++) HANN128[i] = (int16_t)(lut_sin(i * 2) >> 1);
    for (int i = 0; i <= 128; i++) {
        int k = (int)(((int32_t)i * 256 * (sr / 125)) / (128 * (24000 / 125)));
        BIN_MAP_V[i] = (uint8_t)(k > 256 ? 256 : k);
    }
    for (int i = 0; i <= 64; i++) {
        int k = (int)(((int32_t)i * 128 * (sr / 125)) / (64 * (24000 / 125)));
        BIN_MAP_N[i] = (uint8_t)(k > 128 ? 128 : k);
    }
    /* Precompute contiguous twiddle tables for FFT stages h = 4..128 */
    int pos = 0;
    for (int s = 0, h = 4; h <= 128; s++, h <<= 1) {
        FFT_TW_OFF[s] = (int16_t)pos;
        int w_step = 256 / h; /* 512 / (2*h) */
        for (int j = 1; j < h; j++) {
            int idx = (j * w_step) & 511;
            FFT_TW[pos][0] = lut_cos(idx);
            FFT_TW[pos][1] = (int16_t)(-lut_sin(idx));
            pos++;
        }
    }
}

/* Hardware 16x16->32 unsigned multiply helper so GCC emits MULU.W */
static inline uint32_t mulu16(uint16_t a, uint16_t b) {
    return (uint32_t)a * (uint32_t)b;
}

static inline int16_t lut_sin_q16(uint16_t ph16) {
    int idx = ph16 >> 7;                /* 0..511 */
    int16_t frac = (int16_t)(ph16 & 127); /* 0..127 */
    int16_t s0 = LUT_SIN512[idx];
    int16_t s1 = LUT_SIN512[(idx + 1) & 511];
    return (int16_t)(s0 + (muls16((int16_t)(s1 - s0), frac) >> 7));
}

static inline int16_t lut_cos_q16(uint16_t ph16) {
    return lut_sin_q16((uint16_t)(ph16 + 16384U));
}

static int32_t exp_q11_to_q(int32_t x_q11, int out_q) {
    if (x_q11 < -14 * 2048) x_q11 = -14 * 2048;
    if (x_q11 >   6 * 2048) x_q11 =   6 * 2048;
    int32_t y_q8 = muls16((int16_t)x_q11, 23637) >> 17;
    int32_t ip = y_q8 >> 8;
    int32_t fp = y_q8 & 255;
    uint32_t base = LUT_EXP2_FRAC[fp];
    int shift = 15 - out_q - ip;
    if (shift >= 31) return 0;
    if (shift >= 0) return (int32_t)(base >> shift);
    if (shift < -15) return 0x7FFFFFFF;
    return (int32_t)(base << (-shift));
}

static inline uint32_t lfsr_next(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *st = x;
    return x;
}

static inline int16_t fast_gauss_q12(uint32_t *st) {
    int16_t s = 0;
    s += (int16_t)((lfsr_next(st) & 0xFFF) - 2048);
    s += (int16_t)((lfsr_next(st) & 0xFFF) - 2048);
    s += (int16_t)((lfsr_next(st) & 0xFFF) - 2048);
    s += (int16_t)((lfsr_next(st) & 0xFFF) - 2048);
    return (int16_t)(muls16(s, 14190) >> 13);
}

/* ==========================================================================
 * Ultra-fast MC68000 NN primitives (16-bit accumulators!)
 * ========================================================================== */
static void rms_norm_vec_q10(const int16_t *r, int16_t *o) {
    uint32_t sum = 0;
    for (int j = 0; j < KOME_D; j++) {
        int16_t v = r[j] >> 2;
        sum += (uint32_t)muls16(v, v);
    }
    /* sum / 48 == (sum >> 4) / 3; fast isqrt starting at bit 24 */
    uint32_t n = (sum >> 4) / 3 + 1;
    uint32_t res = 0, bit = 1UL << 24;
    while (bit > n) bit >>= 2;
    while (bit != 0) {
        if (n >= res + bit) { n -= res + bit; res = (res >> 1) + bit; }
        else res >>= 1;
        bit >>= 2;
    }
    uint16_t rms_q8 = (uint16_t)(res ? res : 1);
    int16_t inv = (int16_t)(1048576UL / rms_q8);
    for (int j = 0; j < KOME_D; j++) o[j] = sat16(muls16(r[j], inv) >> 12);
}

/*
 * Dense sequential MC68000 block-6 matvec (for dec.w1.0: 48->96, nearly 100% nonzero).
 * Zero offset calculation in inner loop: just (%a3)+ sequential reads!
 */
static void matvec_3bit_q10_dense6(
    const int16_t *ar, int k,
    const uint8_t *w_blk6, const int16_t *ws_q14, int m,
    int16_t *yr, int relu
) {
    int32_t x_odd_all[KOME_D][8];
    for (int j = 0; j < k; j++) {
        int32_t x1 = ar[j];
        int32_t x2 = x1 + x1;
        int32_t x3 = x2 + x1;
        int32_t x5 = x3 + x2;
        int32_t x7 = x5 + x2;
        int32_t *xo = x_odd_all[j];
        xo[0] = -x7; xo[1] = -x5; xo[2] = -x3; xo[3] = -x1;
        xo[4] =  x1; xo[5] =  x3; xo[6] =  x5; xo[7] =  x7;
    }

    int blocks = m / 6;
    const uint8_t *blk_ptr = w_blk6;

    for (int b = 0; b < blocks; b++) {
        int32_t out6[6];
#ifdef __m68k__
        const int32_t *p_xodd = &x_odd_all[0][0];
        int16_t cnt = (int16_t)(k - 1);
        int32_t idx_d = 0;
        __asm__ volatile (
            "moveq   #0,%%d2\n\t"
            "moveq   #0,%%d3\n\t"
            "moveq   #0,%%d4\n\t"
            "moveq   #0,%%d5\n\t"
            "moveq   #0,%%d6\n\t"
            "moveq   #0,%%d7\n\t"
            "1:\n\t"
            "move.b  (%0)+,%3\n\t"
            "add.l   0(%1,%3.w),%%d2\n\t"
            "move.b  (%0)+,%3\n\t"
            "add.l   0(%1,%3.w),%%d3\n\t"
            "move.b  (%0)+,%3\n\t"
            "add.l   0(%1,%3.w),%%d4\n\t"
            "move.b  (%0)+,%3\n\t"
            "add.l   0(%1,%3.w),%%d5\n\t"
            "move.b  (%0)+,%3\n\t"
            "add.l   0(%1,%3.w),%%d6\n\t"
            "move.b  (%0)+,%3\n\t"
            "add.l   0(%1,%3.w),%%d7\n\t"
            "lea     32(%1),%1\n\t"
            "dbra    %2,1b\n\t"
            "movem.l %%d2-%%d7,(%4)\n\t"
            : "+a"(blk_ptr), "+a"(p_xodd), "+d"(cnt), "+d"(idx_d)
            : "a"(out6)
            : "d2", "d3", "d4", "d5", "d6", "d7", "memory", "cc"
        );
#else
        int32_t d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;
        for (int j = 0; j < k; j++) {
            const int32_t *xo = x_odd_all[j];
            d2 += xo[*blk_ptr++ >> 2];
            d3 += xo[*blk_ptr++ >> 2];
            d4 += xo[*blk_ptr++ >> 2];
            d5 += xo[*blk_ptr++ >> 2];
            d6 += xo[*blk_ptr++ >> 2];
            d7 += xo[*blk_ptr++ >> 2];
        }
        out6[0] = d2; out6[1] = d3; out6[2] = d4;
        out6[3] = d5; out6[4] = d6; out6[5] = d7;
#endif
        int c0 = b * 6;
        for (int u = 0; u < 6; u++) {
            int32_t v = muls16((int16_t)(out6[u] >> 4), ws_q14[c0 + u]) >> 10;
            if (relu && v < 0) v = 0;
            yr[c0 + u] = sat16(v);
        }
    }
}

/*
 * Sparse MC68000 block-6 matvec with relative skip (for dec.w2.0: 96->48 after ReLU).
 * Eliminates move.l %a6,%a3 by storing delta skips between nonzero inputs!
 */
static void matvec_3bit_q10_blk6(
    const int16_t *ar, int k,
    const uint8_t *w_blk6, const int16_t *ws_q14, int m,
    int16_t *yr, int relu
) {
    int32_t x_odd_all[KOME_EX][8];
    int16_t nz_skip[KOME_EX];
    int nz = 0;
    int prev_end = 0;

    for (int j = 0; j < k; j++) {
        int32_t x1 = ar[j];
        if (x1 == 0) continue;
        int32_t x2 = x1 + x1;
        int32_t x3 = x2 + x1;
        int32_t x5 = x3 + x2;
        int32_t x7 = x5 + x2;
        int32_t *xo = x_odd_all[nz];
        xo[0] = -x7; xo[1] = -x5; xo[2] = -x3; xo[3] = -x1;
        xo[4] =  x1; xo[5] =  x3; xo[6] =  x5; xo[7] =  x7;
        nz_skip[nz] = (int16_t)((j - prev_end) * 6);
        prev_end = j + 1;
        nz++;
    }

    if (nz == 0) {
        memset(yr, 0, (size_t)m * sizeof(int16_t));
        return;
    }

    int blocks = m / 6;
    int blk_stride = k * 6;
    const uint8_t *blk_ptr = w_blk6;

    for (int b = 0; b < blocks; b++, blk_ptr += blk_stride) {
        int32_t out6[6];
#ifdef __m68k__
        const uint8_t *w_ptr = blk_ptr;
        const int32_t *p_xodd = &x_odd_all[0][0];
        const int16_t *p_skip = nz_skip;
        int16_t cnt = (int16_t)(nz - 1);
        int32_t idx_d = 0;
        __asm__ volatile (
            "moveq   #0,%%d2\n\t"
            "moveq   #0,%%d3\n\t"
            "moveq   #0,%%d4\n\t"
            "moveq   #0,%%d5\n\t"
            "moveq   #0,%%d6\n\t"
            "moveq   #0,%%d7\n\t"
            "1:\n\t"
            "adda.w  (%2)+,%0\n\t"
            "move.b  (%0)+,%4\n\t"
            "add.l   0(%1,%4.w),%%d2\n\t"
            "move.b  (%0)+,%4\n\t"
            "add.l   0(%1,%4.w),%%d3\n\t"
            "move.b  (%0)+,%4\n\t"
            "add.l   0(%1,%4.w),%%d4\n\t"
            "move.b  (%0)+,%4\n\t"
            "add.l   0(%1,%4.w),%%d5\n\t"
            "move.b  (%0)+,%4\n\t"
            "add.l   0(%1,%4.w),%%d6\n\t"
            "move.b  (%0)+,%4\n\t"
            "add.l   0(%1,%4.w),%%d7\n\t"
            "lea     32(%1),%1\n\t"
            "dbra    %3,1b\n\t"
            "movem.l %%d2-%%d7,(%5)\n\t"
            : "+a"(w_ptr), "+a"(p_xodd), "+a"(p_skip), "+d"(cnt), "+d"(idx_d)
            : "a"(out6)
            : "d2", "d3", "d4", "d5", "d6", "d7", "memory", "cc"
        );
#else
        int32_t d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;
        const uint8_t *wp = blk_ptr;
        for (int t = 0; t < nz; t++) {
            wp += nz_skip[t];
            const int32_t *xo = x_odd_all[t];
            d2 += xo[*wp++ >> 2];
            d3 += xo[*wp++ >> 2];
            d4 += xo[*wp++ >> 2];
            d5 += xo[*wp++ >> 2];
            d6 += xo[*wp++ >> 2];
            d7 += xo[*wp++ >> 2];
        }
        out6[0] = d2; out6[1] = d3; out6[2] = d4;
        out6[3] = d5; out6[4] = d6; out6[5] = d7;
#endif
        int c0 = b * 6;
        for (int u = 0; u < 6; u++) {
            int32_t v = muls16((int16_t)(out6[u] >> 4), ws_q14[c0 + u]) >> 10;
            if (relu && v < 0) v = 0;
            yr[c0 + u] = sat16(v);
        }
    }
}

/*
 * Fast MC68000 block-6 4-bit output projection (48 -> 135, padded to 138 = 23*6).
 */
static void matvec_4bit_out_blk6(const int16_t *ar, int16_t *out_v) {
    int32_t x_odd_all[KOME_D][16];
    for (int j = 0; j < KOME_D; j++) {
        int32_t x1 = ar[j];
        int32_t x2 = x1 + x1;
        int32_t cur = x1;
        int32_t *xo = x_odd_all[j];
        for (int q = 8; q < 16; q++) {
            xo[q] = cur;
            xo[15 - q] = -cur;
            cur += x2;
        }
    }

    const uint8_t *blk_ptr = W_out_blk6;
    for (int b = 0; b < 23; b++) {
        int32_t out6[6];
#ifdef __m68k__
        const int32_t *p_xodd = &x_odd_all[0][0];
        int16_t cnt = KOME_D - 1;
        int32_t idx_d = 0;
        __asm__ volatile (
            "moveq   #0,%%d2\n\t"
            "moveq   #0,%%d3\n\t"
            "moveq   #0,%%d4\n\t"
            "moveq   #0,%%d5\n\t"
            "moveq   #0,%%d6\n\t"
            "moveq   #0,%%d7\n\t"
            "1:\n\t"
            "move.b  (%0)+,%3\n\t"
            "add.l   0(%1,%3.w),%%d2\n\t"
            "move.b  (%0)+,%3\n\t"
            "add.l   0(%1,%3.w),%%d3\n\t"
            "move.b  (%0)+,%3\n\t"
            "add.l   0(%1,%3.w),%%d4\n\t"
            "move.b  (%0)+,%3\n\t"
            "add.l   0(%1,%3.w),%%d5\n\t"
            "move.b  (%0)+,%3\n\t"
            "add.l   0(%1,%3.w),%%d6\n\t"
            "move.b  (%0)+,%3\n\t"
            "add.l   0(%1,%3.w),%%d7\n\t"
            "lea     64(%1),%1\n\t"
            "dbra    %2,1b\n\t"
            "movem.l %%d2-%%d7,(%4)\n\t"
            : "+a"(blk_ptr), "+a"(p_xodd), "+d"(cnt), "+d"(idx_d)
            : "a"(out6)
            : "d2", "d3", "d4", "d5", "d6", "d7", "memory", "cc"
        );
#else
        int32_t d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;
        for (int j = 0; j < KOME_D; j++) {
            const int32_t *xo = x_odd_all[j];
            d2 += xo[*blk_ptr++ >> 2];
            d3 += xo[*blk_ptr++ >> 2];
            d4 += xo[*blk_ptr++ >> 2];
            d5 += xo[*blk_ptr++ >> 2];
            d6 += xo[*blk_ptr++ >> 2];
            d7 += xo[*blk_ptr++ >> 2];
        }
        out6[0] = d2; out6[1] = d3; out6[2] = d4;
        out6[3] = d5; out6[4] = d6; out6[5] = d7;
#endif
        int c0 = b * 6;
        int lim = (c0 + 6 <= KOME_OUT) ? 6 : (KOME_OUT - c0);
        for (int u = 0; u < lim; u++) {
            int k = c0 + u;
            int16_t raw = sat16(muls16((int16_t)(out6[u] >> 4), W_out_s[k]) >> 8);
            int16_t tmp = sat16((int32_t)raw + W_outb[k]);
            out_v[k] = sat16((muls16(tmp, W_std[k]) >> 12) + W_mean[k]);
        }
    }
}

static void matvec_4bit_to_q12(
    const int16_t *ar, int k,
    const uint8_t *wq, const int16_t *ws_q14, int m,
    int16_t *yr
) {
    int32_t acc[KOME_OUT];
    int32_t x_odd[16];
    memset(acc, 0, (size_t)m * sizeof(int32_t));

    for (int j = 0; j < k; j++) {
        int32_t x1 = ar[j];
        if (x1 == 0) continue;
        int32_t x2 = x1 + x1;
        int32_t cur = x1;
        for (int q = 8; q < 16; q++) {
            x_odd[q] = cur;
            x_odd[15 - q] = -cur;
            cur += x2;
        }
        int base = j * m;
        for (int c = 0; c < m; c++) {
            int idx = base + c;
            uint8_t byte = wq[idx >> 1];
            acc[c] += x_odd[(idx & 1) ? (byte >> 4) : (byte & 0x0F)];
        }
    }
    for (int c = 0; c < m; c++) {
        yr[c] = sat16(muls16((int16_t)(acc[c] >> 4), ws_q14[c]) >> 8);
    }
}

static void unpack_embed_row_q10(const uint8_t *wq, const int16_t *ws_q14, int row, int16_t *out) {
    int base = row * KOME_D;
    int16_t s = ws_q14[row];
    for (int j = 0; j < KOME_D; j++) {
        int idx = base + j;
        uint8_t byte = wq[idx >> 1];
        int16_t q = (idx & 1) ? (byte >> 4) : (byte & 0x0F);
        out[j] = sat16(muls16((int16_t)((q << 1) - 15), s) >> 4);
    }
}

/* ==========================================================================
 * Encoder & 8-stage Streaming Decoder
 * ========================================================================== */
static void run_encoder(KomeState *st, const int *ids, const int *pitch, int n_tok) {
    st->n_tok = n_tok;
    int16_t tok_r[KOME_D], pit_r[KOME_D];
    for (int i = 0; i < n_tok; i++) {
        unpack_embed_row_q10(W_tok_q, W_tok_s, ids[i], tok_r);
        unpack_embed_row_q10(W_pit_q, W_pit_s, pitch[i], pit_r);
        for (int j = 0; j < KOME_D; j++) {
            st->enc_out[i][j] = sat16((int32_t)tok_r[j] + pit_r[j] + (W_v1[j] >> 2));
        }
        rms_norm_vec_q10(st->enc_out[i], st->enc_out[i]);
    }

    int16_t y[KOME_D], a[KOME_EX], z[KOME_D];
    for (int t = 0; t < KOME_EL; t++) {
        int far = 1 << (t % 3);
        for (int i = 0; i < n_tok; i++) {
            rms_norm_vec_q10(st->enc_out[i], st->pipe.enc_r[i]);
            for (int j = 0; j < KOME_D; j++) {
                int32_t v = (muls16(st->pipe.enc_r[i][j], W_enc_g[t * KOME_D + j]) >> 12)
                          + (W_enc_b[t * KOME_D + j] >> 2);
                st->pipe.enc_r[i][j] = sat16(v);
            }
        }
        for (int i = 0; i < n_tok; i++) {
            int32_t sum[KOME_D];
            memset(sum, 0, sizeof(sum));
            for (int k = 0; k < 7; k++) {
                int s = i + (k - 3) * far;
                if (s < 0 || s >= n_tok) continue;
                const int16_t *src = st->pipe.enc_r[s];
                const int16_t *wt = W_enc_dw_0 + k * KOME_D;
                for (int j = 0; j < KOME_D; j++) sum[j] += muls16(src[j], wt[j]);
            }
            for (int j = 0; j < KOME_D; j++) y[j] = sat16(sum[j] >> 12);
            matvec_3bit_q10_dense6(y, KOME_D, W_enc_w1_0_blk6, W_enc_w1_0_s, KOME_EX, a, 1);
            matvec_3bit_q10_blk6(a, KOME_EX, W_enc_w2_0_blk6, W_enc_w2_0_s, KOME_D, z, 0);
            for (int j = 0; j < KOME_D; j++) st->enc_out[i][j] = sat16((int32_t)st->enc_out[i][j] + z[j]);
        }
    }

    st->total_frames = 0;
    for (int i = 0; i < n_tok; i++) {
        rms_norm_vec_q10(st->enc_out[i], st->enc_out[i]);
        int16_t u[2];
        matvec_4bit_to_q12(st->enc_out[i], KOME_D, W_dur_q, W_dur_s, 2, u);
        int id = ids[i];
        int on = (id == 1 || id == 2 || id == 4 || id >= 8 || ((int32_t)u[1] + W_durb[1] > 0));
        int dur = 0;
        if (on) {
            int32_t val_q11 = ((int32_t)u[0] + W_durb[0]) >> 1;
            if (val_q11 < 0) val_q11 = 0;
            if (val_q11 > 6 * 2048) val_q11 = 6 * 2048;
            int32_t em1_q8 = exp_q11_to_q(val_q11, 8) - 256;
            dur = (em1_q8 + 128) >> 8;
            if (dur < 1) dur = 1;
            if (dur > 127) dur = 127;
        }
        st->durs[i] = (uint8_t)dur;
        st->total_frames += dur;
    }
}

static int decoder_step(KomeState *st, const int16_t *in_x, int16_t *out_v) {
    int16_t cur[KOME_D];
    int valid = (in_x != NULL);
    if (valid) rms_norm_vec_q10(in_x, cur);
    else memset(cur, 0, sizeof(cur));

    int frame_id = st->pipe.dec.pushed++;
    int stage_valid = valid;
    int stage_t_idx = frame_id;
    int16_t r_vec[KOME_D], y[KOME_D], a[KOME_EX], z[KOME_D];

    for (int t = 0; t < KOME_DL; t++) {
        int far = DEC_FAR[t], rad = DEC_RAD[t];
        int r_len = 2 * rad + 1, h_len = rad + 1;
        int r_off = DEC_R_OFF[t], h_off = DEC_H_OFF[t];
        int rp = st->pipe.dec.r_pos[t], hp = st->pipe.dec.h_pos[t];

        if (stage_valid) {
            rms_norm_vec_q10(cur, r_vec);
            for (int j = 0; j < KOME_D; j++) {
                int32_t v = (muls16(r_vec[j], W_dec_g[t * KOME_D + j]) >> 12)
                          + (W_dec_b[t * KOME_D + j] >> 2);
                st->pipe.dec.r_ring[r_off + rp][j] = sat16(v);
                st->pipe.dec.h_ring[h_off + hp][j] = cur[j];
            }
        } else {
            memset(st->pipe.dec.r_ring[r_off + rp], 0, sizeof(cur));
            memset(st->pipe.dec.h_ring[h_off + hp], 0, sizeof(cur));
        }

        int out_time = stage_t_idx - rad;
        if (out_time < 0 || out_time >= st->total_frames) {
            stage_valid = 0;
            memset(cur, 0, sizeof(cur));
        } else {
            stage_valid = 1;
            int32_t sum[KOME_D];
            memset(sum, 0, sizeof(sum));
            for (int k = 0; k < 7; k++) {
                int tap_time = out_time + (k - 3) * far;
                if (tap_time < 0 || tap_time >= st->total_frames) continue;
                int idx = rp + (k - 6) * far;
                while (idx < 0) idx += r_len;
                const int16_t *src = st->pipe.dec.r_ring[r_off + idx];
                const int16_t *wt = W_dec_dw_0 + k * KOME_D;
                for (int j = 0; j < KOME_D; j++) sum[j] += muls16(src[j], wt[j]);
            }
            for (int j = 0; j < KOME_D; j++) y[j] = sat16(sum[j] >> 12);
            matvec_3bit_q10_dense6(y, KOME_D, W_dec_w1_0_blk6, W_dec_w1_0_s, KOME_EX, a, 1);
            matvec_3bit_q10_blk6(a, KOME_EX, W_dec_w2_0_blk6, W_dec_w2_0_s, KOME_D, z, 0);

            int h_center = hp - rad;
            if (h_center < 0) h_center += h_len;
            const int16_t *h_old = st->pipe.dec.h_ring[h_off + h_center];
            for (int j = 0; j < KOME_D; j++) cur[j] = sat16((int32_t)h_old[j] + z[j]);
        }
        rp++; if (rp >= r_len) rp = 0;
        hp++; if (hp >= h_len) hp = 0;
        st->pipe.dec.r_pos[t] = (uint8_t)rp;
        st->pipe.dec.h_pos[t] = (uint8_t)hp;
        stage_t_idx = out_time;
    }
    if (!stage_valid) return 0;

    rms_norm_vec_q10(cur, cur);
    matvec_4bit_out_blk6(cur, out_v);
    return 1;
}

/* ==========================================================================
 * Fast 16-bit Radix-2 FFT with multiply-free Stage 1 & Stage 2!
 * ========================================================================== */
static void fft_fixed16(int16_t *re, int16_t *im, int n, int scale_per_stage) {
    /* Bit reversal */
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            int16_t t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }

    /* Stage 1 (h=1): twiddle = 1 -> ZERO multiplies! */
    if (scale_per_stage) {
        for (int i = 0; i < n; i += 2) {
            int16_t ra = re[i], ia = im[i], rb = re[i + 1], ib = im[i + 1];
            re[i]     = (int16_t)((ra + rb) >> 1); im[i]     = (int16_t)((ia + ib) >> 1);
            re[i + 1] = (int16_t)((ra - rb) >> 1); im[i + 1] = (int16_t)((ia - ib) >> 1);
        }
    } else {
        for (int i = 0; i < n; i += 2) {
            int16_t ra = re[i], ia = im[i], rb = re[i + 1], ib = im[i + 1];
            re[i]     = (int16_t)(ra + rb); im[i]     = (int16_t)(ia + ib);
            re[i + 1] = (int16_t)(ra - rb); im[i + 1] = (int16_t)(ia - ib);
        }
    }

    /* Stage 2 (h=2): twiddles = {1, -j} -> ZERO multiplies! */
    if (scale_per_stage) {
        for (int i = 0; i < n; i += 4) {
            int16_t r0 = re[i],     i0 = im[i],     r2 = re[i + 2], i2 = im[i + 2];
            int16_t r1 = re[i + 1], i1 = im[i + 1], r3 = re[i + 3], i3 = im[i + 3];
            re[i]     = (int16_t)((r0 + r2) >> 1); im[i]     = (int16_t)((i0 + i2) >> 1);
            re[i + 2] = (int16_t)((r0 - r2) >> 1); im[i + 2] = (int16_t)((i0 - i2) >> 1);
            /* j=1: (r3 + j*i3) * (-j) = i3 - j*r3 */
            re[i + 1] = (int16_t)((r1 + i3) >> 1); im[i + 1] = (int16_t)((i1 - r3) >> 1);
            re[i + 3] = (int16_t)((r1 - i3) >> 1); im[i + 3] = (int16_t)((i1 + r3) >> 1);
        }
    } else {
        for (int i = 0; i < n; i += 4) {
            int16_t r0 = re[i],     i0 = im[i],     r2 = re[i + 2], i2 = im[i + 2];
            int16_t r1 = re[i + 1], i1 = im[i + 1], r3 = re[i + 3], i3 = im[i + 3];
            re[i]     = (int16_t)(r0 + r2); im[i]     = (int16_t)(i0 + i2);
            re[i + 2] = (int16_t)(r0 - r2); im[i + 2] = (int16_t)(i0 - i2);
            re[i + 1] = (int16_t)(r1 + i3); im[i + 1] = (int16_t)(i1 - r3);
            re[i + 3] = (int16_t)(r1 - i3); im[i + 3] = (int16_t)(i1 + r3);
        }
    }

    /* Remaining stages (h >= 4) using contiguous twiddle table & fast 68k asm! */
    for (int s = 0, h = 4; h < n; s++, h <<= 1) {
        const int16_t *tw_base = &FFT_TW[FFT_TW_OFF[s]][0];
        for (int i = 0; i < n; i += (h << 1)) {
            /* j = 0: twiddle = 1 (no multiply) */
            int16_t ra0 = re[i], ia0 = im[i], rb0 = re[i + h], ib0 = im[i + h];
            if (scale_per_stage) {
                re[i]     = (int16_t)((ra0 + rb0) >> 1); im[i]     = (int16_t)((ia0 + ib0) >> 1);
                re[i + h] = (int16_t)((ra0 - rb0) >> 1); im[i + h] = (int16_t)((ia0 - ib0) >> 1);
            } else {
                re[i]     = (int16_t)(ra0 + rb0); im[i]     = (int16_t)(ia0 + ib0);
                re[i + h] = (int16_t)(ra0 - rb0); im[i + h] = (int16_t)(ia0 - ib0);
            }
#ifdef __m68k__
            int16_t *pa_r = re + i + 1;
            int16_t *pa_i = im + i + 1;
            int16_t *pb_r = re + i + h + 1;
            int16_t *pb_i = im + i + h + 1;
            const int16_t *tw = tw_base;
            int16_t cnt = (int16_t)(h - 2); /* h-1 iterations */
            if (scale_per_stage) {
                __asm__ volatile (
                    "1:\n\t"
                    "move.w  (%4)+,%%d2\n\t"   /* cw */
                    "move.w  (%4)+,%%d3\n\t"   /* sw */
                    "move.w  (%2),%%d4\n\t"    /* rb */
                    "move.w  (%3),%%d5\n\t"    /* ib */
                    "move.w  %%d4,%%d6\n\t"
                    "muls.w  %%d2,%%d6\n\t"    /* rb * cw */
                    "move.w  %%d5,%%d7\n\t"
                    "muls.w  %%d3,%%d7\n\t"    /* ib * sw */
                    "sub.l   %%d7,%%d6\n\t"
                    "add.l   %%d6,%%d6\n\t"
                    "swap    %%d6\n\t"         /* x = (rb*cw - ib*sw) >> 15 */
                    "muls.w  %%d3,%%d4\n\t"    /* rb * sw */
                    "muls.w  %%d2,%%d5\n\t"    /* ib * cw */
                    "add.l   %%d5,%%d4\n\t"
                    "add.l   %%d4,%%d4\n\t"
                    "swap    %%d4\n\t"         /* y = (rb*sw + ib*cw) >> 15 */
                    "move.w  (%0),%%d2\n\t"    /* ra */
                    "move.w  %%d2,%%d3\n\t"
                    "add.w   %%d6,%%d2\n\t"
                    "asr.w   #1,%%d2\n\t"
                    "move.w  %%d2,(%0)+\n\t"
                    "sub.w   %%d6,%%d3\n\t"
                    "asr.w   #1,%%d3\n\t"
                    "move.w  %%d3,(%2)+\n\t"
                    "move.w  (%1),%%d2\n\t"    /* ia */
                    "move.w  %%d2,%%d3\n\t"
                    "add.w   %%d4,%%d2\n\t"
                    "asr.w   #1,%%d2\n\t"
                    "move.w  %%d2,(%1)+\n\t"
                    "sub.w   %%d4,%%d3\n\t"
                    "asr.w   #1,%%d3\n\t"
                    "move.w  %%d3,(%3)+\n\t"
                    "dbra    %5,1b\n\t"
                    : "+a"(pa_r), "+a"(pa_i), "+a"(pb_r), "+a"(pb_i), "+a"(tw), "+d"(cnt)
                    :
                    : "d2", "d3", "d4", "d5", "d6", "d7", "memory", "cc"
                );
            } else {
                __asm__ volatile (
                    "1:\n\t"
                    "move.w  (%4)+,%%d2\n\t"
                    "move.w  (%4)+,%%d3\n\t"
                    "move.w  (%2),%%d4\n\t"
                    "move.w  (%3),%%d5\n\t"
                    "move.w  %%d4,%%d6\n\t"
                    "muls.w  %%d2,%%d6\n\t"
                    "move.w  %%d5,%%d7\n\t"
                    "muls.w  %%d3,%%d7\n\t"
                    "sub.l   %%d7,%%d6\n\t"
                    "add.l   %%d6,%%d6\n\t"
                    "swap    %%d6\n\t"
                    "muls.w  %%d3,%%d4\n\t"
                    "muls.w  %%d2,%%d5\n\t"
                    "add.l   %%d5,%%d4\n\t"
                    "add.l   %%d4,%%d4\n\t"
                    "swap    %%d4\n\t"
                    "move.w  (%0),%%d2\n\t"
                    "move.w  %%d2,%%d3\n\t"
                    "add.w   %%d6,%%d2\n\t"
                    "move.w  %%d2,(%0)+\n\t"
                    "sub.w   %%d6,%%d3\n\t"
                    "move.w  %%d3,(%2)+\n\t"
                    "move.w  (%1),%%d2\n\t"
                    "move.w  %%d2,%%d3\n\t"
                    "add.w   %%d4,%%d2\n\t"
                    "move.w  %%d2,(%1)+\n\t"
                    "sub.w   %%d4,%%d3\n\t"
                    "move.w  %%d3,(%3)+\n\t"
                    "dbra    %5,1b\n\t"
                    : "+a"(pa_r), "+a"(pa_i), "+a"(pb_r), "+a"(pb_i), "+a"(tw), "+d"(cnt)
                    :
                    : "d2", "d3", "d4", "d5", "d6", "d7", "memory", "cc"
                );
            }
#else
            const int16_t *tw = tw_base;
            for (int j = 1; j < h; j++) {
                int a = i + j, b = a + h;
                int16_t cw = *tw++;
                int16_t sw = *tw++;
                int16_t rb = re[b], ib = im[b];
                int16_t x = (int16_t)((muls16(rb, cw) - muls16(ib, sw)) >> 15);
                int16_t y = (int16_t)((muls16(rb, sw) + muls16(ib, cw)) >> 15);
                int16_t ra = re[a], ia = im[a];
                if (scale_per_stage) {
                    re[b] = (int16_t)((ra - x) >> 1); im[b] = (int16_t)((ia - y) >> 1);
                    re[a] = (int16_t)((ra + x) >> 1); im[a] = (int16_t)((ia + y) >> 1);
                } else {
                    re[b] = (int16_t)(ra - x); im[b] = (int16_t)(ia - y);
                    re[a] = (int16_t)(ra + x); im[a] = (int16_t)(ia + y);
                }
            }
#endif
        }
    }
}

/*
 * Real-input Forward FFT of length N (N = 128, 256, 512) using N/2-point complex FFT!
 * Input:  src[0..N-1] (real)
 * Output: out_re[0..N/2], out_im[0..N/2]
 * Cuts FFT compute roughly in HALF compared to complex FFT!
 */
static void rfft_fixed16(
    const int16_t *src, int16_t *out_re, int16_t *out_im,
    int n, int scale_per_stage
) {
    int m = n >> 1;
    int16_t *zr = out_re;
    int16_t *zi = out_im;
    for (int k = 0; k < m; k++) {
        zr[k] = src[k << 1];
        zi[k] = src[(k << 1) + 1];
    }
    fft_fixed16(zr, zi, m, scale_per_stage);

    /* Unpack DC and Nyquist */
    int16_t z0r = zr[0], z0i = zi[0];
    if (scale_per_stage) {
        out_re[0] = (int16_t)((z0r + z0i) >> 1);
        out_im[0] = 0;
        out_re[m] = (int16_t)((z0r - z0i) >> 1);
        out_im[m] = 0;
    } else {
        out_re[0] = (int16_t)(z0r + z0i);
        out_im[0] = 0;
        out_re[m] = (int16_t)(z0r - z0i);
        out_im[m] = 0;
    }

    int step = 512 / n;
    int half_m = m >> 1;
    for (int k = 1; k < half_m; k++) {
        int nk = m - k;
        int16_t zkr = zr[k],  zki = zi[k];
        int16_t znr = zr[nk], zni = zi[nk];

        int16_t er = (int16_t)((zkr + znr) >> 1);
        int16_t ei = (int16_t)((zki - zni) >> 1);
        int16_t or_ = (int16_t)((zki + zni) >> 1);
        int16_t oi  = (int16_t)((znr - zkr) >> 1);

        int idx = (k * step) & 511;
        int16_t cw = lut_cos(idx);
        int16_t sw = -lut_sin(idx);
        int16_t tr = (int16_t)((muls16(or_, cw) - muls16(oi, sw)) >> 15);
        int16_t ti = (int16_t)((muls16(or_, sw) + muls16(oi, cw)) >> 15);

        if (scale_per_stage) {
            out_re[k]  = (int16_t)((er + tr) >> 1);
            out_im[k]  = (int16_t)((ei + ti) >> 1);
            out_re[nk] = (int16_t)((er - tr) >> 1);
            out_im[nk] = (int16_t)((ti - ei) >> 1);
        } else {
            out_re[k]  = (int16_t)(er + tr);
            out_im[k]  = (int16_t)(ei + ti);
            out_re[nk] = (int16_t)(er - tr);
            out_im[nk] = (int16_t)(ti - ei);
        }
    }
    /* k = m/2: W_N^(N/4) = -j -> X[m/2] = conj(Z[m/2]) */
    if (scale_per_stage) {
        out_re[half_m] = (int16_t)(zr[half_m] >> 1);
        out_im[half_m] = (int16_t)((-zi[half_m]) >> 1);
    } else {
        out_re[half_m] = zr[half_m];
        out_im[half_m] = (int16_t)(-zi[half_m]);
    }
}

/*
 * Real-output Inverse FFT of length N (unscaled, since forward RFFT already divided by N!)
 * Input:  in_re[0..N/2], in_im[0..N/2] (Hermitian spectrum)
 * Output: dst[0..N-1] (real)
 */
static void irfft_fixed16(
    const int16_t *in_re, const int16_t *in_im, int16_t *dst,
    int16_t *tmp_r, int16_t *tmp_i, int n
) {
    int m = n >> 1;
    /* Pack Z[k] for IFFT: Z[k] = E[k] + j * W_N^{+k} * O[k], then take conj for forward FFT */
    tmp_r[0] = (int16_t)(in_re[0] + in_re[m]);
    tmp_i[0] = (int16_t)(-(in_re[0] - in_re[m]));

    int step = 512 / n;
    int half_m = m >> 1;
    for (int k = 1; k < half_m; k++) {
        int nk = m - k;
        int16_t xkr = in_re[k],  xki = in_im[k];
        int16_t xnr = in_re[nk], xni = in_im[nk];

        int16_t er = (int16_t)(xkr + xnr);
        int16_t ei = (int16_t)(xki - xni);
        int16_t dr = (int16_t)(xkr - xnr);
        int16_t di = (int16_t)(xki + xni);

        /* Multiply (dr + j*di) by j * W_N^{+k} = (-sin + j*cos) */
        int idx = (k * step) & 511;
        int16_t cw = lut_cos(idx);
        int16_t sw = lut_sin(idx);
        /* (dr + j*di) * (-sw + j*cw) = (-dr*sw - di*cw) + j*(dr*cw - di*sw) */
        int16_t tr = (int16_t)((-muls16(dr, sw) - muls16(di, cw)) >> 15);
        int16_t ti = (int16_t)(( muls16(dr, cw) - muls16(di, sw)) >> 15);

        /* Store conj(Z[k]) and conj(Z[m-k]) so forward fft_fixed16 computes IFFT */
        tmp_r[k]  = (int16_t)(er + tr);
        tmp_i[k]  = (int16_t)(-(ei + ti));
        tmp_r[nk] = (int16_t)(er - tr);
        tmp_i[nk] = (int16_t)(-(ti - ei));
    }
    tmp_r[half_m] = (int16_t)(in_re[half_m] << 1);
    tmp_i[half_m] = (int16_t)(in_im[half_m] << 1);

    fft_fixed16(tmp_r, tmp_i, m, 0);
    for (int k = 0; k < m; k++) {
        dst[k << 1]       = tmp_r[k];
        dst[(k << 1) + 1] = (int16_t)(-tmp_i[k]);
    }
}

/* Compute voiced & noise spectral filters ONCE per frame using Real FFT! */
static void update_frame_filters(KomeState *st) {
    /* 1. Voiced filter (512-pt Real FFT -> 256-pt complex FFT -> 129 bins) */
    int16_t cep[512];
    memset(cep, 0, sizeof(cep));
    for (int i = 0; i < 80; i++) {
        int16_t avg = (int16_t)(((int32_t)st->v_prev[1 + i] + st->v_curr[1 + i]) >> 1);
        cep[i] = (int16_t)(muls16(avg, LUT_LIFT80[i]) >> 16);
    }
    for (int i = 0; i < 16; i++) {
        int16_t avg = (int16_t)(((int32_t)st->v_prev[81 + i] + st->v_curr[81 + i]) >> 1);
        cep[511 - i] = (int16_t)(muls16(avg, LUT_LIFT_P16[i]) >> 16);
    }
    int16_t v_gain_avg = (int16_t)(((int32_t)st->v_prev[97] + st->v_prev[98]) >> 3);
    cep[0] = (int16_t)(cep[0] + v_gain_avg);
    rfft_fixed16(cep, st->fft_a, st->fft_b, 512, 0);

    int32_t v_peak_g = 0;
    for (int i = 0; i <= 128; i++) {
        int k = BIN_MAP_V[i];
        int32_t g_q10 = exp_q11_to_q((int32_t)st->fft_a[k] << 1, 10);
        if (g_q10 > 32767) g_q10 = 32767;
        if (g_q10 > v_peak_g) v_peak_g = g_q10;
        int ph = (int)(muls16(st->fft_b[k], 5215) >> 16) & 511;
        st->v_filt_c[i] = (int16_t)(muls16((int16_t)g_q10, lut_cos(ph)) >> 15);
        st->v_filt_s[i] = (int16_t)(muls16((int16_t)g_q10, lut_sin(ph)) >> 15);
    }
    st->v_active = (v_peak_g >= 8) ? 1 : 0;

    /* 2. Noise filter (256-pt Real FFT -> 128-pt complex FFT -> 65 bins) */
    int16_t n_gain_avg = (int16_t)(((int32_t)st->v_prev[131] + st->v_prev[132]
                                  + st->v_prev[133] + st->v_prev[134]) >> 4);
    int16_t n_dc_q10 = (int16_t)((muls16(st->v_prev[99], LUT_LIFT80[0]) >> 16) + n_gain_avg);
    if (n_dc_q10 < -6144) {
        st->n_active = 0;
        return;
    }
    memset(cep, 0, 256 * sizeof(int16_t));
    for (int i = 0; i < 32; i++) {
        cep[i] = (int16_t)(muls16(st->v_prev[99 + i], LUT_LIFT80[i]) >> 16);
    }
    cep[0] = (int16_t)(cep[0] + n_gain_avg);
    rfft_fixed16(cep, st->fft_a, st->fft_b, 256, 0);

    int32_t n_peak_g = 0;
    for (int i = 0; i <= 64; i++) {
        int k = BIN_MAP_N[i];
        int32_t g_q10 = exp_q11_to_q((int32_t)st->fft_a[k] << 1, 10);
        if (g_q10 > 32767) g_q10 = 32767;
        if (g_q10 > n_peak_g) n_peak_g = g_q10;
        int ph = (int)(muls16(st->fft_b[k], 5215) >> 16) & 511;
        st->n_filt_c[i] = (int16_t)(muls16((int16_t)g_q10, lut_cos(ph)) >> 15);
        st->n_filt_s[i] = (int16_t)(muls16((int16_t)g_q10, lut_sin(ph)) >> 15);
    }
    st->n_active = (n_peak_g >= 24) ? 1 : 0;
}

/* 50% OLA voiced piece using 256-pt Real FFT / IRFFT (128-pt complex FFT!) */
static void run_voiced_piece(KomeState *st) {
    const int n_fft = 256, h = 128;
    int16_t wsrc[256];
    for (int i = 0; i < n_fft; i++) {
        wsrc[i] = (int16_t)(muls16(st->v_src[i], HANN256[i]) >> 14);
    }
    rfft_fixed16(wsrc, st->fft_x, st->fft_y, n_fft, 1);

    for (int i = 0; i <= h; i++) {
        int16_t c = st->v_filt_c[i], s = st->v_filt_s[i];
        int16_t xr = st->fft_x[i], xi = st->fft_y[i];
        st->fft_x[i] = sat16((muls16(xr, c) - muls16(xi, s)) >> 10);
        st->fft_y[i] = (i > 0 && i < h) ? sat16((muls16(xr, s) + muls16(xi, c)) >> 10) : 0;
    }
    irfft_fixed16(st->fft_x, st->fft_y, wsrc, st->fft_a, st->fft_b, n_fft);

    for (int i = 0; i < n_fft; i++) {
        st->v_ola[i] += muls16(wsrc[i], HANN256[i]) >> 14;
    }
}

static void run_noise_piece(KomeState *st) {
    const int n_fft = 128, h = 64;
    int16_t wsrc[128];
    for (int i = 0; i < n_fft; i++) {
        wsrc[i] = (int16_t)(muls16(st->n_src[i], HANN128[i]) >> 14);
    }
    rfft_fixed16(wsrc, st->fft_x, st->fft_y, n_fft, 1);

    for (int i = 0; i <= h; i++) {
        int16_t c = st->n_filt_c[i], s = st->n_filt_s[i];
        int16_t xr = st->fft_x[i], xi = st->fft_y[i];
        st->fft_x[i] = sat16((muls16(xr, c) - muls16(xi, s)) >> 10);
        st->fft_y[i] = (i > 0 && i < h) ? sat16((muls16(xr, s) + muls16(xi, c)) >> 10) : 0;
    }
    irfft_fixed16(st->fft_x, st->fft_y, wsrc, st->fft_a, st->fft_b, n_fft);

    for (int i = 0; i < n_fft; i++) {
        st->n_ola[i] += muls16(wsrc[i], HANN128[i]) >> 14;
    }
}

static void vocoder_push_frame(KomeState *st, const int16_t *v_next) {
    if (!st->has_prev) {
        memcpy(st->v_prev, v_next, sizeof(st->v_prev));
        st->has_prev = 1;
        return;
    }
    memcpy(st->v_curr, v_next, sizeof(st->v_curr));
    update_frame_filters(st);

    int16_t f0_a = (int16_t)((200 * exp_q11_to_q(st->v_prev[0] >> 1, 10)) >> 10);
    if (f0_a < 50) f0_a = 50; else if (f0_a > 1100) f0_a = 1100;
    int16_t f0_b = (int16_t)((200 * exp_q11_to_q(st->v_curr[0] >> 1, 10)) >> 10);
    if (f0_b < 50) f0_b = 50; else if (f0_b > 1100) f0_b = 1100;
    int16_t f_mid = (int16_t)((f0_a + f0_b) >> 1);

    /* dph = f_mid * 2^24 / sr */
    int16_t sr_scale = (st->sr == 15625) ? 1074 : 1611; /* 2^24/15625=1074, 2^24/10417=1611 */
    uint32_t dph = (uint32_t)muls16(f_mid, sr_scale);

    int32_t h_num = (st->sr == 15625) ? 7324L : 4883L; /* round(0.46875 * sr) */
    int16_t nh = (int16_t)(h_num / f_mid);
    /* Pick closest precomputed Dirichlet pulse wavetable (zero divs.w, zero sin!) */
    int band = 0;
    while (band + 1 < LUT_PULSE_BANDS && LUT_PULSE_NH[band] < nh) band++;
    const int16_t *pulse_tbl = LUT_PULSE[band];

    uint32_t ph = st->phase_q24;
    uint16_t nidx = (uint16_t)((st->noise_idx + 137) & 511);
    uint8_t v_act = st->v_active;
    uint8_t n_act = st->n_active;

    int16_t out_chunk[64];
    int out_n = 0;

    for (int i = 0; i < st->hop_frame; i++) {
        ph = (ph + dph) & 0x00FFFFFFUL;
        /* Single table lookup with linear interpolation (1 muls16, ZERO divs.w!) */
        int pidx = (int)(ph >> 16);
        int16_t pfrac = (int16_t)((ph >> 8) & 255);
        int16_t p0 = pulse_tbl[pidx];
        int16_t p1 = pulse_tbl[(pidx + 1) & 255];
        int16_t p_samp = (int16_t)(p0 + (muls16((int16_t)(p1 - p0), pfrac) >> 8));

        /* Voiced 50% OLA (N=256, hop=128) - skipped on silent frames! */
        st->v_src[st->v_src_fill++] = p_samp;
        if (st->v_src_fill == 256) {
            if (v_act) run_voiced_piece(st);
            memcpy(st->v_src, st->v_src + 128, 128 * sizeof(int16_t));
            st->v_src_fill = 128;
            st->v_ready = 1;
        }

        /* Noise 50% OLA (N=128, hop=64) - skipped completely on quiet/voiced frames! */
        st->n_src[st->n_src_fill++] = LUT_GAUSS512[nidx];
        nidx = (uint16_t)((nidx + 1) & 511);
        if (st->n_src_fill == 128) {
            if (n_act) run_noise_piece(st);
            memcpy(st->n_src, st->n_src + 64, 64 * sizeof(int16_t));
            st->n_src_fill = 64;
            st->n_ready = 1;
        }

        int v_pos = st->v_src_fill - 128; /* 0..127 */
        int n_pos = st->n_src_fill - 64;  /* 0..63 */
        if (st->v_ready && st->n_ready && v_pos >= 0 && n_pos >= 0) {
            int32_t sum = st->v_ola[v_pos] + st->n_ola[n_pos];
            out_chunk[out_n++] = sat16(sum * 5);
            if (out_n == 64) { adpcm_push_pcm16(&g_adpcm, out_chunk, out_n); out_n = 0; }
        }

        if (v_pos == 127 && st->v_ready) {
            memcpy(st->v_ola, st->v_ola + 128, 128 * sizeof(int32_t));
            memset(st->v_ola + 128, 0, 128 * sizeof(int32_t));
        }
        if (n_pos == 63 && st->n_ready) {
            memcpy(st->n_ola, st->n_ola + 64, 64 * sizeof(int32_t));
            memset(st->n_ola + 64, 0, 64 * sizeof(int32_t));
        }
    }
    st->phase_q24 = ph;
    st->noise_idx = nidx;
    if (out_n > 0) adpcm_push_pcm16(&g_adpcm, out_chunk, out_n);
    memcpy(st->v_prev, st->v_curr, sizeof(st->v_prev));
}

static int g_dec_cs = 0;
static int g_voc_cs = 0;

static void synthesize_x68k(const int *ids, const int *pitch, int n_tok, int sr) {
    KomeState *st = &g_state;
    g_dec_cs = 0;
    g_voc_cs = 0;
    adpcm_init(&g_adpcm);
    run_encoder(st, ids, pitch, n_tok);

    memset(&st->pipe.dec, 0, sizeof(st->pipe.dec));
    st->sr = sr;
    st->hop_frame = (sr == 15625) ? 167 : 111;
    st->phase_q24 = 0;
    st->rng_state = 0x12345678UL;
    st->noise_idx = 0;
    st->n_active = 0;
    st->has_prev = 0;
    memset(st->v_src, 0, sizeof(st->v_src));
    memset(st->v_ola, 0, sizeof(st->v_ola));
    st->v_src_fill = 128; st->v_ready = 0;
    memset(st->n_src, 0, sizeof(st->n_src));
    memset(st->n_ola, 0, sizeof(st->n_ola));
    st->n_src_fill = 64; st->n_ready = 0;

    int16_t x_in[KOME_D];
    int16_t v_out[KOME_OUT];
    int decoded = 0;

    printf("Synthesizing %d frames (%d Hz)", st->total_frames, sr);
    fflush(stdout);

    for (int i = 0; i < n_tok; i++) {
        int16_t t = st->durs[i];
        for (int16_t k = 0; k < t; k++) {
            int16_t r_q12 = divs16((int32_t)(2 * k + 1) * 2048, t);
            int16_t edge = k < (t - 1 - k) ? k : (int16_t)(t - 1 - k);
            if (edge > 8) edge = 8;
            int16_t f_q12[4] = { r_q12, (int16_t)(4096 - r_q12), LUT_LOG1P_Q12[t], (int16_t)(edge << 9) };
            for (int j = 0; j < KOME_D; j++) {
                int32_t pos_q10 = (muls16(f_q12[0], W_pos[j])
                                 + muls16(f_q12[1], W_pos[KOME_D + j])
                                 + muls16(f_q12[2], W_pos[2 * KOME_D + j])
                                 + muls16(f_q12[3], W_pos[3 * KOME_D + j])) >> 14;
                x_in[j] = sat16((int32_t)st->enc_out[i][j] + (W_v2[j] >> 2) + pos_q10);
            }
#ifdef __m68k__
            int td0 = _iocs_ontime().sec;
#endif
            int got = decoder_step(st, x_in, v_out);
#ifdef __m68k__
            int td1 = _iocs_ontime().sec;
            int ddt = td1 - td0; if (ddt < 0) ddt += 8640000;
            g_dec_cs += ddt;
#endif
            if (got) {
#ifdef __m68k__
                int tv0 = _iocs_ontime().sec;
#endif
                vocoder_push_frame(st, v_out);
#ifdef __m68k__
                int tv1 = _iocs_ontime().sec;
                int vdt = tv1 - tv0; if (vdt < 0) vdt += 8640000;
                g_voc_cs += vdt;
#endif
                decoded++;
                if ((decoded & 15) == 0) { putchar('.'); fflush(stdout); }
            }
        }
    }
    for (int f = 0; f < DEC_LATENCY; f++) {
#ifdef __m68k__
        int td0 = _iocs_ontime().sec;
#endif
        int got = decoder_step(st, NULL, v_out);
#ifdef __m68k__
        int td1 = _iocs_ontime().sec;
        int ddt = td1 - td0; if (ddt < 0) ddt += 8640000;
        g_dec_cs += ddt;
#endif
        if (got) {
#ifdef __m68k__
            int tv0 = _iocs_ontime().sec;
#endif
            vocoder_push_frame(st, v_out);
#ifdef __m68k__
            int tv1 = _iocs_ontime().sec;
            int vdt = tv1 - tv0; if (vdt < 0) vdt += 8640000;
            g_voc_cs += vdt;
#endif
            decoded++;
        }
    }
    vocoder_push_frame(st, v_out);
    printf(" done! (%lu ADPCM bytes)\n", (unsigned long)g_adpcm.out_bytes);
}

static int parse_phonemes(const char *str, int *ids, int *pitch, int max_n) {
    char buf[1024];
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

static int has_sjis_bytes(const char *s) {
    for (const uint8_t *p = (const uint8_t *)s; *p; p++) {
        if (*p >= 0x80) return 1;
    }
    return 0;
}

static void print_help(void) {
    printf("kome-tts for X68000 v1.3.3 (15.8KB neural TTS + YOMI.DAT / fast DIC.DAT)\n");
    printf("Usage: kome68k.x [options] [text|phonemes]\n");
    printf("Options:\n");
    printf("  -yomi     Use mame-yomi neural G2P (5,330 kanji, YOMI.DAT, default)\n");
    printf("  -dic      Use fast awa-g2p + DIC.DAT G2P (0.05s!)\n");
    printf("  -dicfile <path>  Use fast G2P with specified dictionary file\n");
    printf("  -15k      Output 15.625 kHz ADPCM (default)\n");
    printf("  -10k      Output 10.417 kHz ADPCM (faster, smaller)\n");
    printf("  -o <path> Save raw OKI ADPCM output to file\n");
    printf("  -silent   Skip ADPCM playback (-silence, -noplay alias)\n");
    printf("  -long     Play built-in long demo phrase\n");
    printf("  -help     Show this help message\n");
    printf("Examples:\n");
    printf("  kome68k.x\n");
    printf("  kome68k.x <SJIS Japanese text>\n");
    printf("  kome68k.x -dic <SJIS Japanese text>\n");
    printf("  kome68k.x -10k <SJIS Japanese text>\n");
    printf("  kome68k.x \"h/1 a/1 sh/2 i/2\"\n");
}

int main(int argc, char **argv) {
    const char *sample_short = "h/1 a/1 j/2 i/2 m/2 e/2 m/3 a/3 sh/1 I/1 t/1 e/1";
    const char *sample_long =
        "h/1 a/1 j/2 i/2 m/2 e/2 m/3 a/3 sh/1 I/1 t/1 e/1 _/0 "
        "w/1 a/1 t/2 a/2 sh/2 i/2 w/2 a/2 _/0 "
        "t/1 o/1 t/2 e/2 m/2 o/2 <sp>/0 "
        "ch/1 i/1 i/2 s/2 a/2 n/2 a/2 <sp>/0 "
        "o/1 N/2 s/2 e/2 e/2 g/3 o/3 o/1 s/1 e/1 e/1 d/1 e/1 s/1 U/1";

    const char *sample = sample_short;
    int sr = 15625;
    int adpcm_mode = 0x0403; /* 15.625 kHz L+R */
    int use_dic = 0;
    const char *dic_path = "DIC.DAT";
    const char *out_path = NULL;
    int silent_mode = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-help") == 0 || strcmp(argv[i], "-h") == 0 ||
            strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-?") == 0) {
            print_help();
            return 0;
        } else if (strcmp(argv[i], "-10k") == 0) {
            sr = 10417;
            adpcm_mode = 0x0303; /* 10.417 kHz L+R */
        } else if (strcmp(argv[i], "-15k") == 0) {
            sr = 15625;
            adpcm_mode = 0x0403; /* 15.625 kHz L+R */
        } else if (strcmp(argv[i], "-dic") == 0 || strcmp(argv[i], "-awa") == 0 || strcmp(argv[i], "-fastg2p") == 0) {
            use_dic = 1;
        } else if ((strcmp(argv[i], "-dicfile") == 0 || strcmp(argv[i], "-df") == 0) && i + 1 < argc) {
            dic_path = argv[++i];
            use_dic = 1;
        } else if (strcmp(argv[i], "-yomi") == 0) {
            use_dic = 0;
        } else if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "-out") == 0) && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "-silent") == 0 || strcmp(argv[i], "-silence") == 0 || strcmp(argv[i], "-noplay") == 0) {
            silent_mode = 1;
        } else if (strcmp(argv[i], "-long") == 0) {
            sample = sample_long;
        } else {
            sample = argv[i];
        }
    }

    init_tables(sr);
    if (use_dic) dic_load(dic_path);
    printf("kome-tts for X68000 v1.3.3 (%s + FULL-ASM, %d Hz ADPCM)\n",
           use_dic ? (g_dic.loaded ? "awa-g2p+DIC" : "awa-g2p") : "mame-yomi", sr);

    int ids[MAX_TOKENS], pitch[MAX_TOKENS];
    int n = 0;
    int yomi_cs = 0;

#ifdef __m68k__
    struct iocs_time t0 = _iocs_ontime();
#endif
    if (has_sjis_bytes(sample)) {
        if (use_dic) {
            printf("G2P (%s)... ", g_dic.loaded ? "awa-g2p+DIC" : "awa-g2p");
            fflush(stdout);
            n = dic_sjis_to_phonemes(sample, ids, pitch, MAX_TOKENS);
        } else {
            printf("G2P (SJIS mame-yomi)... ");
            fflush(stdout);
            n = yomi_sjis_to_phonemes(sample, ids, pitch, MAX_TOKENS);
        }
        printf("%d tokens\n", n);
        if (n <= 2) { printf("Nothing to speak.\n"); return 0; }
    } else {
        n = parse_phonemes(sample, ids, pitch, MAX_TOKENS);
    }
#ifdef __m68k__
    struct iocs_time ty = _iocs_ontime();
    yomi_cs = ty.sec - t0.sec;
    if (yomi_cs < 0) yomi_cs += 8640000;
    synthesize_x68k(ids, pitch, n, sr);
    struct iocs_time t1 = _iocs_ontime();
    int elapsed_cs = t1.sec - t0.sec;
    if (elapsed_cs < 0) elapsed_cs += 8640000;
    printf("Synthesis time: %d.%02d sec (yomi: %d.%02ds, dec: %d.%02ds, voc: %d.%02ds)\n",
           elapsed_cs / 100, elapsed_cs % 100,
           yomi_cs / 100, yomi_cs % 100,
           g_dec_cs / 100, g_dec_cs % 100,
           g_voc_cs / 100, g_voc_cs % 100);

    if (out_path) {
        FILE *fp = fopen(out_path, "wb");
        if (fp) {
            fwrite(g_adpcm.buf, 1, g_adpcm.out_bytes, fp);
            fclose(fp);
            printf("Saved %lu ADPCM bytes to %s\n", (unsigned long)g_adpcm.out_bytes, out_path);
        } else {
            printf("Error: failed to open %s\n", out_path);
        }
    }
    if (!silent_mode) {
        printf("Playing ADPCM (%d Hz)...\n", sr);
        _iocs_adpcmmod(0);
        _iocs_adpcmout(g_adpcm.buf, adpcm_mode, (int)g_adpcm.out_bytes);
        while (_iocs_adpcmsns() != 0) {}
    }
    printf("Finished.\n");
#else
    (void)adpcm_mode;
    (void)yomi_cs;
    (void)silent_mode;
    synthesize_x68k(ids, pitch, n, sr);
    const char *save_p = out_path ? out_path : "out_x68k.pcm";
    FILE *fp = fopen(save_p, "wb");
    if (fp) {
        fwrite(g_adpcm.buf, 1, g_adpcm.out_bytes, fp);
        fclose(fp);
    }
#endif
    return 0;
}
