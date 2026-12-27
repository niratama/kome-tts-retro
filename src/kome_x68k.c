/*
 * kome_x68k.c - kome-min.tts for SHARP X68000 / X68000 Z / Z2 (Human68k)
 *
 * Features:
 *  - Zero <math.h>, zero float/double, zero int64_t hot-paths, zero malloc
 *  - Static RAM: ~35 KB engine + 64 KB ADPCM output buffer (~8 sec @ 15.625 kHz)
 *  - Multiply-free 3-bit shift-and-add weights
 *  - Built-in OKI MSM6258V 4-bit ADPCM encoder + IOCS _iocs_adpcmout() playback
 *  - Real-time synthesis timer via IOCS _iocs_ontime()
 *
 * Build (elf2x68k):
 *   m68k-xelf-gcc -O2 -m68000 -Wall -o kome68k.x src/kome_x68k.c
 *
 * Usage on X68000:
 *   kome68k.x                         (speaks default demo sentence)
 *   kome68k.x "h/1 a/1 sh/2 i/2 ..."  (speaks custom phoneme/pitch string)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __m68k__
#include <x68k/iocs.h>
#endif

#include "model_fixed.h"
#include "lut_fixed.h"

#define TARGET_SR   15625
#define HOP_FRAME   167   /* round(256 * 15625 / 24000) */
#define MAX_TOKENS  96
#define ADPCM_BUF_SIZE 65000 /* ~8.3 sec at 15.625 kHz (4-bit ADPCM = 7812 B/sec) */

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
 * OKI MSM6258V 4-bit ADPCM Encoder (X68000 standard)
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
    int16_t est;
    int8_t  step_idx;
    uint8_t nibble_hi;
    uint8_t cur_byte;
    uint32_t out_bytes;
    uint8_t buf[ADPCM_BUF_SIZE];
} AdpcmEnc;

static AdpcmEnc g_adpcm;

static void adpcm_init(AdpcmEnc *e) {
    e->est = 0; e->step_idx = 0; e->nibble_hi = 0; e->cur_byte = 0; e->out_bytes = 0;
}

static void adpcm_push_pcm16(AdpcmEnc *e, const int16_t *pcm, int count) {
    for (int i = 0; i < count; i++) {
        if (e->out_bytes >= ADPCM_BUF_SIZE) return;
        int16_t target = pcm[i] >> 4;
        int16_t diff = target - e->est;
        uint8_t code = 0;
        if (diff < 0) { code = 8; diff = -diff; }

        int16_t step = ADPCM_STEP[e->step_idx];
        int16_t delta = step >> 3;
        if (diff >= step) { code |= 4; diff -= step; delta += step; }
        step >>= 1;
        if (diff >= step) { code |= 2; diff -= step; delta += step; }
        step >>= 1;
        if (diff >= step) { code |= 1; delta += step; }

        int32_t next_est = e->est + ((code & 8) ? -delta : delta);
        if (next_est > 2047) next_est = 2047;
        else if (next_est < -2048) next_est = -2048;
        e->est = (int16_t)next_est;

        int next_idx = e->step_idx + ADPCM_DIFF[code & 7];
        if (next_idx < 0) next_idx = 0;
        else if (next_idx > 48) next_idx = 48;
        e->step_idx = (int8_t)next_idx;

        if (!e->nibble_hi) {
            e->cur_byte = code & 0x0F;
            e->nibble_hi = 1;
        } else {
            e->buf[e->out_bytes++] = e->cur_byte | ((code & 0x0F) << 4);
            e->nibble_hi = 0;
        }
    }
}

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

    uint32_t phase_q24;
    uint32_t rng_state;

    int16_t v_prev[KOME_OUT];
    int16_t v_curr[KOME_OUT];
    int has_prev;

    int16_t v_src[256];
    int32_t v_ola_acc[256];
    int32_t v_ola_w[256];
    int v_src_fill;
    int v_piece_idx;

    int16_t n_src[128];
    int32_t n_ola_acc[128];
    int32_t n_ola_w[128];
    int n_src_fill;
    int n_piece_idx;

    int32_t fft_a[512];
    int32_t fft_b[512];
    int32_t fft_x[256];
    int32_t fft_y[256];
} KomeState;

static KomeState g_state;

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

static inline int32_t lut_sin_q24(uint32_t phase_q24) {
    uint32_t p = phase_q24 & 0x00FFFFFFUL;
    int idx = (int)(p >> 15);
    int32_t frac = (int32_t)(p & 0x7FFF);
    int32_t s0 = LUT_SIN512[idx];
    int32_t s1 = LUT_SIN512[(idx + 1) & 511];
    return s0 + (((s1 - s0) * frac) >> 15);
}

static inline int32_t lut_cos_q24(uint32_t phase_q24) {
    return lut_sin_q24(phase_q24 + 0x00400000UL);
}

static int32_t exp_q12_to_q(int32_t x_q12, int out_q) {
    if (x_q12 < -14 * 4096) x_q12 = -14 * 4096;
    if (x_q12 >   6 * 4096) x_q12 =   6 * 4096;
    int32_t y_q8 = (x_q12 * 23637) >> 18;
    int32_t ip = y_q8 >> 8;
    int32_t fp = y_q8 & 255;
    uint32_t base = LUT_EXP2_FRAC[fp];
    int shift = 15 - out_q - ip;
    if (shift >= 31) return 0;
    if (shift >= 0) return (int32_t)(base >> shift);
    if (shift < -15) return 0x7FFFFFFF;
    return (int32_t)(base << (-shift));
}

static uint32_t lfsr_next(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *st = x;
    return x;
}

static int16_t fast_gauss_q12(uint32_t *st) {
    int32_t s = 0;
    for (int k = 0; k < 4; k++) s += (int32_t)(lfsr_next(st) & 0xFFF) - 2048;
    return (int16_t)((s * 14190) >> 13);
}

static void rms_norm_vec_q10(const int16_t *r, int16_t *o) {
    uint32_t sum = 0;
    for (int j = 0; j < KOME_D; j++) {
        int32_t v = r[j] >> 2;
        sum += (uint32_t)(v * v);
    }
    uint32_t rms_q8 = isqrt32(sum / KOME_D + 1);
    if (rms_q8 < 1) rms_q8 = 1;
    int32_t inv = (int32_t)(1048576UL / rms_q8);
    for (int j = 0; j < KOME_D; j++) o[j] = sat16(((int32_t)r[j] * inv) >> 12);
}

static inline int32_t mul_3bit_odd(int32_t x, uint8_t q) {
    switch (q) {
        case 0: return -((x << 3) - x);
        case 1: return -((x << 2) + x);
        case 2: return -((x << 1) + x);
        case 3: return -x;
        case 4: return  x;
        case 5: return  (x << 1) + x;
        case 6: return  (x << 2) + x;
        default: return (x << 3) - x;
    }
}

static void matvec_3bit_q10(
    const int16_t *ar, int k,
    const uint8_t *wq, const int16_t *ws_q14, int m,
    int16_t *yr, int relu
) {
    int32_t acc[KOME_EX];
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
        int32_t v = ((acc[c] >> 3) * (int32_t)ws_q14[c]) >> 11;
        if (relu && v < 0) v = 0;
        yr[c] = sat16(v);
    }
}

static void matvec_4bit_to_q12(
    const int16_t *ar, int k,
    const uint8_t *wq, const int16_t *ws_q14, int m,
    int16_t *yr
) {
    int32_t acc[KOME_OUT];
    memset(acc, 0, (size_t)m * sizeof(int32_t));
    for (int j = 0; j < k; j++) {
        int32_t xv = ar[j];
        if (xv == 0) continue;
        int base = j * m;
        for (int c = 0; c < m; c++) {
            int idx = base + c;
            uint8_t byte = wq[idx >> 1];
            int32_t q = (idx & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
            acc[c] += xv * ((q << 1) - 15);
        }
    }
    for (int c = 0; c < m; c++) {
        int32_t v = ((acc[c] >> 3) * (int32_t)ws_q14[c]) >> 9;
        yr[c] = sat16(v);
    }
}

static void unpack_embed_row_q10(const uint8_t *wq, const int16_t *ws_q14, int row, int16_t *out) {
    int base = row * KOME_D;
    int32_t s = ws_q14[row];
    for (int j = 0; j < KOME_D; j++) {
        int idx = base + j;
        uint8_t byte = wq[idx >> 1];
        int32_t q = (idx & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
        out[j] = sat16((((q << 1) - 15) * s) >> 4);
    }
}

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
                int32_t v = (((int32_t)st->pipe.enc_r[i][j] * W_enc_g[t * KOME_D + j]) >> 12)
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
                for (int j = 0; j < KOME_D; j++) sum[j] += (int32_t)src[j] * (int32_t)wt[j];
            }
            for (int j = 0; j < KOME_D; j++) y[j] = sat16(sum[j] >> 12);
            matvec_3bit_q10(y, KOME_D, W_enc_w1_0_q, W_enc_w1_0_s, KOME_EX, a, 1);
            matvec_3bit_q10(a, KOME_EX, W_enc_w2_0_q, W_enc_w2_0_s, KOME_D, z, 0);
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
            int32_t val = (int32_t)u[0] + W_durb[0];
            if (val < 0) val = 0;
            if (val > 6 * 4096) val = 6 * 4096;
            int32_t em1_q8 = exp_q12_to_q(val, 8) - 256;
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
                int32_t v = (((int32_t)r_vec[j] * W_dec_g[t * KOME_D + j]) >> 12)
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
                for (int j = 0; j < KOME_D; j++) sum[j] += (int32_t)src[j] * (int32_t)wt[j];
            }
            for (int j = 0; j < KOME_D; j++) y[j] = sat16(sum[j] >> 12);
            matvec_3bit_q10(y, KOME_D, W_dec_w1_0_q, W_dec_w1_0_s, KOME_EX, a, 1);
            matvec_3bit_q10(a, KOME_EX, W_dec_w2_0_q, W_dec_w2_0_s, KOME_D, z, 0);

            int h_center = hp - rad;
            if (h_center < 0) h_center += h_len;
            const int16_t *h_old = st->pipe.dec.h_ring[h_off + h_center];
            for (int j = 0; j < KOME_D; j++) cur[j] = sat16((int32_t)h_old[j] + z[j]);
        }
        st->pipe.dec.r_pos[t] = (uint8_t)((rp + 1) % r_len);
        st->pipe.dec.h_pos[t] = (uint8_t)((hp + 1) % h_len);
        stage_t_idx = out_time;
    }
    if (!stage_valid) return 0;

    rms_norm_vec_q10(cur, cur);
    matvec_4bit_to_q12(cur, KOME_D, W_out_q, W_out_s, KOME_OUT, out_v);
    for (int k = 0; k < KOME_OUT; k++) {
        int32_t tmp = (int32_t)out_v[k] + W_outb[k];
        out_v[k] = sat16(((tmp * W_std[k]) >> 12) + W_mean[k]);
    }
    return 1;
}

static void fft_fixed32(int32_t *re, int32_t *im, int n, int scale_per_stage) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            int32_t t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    int step_lut = 512 / n;
    for (int h = 1, st = n >> 1; h < n; h <<= 1, st >>= 1) {
        for (int i = 0; i < n; i += (h << 1)) {
            for (int j = 0; j < h; j++) {
                int a = i + j, b = a + h;
                int idx = (j * st * step_lut) & 511;
                int32_t cw = lut_cos(idx) >> 4;
                int32_t sw = (-lut_sin(idx)) >> 4;
                int32_t x = (re[b] * cw - im[b] * sw) >> 11;
                int32_t y = (re[b] * sw + im[b] * cw) >> 11;
                int32_t ra = re[a], ia = im[a];
                if (scale_per_stage) {
                    re[b] = (ra - x) >> 1; im[b] = (ia - y) >> 1;
                    re[a] = (ra + x) >> 1; im[a] = (ia + y) >> 1;
                } else {
                    re[b] = ra - x; im[b] = ia - y;
                    re[a] = ra + x; im[a] = ia + y;
                }
            }
        }
    }
}

static void run_voiced_piece(KomeState *st, const int16_t *v_a, const int16_t *v_b, int sub_half) {
    const int n_fft = 256, h = 128;
    memset(st->fft_a, 0, 512 * sizeof(int32_t));
    memset(st->fft_b, 0, 512 * sizeof(int32_t));
    for (int i = 0; i < 80; i++) {
        int32_t avg = ((int32_t)v_a[1 + i] + v_b[1 + i]) >> 1;
        st->fft_a[i] = (avg * LUT_LIFT80[i]) >> 14;
    }
    for (int i = 0; i < 16; i++) {
        int32_t avg = ((int32_t)v_a[81 + i] + v_b[81 + i]) >> 1;
        st->fft_a[511 - i] = (avg * LUT_LIFT_P16[i]) >> 14;
    }
    st->fft_a[0] += v_a[97 + (sub_half & 1)];
    fft_fixed32(st->fft_a, st->fft_b, 512, 0);

    for (int i = 0; i < n_fft; i++) {
        int32_t w = (32768 - lut_cos(i * 2)) >> 2;
        st->fft_x[i] = ((int32_t)st->v_src[i] * w) >> 14;
        st->fft_y[i] = 0;
    }
    fft_fixed32(st->fft_x, st->fft_y, n_fft, 0);

    for (int i = 0; i <= h; i++) {
        int k = (i * 125) / 96;
        if (k > 256) k = 256;
        int32_t g_q10 = exp_q12_to_q(st->fft_a[k], 10);
        int ph = (int)((st->fft_b[k] * 1304) >> 16) & 511;
        int32_t c_q10 = (g_q10 * (lut_cos(ph) >> 4)) >> 11;
        int32_t s_q10 = (g_q10 * (lut_sin(ph) >> 4)) >> 11;
        int32_t xr = st->fft_x[i] >> 2, xi = st->fft_y[i] >> 2;
        int32_t r = (xr * c_q10 - xi * s_q10) >> 8;
        int32_t m = (i > 0 && i < h) ? ((xr * s_q10 + xi * c_q10) >> 8) : 0;
        st->fft_x[i] = r; st->fft_y[i] = -m;
        if (i > 0 && i < h) { st->fft_x[n_fft - i] = r; st->fft_y[n_fft - i] = m; }
    }
    fft_fixed32(st->fft_x, st->fft_y, n_fft, 1);

    for (int i = 0; i < n_fft; i++) {
        int32_t w = (32768 - lut_cos(i * 2)) >> 2;
        st->v_ola_acc[i] += (st->fft_x[i] * (w >> 2)) >> 12;
        st->v_ola_w[i]   += (w * w) >> 14;
    }
}

static void run_noise_piece(KomeState *st, const int16_t *v_a, int sub_qtr) {
    const int n_fft = 128, h = 64;
    memset(st->fft_a, 0, 256 * sizeof(int32_t));
    memset(st->fft_b, 0, 256 * sizeof(int32_t));
    for (int i = 0; i < 32; i++) {
        st->fft_a[i] = ((int32_t)v_a[99 + i] * LUT_LIFT80[i]) >> 14;
    }
    st->fft_a[0] += v_a[131 + (sub_qtr & 3)];
    fft_fixed32(st->fft_a, st->fft_b, 256, 0);

    for (int i = 0; i < n_fft; i++) {
        int32_t w = (32768 - lut_cos(i * 4)) >> 2;
        st->fft_x[i] = ((int32_t)st->n_src[i] * w) >> 14;
        st->fft_y[i] = 0;
    }
    fft_fixed32(st->fft_x, st->fft_y, n_fft, 0);

    for (int i = 0; i <= h; i++) {
        int k = (i * 125) / 96;
        if (k > 128) k = 128;
        int32_t g_q10 = exp_q12_to_q(st->fft_a[k], 10);
        int ph = (int)((st->fft_b[k] * 1304) >> 16) & 511;
        int32_t c_q10 = (g_q10 * (lut_cos(ph) >> 4)) >> 11;
        int32_t s_q10 = (g_q10 * (lut_sin(ph) >> 4)) >> 11;
        int32_t xr = st->fft_x[i] >> 2, xi = st->fft_y[i] >> 2;
        int32_t r = (xr * c_q10 - xi * s_q10) >> 8;
        int32_t m = (i > 0 && i < h) ? ((xr * s_q10 + xi * c_q10) >> 8) : 0;
        st->fft_x[i] = r; st->fft_y[i] = -m;
        if (i > 0 && i < h) { st->fft_x[n_fft - i] = r; st->fft_y[n_fft - i] = m; }
    }
    fft_fixed32(st->fft_x, st->fft_y, n_fft, 1);

    for (int i = 0; i < n_fft; i++) {
        int32_t w = (32768 - lut_cos(i * 4)) >> 2;
        st->n_ola_acc[i] += (st->fft_x[i] * (w >> 2)) >> 12;
        st->n_ola_w[i]   += (w * w) >> 14;
    }
}

static void vocoder_push_frame(KomeState *st, const int16_t *v_next) {
    if (!st->has_prev) {
        memcpy(st->v_prev, v_next, sizeof(st->v_prev));
        st->has_prev = 1;
        return;
    }
    memcpy(st->v_curr, v_next, sizeof(st->v_curr));

    int32_t f0_a = (200 * exp_q12_to_q(st->v_prev[0], 10)) >> 10;
    if (f0_a < 50) f0_a = 50; else if (f0_a > 1100) f0_a = 1100;
    int32_t f0_b = (200 * exp_q12_to_q(st->v_curr[0], 10)) >> 10;
    if (f0_b < 50) f0_b = 50; else if (f0_b > 1100) f0_b = 1100;

    int16_t out_chunk[64];
    int out_n = 0;

    for (int i = 0; i < HOP_FRAME; i++) {
        int32_t f_hz = (f0_a * (HOP_FRAME - i) + f0_b * i) / HOP_FRAME;
        if (f_hz < 50) f_hz = 50;
        uint32_t dph = (uint32_t)f_hz * 1074UL;
        st->phase_q24 = (st->phase_q24 + dph) & 0x00FFFFFFUL;

        int32_t h_q8 = 1875000 / f_hz;
        if (h_q8 < 256) h_q8 = 256;
        int32_t nh = h_q8 >> 8, frac = h_q8 & 255;

        int32_t d_q15 = lut_sin_q24(st->phase_q24 >> 1) << 1;
        int32_t s_q12;
        if (d_q15 > -64 && d_q15 < 64) {
            s_q12 = nh << 12;
        } else {
            uint32_t num_ph = (st->phase_q24 >> 1) * (uint32_t)(2 * nh + 1);
            s_q12 = ((lut_sin_q24(num_ph) << 12) / d_q15) - 2048;
        }
        uint32_t c_ph = st->phase_q24 * (uint32_t)(nh + 1);
        int32_t total_q12 = s_q12 + ((frac * lut_cos_q24(c_ph)) >> 11);
        uint32_t norm_q8 = isqrt32(33554432UL / (uint32_t)h_q8);
        int16_t p_samp = sat16((total_q12 * (int32_t)norm_q8) >> 8);
        int16_t n_samp = fast_gauss_q12(&st->rng_state);

        st->v_src[st->v_src_fill++] = p_samp;
        if (st->v_src_fill == 256) {
            int sub = (i * 2) / HOP_FRAME;
            run_voiced_piece(st, st->v_prev, (sub == 0) ? st->v_prev : st->v_curr, sub);
            memmove(st->v_src, st->v_src + 64, 192 * sizeof(int16_t));
            st->v_src_fill = 192;
            st->v_piece_idx++;
        }

        st->n_src[st->n_src_fill++] = n_samp;
        if (st->n_src_fill == 128) {
            int sub = (i * 4) / HOP_FRAME;
            run_noise_piece(st, st->v_prev, sub);
            memmove(st->n_src, st->n_src + 32, 96 * sizeof(int16_t));
            st->n_src_fill = 96;
            st->n_piece_idx++;
        }

        int v_pos = st->v_src_fill - 192;
        int n_pos = st->n_src_fill - 96;
        if (st->v_piece_idx >= 3 && st->n_piece_idx >= 3 && v_pos >= 0 && n_pos >= 0) {
            int32_t vw = st->v_ola_w[v_pos] >> 7;
            int32_t nw = st->n_ola_w[n_pos] >> 7;
            int32_t v_val = (vw > 0) ? ((st->v_ola_acc[v_pos] << 7) / vw) : 0;
            int32_t n_val = (nw > 0) ? ((st->n_ola_acc[n_pos] << 7) / nw) : 0;
            out_chunk[out_n++] = sat16((v_val + n_val) * 5);
            if (out_n == 64) { adpcm_push_pcm16(&g_adpcm, out_chunk, out_n); out_n = 0; }
        }

        if (v_pos == 63 && st->v_piece_idx >= 1) {
            memmove(st->v_ola_acc, st->v_ola_acc + 64, 192 * sizeof(int32_t));
            memmove(st->v_ola_w,   st->v_ola_w   + 64, 192 * sizeof(int32_t));
            memset(st->v_ola_acc + 192, 0, 64 * sizeof(int32_t));
            memset(st->v_ola_w   + 192, 0, 64 * sizeof(int32_t));
        }
        if (n_pos == 31 && st->n_piece_idx >= 1) {
            memmove(st->n_ola_acc, st->n_ola_acc + 32, 96 * sizeof(int32_t));
            memmove(st->n_ola_w,   st->n_ola_w   + 32, 96 * sizeof(int32_t));
            memset(st->n_ola_acc + 96, 0, 32 * sizeof(int32_t));
            memset(st->n_ola_w   + 96, 0, 32 * sizeof(int32_t));
        }
    }
    if (out_n > 0) adpcm_push_pcm16(&g_adpcm, out_chunk, out_n);
    memcpy(st->v_prev, st->v_curr, sizeof(st->v_prev));
}

static void synthesize_x68k(const int *ids, const int *pitch, int n_tok) {
    KomeState *st = &g_state;
    adpcm_init(&g_adpcm);
    run_encoder(st, ids, pitch, n_tok);

    memset(&st->pipe.dec, 0, sizeof(st->pipe.dec));
    st->phase_q24 = 0;
    st->rng_state = 0x12345678UL;
    st->has_prev = 0;
    memset(st->v_src, 0, sizeof(st->v_src));
    memset(st->v_ola_acc, 0, sizeof(st->v_ola_acc));
    memset(st->v_ola_w, 0, sizeof(st->v_ola_w));
    st->v_src_fill = 128; st->v_piece_idx = 0;
    memset(st->n_src, 0, sizeof(st->n_src));
    memset(st->n_ola_acc, 0, sizeof(st->n_ola_acc));
    memset(st->n_ola_w, 0, sizeof(st->n_ola_w));
    st->n_src_fill = 64; st->n_piece_idx = 0;

    int16_t x_in[KOME_D];
    int16_t v_out[KOME_OUT];
    int decoded = 0;

    printf("Synthesizing %d frames", st->total_frames);
    fflush(stdout);

    for (int i = 0; i < n_tok; i++) {
        int t = st->durs[i];
        for (int k = 0; k < t; k++) {
            int32_t r_q12 = ((2 * k + 1) * 2048) / t;
            int edge = k < (t - 1 - k) ? k : (t - 1 - k);
            if (edge > 8) edge = 8;
            int32_t f_q12[4] = { r_q12, 4096 - r_q12, LUT_LOG1P_Q12[t], edge * 512 };
            for (int j = 0; j < KOME_D; j++) {
                int32_t pos_q10 = 0;
                for (int q = 0; q < 4; q++) pos_q10 += (f_q12[q] * W_pos[q * KOME_D + j]) >> 14;
                x_in[j] = sat16((int32_t)st->enc_out[i][j] + (W_v2[j] >> 2) + pos_q10);
            }
            if (decoder_step(st, x_in, v_out)) {
                vocoder_push_frame(st, v_out);
                decoded++;
                if ((decoded & 31) == 0) { putchar('.'); fflush(stdout); }
            }
        }
    }
    for (int f = 0; f < DEC_LATENCY; f++) {
        if (decoder_step(st, NULL, v_out)) {
            vocoder_push_frame(st, v_out);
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

int main(int argc, char **argv) {
    const char *sample = (argc > 1) ? argv[1] :
        "h/1 a/1 j/2 i/2 m/2 e/2 m/3 a/3 sh/1 I/1 t/1 e/1 _/0 "
        "w/1 a/1 t/2 a/2 sh/2 i/2 w/2 a/2 _/0 "
        "t/1 o/1 t/2 e/2 m/2 o/2 <sp>/0 "
        "ch/1 i/1 i/2 s/2 a/2 n/2 a/2 <sp>/0 "
        "o/1 N/2 s/2 e/2 e/2 g/3 o/3 o/1 s/1 e/1 e/1 d/1 e/1 s/1 U/1";

    printf("kome-tts for X68000 (kome-min 15.8KB, 15.625kHz ADPCM)\n");

    int ids[MAX_TOKENS], pitch[MAX_TOKENS];
    int n = parse_phonemes(sample, ids, pitch, MAX_TOKENS);

#ifdef __m68k__
    struct iocs_time t0 = _iocs_ontime();
    synthesize_x68k(ids, pitch, n);
    struct iocs_time t1 = _iocs_ontime();
    int elapsed_cs = t1.sec - t0.sec;
    if (elapsed_cs < 0) elapsed_cs += 8640000;
    printf("Synthesis time: %d.%02d sec\n", elapsed_cs / 100, elapsed_cs % 100);

    printf("Playing ADPCM (15.625 kHz)...\n");
    _iocs_adpcmmod(0);
    _iocs_adpcmout(g_adpcm.buf, 0x0403, (int)g_adpcm.out_bytes);
    while (_iocs_adpcmsns() != 0) {}
    printf("Finished.\n");
#else
    synthesize_x68k(ids, pitch, n);
    FILE *fp = fopen("out_x68k.pcm", "wb");
    if (fp) {
        fwrite(g_adpcm.buf, 1, g_adpcm.out_bytes, fp);
        fclose(fp);
        printf("Host build: wrote out_x68k.pcm (%lu bytes)\n", (unsigned long)g_adpcm.out_bytes);
    }
#endif
    return 0;
}
