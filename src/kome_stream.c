/*
 * kome_stream.c - Zero-malloc, streaming, fixed-point implementation of kome-min.tts
 * Designed directly for X68000 (68000) & MSX2 (Z80 + MegaROM).
 *
 * Key design:
 *  - Zero <math.h>, zero float/double, zero malloc/free (100% static RAM!)
 *  - 8-stage ring-buffer pipeline for the 8-loop dilated 1D-CNN decoder
 *    (bit-exact match with full-sentence decoder using only ~15 KB RAM!)
 *  - Frame-by-frame OLA vocoder (256-pt voiced FFT, 128-pt noise FFT for <=16kHz)
 *  - Emits PCM samples incrementally via callback (ready for ADPCM / PSG / disk)
 *
 * Build: gcc -O2 -Wall -o kome_stream.exe src/kome_stream.c
 * Run:   ./kome_stream.exe [out.wav] [sample_rate]
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_fixed.h"
#include "lut_fixed.h"

#define MAX_TOKENS 96

/* Ring buffer sizes for 8 decoder loops: far = 1,2,4,1,2,4,1,2 -> radius = 3*far */
static const uint8_t DEC_FAR[KOME_DL] = { 1, 2, 4, 1, 2, 4, 1, 2 };
static const uint8_t DEC_RAD[KOME_DL] = { 3, 6, 12, 3, 6, 12, 3, 6 };
/* Total ring slots for r: sum(2*rad+1) = 7+13+25+7+13+25+7+13 = 110 */
#define DEC_R_SLOTS 110
/* Total delay slots for residual h: sum(rad+1) = 4+7+13+4+7+13+4+7 = 59 */
#define DEC_H_SLOTS 59
/* Total pipeline latency = sum(rad) = 51 frames */
#define DEC_LATENCY 51

static const uint8_t DEC_R_OFF[KOME_DL] = { 0, 7, 20, 45, 52, 65, 90, 97 };
static const uint8_t DEC_H_OFF[KOME_DL] = { 0, 4, 11, 24, 28, 35, 48, 52 };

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
 * Static RAM workspace (everything needed at runtime, zero malloc!)
 * ========================================================================== */
typedef struct {
    /* Encoder output (kept during decoding) */
    int16_t enc_out[MAX_TOKENS][KOME_D]; /* 96 * 48 * 2 = 9,216 B */
    uint8_t durs[MAX_TOKENS];            /* 96 B */
    int n_tok;
    int total_frames;

    /* Shared scratch: during encoding holds enc_r; during decoding holds 8-stage pipeline */
    union {
        int16_t enc_r[MAX_TOKENS][KOME_D]; /* 9,216 B (only used during encode) */
        struct {
            int16_t r_ring[DEC_R_SLOTS][KOME_D]; /* 110 * 48 * 2 = 10,560 B */
            int16_t h_ring[DEC_H_SLOTS][KOME_D]; /*  59 * 48 * 2 =  5,664 B */
            uint8_t r_pos[KOME_DL];
            uint8_t h_pos[KOME_DL];
            int pushed;
        } dec;
    } pipe; /* max(9216, 16240) = 16,240 B */

    /* Streaming vocoder state (~8.5 KB) */
    int sr;
    int hop_frame;
    uint32_t phase_q24;
    uint32_t rng_state;

    /* Previous frame features for voiced interpolation */
    int16_t v_prev[KOME_OUT];
    int16_t v_curr[KOME_OUT];
    int has_prev;
    int frame_idx;

    /* Voiced OLA (256-pt FFT, hop=64) */
    int16_t v_src[256];     /* sliding source buffer */
    int32_t v_ola_acc[256]; /* overlap-add accumulator */
    int32_t v_ola_w[256];   /* overlap-add window^2 sum */
    int v_src_fill;
    int v_piece_idx;

    /* Noise OLA (128-pt FFT, hop=32) */
    int16_t n_src[128];
    int32_t n_ola_acc[128];
    int32_t n_ola_w[128];
    int n_src_fill;
    int n_piece_idx;

    /* Reusable FFT scratch (shared between voiced & noise) */
    int32_t fft_a[512];
    int32_t fft_b[512];
    int32_t fft_x[256];
    int32_t fft_y[256];
} KomeState;

static KomeState g_state;

/* ==========================================================================
 * Integer math helpers (no <math.h>)
 * ========================================================================== */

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
    int32_t y_q8 = (int32_t)(((int64_t)x_q12 * 23637LL) >> 18);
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

/* ==========================================================================
 * Single-vector NN primitives (zero heap allocation!)
 * ========================================================================== */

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
        int32_t v = (int32_t)(((int64_t)acc[c] * (int64_t)ws_q14[c]) >> 14);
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
        yr[c] = sat16((int32_t)(((int64_t)acc[c] * (int64_t)ws_q14[c]) >> 12));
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

/* ==========================================================================
 * Encoder (runs once per sentence, uses only enc_out + enc_r)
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

/* ==========================================================================
 * Streaming 8-stage Ring-Buffer Decoder (bit-exact with batch decoder!)
 * ========================================================================== */

static void decoder_init(KomeState *st) {
    memset(&st->pipe.dec, 0, sizeof(st->pipe.dec));
}

/*
 * Push one input frame (or NULL to flush zeros at end of sentence).
 * Returns 1 and fills out_v[KOME_OUT] when a decoded frame emerges (after DEC_LATENCY).
 */
static int decoder_step(KomeState *st, const int16_t *in_x, int16_t *out_v) {
    int16_t cur[KOME_D];
    int valid = (in_x != NULL);
    if (valid) {
        rms_norm_vec_q10(in_x, cur);
    } else {
        memset(cur, 0, sizeof(cur));
    }

    int frame_id = st->pipe.dec.pushed++;
    int stage_valid = valid;
    int stage_t_idx = frame_id; /* time index entering current stage */

    int16_t r_vec[KOME_D], y[KOME_D], a[KOME_EX], z[KOME_D];

    for (int t = 0; t < KOME_DL; t++) {
        int far = DEC_FAR[t];
        int rad = DEC_RAD[t];
        int r_len = 2 * rad + 1;
        int h_len = rad + 1;
        int r_off = DEC_R_OFF[t];
        int h_off = DEC_H_OFF[t];

        /* Write incoming frame (or zero padding) into ring buffers */
        int rp = st->pipe.dec.r_pos[t];
        int hp = st->pipe.dec.h_pos[t];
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

        /* Output frame for this stage is delayed by `rad` steps */
        int out_time = stage_t_idx - rad;
        if (out_time < 0 || out_time >= st->total_frames) {
            stage_valid = 0;
            memset(cur, 0, sizeof(cur));
        } else {
            stage_valid = 1;
            int32_t sum[KOME_D];
            memset(sum, 0, sizeof(sum));
            /*
             * Current write index `rp` holds time `stage_t_idx`.
             * Center time `out_time` is at offset `-rad`.
             * Tap k (0..6) accesses `out_time + (k - 3)*far`,
             * which is at offset `-rad + (k - 3)*far = (k - 6)*far` from `rp`!
             */
            for (int k = 0; k < 7; k++) {
                int tap_time = out_time + (k - 3) * far;
                if (tap_time < 0 || tap_time >= st->total_frames) continue;
                int delta = (k - 6) * far; /* in [-2*rad .. 0] */
                int idx = rp + delta;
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

/* ==========================================================================
 * Streaming Vocoder (256-pt voiced FFT / 128-pt noise FFT, OLA output)
 * ========================================================================== */

static void fft_fixed(int32_t *re, int32_t *im, int n, int scale_per_stage) {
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
                int32_t cw = lut_cos(idx), sw = -lut_sin(idx);
                int32_t x = (int32_t)(((int64_t)re[b] * cw - (int64_t)im[b] * sw) >> 15);
                int32_t y = (int32_t)(((int64_t)re[b] * sw + (int64_t)im[b] * cw) >> 15);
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

static void vocoder_init(KomeState *st, int sr) {
    st->sr = sr;
    st->hop_frame = (256 * sr + 12000) / 24000;
    st->phase_q24 = 0;
    st->rng_state = 0x12345678UL;
    st->has_prev = 0;
    st->frame_idx = 0;
    memset(st->v_src, 0, sizeof(st->v_src));
    memset(st->v_ola_acc, 0, sizeof(st->v_ola_acc));
    memset(st->v_ola_w, 0, sizeof(st->v_ola_w));
    st->v_src_fill = 128; /* half-window pre-delay */
    st->v_piece_idx = 0;

    memset(st->n_src, 0, sizeof(st->n_src));
    memset(st->n_ola_acc, 0, sizeof(st->n_ola_acc));
    memset(st->n_ola_w, 0, sizeof(st->n_ola_w));
    st->n_src_fill = 64;
    st->n_piece_idx = 0;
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
    fft_fixed(st->fft_a, st->fft_b, 512, 0);

    for (int i = 0; i < n_fft; i++) {
        int32_t w = (32768 - lut_cos(i * 2)) >> 2;
        st->fft_x[i] = ((int32_t)st->v_src[i] * w) >> 14;
        st->fft_y[i] = 0;
    }
    fft_fixed(st->fft_x, st->fft_y, n_fft, 0);

    for (int i = 0; i <= h; i++) {
        int k = (int)(((int64_t)i * 256 * st->sr) / ((int64_t)h * 24000));
        if (k > 256) k = 256;
        int32_t g_q10 = exp_q12_to_q(st->fft_a[k], 10);
        int ph = (int)((st->fft_b[k] * 1304) >> 16) & 511;
        int32_t c_q10 = (int32_t)(((int64_t)g_q10 * lut_cos(ph)) >> 15);
        int32_t s_q10 = (int32_t)(((int64_t)g_q10 * lut_sin(ph)) >> 15);
        int32_t r = (int32_t)(((int64_t)st->fft_x[i] * c_q10 - (int64_t)st->fft_y[i] * s_q10) >> 10);
        int32_t m = (i > 0 && i < h) ? (int32_t)(((int64_t)st->fft_x[i] * s_q10 + (int64_t)st->fft_y[i] * c_q10) >> 10) : 0;
        st->fft_x[i] = r; st->fft_y[i] = -m;
        if (i > 0 && i < h) { st->fft_x[n_fft - i] = r; st->fft_y[n_fft - i] = m; }
    }
    fft_fixed(st->fft_x, st->fft_y, n_fft, 1);

    for (int i = 0; i < n_fft; i++) {
        int32_t w = (32768 - lut_cos(i * 2)) >> 2;
        st->v_ola_acc[i] += (st->fft_x[i] * w) >> 14;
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
    fft_fixed(st->fft_a, st->fft_b, 256, 0);

    for (int i = 0; i < n_fft; i++) {
        int32_t w = (32768 - lut_cos(i * 4)) >> 2;
        st->fft_x[i] = ((int32_t)st->n_src[i] * w) >> 14;
        st->fft_y[i] = 0;
    }
    fft_fixed(st->fft_x, st->fft_y, n_fft, 0);

    for (int i = 0; i <= h; i++) {
        int k = (int)(((int64_t)i * 128 * st->sr) / ((int64_t)h * 24000));
        if (k > 128) k = 128;
        int32_t g_q10 = exp_q12_to_q(st->fft_a[k], 10);
        int ph = (int)((st->fft_b[k] * 1304) >> 16) & 511;
        int32_t c_q10 = (int32_t)(((int64_t)g_q10 * lut_cos(ph)) >> 15);
        int32_t s_q10 = (int32_t)(((int64_t)g_q10 * lut_sin(ph)) >> 15);
        int32_t r = (int32_t)(((int64_t)st->fft_x[i] * c_q10 - (int64_t)st->fft_y[i] * s_q10) >> 10);
        int32_t m = (i > 0 && i < h) ? (int32_t)(((int64_t)st->fft_x[i] * s_q10 + (int64_t)st->fft_y[i] * c_q10) >> 10) : 0;
        st->fft_x[i] = r; st->fft_y[i] = -m;
        if (i > 0 && i < h) { st->fft_x[n_fft - i] = r; st->fft_y[n_fft - i] = m; }
    }
    fft_fixed(st->fft_x, st->fft_y, n_fft, 1);

    for (int i = 0; i < n_fft; i++) {
        int32_t w = (32768 - lut_cos(i * 4)) >> 2;
        st->n_ola_acc[i] += (st->fft_x[i] * w) >> 14;
        st->n_ola_w[i]   += (w * w) >> 14;
    }
}

typedef void (*PcmCallback)(const int16_t *samples, int count, void *user);

/* Feed one decoded frame (v_curr) into streaming vocoder and emit PCM via callback */
static void vocoder_push_frame(KomeState *st, const int16_t *v_next, PcmCallback cb, void *user) {
    if (!st->has_prev) {
        memcpy(st->v_prev, v_next, sizeof(st->v_prev));
        st->has_prev = 1;
        return;
    }
    memcpy(st->v_curr, v_next, sizeof(st->v_curr));

    /* Synthesize hop_frame excitation samples and process OLA chunks */
    int32_t f0_a = (200 * exp_q12_to_q(st->v_prev[0], 10)) >> 10;
    if (f0_a < 50) f0_a = 50; else if (f0_a > 1100) f0_a = 1100;
    int32_t f0_b = (200 * exp_q12_to_q(st->v_curr[0], 10)) >> 10;
    if (f0_b < 50) f0_b = 50; else if (f0_b > 1100) f0_b = 1100;

    int16_t out_chunk[64];
    int out_n = 0;

    for (int i = 0; i < st->hop_frame; i++) {
        int32_t f_q8 = ((f0_a * (st->hop_frame - i) + f0_b * i) << 8) / st->hop_frame;
        if (f_q8 < 50 * 256) f_q8 = 50 * 256;
        uint32_t dph = (uint32_t)(((uint64_t)f_q8 << 16) / (uint32_t)st->sr);
        st->phase_q24 = (st->phase_q24 + dph) & 0x00FFFFFFUL;

        int32_t h_q8 = (int32_t)(((int64_t)(st->sr * 120) << 8) / f_q8);
        if (h_q8 < 256) h_q8 = 256;
        int32_t nh = h_q8 >> 8, frac = h_q8 & 255;

        int32_t d_q15 = lut_sin_q24(st->phase_q24 >> 1) << 1;
        int32_t s_q12;
        if (d_q15 > -64 && d_q15 < 64) {
            s_q12 = nh << 12;
        } else {
            uint32_t num_ph = (uint32_t)(((uint64_t)st->phase_q24 * (uint64_t)(2 * nh + 1)) >> 1);
            s_q12 = (int32_t)(((int64_t)lut_sin_q24(num_ph) << 12) / d_q15) - 2048;
        }
        uint32_t c_ph = (uint32_t)((uint64_t)st->phase_q24 * (uint64_t)(nh + 1));
        int32_t total_q12 = s_q12 + ((frac * lut_cos_q24(c_ph)) >> 11);
        uint32_t norm_q8 = isqrt32((uint32_t)((2ULL << 24) / (uint32_t)h_q8));
        int16_t p_samp = sat16((total_q12 * (int32_t)norm_q8) >> 8);
        int16_t n_samp = fast_gauss_q12(&st->rng_state);

        /* Push into voiced sliding window (256, hop=64) */
        st->v_src[st->v_src_fill++] = p_samp;
        if (st->v_src_fill == 256) {
            int sub = (i * 2) / st->hop_frame;
            run_voiced_piece(st, st->v_prev, (sub == 0) ? st->v_prev : st->v_curr, sub);
            /* Shift sliding window by 64 */
            memmove(st->v_src, st->v_src + 64, 192 * sizeof(int16_t));
            st->v_src_fill = 192;
            st->v_piece_idx++;
        }

        /* Push into noise sliding window (128, hop=32) */
        st->n_src[st->n_src_fill++] = n_samp;
        if (st->n_src_fill == 128) {
            int sub = (i * 4) / st->hop_frame;
            run_noise_piece(st, st->v_prev, sub);
            memmove(st->n_src, st->n_src + 32, 96 * sizeof(int16_t));
            st->n_src_fill = 96;
            st->n_piece_idx++;
        }

        /* Emit ready OLA sample (aligned: voiced hop=64, noise hop=32) */
        int v_pos = st->v_src_fill - 192; /* 0..63 after first piece */
        int n_pos = st->n_src_fill - 96;  /* 0..31 after first piece */
        if (st->v_piece_idx >= 3 && st->n_piece_idx >= 3 && v_pos >= 0 && n_pos >= 0) {
            int32_t v_val = (st->v_ola_w[v_pos] > 0) ? (int32_t)(((int64_t)st->v_ola_acc[v_pos] << 14) / st->v_ola_w[v_pos]) : 0;
            int32_t n_val = (st->n_ola_w[n_pos] > 0) ? (int32_t)(((int64_t)st->n_ola_acc[n_pos] << 14) / st->n_ola_w[n_pos]) : 0;
            /* Fixed streaming gain: Q12 -> int16 PCM (scale = 5x avoids clipping) */
            int32_t pcm = ((v_val + n_val) * 5);
            out_chunk[out_n++] = sat16(pcm);
            if (out_n == 64) { cb(out_chunk, out_n, user); out_n = 0; }
        }

        /* Advance OLA buffers when a hop finishes */
        if (st->v_src_fill == 255) {
            /* Next sample will trigger run_voiced_piece; shift OLA now after reading pos 63 */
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
    if (out_n > 0) cb(out_chunk, out_n, user);

    memcpy(st->v_prev, st->v_curr, sizeof(st->v_prev));
    st->frame_idx++;
}

/* ==========================================================================
 * Top-level streaming synthesis driver
 * ========================================================================== */

static void synthesize_stream(const int *ids, const int *pitch, int n_tok, int sr, PcmCallback cb, void *user) {
    KomeState *st = &g_state;
    run_encoder(st, ids, pitch, n_tok);
    decoder_init(st);
    vocoder_init(st, sr);

    int16_t x_in[KOME_D];
    int16_t v_out[KOME_OUT];
    int decoded = 0;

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
                vocoder_push_frame(st, v_out, cb, user);
                decoded++;
            }
        }
    }
    /* Flush remaining DEC_LATENCY frames */
    for (int f = 0; f < DEC_LATENCY; f++) {
        if (decoder_step(st, NULL, v_out)) {
            vocoder_push_frame(st, v_out, cb, user);
            decoded++;
        }
    }
    /* Push final frame once more to drain last hop */
    vocoder_push_frame(st, v_out, cb, user);

    printf("Streaming %d Hz: %d tokens -> %d frames (static RAM: %u bytes = %.2f KB)\n",
           sr, n_tok, decoded, (unsigned)sizeof(KomeState), (double)sizeof(KomeState) / 1024.0);
}

/* ---- WAV streaming writer ---- */

typedef struct {
    FILE *fp;
    uint32_t samples;
} WavWriter;

static void wav_cb(const int16_t *samples, int count, void *user) {
    WavWriter *w = (WavWriter *)user;
    fwrite(samples, 2, (size_t)count, w->fp);
    w->samples += (uint32_t)count;
}

static void write_wav_header(FILE *fp, uint32_t sr, uint32_t n_samples) {
    uint32_t data_size = n_samples * 2;
    uint32_t riff_size = 36 + data_size;
    uint16_t fmt = 1, ch = 1, bits = 16, align = 2;
    uint32_t fmt_size = 16, byte_rate = sr * 2;
    fseek(fp, 0, SEEK_SET);
    fwrite("RIFF", 1, 4, fp); fwrite(&riff_size, 4, 1, fp); fwrite("WAVE", 1, 4, fp);
    fwrite("fmt ", 1, 4, fp); fwrite(&fmt_size, 4, 1, fp); fwrite(&fmt, 2, 1, fp);
    fwrite(&ch, 2, 1, fp);    fwrite(&sr, 4, 1, fp);       fwrite(&byte_rate, 4, 1, fp);
    fwrite(&align, 2, 1, fp); fwrite(&bits, 2, 1, fp);
    fwrite("data", 1, 4, fp); fwrite(&data_size, 4, 1, fp);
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
    const char *out_path = (argc > 1) ? argv[1] : "out_stream_12k.wav";
    int sr = (argc > 2) ? atoi(argv[2]) : 12000;
    if (sr > 16000) {
        fprintf(stderr, "Note: kome_stream uses 256-pt FFT (designed for <= 16000 Hz, e.g. 15625 / 12000 / 8000).\n");
    }
    const char *sample = (argc > 3) ? argv[3] :
        "h/1 a/1 j/2 i/2 m/2 e/2 m/3 a/3 sh/1 I/1 t/1 e/1 _/0 "
        "w/1 a/1 t/2 a/2 sh/2 i/2 w/2 a/2 _/0 "
        "t/1 o/1 t/2 e/2 m/2 o/2 <sp>/0 "
        "ch/1 i/1 i/2 s/2 a/2 n/2 a/2 <sp>/0 "
        "o/1 N/2 s/2 e/2 e/2 g/3 o/3 o/1 s/1 e/1 e/1 d/1 e/1 s/1 U/1";

    int ids[MAX_TOKENS], pitch[MAX_TOKENS];
    int n = parse_phonemes(sample, ids, pitch, MAX_TOKENS);

    WavWriter ww;
    ww.fp = fopen(out_path, "wb");
    if (!ww.fp) { perror(out_path); return 1; }
    ww.samples = 0;
    write_wav_header(ww.fp, (uint32_t)sr, 0);

    synthesize_stream(ids, pitch, n, sr, wav_cb, &ww);

    write_wav_header(ww.fp, (uint32_t)sr, ww.samples);
    fclose(ww.fp);
    printf("Wrote %s (%u samples, %.2f sec)\n", out_path, ww.samples, (double)ww.samples / sr);
    return 0;
}
