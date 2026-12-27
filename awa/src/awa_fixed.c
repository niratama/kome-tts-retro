/*
 * awa_fixed.c - Pure-C fixed-point, zero-<math.h>, zero-malloc port of awa-tts (2 KB K2FN)
 * Version: awa-v1 (24 kHz reference-matched fixed-point C)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/lut_fixed.h"
#include "awa_model_fixed.h"

#define AWA_VOCAB    56
#define AWA_N_PROS   16
#define AWA_SR       24000
#define AWA_HOP      256
#define AWA_NFFT_H   512
#define AWA_NBINS_H  257
#define AWA_NFFT_N   256
#define AWA_NBINS_N  129

#define MAX_CHARS    256
#define MAX_TOKS     256
#define MAX_FRAMES   600

enum {
    ID_PAD=0, ID_BOS=1, ID_EOS=2, ID_SP=3, ID_UNK=4, ID_PAU=5, ID_Q=6, ID_EX=7,
    ID_A=8, ID_I=9, ID_U=10, ID_E=11, ID_O=12,
    ID_UA=13, ID_UI=14, ID_UU=15, ID_UE=16, ID_UO=17,
    ID_K=18, ID_G=19, ID_S=20, ID_Z=21, ID_T=22, ID_D=23, ID_N0=24, ID_H=25, ID_B=26, ID_P=27,
    ID_M=28, ID_Y=29, ID_R=30, ID_W=31, ID_F=32, ID_J=33, ID_V=34, ID_N=35, ID_CL=36,
    ID_SH=37, ID_CH=38, ID_TS=39, ID_KY=40, ID_GY=41, ID_HY=42, ID_BY=43, ID_PY=44,
    ID_MY=45, ID_NY=46, ID_RY=47, ID_FY=48, ID_TY=49, ID_DY=50, ID_KW=51, ID_GW=52
};

/* ---------------- Fixed-point math helpers (zero <math.h>) ---------------- */
static inline int16_t sat16(int32_t x) {
    if (x > 32767) return 32767;
    if (x < -32768) return -32768;
    return (int16_t)x;
}

static uint32_t isqrt32(uint32_t n) {
    uint32_t r = 0, bit = 1UL << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0) {
        if (n >= r + bit) { n -= r + bit; r = (r >> 1) + bit; }
        else r >>= 1;
        bit >>= 2;
    }
    return r;
}

/* phase in [0..65535] -> sin in Q15 [-32767..32767] */
static inline int16_t lut_sin_q15(uint16_t ph) {
    uint16_t idx = ph >> 7;
    uint16_t frac = ph & 127;
    int32_t a = LUT_SIN512[idx];
    int32_t b = LUT_SIN512[(idx + 1) & 511];
    return (int16_t)(a + (((b - a) * (int32_t)frac) >> 7));
}

static inline int16_t lut_cos_q15(uint16_t ph) {
    return lut_sin_q15((uint16_t)(ph + 16384));
}

/* exp(x_q12) -> Q16 unsigned (clamped to [-14, +6]) */
static uint32_t exp_q12_to_q16(int32_t x_q12) {
    if (x_q12 < -57344) x_q12 = -57344; /* -14.0 */
    if (x_q12 > 24576)  x_q12 = 24576;  /* +6.0 */
    /* x * log2(e) where log2(e) = 1.44269504 = 23637 / 16384 */
    int32_t t_q12 = (int32_t)(((int64_t)x_q12 * 23637) >> 14);
    int32_t ip = t_q12 >> 12;
    uint32_t fp = (uint32_t)(t_q12 & 4095); /* [0..4095] -> LUT_EXP2_FRAC[0..256] */
    uint32_t idx = fp >> 4;
    uint32_t rem = fp & 15;
    uint32_t a = LUT_EXP2_FRAC[idx];
    uint32_t b = (idx < 255) ? (uint32_t)LUT_EXP2_FRAC[idx + 1] : 65536UL;
    uint32_t v = a + (((b - a) * rem) >> 4); /* Q15 in [32768..65536] */
    /* convert Q15 -> Q16 with shift ip */
    int sh = ip + 1;
    if (sh >= 0) {
        if (sh > 15) return 0x7FFFFFFFu;
        return v << sh;
    } else {
        int rsh = -sh;
        if (rsh >= 31) return 0;
        return v >> rsh;
    }
}

/* log1p(n)/4 in Q12 for integer n >= 0 (LUT_LOG1P_Q12 already stores log1p(n)/4 * 4096) */
static int32_t log1p_div4_q12(int n) {
    if (n <= 0) return 0;
    if (n < 128) return LUT_LOG1P_Q12[n];
    int k = 0;
    int m = n + 1;
    while (m >= 128) { m >>= 1; k++; }
    return LUT_LOG1P_Q12[m - 1] + k * 710; /* (ln(2)/4)*4096 = 710 */
}

/* ---------------- Phoneme frontend (UTF-8 Hiragana/Katakana) ---------------- */
static int is_vowel_id(int id) { return id >= ID_A && id <= ID_O; }
static int is_vless_v(int id) { return id >= ID_UA && id <= ID_UO; }
static int is_break_id(int id) { return id == ID_BOS || id == ID_EOS || id == ID_SP || id == ID_PAU || id == ID_Q || id == ID_EX; }
static int is_major_break(int id) { return id == ID_PAU || id == ID_EOS || id == ID_Q || id == ID_EX; }
static int is_voiceless_c(int id) {
    return id==ID_K||id==ID_S||id==ID_T||id==ID_H||id==ID_P||id==ID_F||
           id==ID_SH||id==ID_CH||id==ID_TS||id==ID_KY||id==ID_HY||id==ID_PY||id==ID_FY||id==ID_TY||id==ID_KW;
}
static int is_fric(int id) { return id==ID_S||id==ID_SH||id==ID_H||id==ID_F||id==ID_HY||id==ID_FY; }
static int is_mora_end(int id) { return (id >= ID_A && id <= ID_UO) || id == ID_N || id == ID_CL; }
static int is_aspirated_fric(int id) {
    return is_vless_v(id) || id==ID_S||id==ID_SH||id==ID_H||id==ID_F||id==ID_CH||id==ID_TS||
           id==ID_T||id==ID_K||id==ID_P||id==ID_HY||id==ID_KY||id==ID_PY||id==ID_TY;
}

typedef struct { int8_t p[2]; int8_t n; } Mora;

static int kana_one(uint32_t c, Mora *m) {
    static const int8_t C1[90] = {
        ID_A,ID_A,ID_I,ID_I,ID_U,ID_U,ID_E,ID_E,ID_O,ID_O,
        ID_K,ID_G,ID_K,ID_G,ID_K,ID_G,ID_K,ID_G,ID_K,ID_G,
        ID_S,ID_Z,ID_SH,ID_J,ID_S,ID_Z,ID_S,ID_Z,ID_S,ID_Z,
        ID_T,ID_D,ID_CH,ID_J,ID_CL,ID_TS,ID_Z,ID_T,ID_D,ID_T,ID_D,
        ID_N0,ID_N0,ID_N0,ID_N0,ID_N0,
        ID_H,ID_B,ID_P,ID_H,ID_B,ID_P,ID_F,ID_B,ID_P,ID_H,ID_B,ID_P,ID_H,ID_B,ID_P,
        ID_M,ID_M,ID_M,ID_M,ID_M,
        ID_Y,ID_Y,ID_Y,ID_Y,ID_Y,ID_Y,
        ID_R,ID_R,ID_R,ID_R,ID_R,
        ID_W,ID_W,ID_I,ID_E,ID_O,ID_N,ID_V,
        ID_K,ID_K,ID_V,ID_V,ID_V,ID_V
    };
    static const int8_t C2[90] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        ID_A,ID_A,ID_I,ID_I,ID_U,ID_U,ID_E,ID_E,ID_O,ID_O,
        ID_A,ID_A,ID_I,ID_I,ID_U,ID_U,ID_E,ID_E,ID_O,ID_O,
        ID_A,ID_A,ID_I,ID_I,-1,ID_U,ID_U,ID_E,ID_E,ID_O,ID_O,
        ID_A,ID_I,ID_U,ID_E,ID_O,
        ID_A,ID_A,ID_A,ID_I,ID_I,ID_I,ID_U,ID_U,ID_U,ID_E,ID_E,ID_E,ID_O,ID_O,ID_O,
        ID_A,ID_I,ID_U,ID_E,ID_O,
        ID_A,ID_A,ID_U,ID_U,ID_O,ID_O,
        ID_A,ID_I,ID_U,ID_E,ID_O,
        ID_A,ID_A,-1,-1,-1,-1,ID_U,
        ID_A,ID_E,ID_A,ID_I,ID_E,ID_O
    };
    if (c < 0x30A1 || c > 0x30FA) return 0;
    int idx = (int)(c - 0x30A1);
    m->p[0] = C1[idx];
    if (C2[idx] >= 0) { m->p[1] = C2[idx]; m->n = 2; } else { m->n = 1; }
    return 1;
}

static int kana_two(uint32_t h, uint32_t s, Mora *m) {
    int sv = -1;
    if (s == 0x30E3) sv = ID_A; else if (s == 0x30E5) sv = ID_U;
    else if (s == 0x30E7) sv = ID_O; else if (s == 0x30A7) sv = ID_E;
    if (sv >= 0) {
        int th = -1;
        switch (h) {
            case 0x30AD: th = ID_KY; break; case 0x30AE: th = ID_GY; break;
            case 0x30B7: th = ID_SH; break; case 0x30B8: th = ID_J;  break;
            case 0x30C1: th = ID_CH; break; case 0x30C2: th = ID_J;  break;
            case 0x30CB: th = ID_NY; break; case 0x30D2: th = ID_HY; break;
            case 0x30D3: th = ID_BY; break; case 0x30D4: th = ID_PY; break;
            case 0x30DF: th = ID_MY; break; case 0x30EA: th = ID_RY; break;
        }
        if (th >= 0) { m->p[0] = (int8_t)th; m->p[1] = (int8_t)sv; m->n = 2; return 1; }
    }
    int v5 = -1;
    if (s == 0x30A1) v5 = ID_A; else if (s == 0x30A3) v5 = ID_I; else if (s == 0x30A5) v5 = ID_U;
    else if (s == 0x30A7) v5 = ID_E; else if (s == 0x30A9) v5 = ID_O;
    if (h == 0x30D5) {
        if (v5 >= 0 && v5 != ID_U) { m->p[0] = ID_F; m->p[1] = (int8_t)v5; m->n = 2; return 1; }
        if (s == 0x30E3 || s == 0x30E5 || s == 0x30E7) { m->p[0] = ID_FY; m->p[1] = (int8_t)(s==0x30E3?ID_A:(s==0x30E5?ID_U:ID_O)); m->n = 2; return 1; }
    } else if (h == 0x30C6 || h == 0x30C7) {
        int c0 = (h == 0x30C6) ? ID_T : ID_D, cy = (h == 0x30C6) ? ID_TY : ID_DY;
        if (s == 0x30A3) { m->p[0] = (int8_t)c0; m->p[1] = ID_I; m->n = 2; return 1; }
        if (s == 0x30E3 || s == 0x30E5 || s == 0x30E7) { m->p[0] = (int8_t)cy; m->p[1] = (int8_t)(s==0x30E3?ID_A:(s==0x30E5?ID_U:ID_O)); m->n = 2; return 1; }
    } else if (h == 0x30C8 && s == 0x30A5) { m->p[0] = ID_T; m->p[1] = ID_U; m->n = 2; return 1; }
    else if (h == 0x30C9 && s == 0x30A5) { m->p[0] = ID_D; m->p[1] = ID_U; m->n = 2; return 1; }
    else if (h == 0x30A6 && (s == 0x30A3 || s == 0x30A7 || s == 0x30A9)) { m->p[0] = ID_W; m->p[1] = (int8_t)v5; m->n = 2; return 1; }
    else if (h == 0x30F4 && v5 >= 0 && v5 != ID_U) { m->p[0] = ID_V; m->p[1] = (int8_t)v5; m->n = 2; return 1; }
    else if (h == 0x30C4 && v5 >= 0 && v5 != ID_U) { m->p[0] = ID_TS; m->p[1] = (int8_t)v5; m->n = 2; return 1; }
    else if (h == 0x30B9 && s == 0x30A3) { m->p[0] = ID_S; m->p[1] = ID_I; m->n = 2; return 1; }
    else if (h == 0x30BA && s == 0x30A3) { m->p[0] = ID_Z; m->p[1] = ID_I; m->n = 2; return 1; }
    else if (h == 0x30A4 && s == 0x30A7) { m->p[0] = ID_Y; m->p[1] = ID_E; m->n = 2; return 1; }
    else if ((h == 0x30AF || h == 0x30B0) && (v5 >= 0 || s == 0x30EE)) {
        m->p[0] = (h == 0x30AF) ? ID_KW : ID_GW;
        m->p[1] = (int8_t)(s == 0x30EE ? ID_A : v5);
        m->n = 2; return 1;
    }
    return 0;
}

static int is_small_kana(uint32_t c) {
    return c==0x30A1||c==0x30A3||c==0x30A5||c==0x30A7||c==0x30A9||c==0x30E3||c==0x30E5||c==0x30E7||c==0x30EE;
}

static int moras_of(const uint32_t *s, int len, Mora *out, int max_out) {
    int i = 0, n = 0;
    while (i < len && n < max_out) {
        Mora m;
        if (i + 1 < len && is_small_kana(s[i + 1]) && kana_two(s[i], s[i + 1], &m)) {
            out[n++] = m; i += 2; continue;
        }
        if (s[i] == 0x30FC) {
            if (n > 0 && out[n - 1].n == 1 && out[n - 1].p[0] == ID_N) {
                m.p[0] = ID_N; m.n = 1; out[n++] = m;
            } else {
                int last_v = -1, k, j;
                for (k = n - 1; k >= 0 && last_v < 0; k--)
                    for (j = out[k].n - 1; j >= 0; j--)
                        if (is_vowel_id(out[k].p[j])) { last_v = out[k].p[j]; break; }
                if (last_v >= 0) { m.p[0] = (int8_t)last_v; m.n = 1; out[n++] = m; }
            }
        } else if (kana_one(s[i], &m)) {
            out[n++] = m;
        }
        i++;
    }
    return n;
}

static int utf8_to_cp(const char *s, uint32_t *out, int max_out) {
    const uint8_t *p = (const uint8_t *)s;
    int n = 0;
    while (*p && n < max_out) {
        uint32_t c = *p;
        if (c < 0x80) { out[n++] = c; p++; }
        else if ((c & 0xE0) == 0xC0 && p[1]) { out[n++] = ((c & 0x1F) << 6) | (p[1] & 0x3F); p += 2; }
        else if ((c & 0xF0) == 0xE0 && p[1] && p[2]) { out[n++] = ((c & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F); p += 3; }
        else if ((c & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) { out[n++] = ((c & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F); p += 4; }
        else p++;
    }
    return n;
}

static int text_to_ids_pit(const char *input, uint8_t *ids, uint8_t *pit, int max_toks) {
    static uint32_t raw[MAX_CHARS];
    static uint32_t ph_buf[MAX_CHARS];
    static int ph_off[64], ph_len[64], ph_sep[64];
    static Mora moras[MAX_TOKS];
    static uint8_t high[MAX_TOKS], brk[MAX_TOKS], falls_end[MAX_TOKS];

    int raw_n = utf8_to_cp(input, raw, MAX_CHARS);
    int fin = 0, i;
    for (i = raw_n - 1; i >= 0; i--) {
        uint32_t c = raw[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x3000) continue;
        if (c == '?' || c == 0xFF1F) { fin = ID_Q; break; }
        if (c == '!' || c == 0xFF01) { fin = ID_EX; break; }
        if (c == 0x3002 || c == '.') { fin = ID_PAU; break; }
        break;
    }

    int n_ph = 0, buf_pos = 0, cur_start = 0;
    for (i = 0; i < raw_n; i++) {
        uint32_t c = raw[i];
        if (c >= 0x3041 && c <= 0x3096) c += 0x60;
        int sep = 0;
        if (c == '/' || c == ' ' || c == 0x3000) sep = 1;
        else if (c == '_' || c == 0x3001 || c == ',' || c == 0x3002 || c == '.' || c == '?' || c == 0xFF1F || c == '!' || c == 0xFF01) sep = 2;
        if (sep) {
            if (buf_pos > cur_start && n_ph < 64) {
                ph_off[n_ph] = cur_start; ph_len[n_ph] = buf_pos - cur_start; ph_sep[n_ph] = sep; n_ph++;
                cur_start = buf_pos;
            } else if (n_ph > 0 && sep == 2) {
                ph_sep[n_ph - 1] = 2;
            }
        } else if (c == '\'' || (c >= 0x30A1 && c <= 0x30FA) || c == 0x30FC) {
            if (buf_pos < MAX_CHARS) ph_buf[buf_pos++] = c;
        }
    }
    if (buf_pos > cur_start && n_ph < 64) {
        ph_off[n_ph] = cur_start; ph_len[n_ph] = buf_pos - cur_start; ph_sep[n_ph] = 0; n_ph++;
    }

    int n_mora = 0, pi;
    for (pi = 0; pi < n_ph; pi++) {
        const uint32_t *ps = ph_buf + ph_off[pi];
        int plen = ph_len[pi];
        uint32_t plain[MAX_CHARS], pre[MAX_CHARS];
        int pn = 0, pren = 0, at = -1;
        for (i = 0; i < plen; i++) {
            if (ps[i] == '\'') { if (at < 0) at = i; }
            else { plain[pn++] = ps[i]; if (at < 0) pre[pren++] = ps[i]; }
        }
        if (pn == 0) continue;
        Mora pm[MAX_TOKS];
        int n = moras_of(plain, pn, pm, MAX_TOKS);
        if (n == 0) continue;
        int nucleus = n;
        if (at > 0) {
            Mora pre_m[MAX_TOKS];
            nucleus = moras_of(pre, pren, pre_m, MAX_TOKS);
        }
        if (nucleus >= n) nucleus = 0;
        int j;
        for (j = 0; j < n && n_mora < MAX_TOKS; j++) {
            int h = (nucleus == 1) ? (j == 0 ? 1 : 0) : ((j > 0 && (nucleus == 0 || j < nucleus)) ? 1 : 0);
            high[n_mora] = (uint8_t)h; brk[n_mora] = 0; falls_end[n_mora] = 0;
            moras[n_mora++] = pm[j];
        }
        if (plen > 0 && ps[plen - 1] == '\'' && n_mora > 0) falls_end[n_mora - 1] = 1;
        if (ph_sep[pi] != 0 && n_mora > 0) brk[n_mora - 1] = (uint8_t)ph_sep[pi];
    }
    if (n_mora == 0) return 0;
    brk[n_mora - 1] = 0;

    int L = 0, j, k;
    ids[L] = ID_BOS; pit[L++] = 0;
    for (j = 0; j < n_mora && L < max_toks - 4; j++) {
        int last_of_phrase = (brk[j] != 0) || (j + 1 == n_mora);
        int val = !high[j] ? 1 : ((!last_of_phrase && !high[j + 1]) ? 3 : 2);
        if (falls_end[j]) val = 3;
        for (k = 0; k < moras[j].n; k++) { ids[L] = (uint8_t)moras[j].p[k]; pit[L++] = (uint8_t)val; }
        if (brk[j] == 1) { ids[L] = ID_SP; pit[L++] = 0; }
        else if (brk[j] == 2) { ids[L] = ID_PAU; pit[L++] = 0; }
    }
    if (fin) { ids[L] = (uint8_t)fin; pit[L++] = 0; }
    ids[L] = ID_EOS; pit[L++] = 0;

    /* Vowel devoicing */
    typedef struct { int onset0, onset_last, end_idx, p, after; } DMora;
    static DMora dm[MAX_TOKS];
    static uint8_t done[MAX_TOKS];
    int n_dm = 0, o0 = -1, ol = -1;
    for (i = 0; i < L; i++) {
        int s = ids[i];
        if (s == ID_SP || s == ID_PAU || s == ID_Q || s == ID_EX || s == ID_EOS) {
            if (n_dm > 0 && (dm[n_dm - 1].after == 0 || dm[n_dm - 1].after == ID_SP)) dm[n_dm - 1].after = s;
        } else if (is_mora_end(s)) {
            dm[n_dm].onset0 = o0; dm[n_dm].onset_last = ol;
            dm[n_dm].end_idx = i; dm[n_dm].p = pit[i]; dm[n_dm].after = 0;
            n_dm++; o0 = ol = -1;
        } else if (!is_break_id(s) && s != ID_PAD && s != ID_UNK) {
            if (o0 < 0) o0 = s;
            ol = s;
        }
    }
    memset(done, 0, n_dm);
    for (k = 0; k < n_dm; ) {
        int v = ids[dm[k].end_idx];
        int cand_k = (v == ID_I || v == ID_U) && dm[k].onset_last >= 0 && is_voiceless_c(dm[k].onset_last);
        int is_last_k = (dm[k].after == ID_PAU || dm[k].after == ID_Q || dm[k].after == ID_EX || dm[k].after == ID_EOS);
        int can_k = (k + 1 < n_dm && !is_last_k)
            ? (dm[k].p != 3 && ids[dm[k + 1].end_idx] != ID_CL && dm[k + 1].onset0 >= 0 && is_voiceless_c(dm[k + 1].onset0))
            : (dm[k].onset_last == ID_S && v == ID_U);
        if (!cand_k || (k > 0 && done[k - 1]) || !can_k) { k++; continue; }
        if (k + 1 < n_dm && !is_last_k && dm[k + 1].onset0 >= 0 && is_fric(dm[k + 1].onset0)) {
            int v1 = ids[dm[k + 1].end_idx];
            int cand_1 = (v1 == ID_I || v1 == ID_U) && dm[k + 1].onset_last >= 0 && is_voiceless_c(dm[k + 1].onset_last);
            int is_last_1 = (dm[k + 1].after == ID_PAU || dm[k + 1].after == ID_Q || dm[k + 1].after == ID_EX || dm[k + 1].after == ID_EOS);
            int can_1 = (k + 2 < n_dm && !is_last_1)
                ? (dm[k + 1].p != 3 && ids[dm[k + 2].end_idx] != ID_CL && dm[k + 2].onset0 >= 0 && is_voiceless_c(dm[k + 2].onset0))
                : (dm[k + 1].onset_last == ID_S && v1 == ID_U);
            if (cand_1 && can_1) { done[k + 1] = 1; k += 2; continue; }
        }
        done[k] = 1; k++;
    }
    for (k = 0; k < n_dm; k++) {
        if (done[k]) {
            int idx = dm[k].end_idx;
            if (ids[idx] == ID_I) ids[idx] = ID_UI;
            else if (ids[idx] == ID_U) ids[idx] = ID_UU;
        }
    }
    return L;
}

/* ---------------- Fixed-point Prosody v2 (Q12) ---------------- */
static void compute_prosody_q12(const uint8_t *ids, const uint8_t *pit, int L, int16_t *feat) {
    memset(feat, 0, (size_t)L * AWA_N_PROS * sizeof(int16_t));
    int is_q = 0, i, k;
    for (i = 0; i < L; i++) if (ids[i] == ID_Q) is_q = 1;

    int cum_falls = 0;
    i = 0;
    while (i < L) {
        if (is_break_id(ids[i])) { i++; continue; }
        int ps = i;
        while (i < L && !is_break_id(ids[i])) i++;
        int pe = i, plen = pe - ps;
        int seen_fall = 0, had_fall = 0, idx;
        for (idx = 0; idx < plen; idx++) {
            k = ps + idx;
            feat[k * AWA_N_PROS + 6] = (plen > 1) ? (int16_t)((idx * 4096) / (plen - 1)) : 0;
            /* exp(-(pe - 1 - k) / 2.0) in Q12 */
            int32_t e7 = (int32_t)(exp_q12_to_q16(-((pe - 1 - k) * 2048)) >> 4);
            feat[k * AWA_N_PROS + 7] = (int16_t)e7;
            int32_t ds = (cum_falls * 1024);
            if (ds > 4096) ds = 4096;
            feat[k * AWA_N_PROS + 8] = (int16_t)ds;
            if (seen_fall && pit[k] == 1) feat[k * AWA_N_PROS + 9] = 4096;
            if (pit[k] == 3) { seen_fall = 1; had_fall = 1; }
        }
        if (had_fall) cum_falls++;
        if (pe < L && ids[pe] == ID_PAU) cum_falls = cum_falls > 2 ? cum_falls - 2 : 0;
    }
    int denom = (L > 1) ? (L - 1) : 1;
    for (k = 0; k < L; k++) {
        int16_t *f = feat + k * AWA_N_PROS;
        if (pit[k] <= 3) f[pit[k]] = 4096;
        f[4] = (int16_t)((k * 4096) / denom);
        f[5] = (int16_t)(exp_q12_to_q16(-((L - 1 - k) * 1024)) >> 4);
        if (is_q) {
            int32_t e10 = (int32_t)(exp_q12_to_q16(-(((L - 1 - k) * 4096) / 5)) >> 4);
            f[10] = (int16_t)(819 + ((e10 * 3277) >> 12));
        }
        int tok = ids[k], nxt = (k + 1 < L) ? ids[k + 1] : ID_EOS;
        if (is_vowel_id(tok)) f[11] = 4096;
        else if (tok == ID_N) f[11] = 2048;
        else if (is_vless_v(tok) || tok == ID_CL) f[11] = -2048;
        else if (is_break_id(tok)) f[11] = -4096;
        if ((is_vowel_id(tok) || tok == ID_N) && is_major_break(nxt)) f[12] = 4096;
        if (k >= L - 3 && !is_major_break(tok) && tok != ID_BOS) f[13] = 4096;
        if (is_major_break(tok) || tok == ID_BOS) f[14] = 4096;
        if (is_aspirated_fric(tok)) f[15] = 4096;
        else if (tok == ID_Z || tok == ID_J || tok == ID_V) f[15] = 2048;
    }
}

/* ---------------- Fixed-point ConvNeXt (Q10 activations) ---------------- */
/* RMSNorm in-place on x[T][D] in Q10 */
static void rms_norm_q10(int16_t *x, int T, int D) {
    int t, d;
    for (t = 0; t < T; t++) {
        int16_t *v = x + t * D;
        uint32_t s = 0;
        for (d = 0; d < D; d++) {
            int32_t q = v[d] >> 2; /* Q8 */
            s += (uint32_t)(q * q);
        }
        uint32_t mean_q16 = s / (uint32_t)D;
        uint32_t rms_q8 = isqrt32(mean_q16);
        if (rms_q8 < 1) rms_q8 = 1;
        /* inv_q12 = (256 * 4096) / rms_q8 = 1048576 / rms_q8 */
        uint32_t inv_q12 = 1048576UL / rms_q8;
        for (d = 0; d < D; d++) {
            v[d] = sat16(((int32_t)v[d] * (int32_t)inv_q12) >> 12);
        }
    }
}

static int16_t g_r[MAX_FRAMES * AWA_D];
static int16_t g_c[AWA_D];
static int16_t g_a[AWA_DH];

static void run_stack_q10(int16_t *h, int T, int D, int H, int ksz, int loop_off, int loops,
                          const int16_t *dw_q12,
                          const int8_t *w1_q, int32_t w1_sc_q14,
                          const int8_t *w2_q, const int16_t *w2_sc_q14) {
    int hk = ksz / 2;
    int l, t, d, j;
    for (l = 0; l < loops; l++) {
        int dil = 1 << (l % 3);
        const int16_t *g = AWA_GB_G_Q12 + (loop_off + l) * D;
        const int16_t *b = AWA_GB_B_Q12 + (loop_off + l) * D;
        for (t = 0; t < T; t++) {
            const int16_t *ht = h + t * D;
            uint32_t s = 0;
            for (d = 0; d < D; d++) { int32_t q = ht[d] >> 2; s += (uint32_t)(q * q); }
            uint32_t rms_q8 = isqrt32(s / (uint32_t)D);
            if (rms_q8 < 1) rms_q8 = 1;
            int32_t inv_q12 = (int32_t)(1048576UL / rms_q8);
            int16_t *rt = g_r + t * D;
            for (d = 0; d < D; d++) {
                int32_t rn = ((int32_t)ht[d] * inv_q12) >> 12; /* Q10 */
                int32_t val = ((rn * (int32_t)g[d]) >> 12) + (b[d] >> 2); /* Q10 */
                rt[d] = sat16(val);
            }
        }
        for (t = 0; t < T; t++) {
            for (d = 0; d < D; d++) {
                int32_t acc = 0;
                const int16_t *dwd = dw_q12 + d * ksz;
                for (j = 0; j < ksz; j++) {
                    int s = t + (j - hk) * dil;
                    if (s >= 0 && s < T) acc += (int32_t)g_r[s * D + d] * (int32_t)dwd[j];
                }
                g_c[d] = sat16(acc >> 12); /* Q10 */
            }
            for (j = 0; j < H; j++) {
                int32_t acc = 0;
                for (d = 0; d < D; d++) {
                    int8_t w = w1_q[d * H + j];
                    if (w) acc += (int32_t)g_c[d] * (int32_t)w;
                }
                if (acc > 0) g_a[j] = sat16((int32_t)(((int64_t)acc * w1_sc_q14) >> 14));
                else g_a[j] = 0;
            }
            int16_t *ht = h + t * D;
            for (d = 0; d < D; d++) {
                int32_t acc = 0;
                for (j = 0; j < H; j++) {
                    int8_t w = w2_q[j * D + d];
                    if (w) acc += (int32_t)g_a[j] * (int32_t)w;
                }
                int32_t delta = (int32_t)(((int64_t)acc * (int32_t)w2_sc_q14[d]) >> 14);
                ht[d] = sat16((int32_t)ht[d] + delta);
            }
        }
    }
    rms_norm_q10(h, T, D);
}

/* ---------------- Fixed-point Radix-2 FFT (Q15 twiddles, int32_t arrays) ---------------- */
static void fft_i32(int32_t *re, int32_t *im, int n, int inv) {
    int i, j, bit, len;
    for (i = 1, j = 0; i < n; i++) {
        bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            int32_t tr = re[i]; re[i] = re[j]; re[j] = tr;
            int32_t ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        uint16_t step = (uint16_t)(65536 / len);
        for (i = 0; i < n; i += len) {
            uint16_t ph = 0;
            for (j = 0; j < half; j++, ph += step) {
                int32_t wr = lut_cos_q15(ph);
                int32_t wi = inv ? lut_sin_q15(ph) : -lut_sin_q15(ph);
                int u = i + j, v = u + half;
                int32_t tr = (int32_t)(((int64_t)re[v] * wr - (int64_t)im[v] * wi) >> 15);
                int32_t ti = (int32_t)(((int64_t)re[v] * wi + (int64_t)im[v] * wr) >> 15);
                re[v] = re[u] - tr; im[v] = im[u] - ti;
                re[u] += tr;        im[u] += ti;
            }
        }
    }
    if (inv) {
        int sh = (n == 512) ? 9 : 8;
        for (i = 0; i < n; i++) { re[i] >>= sh; im[i] >>= sh; }
    }
}

/* Static buffers for synthesis */
static uint8_t g_ids[MAX_TOKS], g_pit[MAX_TOKS];
static int16_t g_pros[MAX_TOKS * AWA_N_PROS];
static int16_t g_h[MAX_TOKS * AWA_D];
static int16_t g_dur[MAX_TOKS];
static int16_t g_hd[MAX_FRAMES * AWA_D];
static uint16_t g_ix[MAX_FRAMES];
static int16_t g_xr0[MAX_FRAMES], g_xr1[MAX_FRAMES];
static int16_t g_f0_q[MAX_TOKS * 3];
static int16_t g_f0_macro[MAX_FRAMES];
static int16_t g_f0[MAX_FRAMES]; /* logf0 in Q12 */

/* Per-frame Mel-DCT coefficients zh (24) and zn (12) in Q10 */
static int16_t g_zh[MAX_FRAMES * AWA_CH];
static int16_t g_zn[MAX_FRAMES * AWA_CN];

/* Vocoder buffers (up to MAX_FRAMES * 256 = 153600 samples) */
#define MAX_SAMPLES (MAX_FRAMES * AWA_HOP)
static int16_t g_pulse[MAX_SAMPLES]; /* Q12 */
static int32_t g_out[MAX_SAMPLES];   /* Q12 */
static int16_t g_win512[512];        /* Hann Q15 */
static int16_t g_win256[256];        /* Hann Q15 */

static void init_hann(void) {
    int i;
    for (i = 0; i < 512; i++) {
        uint16_t ph = (uint16_t)(i * 128);
        g_win512[i] = (int16_t)((32768 - (int32_t)lut_cos_q15(ph)) >> 1);
    }
    for (i = 0; i < 256; i++) {
        uint16_t ph = (uint16_t)(i * 256);
        g_win256[i] = (int16_t)((32768 - (int32_t)lut_cos_q15(ph)) >> 1);
    }
}

/* Compute minphase filter H_r, H_i (Q14) from logmag_q12[0..h] + optional glottal phase */
static void compute_minphase_filter(const int32_t *logmag_q12, int n_fft, int add_gphase,
                                    int32_t *hr_q14, int32_t *hi_q14) {
    static int32_t re[512], im[512];
    int h = n_fft >> 1, k, i;
    for (k = 0; k <= h; k++) {
        int32_t v = logmag_q12[k];
        if (v < -57344) v = -57344;
        else if (v > 24576) v = 24576;
        re[k] = v; im[k] = 0;
        if (k > 0 && k < h) { re[n_fft - k] = v; im[n_fft - k] = 0; }
    }
    fft_i32(re, im, n_fft, 1); /* cepstrum in Q12 */
    for (k = 1; k < h; k++) re[k] <<= 1;
    for (k = h + 1; k < n_fft; k++) re[k] = 0;
    for (k = 0; k < n_fft; k++) im[k] = 0;
    if (add_gphase) {
        for (i = 0; i < AWA_NPHASE; i++) {
            re[1 + i] -= AWA_GPHASE_Q12[i];
            re[n_fft - 1 - i] += AWA_GPHASE_Q12[i];
        }
    }
    fft_i32(re, im, n_fft, 0); /* cr = re (Q12), ci = im (Q12 radians) */
    for (k = 0; k <= h; k++) {
        uint32_t g_q16 = exp_q12_to_q16(re[k]);
        /* radians Q12 -> phase uint16: ph = ci * (65536 / 2pi) / 4096 = ci * 10430 / 4096 */
        uint16_t ph = (uint16_t)((im[k] * 10430L) >> 12);
        int32_t cs = lut_cos_q15(ph);
        int32_t sn = (k == 0 || k == h) ? 0 : lut_sin_q15(ph);
        /* g_q16 * cs(Q15) >> 17 -> Q14 */
        hr_q14[k] = (int32_t)(((int64_t)g_q16 * cs) >> 17);
        hi_q14[k] = (int32_t)(((int64_t)g_q16 * sn) >> 17);
    }
}

static void eval_spec_h(int frame, int32_t *spec_q12) {
    const int16_t *z = g_zh + frame * AWA_CH;
    int b, k;
    for (b = 0; b < AWA_NBINS_H; b++) {
        int32_t acc = 0;
        for (k = 0; k < AWA_CH; k++) {
            acc += (int32_t)z[k] * (int32_t)AWA_BH_Q12[k * AWA_NBINS_H + b];
        }
        spec_q12[b] = acc >> 10; /* Q10 * Q12 >> 10 = Q12 */
    }
}

static void eval_spec_n(int frame, int32_t *spec_q12) {
    const int16_t *z = g_zn + frame * AWA_CN;
    int b, k;
    for (b = 0; b < AWA_NBINS_N; b++) {
        int32_t acc = 0;
        for (k = 0; k < AWA_CN; k++) {
            acc += (int32_t)z[k] * (int32_t)AWA_BN_Q12[k * AWA_NBINS_N + b];
        }
        spec_q12[b] = acc >> 10; /* Q12 */
    }
}

static int synthesize_awa(const char *text, int16_t *pcm_out) {
    int L = text_to_ids_pit(text, g_ids, g_pit, MAX_TOKS);
    if (L <= 0) return 0;

    compute_prosody_q12(g_ids, g_pit, L, g_pros);

    /* Encoder input: rn(art_emb[id] + pros @ pros_proj) in Q10 */
    int i, d, j, k, t;
    for (i = 0; i < L; i++) {
        const int16_t *ae = AWA_ART_EMB_Q12 + g_ids[i] * AWA_D;
        const int16_t *pi = g_pros + i * AWA_N_PROS;
        for (d = 0; d < AWA_D; d++) {
            int32_t s = (int32_t)ae[d] << 12; /* Q24 */
            for (j = 0; j < AWA_N_PROS; j++) {
                s += (int32_t)pi[j] * (int32_t)AWA_PROS_PROJ_Q12[j * AWA_D + d];
            }
            g_h[i * AWA_D + d] = sat16(s >> 14); /* Q10 */
        }
    }
    rms_norm_q10(g_h, L, AWA_D);
    run_stack_q10(g_h, L, AWA_D, AWA_EH, AWA_EK, 0, AWA_EL,
                  AWA_EDW_Q12, AWA_EW1_Q, AWA_EW1_SC_Q14, AWA_EW2_Q, AWA_EW2_SC_Q14);

    /* Durations */
    int T = 0;
    for (i = 0; i < L; i++) {
        int32_t d0 = (int32_t)AWA_BASE_DUR_Q12[g_ids[i]] << 10; /* Q22 */
        int32_t d1 = (int32_t)AWA_DURB1_Q12 << 10;
        for (d = 0; d < AWA_D; d++) {
            d0 += (int32_t)g_h[i * AWA_D + d] * (int32_t)AWA_DUR_W_Q12[d * 2];
            d1 += (int32_t)g_h[i * AWA_D + d] * (int32_t)AWA_DUR_W_Q12[d * 2 + 1];
        }
        int32_t p0 = 0, p1 = 0;
        for (j = 0; j < AWA_N_PROS; j++) {
            p0 += (int32_t)g_pros[i * AWA_N_PROS + j] * (int32_t)AWA_DUR_LIN_Q12[j * 2];
            p1 += (int32_t)g_pros[i * AWA_N_PROS + j] * (int32_t)AWA_DUR_LIN_Q12[j * 2 + 1];
        }
        d0 = (d0 >> 10) + (p0 >> 12); /* Q12 */
        d1 = (d1 >> 10) + (p1 >> 12); /* Q12 */
        int id = g_ids[i];
        int on = (id == 1 || id == 2 || id == 4 || id >= 8 || d1 > 0);
        int di = 0;
        if (on) {
            if (d0 < 0) d0 = 0; else if (d0 > 24576) d0 = 24576;
            uint32_t ex = exp_q12_to_q16(d0); /* Q16 */
            di = (int)((ex > 65536 ? (ex - 65536 + 32768) : 0) >> 16);
            if (di < 1) di = 1;
        }
        if (T + di > MAX_FRAMES) di = MAX_FRAMES - T;
        g_dur[i] = (int16_t)di;
        T += di;
    }
    if (T <= 0) return 0;

    /* Expand to frame level + positional encoding */
    int cur = 0;
    for (i = 0; i < L; i++) {
        int di = g_dur[i];
        int32_t log_di_q12 = log1p_div4_q12(di); /* log1p(di) * 0.25 in Q12 */
        int off;
        for (off = 0; off < di; off++, cur++) {
            g_ix[cur] = (uint16_t)i;
            int32_t rel = ((off * 2 + 1) * 2048) / di; /* Q12 */
            int edge = (off < di - 1 - off) ? off : (di - 1 - off);
            if (edge > 8) edge = 8;
            int32_t xp[4] = { rel, 4096 - rel, log_di_q12, edge * 512 };
            g_xr0[cur] = (int16_t)rel;
            g_xr1[cur] = (int16_t)(4096 - rel);
            for (d = 0; d < AWA_D; d++) {
                int32_t s = (int32_t)g_h[i * AWA_D + d] << 14; /* Q24 */
                for (k = 0; k < 4; k++) s += xp[k] * (int32_t)AWA_POS_Q12[k * AWA_D + d];
                g_hd[cur * AWA_D + d] = sat16(s >> 14); /* Q10 */
            }
        }
    }
    rms_norm_q10(g_hd, T, AWA_D);
    run_stack_q10(g_hd, T, AWA_D, AWA_DH, AWA_DK, AWA_EL, AWA_DL,
                  AWA_DDW_Q12, AWA_DW1_Q, AWA_DW1_SC_Q14, AWA_DW2_Q, AWA_DW2_SC_Q14);

    /* Dual-scale F0 (Q12) */
    for (i = 0; i < L; i++) {
        for (k = 0; k < 3; k++) {
            int32_t sp = 0, sh = 0;
            for (j = 0; j < AWA_N_PROS; j++) sp += (int32_t)g_pros[i * AWA_N_PROS + j] * (int32_t)AWA_F0_LIN_Q12[j * 3 + k];
            for (d = 0; d < AWA_D; d++) sh += (int32_t)g_h[i * AWA_D + d] * (int32_t)AWA_F0_H_Q12[d * 3 + k];
            g_f0_q[i * 3 + k] = sat16((sp >> 12) + (sh >> 10)); /* Q12 */
        }
    }
    for (t = 0; t < T; t++) {
        const int16_t *fq = g_f0_q + g_ix[t] * 3;
        int32_t r0 = g_xr0[t], r1 = g_xr1[t];
        int32_t c0 = (r1 * r1) >> 12;
        int32_t c1 = (r0 * r1) >> 11; /* 2*r0*r1 */
        int32_t c2 = (r0 * r0) >> 12;
        g_f0_macro[t] = sat16((c0 * fq[0] + c1 * fq[1] + c2 * fq[2]) >> 12);
    }
    for (t = 0; t < T; t++) {
        int32_t sm = 0;
        for (k = 0; k < 11; k++) {
            int s = t + k - 5;
            if (s >= 0 && s < T) sm += (int32_t)g_f0_macro[s] * (int32_t)AWA_F0_KERN_Q14[k];
        }
        int32_t fd = 0;
        for (d = 0; d < AWA_D; d++) fd += (int32_t)g_hd[t * AWA_D + d] * (int32_t)AWA_F0_D_Q12[d];
        g_f0[t] = sat16((sm >> 14) + (fd >> 10) + AWA_F0_BIAS_Q12);
    }

    /* Project decoder output -> zh (24), zn (12) in Q10 */
    for (t = 0; t < T; t++) {
        const int16_t *hdt = g_hd + t * AWA_D;
        for (k = 0; k < AWA_CH; k++) {
            int32_t s = 0;
            for (d = 0; d < AWA_D; d++) s += (int32_t)hdt[d] * (int32_t)AWA_OUT_V_Q12[d * AWA_CH + k];
            g_zh[t * AWA_CH + k] = sat16((s >> 12) + AWA_MCEP_MEAN_Q10[k]);
        }
        for (k = 0; k < AWA_CN; k++) {
            int32_t s = 0;
            for (d = 0; d < AWA_D; d++) s += (int32_t)hdt[d] * (int32_t)AWA_OUT_N_Q12[d * AWA_CN + k];
            g_zn[t * AWA_CN + k] = sat16((s >> 12) + AWA_MCEP_MEAN_Q10[AWA_CH + k]);
        }
    }

    /* ---------------- Vocoder (24 kHz fixed-point) ---------------- */
    init_hann();
    int n_samp = T * AWA_HOP;
    memset(g_out, 0, (size_t)n_samp * sizeof(int32_t));

    /* 1. Dirichlet pulse excitation (Q12) using LUT_PULSE */
    uint32_t ph_q16 = 0;
    for (t = 0; t < T; t++) {
        int32_t lf0 = g_f0[t];
        /* hz = 200 * exp(lf0), clamp [50, 1100] */
        uint32_t hz_q8 = (uint32_t)(((uint64_t)exp_q12_to_q16(lf0) * 200) >> 8);
        if (hz_q8 < (50UL << 8)) hz_q8 = 50UL << 8;
        else if (hz_q8 > (1100UL << 8)) hz_q8 = 1100UL << 8;
        /* phase step per sample in Q16: hz * 65536 / 24000 = (hz_q8 * 256) / 24000 */
        uint32_t step_q16 = (hz_q8 << 8) / AWA_SR;
        /* h = 0.47 * 24000 / hz = 11280 / hz */
        int h_int = (int)((11280UL << 8) / hz_q8);
        if (h_int < 1) h_int = 1;
        /* Select LUT_PULSE table (H values: 8,12,16,20,25,31,39,49,62,78,98,124) */
        int ti = 0;
        while (ti < LUT_PULSE_BANDS - 1 && h_int > ((int)LUT_PULSE_NH[ti] + (int)LUT_PULSE_NH[ti + 1]) / 2) ti++;
        const int16_t *ptbl = LUT_PULSE[ti];
        for (j = 0; j < AWA_HOP; j++) {
            ph_q16 = (ph_q16 + step_q16) & 0xFFFFu;
            uint16_t idx = (uint16_t)(ph_q16 >> 8);
            uint16_t frac = (uint16_t)(ph_q16 & 255);
            int32_t a = ptbl[idx];
            int32_t b = ptbl[(idx + 1) & 255];
            g_pulse[t * AWA_HOP + j] = (int16_t)(a + (((b - a) * (int32_t)frac) >> 8));
        }
    }

    /* 2. Harmonic OLA (N=512, hop=128 -> wsum = 1.5 everywhere in Hann^2) */
    {
        static int32_t spec_p[AWA_NBINS_H], spec_q[AWA_NBINS_H], lm_h[AWA_NBINS_H];
        static int32_t hr[AWA_NBINS_H], hi[AWA_NBINS_H];
        static int32_t xr[512], xi[512];
        int nhf = n_samp / 128 + 3;
        int last_p = -1, last_q = -1;
        for (j = 0; j < nhf; j++) {
            int s = j < 2 * T - 1 ? j : 2 * T - 1;
            int p = s >> 1;
            int q = ((s + 1) >> 1) < T - 1 ? ((s + 1) >> 1) : T - 1;
            if (p != last_p) { eval_spec_h(p, spec_p); last_p = p; }
            if (q == p) {
                memcpy(lm_h, spec_p, sizeof(lm_h));
            } else {
                if (q != last_q) { eval_spec_h(q, spec_q); last_q = q; }
                for (k = 0; k < AWA_NBINS_H; k++) lm_h[k] = (spec_p[k] + spec_q[k]) >> 1;
            }
            compute_minphase_filter(lm_h, 512, 1, hr, hi);
            int at = j * 128 - 256;
            for (i = 0; i < 512; i++) {
                int idx = at + i;
                int32_t x = (idx >= 0 && idx < n_samp) ? g_pulse[idx] : 0;
                xr[i] = (x * (int32_t)g_win512[i]) >> 15; /* Q12 */
                xi[i] = 0;
            }
            fft_i32(xr, xi, 512, 0);
            for (k = 0; k <= 256; k++) {
                int32_t yr = (int32_t)(((int64_t)xr[k] * hr[k] - (int64_t)xi[k] * hi[k]) >> 14);
                int32_t yi = (int32_t)(((int64_t)xr[k] * hi[k] + (int64_t)xi[k] * hr[k]) >> 14);
                if (k == 0 || k == 256) yi = 0;
                xr[k] = yr; xi[k] = yi;
                if (k > 0 && k < 256) { xr[512 - k] = yr; xi[512 - k] = -yi; }
            }
            fft_i32(xr, xi, 512, 1);
            for (i = 0; i < 512; i++) {
                int idx = at + i;
                if (idx >= 0 && idx < n_samp) {
                    /* Divide by 1.5 (Hann^2 sum at 75% overlap): * 2 / 3 */
                    int32_t v = (xr[i] * (int32_t)g_win512[i]) >> 15;
                    g_out[idx] += (v * 2) / 3;
                }
            }
        }
    }

    /* 3. Noise OLA (N=256, hop=64 -> wsum = 1.5 everywhere) */
    {
        static int32_t lm_n[AWA_NBINS_N];
        static int32_t hr[AWA_NBINS_N], hi[AWA_NBINS_N];
        static int32_t xr[256], xi[256];
        /* Generate Gaussian noise using xorshift32 + LUT_GAUSS512 (Q12) */
        static int16_t nsrc[MAX_SAMPLES];
        uint32_t rng = 0x12345678u;
        for (i = 0; i < n_samp; i++) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            nsrc[i] = LUT_GAUSS512[rng & 511];
        }
        int nnf = n_samp / 64 + 3;
        int last_pn = -1;
        for (j = 0; j < nnf; j++) {
            int pn = (j < 4 * T - 1 ? j : 4 * T - 1) >> 2;
            if (pn != last_pn) {
                eval_spec_n(pn, lm_n);
                compute_minphase_filter(lm_n, 256, 0, hr, hi);
                last_pn = pn;
            }
            int at = j * 64 - 128;
            for (i = 0; i < 256; i++) {
                int idx = at + i;
                int32_t x = (idx >= 0 && idx < n_samp) ? nsrc[idx] : 0;
                xr[i] = (x * (int32_t)g_win256[i]) >> 15;
                xi[i] = 0;
            }
            fft_i32(xr, xi, 256, 0);
            for (k = 0; k <= 128; k++) {
                int32_t yr = (int32_t)(((int64_t)xr[k] * hr[k] - (int64_t)xi[k] * hi[k]) >> 14);
                int32_t yi = (int32_t)(((int64_t)xr[k] * hi[k] + (int64_t)xi[k] * hr[k]) >> 14);
                if (k == 0 || k == 128) yi = 0;
                xr[k] = yr; xi[k] = yi;
                if (k > 0 && k < 128) { xr[256 - k] = yr; xi[256 - k] = -yi; }
            }
            fft_i32(xr, xi, 256, 1);
            for (i = 0; i < 256; i++) {
                int idx = at + i;
                if (idx >= 0 && idx < n_samp) {
                    int32_t v = (xr[i] * (int32_t)g_win256[i]) >> 15;
                    g_out[idx] += (v * 2) / 3;
                }
            }
        }
    }

    /* 4. Fade-in/out & peak-safe loudness leveling (integer) */
    int a_len = (g_dur[0] * AWA_HOP) / 4; if (a_len < 1) a_len = 1;
    int b_len = (g_dur[L - 1] * AWA_HOP) / 4; if (b_len < 1) b_len = 1;
    for (i = 0; i < n_samp; i++) {
        int32_t g1 = 32768, g2 = 32768;
        if (i < a_len) g1 = 0;
        else if (i < 2 * a_len) {
            uint16_t ph = (uint16_t)(((int32_t)(i - a_len) * 32768L) / a_len);
            g1 = (32768 - (int32_t)lut_cos_q15(ph)) >> 1;
        }
        int rem = n_samp - b_len - i;
        if (rem <= 0) g2 = 0;
        else if (rem < b_len) {
            uint16_t ph = (uint16_t)(((int32_t)rem * 32768L) / b_len);
            g2 = (32768 - (int32_t)lut_cos_q15(ph)) >> 1;
        }
        int32_t g = (g1 * g2) >> 15;
        g_out[i] = (g_out[i] * g) >> 15;
    }

    /* Target RMS ~ -18 dB (4100 in int16, or 512 in Q12), clamped gain [0.5, 2.5] + peak limit 0.97 */
    int nc = n_samp / 480;
    uint32_t top_ms = 0;
    static uint32_t chunk_ms[MAX_SAMPLES / 480 + 1];
    for (k = 0; k < nc; k++) {
        uint32_t s = 0;
        for (i = 0; i < 480; i++) {
            int32_t v = g_out[k * 480 + i] >> 2; /* Q10 */
            s += (uint32_t)(v * v) >> 8;
        }
        chunk_ms[k] = s / 480;
        if (chunk_ms[k] > top_ms) top_ms = chunk_ms[k];
    }
    uint32_t thresh = top_ms / 316; /* -25 dB = 1/316 */
    uint64_t sum_rms = 0; int mcnt = 0;
    for (k = 0; k < nc; k++) {
        if (chunk_ms[k] > thresh) { sum_rms += isqrt32(chunk_ms[k] << 8); mcnt++; }
    }
    uint32_t mean_rms_q10 = mcnt ? (uint32_t)(sum_rms / (uint64_t)mcnt) : 128;
    if (mean_rms_q10 < 1) mean_rms_q10 = 1;
    /* -18 dB = 0.12589 -> in Q10 = 129; gain_q10 = (129 << 10) / mean_rms_q10 */
    int32_t gain_q10 = (int32_t)((129UL << 10) / mean_rms_q10);
    if (gain_q10 < 512) gain_q10 = 512;
    if (gain_q10 > 2560) gain_q10 = 2560;

    int32_t pk = 0;
    for (i = 0; i < n_samp; i++) {
        int32_t v = (g_out[i] * gain_q10) >> 10; /* Q12 */
        g_out[i] = v;
        int32_t av = v < 0 ? -v : v;
        if (av > pk) pk = av;
    }
    int32_t sc_q12 = 4096;
    if (pk > 3973) sc_q12 = (3973L << 12) / pk; /* 0.97 * 4096 = 3973 */
    for (i = 0; i < n_samp; i++) {
        int32_t v = ((g_out[i] * sc_q12) >> 12) << 3; /* Q12 -> Q15 */
        if (v > 32440) v = 32440;
        else if (v < -32440) v = -32440;
        pcm_out[i] = (int16_t)v;
    }
    return n_samp;
}

static int write_wav(const char *path, const int16_t *pcm, int n) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    uint32_t dsz = (uint32_t)n * 2, rsz = 36 + dsz, sr = AWA_SR, br = AWA_SR * 2, fmt = 16;
    uint16_t pcm_t = 1, ch = 1, ba = 2, bps = 16;
    fwrite("RIFF", 1, 4, f); fwrite(&rsz, 4, 1, f); fwrite("WAVEfmt ", 1, 8, f);
    fwrite(&fmt, 4, 1, f); fwrite(&pcm_t, 2, 1, f); fwrite(&ch, 2, 1, f);
    fwrite(&sr, 4, 1, f); fwrite(&br, 4, 1, f); fwrite(&ba, 2, 1, f); fwrite(&bps, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&dsz, 4, 1, f);
    fwrite(pcm, 2, (size_t)n, f);
    fclose(f);
    return 1;
}

static int16_t g_pcm[MAX_SAMPLES];

int main(int argc, char **argv) {
    static char buf[1024];
    const char *text = "はじめまして。きょうはいいてんきですね。";
    const char *out_path = "awa/out_awa_v1.wav";
    if (argc >= 2) {
        if (strcmp(argv[1], "-") == 0) {
            size_t n = fread(buf, 1, sizeof(buf) - 1, stdin);
            buf[n] = '\0';
            text = buf;
        } else {
            text = argv[1];
        }
    }
    if (argc >= 3) out_path = argv[2];
    int n = synthesize_awa(text, g_pcm);
    if (n <= 0) {
        fprintf(stderr, "Synthesis failed\n");
        return 1;
    }
    write_wav(out_path, g_pcm, n);
    printf("awa_fixed: %d samples (%.2f s) -> %s\n", n, (double)n / AWA_SR, out_path);
    return 0;
}
