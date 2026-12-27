/*
 * awa_x68k.c - SHARP X68000 / X68000 Z / Z2 port of awa-tts (2 KB K2FN)
 * Version: awa-v2 (Streaming low-RAM, 50% sine-window OLA, 15.625 kHz ADPCM, SJIS/UTF-8 kana)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __m68k__
#include <x68k/iocs.h>
#endif

#include "../../src/lut_fixed.h"
#include "awa_model_fixed.h"

#define AWA_VOCAB      56
#define AWA_N_PROS     16
#define AWA_SR         24000
#define AWA_HOP        256
#define AWA_NFFT_H     512
#define AWA_NBINS_H    257
#define AWA_NFFT_N     256
#define AWA_NBINS_N    129

#define MAX_CHARS      256
#define MAX_TOKS       200
#define MAX_FRAMES     512
#define ADPCM_BUF_SIZE 65000

enum {
    ID_PAD=0, ID_BOS=1, ID_EOS=2, ID_SP=3, ID_UNK=4, ID_PAU=5, ID_Q=6, ID_EX=7,
    ID_A=8, ID_I=9, ID_U=10, ID_E=11, ID_O=12,
    ID_UA=13, ID_UI=14, ID_UU=15, ID_UE=16, ID_UO=17,
    ID_K=18, ID_G=19, ID_S=20, ID_Z=21, ID_T=22, ID_D=23, ID_N0=24, ID_H=25, ID_B=26, ID_P=27,
    ID_M=28, ID_Y=29, ID_R=30, ID_W=31, ID_F=32, ID_J=33, ID_V=34, ID_N=35, ID_CL=36,
    ID_SH=37, ID_CH=38, ID_TS=39, ID_KY=40, ID_GY=41, ID_HY=42, ID_BY=43, ID_PY=44,
    ID_MY=45, ID_NY=46, ID_RY=47, ID_FY=48, ID_TY=49, ID_DY=50, ID_KW=51, ID_GW=52
};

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

static void adpcm_push_sample(AdpcmEnc *e, int16_t s) {
    if (e->out_bytes >= ADPCM_BUF_SIZE) return;
    int16_t diff = (s >> 4) - e->est;
    uint8_t code = 0;
    if (diff < 0) { code = 8; diff = -diff; }
    int16_t step = ADPCM_STEP[e->step_idx];
    int16_t delta = step >> 3;
    if (diff >= step) { code |= 4; diff -= step; delta += step; }
    step >>= 1;
    if (diff >= step) { code |= 2; diff -= step; delta += step; }
    step >>= 1;
    if (diff >= step) { code |= 1; delta += step; }
    if (code & 8) e->est -= delta; else e->est += delta;
    if (e->est > 2047) e->est = 2047;
    else if (e->est < -2048) e->est = -2048;
    e->step_idx += ADPCM_DIFF[code & 7];
    if (e->step_idx < 0) e->step_idx = 0;
    else if (e->step_idx > 48) e->step_idx = 48;
    if (!e->nibble_hi) {
        e->cur_byte = code & 0x0F;
        e->nibble_hi = 1;
    } else {
        e->buf[e->out_bytes++] = (uint8_t)(e->cur_byte | ((code & 0x0F) << 4));
        e->nibble_hi = 0;
    }
}

static void adpcm_flush(AdpcmEnc *e) {
    if (e->nibble_hi && e->out_bytes < ADPCM_BUF_SIZE) {
        e->buf[e->out_bytes++] = e->cur_byte;
        e->nibble_hi = 0;
    }
}

/* ==========================================================================
 * Fixed-point math helpers (zero <math.h>, 68000-friendly)
 * ========================================================================== */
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

static uint32_t exp_q12_to_q16(int32_t x_q12) {
    if (x_q12 < -57344) x_q12 = -57344;
    if (x_q12 > 24576)  x_q12 = 24576;
    int32_t t_q12 = (int32_t)(((int32_t)(x_q12 >> 2) * 23637L) >> 12);
    int32_t ip = t_q12 >> 12;
    uint32_t fp = (uint32_t)(t_q12 & 4095);
    uint32_t idx = fp >> 4;
    uint32_t rem = fp & 15;
    uint32_t a = LUT_EXP2_FRAC[idx];
    uint32_t b = (idx < 255) ? (uint32_t)LUT_EXP2_FRAC[idx + 1] : 65536UL;
    uint32_t v = a + (((b - a) * rem) >> 4);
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

static int32_t log1p_div4_q12(int n) {
    if (n <= 0) return 0;
    if (n < 128) return LUT_LOG1P_Q12[n];
    int k = 0, m = n + 1;
    while (m >= 128) { m >>= 1; k++; }
    return LUT_LOG1P_Q12[m - 1] + k * 710;
}

/* ==========================================================================
 * SJIS / UTF-8 Kana Frontend
 * ========================================================================== */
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

static int is_valid_utf8_jp(const char *s) {
    const uint8_t *p = (const uint8_t *)s;
    int has_mb = 0;
    while (*p) {
        if (*p < 0x80) { p++; continue; }
        if ((*p & 0xF0) == 0xE0 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) {
            has_mb = 1; p += 3;
        } else return 0;
    }
    return has_mb;
}

static int decode_to_cp(const char *s, uint32_t *out, int max_out) {
    const uint8_t *p = (const uint8_t *)s;
    int n = 0;
    if (is_valid_utf8_jp(s)) {
        while (*p && n < max_out) {
            uint32_t c = *p;
            if (c < 0x80) { out[n++] = c; p++; }
            else if ((c & 0xF0) == 0xE0 && p[1] && p[2]) {
                out[n++] = ((c & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
                p += 3;
            } else p++;
        }
        return n;
    }
    while (*p && n < max_out) {
        uint8_t b0 = *p++;
        if (b0 < 0x80) {
            out[n++] = b0;
        } else if ((b0 >= 0x81 && b0 <= 0x9F) || (b0 >= 0xE0 && b0 <= 0xFC)) {
            uint8_t b1 = *p;
            if (!b1) break;
            p++;
            uint16_t sj = (uint16_t)((b0 << 8) | b1);
            if (sj >= 0x829F && sj <= 0x82F1) out[n++] = 0x3041 + (sj - 0x829F);
            else if (sj >= 0x8340 && sj <= 0x837E) out[n++] = 0x30A1 + (sj - 0x8340);
            else if (sj >= 0x8380 && sj <= 0x8396) out[n++] = 0x30A1 + (sj - 0x8341);
            else if (sj == 0x815B) out[n++] = 0x30FC;
            else if (sj == 0x8141) out[n++] = 0x3001;
            else if (sj == 0x8142) out[n++] = 0x3002;
            else if (sj == 0x8140) out[n++] = 0x3000;
            else if (sj == 0x8148) out[n++] = 0xFF1F;
            else if (sj == 0x8149) out[n++] = 0xFF01;
        }
    }
    return n;
}

static int text_to_ids_pit(const char *input, uint8_t *ids, uint8_t *pit, int max_toks) {
    static uint32_t raw[MAX_CHARS];
    static uint32_t ph_buf[MAX_CHARS];
    static int ph_off[64], ph_len[64], ph_sep[64];
    static Mora moras[MAX_TOKS];
    static uint8_t high[MAX_TOKS], brk[MAX_TOKS], falls_end[MAX_TOKS];

    int raw_n = decode_to_cp(input, raw, MAX_CHARS);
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

/* ==========================================================================
 * Prosody & ConvNeXt (Q10 activations, 16x16->32 only)
 * ========================================================================== */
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
            feat[k * AWA_N_PROS + 6] = (plen > 1) ? (int16_t)((idx * 4096L) / (plen - 1)) : 0;
            feat[k * AWA_N_PROS + 7] = (int16_t)(exp_q12_to_q16(-((int32_t)(pe - 1 - k) * 2048L)) >> 4);
            int32_t ds = (int32_t)cum_falls * 1024;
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
        f[4] = (int16_t)(((int32_t)k * 4096L) / denom);
        f[5] = (int16_t)(exp_q12_to_q16(-((int32_t)(L - 1 - k) * 1024L)) >> 4);
        if (is_q) {
            int32_t e10 = (int32_t)(exp_q12_to_q16(-(((int32_t)(L - 1 - k) * 4096L) / 5)) >> 4);
            f[10] = (int16_t)(819 + ((e10 * 3277L) >> 12));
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

static void rms_norm_q10(int16_t *x, int T, int D) {
    int t, d;
    for (t = 0; t < T; t++) {
        int16_t *v = x + t * D;
        uint32_t s = 0;
        for (d = 0; d < D; d++) {
            int16_t q = v[d] >> 2;
            s += (uint32_t)((int32_t)q * (int32_t)q);
        }
        uint32_t rms_q8 = isqrt32(s / (uint32_t)D);
        if (rms_q8 < 1) rms_q8 = 1;
        int16_t inv_q12 = (int16_t)(1048576UL / rms_q8);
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
                          const int8_t *w1_q, int16_t w1_sc_q14,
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
            for (d = 0; d < D; d++) { int16_t q = ht[d] >> 2; s += (uint32_t)((int32_t)q * (int32_t)q); }
            uint32_t rms_q8 = isqrt32(s / (uint32_t)D);
            if (rms_q8 < 1) rms_q8 = 1;
            int16_t inv_q12 = (int16_t)(1048576UL / rms_q8);
            int16_t *rt = g_r + t * D;
            for (d = 0; d < D; d++) {
                int16_t rn = (int16_t)(((int32_t)ht[d] * (int32_t)inv_q12) >> 12);
                int32_t val = (((int32_t)rn * (int32_t)g[d]) >> 12) + (b[d] >> 2);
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
                g_c[d] = sat16(acc >> 12);
            }
            for (j = 0; j < H; j++) {
                int32_t acc = 0;
                for (d = 0; d < D; d++) {
                    int8_t w = w1_q[d * H + j];
                    if (w) acc += (int32_t)g_c[d] * (int32_t)w;
                }
                if (acc > 0) {
                    g_a[j] = sat16(((int32_t)sat16(acc >> 4) * (int32_t)w1_sc_q14) >> 10);
                } else {
                    g_a[j] = 0;
                }
            }
            int16_t *ht = h + t * D;
            for (d = 0; d < D; d++) {
                int32_t acc = 0;
                for (j = 0; j < H; j++) {
                    int8_t w = w2_q[j * D + d];
                    if (w) acc += (int32_t)g_a[j] * (int32_t)w;
                }
                int32_t delta = ((int32_t)sat16(acc >> 4) * (int32_t)w2_sc_q14[d]) >> 10;
                ht[d] = sat16((int32_t)ht[d] + delta);
            }
        }
    }
    rms_norm_q10(h, T, D);
}

/* ==========================================================================
 * 16-bit Radix-2 FFT with configurable per-stage shift mask (16x16->32 only!)
 * scale_mask bit s (0..8) == 1 -> shift >>1 at stage s (len = 2 << s)
 * ========================================================================== */
static void fft_i16_ex(int16_t *re, int16_t *im, int n, int inv, uint16_t scale_mask) {
    int i, j, bit, len, stage = 0;
    for (i = 1, j = 0; i < n; i++) {
        bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            int16_t tr = re[i]; re[i] = re[j]; re[j] = tr;
            int16_t ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (len = 2; len <= n; len <<= 1, stage++) {
        int half = len >> 1;
        int do_sh = (scale_mask >> stage) & 1;
        uint16_t step = (uint16_t)(65536 / len);
        if (len == 2) {
            if (do_sh) {
                for (i = 0; i < n; i += 2) {
                    int32_t ur = re[i], ui = im[i], vr = re[i + 1], vi = im[i + 1];
                    re[i] = (int16_t)((ur + vr) >> 1); im[i] = (int16_t)((ui + vi) >> 1);
                    re[i + 1] = (int16_t)((ur - vr) >> 1); im[i + 1] = (int16_t)((ui - vi) >> 1);
                }
            } else {
                for (i = 0; i < n; i += 2) {
                    int32_t ur = re[i], ui = im[i], vr = re[i + 1], vi = im[i + 1];
                    re[i] = sat16(ur + vr); im[i] = sat16(ui + vi);
                    re[i + 1] = sat16(ur - vr); im[i + 1] = sat16(ui - vi);
                }
            }
            continue;
        }
        for (i = 0; i < n; i += len) {
            uint16_t ph = 0;
            for (j = 0; j < half; j++, ph += step) {
                int16_t wr = lut_cos_q15(ph);
                int16_t wi = inv ? lut_sin_q15(ph) : (int16_t)(-lut_sin_q15(ph));
                int u = i + j, v = u + half;
                int32_t tr = ((int32_t)re[v] * (int32_t)wr - (int32_t)im[v] * (int32_t)wi) >> 15;
                int32_t ti = ((int32_t)re[v] * (int32_t)wi + (int32_t)im[v] * (int32_t)wr) >> 15;
                int32_t ur = re[u], ui = im[u];
                if (do_sh) {
                    re[v] = (int16_t)((ur - tr) >> 1); im[v] = (int16_t)((ui - ti) >> 1);
                    re[u] = (int16_t)((ur + tr) >> 1); im[u] = (int16_t)((ui + ti) >> 1);
                } else {
                    re[v] = sat16(ur - tr); im[v] = sat16(ui - ti);
                    re[u] = sat16(ur + tr); im[u] = sat16(ui + ti);
                }
            }
        }
    }
}

/* Static buffers */
static uint8_t g_ids[MAX_TOKS], g_pit[MAX_TOKS];
static int16_t g_pros[MAX_TOKS * AWA_N_PROS];
static int16_t g_h[MAX_TOKS * AWA_D];
static int16_t g_dur[MAX_TOKS];
static int16_t g_hd[MAX_FRAMES * AWA_D];
static uint16_t g_ix[MAX_FRAMES];
static int16_t g_xr0[MAX_FRAMES], g_xr1[MAX_FRAMES];
static int16_t g_f0_q[MAX_TOKS * 3];
static int16_t g_f0_macro[MAX_FRAMES];
static int16_t g_f0[MAX_FRAMES];

static int16_t g_sinw512[512];
static int16_t g_sinw256[256];

static void init_windows(void) {
    int i;
    for (i = 0; i < 512; i++) g_sinw512[i] = lut_sin_q15((uint16_t)(i * 64));
    for (i = 0; i < 256; i++) g_sinw256[i] = lut_sin_q15((uint16_t)(i * 128));
}

/* Compute minphase filter H_r, H_i (Q12) from logmag_q10[0..h] */
static void compute_minphase_q12(const int16_t *logmag_q10, int n_fft, int add_gphase,
                                 int16_t *hr_q12, int16_t *hi_q12) {
    static int16_t re[512], im[512];
    int h = n_fft >> 1, k, i;
    uint16_t all_sh = (n_fft == 512) ? 0x01FFu : 0x00FFu;
    for (k = 0; k <= h; k++) {
        int16_t v = logmag_q10[k];
        if (v < -14336) v = -14336;
        else if (v > 6144) v = 6144;
        re[k] = v; im[k] = 0;
        if (k > 0 && k < h) { re[n_fft - k] = v; im[n_fft - k] = 0; }
    }
    /* IFFT scaled by 1/N -> exact cepstrum in Q10 */
    fft_i16_ex(re, im, n_fft, 1, all_sh);
    for (k = 1; k < h; k++) re[k] = sat16((int32_t)re[k] << 1);
    for (k = h + 1; k < n_fft; k++) re[k] = 0;
    for (k = 0; k < n_fft; k++) im[k] = 0;
    if (add_gphase) {
        for (i = 0; i < AWA_NPHASE; i++) {
            int16_t gp = AWA_GPHASE_Q12[i] >> 2; /* Q10 */
            re[1 + i] -= gp;
            re[n_fft - 1 - i] += gp;
        }
    }
    /* Unscaled forward FFT -> cr (Q10 logmag), ci (Q10 rad) */
    fft_i16_ex(re, im, n_fft, 0, 0x0000u);
    for (k = 0; k <= h; k++) {
        uint32_t g_q16 = exp_q12_to_q16((int32_t)re[k] << 2);
        uint16_t ph = (uint16_t)(((int32_t)im[k] * 10430L) >> 10);
        int16_t cs = lut_cos_q15(ph);
        int16_t sn = (k == 0 || k == h) ? 0 : lut_sin_q15(ph);
        int32_t g_q12 = (int32_t)(g_q16 >> 4);
        if (g_q12 > 32767) g_q12 = 32767;
        hr_q12[k] = sat16((g_q12 * (int32_t)cs) >> 15);
        hi_q12[k] = sat16((g_q12 * (int32_t)sn) >> 15);
    }
}

#ifdef __m68k__
static int g_dec_cs = 0, g_voc_cs = 0;
#endif

static int synthesize_awa_x68k(const char *text, int out_sr) {
    int L = text_to_ids_pit(text, g_ids, g_pit, MAX_TOKS);
    if (L <= 0) return 0;

#ifdef __m68k__
    struct iocs_time td0 = _iocs_ontime();
#endif
    compute_prosody_q12(g_ids, g_pit, L, g_pros);

    int i, d, j, k, t;
    for (i = 0; i < L; i++) {
        const int16_t *ae = AWA_ART_EMB_Q12 + g_ids[i] * AWA_D;
        const int16_t *pi = g_pros + i * AWA_N_PROS;
        for (d = 0; d < AWA_D; d++) {
            int32_t s = (int32_t)ae[d] << 12;
            for (j = 0; j < AWA_N_PROS; j++) s += (int32_t)pi[j] * (int32_t)AWA_PROS_PROJ_Q12[j * AWA_D + d];
            g_h[i * AWA_D + d] = sat16(s >> 14);
        }
    }
    rms_norm_q10(g_h, L, AWA_D);
    run_stack_q10(g_h, L, AWA_D, AWA_EH, AWA_EK, 0, AWA_EL,
                  AWA_EDW_Q12, AWA_EW1_Q, AWA_EW1_SC_Q14, AWA_EW2_Q, AWA_EW2_SC_Q14);

    int T = 0;
    for (i = 0; i < L; i++) {
        int32_t d0 = (int32_t)AWA_BASE_DUR_Q12[g_ids[i]] << 10;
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
        d0 = (d0 >> 10) + (p0 >> 12);
        d1 = (d1 >> 10) + (p1 >> 12);
        int id = g_ids[i];
        int on = (id == 1 || id == 2 || id == 4 || id >= 8 || d1 > 0);
        int di = 0;
        if (on) {
            if (d0 < 0) d0 = 0; else if (d0 > 24576) d0 = 24576;
            uint32_t ex = exp_q12_to_q16(d0);
            di = (int)((ex > 65536 ? (ex - 65536 + 32768) : 0) >> 16);
            if (di < 1) di = 1;
        }
        if (T + di > MAX_FRAMES) di = MAX_FRAMES - T;
        g_dur[i] = (int16_t)di;
        T += di;
    }
    if (T <= 0) return 0;

    int cur = 0;
    for (i = 0; i < L; i++) {
        int di = g_dur[i];
        int32_t log_di_q12 = log1p_div4_q12(di);
        int off;
        for (off = 0; off < di; off++, cur++) {
            g_ix[cur] = (uint16_t)i;
            int32_t rel = ((int32_t)(off * 2 + 1) * 2048L) / di;
            int edge = (off < di - 1 - off) ? off : (di - 1 - off);
            if (edge > 8) edge = 8;
            int32_t xp[4] = { rel, 4096 - rel, log_di_q12, edge * 512 };
            g_xr0[cur] = (int16_t)rel;
            g_xr1[cur] = (int16_t)(4096 - rel);
            for (d = 0; d < AWA_D; d++) {
                int32_t s = (int32_t)g_h[i * AWA_D + d] << 14;
                for (k = 0; k < 4; k++) s += xp[k] * (int32_t)AWA_POS_Q12[k * AWA_D + d];
                g_hd[cur * AWA_D + d] = sat16(s >> 14);
            }
        }
    }
    rms_norm_q10(g_hd, T, AWA_D);
    run_stack_q10(g_hd, T, AWA_D, AWA_DH, AWA_DK, AWA_EL, AWA_DL,
                  AWA_DDW_Q12, AWA_DW1_Q, AWA_DW1_SC_Q14, AWA_DW2_Q, AWA_DW2_SC_Q14);

    for (i = 0; i < L; i++) {
        for (k = 0; k < 3; k++) {
            int32_t sp = 0, sh = 0;
            for (j = 0; j < AWA_N_PROS; j++) sp += (int32_t)g_pros[i * AWA_N_PROS + j] * (int32_t)AWA_F0_LIN_Q12[j * 3 + k];
            for (d = 0; d < AWA_D; d++) sh += (int32_t)g_h[i * AWA_D + d] * (int32_t)AWA_F0_H_Q12[d * 3 + k];
            g_f0_q[i * 3 + k] = sat16((sp >> 12) + (sh >> 10));
        }
    }
    for (t = 0; t < T; t++) {
        const int16_t *fq = g_f0_q + g_ix[t] * 3;
        int32_t r0 = g_xr0[t], r1 = g_xr1[t];
        int32_t c0 = (r1 * r1) >> 12;
        int32_t c1 = (r0 * r1) >> 11;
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
#ifdef __m68k__
    struct iocs_time td1 = _iocs_ontime();
    g_dec_cs = td1.sec - td0.sec;
    if (g_dec_cs < 0) g_dec_cs += 8640000;
    struct iocs_time tv0 = td1;
#endif

    printf("Synthesizing %d frames (%d Hz)", T, out_sr);
    fflush(stdout);

    /* ---------------- Streaming Vocoder + Resampler + ADPCM ---------------- */
    init_windows();
    adpcm_init(&g_adpcm);

    static int16_t pulse_ring[512];
    static int16_t noise_ring[256];
    static int16_t ola_h[256];
    static int16_t ola_n[128];
    static int16_t hr_h[AWA_NBINS_H], hi_h[AWA_NBINS_H];
    static int16_t hr_n[AWA_NBINS_N], hi_n[AWA_NBINS_N];
    static int16_t lm_h[AWA_NBINS_H], lm_n[AWA_NBINS_N];
    static int16_t xr[512], xi[512];
    static int32_t out_buf[256];

    memset(pulse_ring, 0, sizeof(pulse_ring));
    memset(noise_ring, 0, sizeof(noise_ring));
    memset(ola_h, 0, sizeof(ola_h));
    memset(ola_n, 0, sizeof(ola_n));

    uint32_t ph_q16 = 0;
    uint32_t rng = 0x12345678u;
    uint32_t rs_pos = 0;
    uint32_t rs_inc = ((uint32_t)AWA_SR << 16) / (uint32_t)out_sr;
    int16_t prev_s = 0;

    for (t = 0; t < T; t++) {
        if ((t & 15) == 0) { putchar('.'); fflush(stdout); }
        const int16_t *hdt = g_hd + t * AWA_D;

        /* 1. Project zh (24) & zn (12) in Q10 */
        int16_t zh[AWA_CH], zn[AWA_CN];
        for (k = 0; k < AWA_CH; k++) {
            int32_t s = 0;
            for (d = 0; d < AWA_D; d++) s += (int32_t)hdt[d] * (int32_t)AWA_OUT_V_Q12[d * AWA_CH + k];
            zh[k] = sat16((s >> 12) + AWA_MCEP_MEAN_Q10[k]);
        }
        for (k = 0; k < AWA_CN; k++) {
            int32_t s = 0;
            for (d = 0; d < AWA_D; d++) s += (int32_t)hdt[d] * (int32_t)AWA_OUT_N_Q12[d * AWA_CN + k];
            zn[k] = sat16((s >> 12) + AWA_MCEP_MEAN_Q10[AWA_CH + k]);
        }

        /* 2. Evaluate log-magnitude spectra (Q10) */
        int16_t max_lm_h = -32768, max_lm_n = -32768;
        for (j = 0; j < AWA_NBINS_H; j++) {
            int32_t acc = 0;
            for (k = 0; k < AWA_CH; k++) acc += (int32_t)zh[k] * (int32_t)AWA_BH_Q12[k * AWA_NBINS_H + j];
            int16_t v = sat16(acc >> 12);
            lm_h[j] = v;
            if (v > max_lm_h) max_lm_h = v;
        }
        for (j = 0; j < AWA_NBINS_N; j++) {
            int32_t acc = 0;
            for (k = 0; k < AWA_CN; k++) acc += (int32_t)zn[k] * (int32_t)AWA_BN_Q12[k * AWA_NBINS_N + j];
            int16_t v = sat16(acc >> 12);
            lm_n[j] = v;
            if (v > max_lm_n) max_lm_n = v;
        }

        /* 3. Generate 256 samples of Dirichlet pulse excitation */
        memmove(pulse_ring, pulse_ring + 256, 256 * sizeof(int16_t));
        uint32_t ex_f0 = exp_q12_to_q16(g_f0[t]);
        uint32_t hz_q8 = (ex_f0 >> 8) * 200UL;
        if (hz_q8 < (50UL << 8)) hz_q8 = 50UL << 8;
        else if (hz_q8 > (1100UL << 8)) hz_q8 = 1100UL << 8;
        uint32_t step_q16 = (hz_q8 << 8) / AWA_SR;
        int h_int = (int)((11280UL << 8) / hz_q8);
        if (h_int < 1) h_int = 1;
        int ti = 0;
        while (ti < LUT_PULSE_BANDS - 1 && h_int > ((int)LUT_PULSE_NH[ti] + (int)LUT_PULSE_NH[ti + 1]) / 2) ti++;
        const int16_t *ptbl = LUT_PULSE[ti];
        for (j = 0; j < 256; j++) {
            ph_q16 = (ph_q16 + step_q16) & 0xFFFFu;
            uint16_t idx = (uint16_t)(ph_q16 >> 8);
            uint16_t frac = (uint16_t)(ph_q16 & 255);
            int32_t a = ptbl[idx], b = ptbl[(idx + 1) & 255];
            pulse_ring[256 + j] = (int16_t)(a + (((b - a) * (int32_t)frac) >> 8));
        }

        /* 4. Harmonic 512-pt OLA (50% sine window, skip if silent < -9.5 logmag) */
        for (i = 0; i < 256; i++) out_buf[i] = ola_h[i];
        if (max_lm_h > -9728) {
            compute_minphase_q12(lm_h, 512, 1, hr_h, hi_h);
            for (i = 0; i < 512; i++) {
                xr[i] = (int16_t)(((int32_t)pulse_ring[i] * (int32_t)g_sinw512[i]) >> 15);
                xi[i] = 0;
            }
            /* Forward FFT: shift first 5 stages (0x001F -> /32) */
            fft_i16_ex(xr, xi, 512, 0, 0x001Fu);
            for (k = 0; k <= 256; k++) {
                int16_t yr = sat16(((int32_t)xr[k] * (int32_t)hr_h[k] - (int32_t)xi[k] * (int32_t)hi_h[k]) >> 12);
                int16_t yi = (k == 0 || k == 256) ? 0 : sat16(((int32_t)xr[k] * (int32_t)hi_h[k] + (int32_t)xi[k] * (int32_t)hr_h[k]) >> 12);
                xr[k] = yr; xi[k] = yi;
                if (k > 0 && k < 256) { xr[512 - k] = yr; xi[512 - k] = (int16_t)(-yi); }
            }
            /* Inverse FFT: shift last 4 stages (0x01E0 -> /16, net /512) */
            fft_i16_ex(xr, xi, 512, 1, 0x01E0u);
            for (i = 0; i < 256; i++) {
                out_buf[i] += ((int32_t)xr[i] * (int32_t)g_sinw512[i]) >> 15;
                ola_h[i] = (int16_t)(((int32_t)xr[256 + i] * (int32_t)g_sinw512[256 + i]) >> 15);
            }
        } else {
            memset(ola_h, 0, sizeof(ola_h));
        }

        /* 5. Noise 256-pt OLA (two 128-sample halves, skip if silent < -9.5 logmag) */
        int noise_active = (max_lm_n > -9728);
        if (noise_active) compute_minphase_q12(lm_n, 256, 0, hr_n, hi_n);
        int sub;
        for (sub = 0; sub < 2; sub++) {
            memmove(noise_ring, noise_ring + 128, 128 * sizeof(int16_t));
            for (j = 0; j < 128; j++) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                noise_ring[128 + j] = LUT_GAUSS512[rng & 511];
            }
            int base = sub * 128;
            for (i = 0; i < 128; i++) out_buf[base + i] += ola_n[i];
            if (noise_active) {
                for (i = 0; i < 256; i++) {
                    xr[i] = (int16_t)(((int32_t)noise_ring[i] * (int32_t)g_sinw256[i]) >> 15);
                    xi[i] = 0;
                }
                fft_i16_ex(xr, xi, 256, 0, 0x000Fu); /* /16 */
                for (k = 0; k <= 128; k++) {
                    int16_t yr = sat16(((int32_t)xr[k] * (int32_t)hr_n[k] - (int32_t)xi[k] * (int32_t)hi_n[k]) >> 12);
                    int16_t yi = (k == 0 || k == 128) ? 0 : sat16(((int32_t)xr[k] * (int32_t)hi_n[k] + (int32_t)xi[k] * (int32_t)hr_n[k]) >> 12);
                    xr[k] = yr; xi[k] = yi;
                    if (k > 0 && k < 128) { xr[256 - k] = yr; xi[256 - k] = (int16_t)(-yi); }
                }
                fft_i16_ex(xr, xi, 256, 1, 0x00F0u); /* /16, net /256 */
                for (i = 0; i < 128; i++) {
                    out_buf[base + i] += ((int32_t)xr[i] * (int32_t)g_sinw256[i]) >> 15;
                    ola_n[i] = (int16_t)(((int32_t)xr[128 + i] * (int32_t)g_sinw256[128 + i]) >> 15);
                }
            } else {
                memset(ola_n, 0, sizeof(ola_n));
            }
        }

        /* 6. Apply fixed target gain (Q12 -> PCM16, ~0.875x) + linear resample 24kHz -> out_sr -> ADPCM */
        while (rs_pos < (256UL << 16)) {
            int idx = (int)(rs_pos >> 16);
            int32_t frac = (int32_t)((rs_pos & 0xFFFFu) >> 8); /* 0..255 */
            int16_t s0 = (idx == 0) ? prev_s : sat16(out_buf[idx - 1] * 5);
            int16_t s1 = sat16(out_buf[idx] * 5);
            int16_t s = (int16_t)(s0 + (((int32_t)(s1 - s0) * frac) >> 8));
            adpcm_push_sample(&g_adpcm, s);
            rs_pos += rs_inc;
        }
        prev_s = sat16(out_buf[255] * 5);
        rs_pos -= (256UL << 16);
    }
    adpcm_flush(&g_adpcm);

#ifdef __m68k__
    struct iocs_time tv1 = _iocs_ontime();
    g_voc_cs = tv1.sec - tv0.sec;
    if (g_voc_cs < 0) g_voc_cs += 8640000;
#endif
    printf(" done! (%lu ADPCM bytes)\n", (unsigned long)g_adpcm.out_bytes);
    return T;
}

/* Default SJIS phrase: "はじめまして。きょうはいいてんきですね。" */
static const uint8_t DEFAULT_SJIS[] = {
    0x82,0xCD, 0x82,0xB6, 0x82,0xDF, 0x82,0xDC, 0x82,0xB5, 0x82,0xC4, 0x81,0x42,
    0x82,0xAB, 0x82,0xE5, 0x82,0xA4, 0x82,0xCD, 0x82,0xA2, 0x82,0xA2, 0x82,0xC4,
    0x82,0xF1, 0x82,0xAB, 0x82,0xC5, 0x82,0xB7, 0x82,0xCB, 0x81,0x42, 0x00
};

int main(int argc, char **argv) {
    const char *text = (const char *)DEFAULT_SJIS;
    int sr = 15625;
    int adpcm_mode = 0x0403;

    int i;
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-10k") == 0) {
            sr = 10417;
            adpcm_mode = 0x0303;
        } else {
            text = argv[i];
        }
    }

    printf("awa-tts for X68000 (awa-v2 streaming 2KB K2FN, %d Hz ADPCM)\n", sr);
#ifdef __m68k__
    struct iocs_time t0 = _iocs_ontime();
    synthesize_awa_x68k(text, sr);
    struct iocs_time t1 = _iocs_ontime();
    int elapsed_cs = t1.sec - t0.sec;
    if (elapsed_cs < 0) elapsed_cs += 8640000;
    printf("Synthesis time: %d.%02d sec (dec: %d.%02ds, voc: %d.%02ds)\n",
           elapsed_cs / 100, elapsed_cs % 100,
           g_dec_cs / 100, g_dec_cs % 100,
           g_voc_cs / 100, g_voc_cs % 100);
    printf("Playing ADPCM (%d Hz)...\n", sr);
    _iocs_adpcmmod(0);
    _iocs_adpcmout(g_adpcm.buf, adpcm_mode, (int)g_adpcm.out_bytes);
    while (_iocs_adpcmsns() != 0) {}
    printf("Finished.\n");
#else
    (void)adpcm_mode;
    synthesize_awa_x68k(text, sr);
    FILE *fp = fopen("out_awa_x68k.pcm", "wb");
    if (fp) {
        fwrite(g_adpcm.buf, 1, g_adpcm.out_bytes, fp);
        fclose(fp);
    }
#endif
    return 0;
}
