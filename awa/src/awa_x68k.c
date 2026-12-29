/*
 * awa_x68k.c - SHARP X68000 / X68000 Z / Z2 port of awa-tts (2 KB K2FN & 754 B A5V2)
 * Version: v1.3.0 (Dual model -2kb/-754b, Dual vocoder -hq/-fast Zero-FFT, Dual G2P -awa/-yomi)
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
#include "awa_model_x68k.h"
#include "awa_model_754b.h"
#include "awa_model_500b.h"
#include "awa_model_252b.h"
#include "awa_g2p_sjis.h"
#include "../../src/dic_g2p_sjis.h"
#include "../../src/yomi_sjis.h"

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
static const int8_t ADPCM_DIFF2[8] = { -2, -2, -2, -2, 4, 8, 12, 16 };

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

static void adpcm_enc_pairs_68k(const int16_t *src, uint8_t *dst, int n_pairs,
                                int16_t *est_io, int8_t *sidx_io) {
#ifdef __m68k__
    register int16_t est __asm__("d0") = *est_io;
    register int16_t sidx2 __asm__("d1") = (int16_t)((*sidx_io) << 1);
    const void *args[5] = { src, dst, ADPCM_STEP, ADPCM_DIFF2, (const void *)(long)(n_pairs - 1) };
    __asm__ __volatile__ (
        "movem.l %%d2-%%d7/%%a2-%%a4,-(%%sp)\n\t"
        "move.l  %2,%%a4\n\t"
        "move.l  0(%%a4),%%a0\n\t"
        "move.l  4(%%a4),%%a1\n\t"
        "move.l  8(%%a4),%%a2\n\t"
        "move.l  12(%%a4),%%a3\n\t"
        "move.l  16(%%a4),%%d7\n\t"
        "10:\n\t"
        /* Sample 0 -> low nibble in d6 */
        "move.w  (%%a0)+,%%d2\n\t"
        "asr.w   #4,%%d2\n\t"
        "moveq   #0,%%d3\n\t"
        "sub.w   %0,%%d2\n\t"
        "bpl.s   13f\n\t"
        "moveq   #8,%%d3\n\t"
        "neg.w   %%d2\n\t"
        "13:\n\t"
        "move.w  0(%%a2,%1.w),%%d4\n\t"
        "move.w  %%d4,%%d5\n\t"
        "asr.w   #3,%%d5\n\t"
        "cmp.w   %%d4,%%d2\n\t"
        "blt.s   14f\n\t"
        "or.w    #4,%%d3\n\t"
        "sub.w   %%d4,%%d2\n\t"
        "add.w   %%d4,%%d5\n\t"
        "14:\n\t"
        "asr.w   #1,%%d4\n\t"
        "cmp.w   %%d4,%%d2\n\t"
        "blt.s   15f\n\t"
        "or.w    #2,%%d3\n\t"
        "sub.w   %%d4,%%d2\n\t"
        "add.w   %%d4,%%d5\n\t"
        "15:\n\t"
        "asr.w   #1,%%d4\n\t"
        "cmp.w   %%d4,%%d2\n\t"
        "blt.s   16f\n\t"
        "or.w    #1,%%d3\n\t"
        "add.w   %%d4,%%d5\n\t"
        "16:\n\t"
        "btst    #3,%%d3\n\t"
        "beq.s   17f\n\t"
        "sub.w   %%d5,%0\n\t"
        "cmp.w   #-2048,%0\n\t"
        "bge.s   18f\n\t"
        "move.w  #-2048,%0\n\t"
        "bra.s   18f\n\t"
        "17:\n\t"
        "add.w   %%d5,%0\n\t"
        "cmp.w   #2047,%0\n\t"
        "ble.s   18f\n\t"
        "move.w  #2047,%0\n\t"
        "18:\n\t"
        "move.w  %%d3,%%d6\n\t"
        "and.w   #7,%%d3\n\t"
        "move.b  0(%%a3,%%d3.w),%%d2\n\t"
        "ext.w   %%d2\n\t"
        "add.w   %%d2,%1\n\t"
        "bpl.s   19f\n\t"
        "moveq   #0,%1\n\t"
        "bra.s   20f\n\t"
        "19:\n\t"
        "cmp.w   #96,%1\n\t"
        "ble.s   20f\n\t"
        "moveq   #96,%1\n\t"
        "20:\n\t"
        /* Sample 1 -> high nibble in d3 */
        "move.w  (%%a0)+,%%d2\n\t"
        "asr.w   #4,%%d2\n\t"
        "moveq   #0,%%d3\n\t"
        "sub.w   %0,%%d2\n\t"
        "bpl.s   23f\n\t"
        "moveq   #8,%%d3\n\t"
        "neg.w   %%d2\n\t"
        "23:\n\t"
        "move.w  0(%%a2,%1.w),%%d4\n\t"
        "move.w  %%d4,%%d5\n\t"
        "asr.w   #3,%%d5\n\t"
        "cmp.w   %%d4,%%d2\n\t"
        "blt.s   24f\n\t"
        "or.w    #4,%%d3\n\t"
        "sub.w   %%d4,%%d2\n\t"
        "add.w   %%d4,%%d5\n\t"
        "24:\n\t"
        "asr.w   #1,%%d4\n\t"
        "cmp.w   %%d4,%%d2\n\t"
        "blt.s   25f\n\t"
        "or.w    #2,%%d3\n\t"
        "sub.w   %%d4,%%d2\n\t"
        "add.w   %%d4,%%d5\n\t"
        "25:\n\t"
        "asr.w   #1,%%d4\n\t"
        "cmp.w   %%d4,%%d2\n\t"
        "blt.s   26f\n\t"
        "or.w    #1,%%d3\n\t"
        "add.w   %%d4,%%d5\n\t"
        "26:\n\t"
        "btst    #3,%%d3\n\t"
        "beq.s   27f\n\t"
        "sub.w   %%d5,%0\n\t"
        "cmp.w   #-2048,%0\n\t"
        "bge.s   28f\n\t"
        "move.w  #-2048,%0\n\t"
        "bra.s   28f\n\t"
        "27:\n\t"
        "add.w   %%d5,%0\n\t"
        "cmp.w   #2047,%0\n\t"
        "ble.s   28f\n\t"
        "move.w  #2047,%0\n\t"
        "28:\n\t"
        "move.w  %%d3,%%d4\n\t"
        "lsl.w   #4,%%d4\n\t"
        "or.w    %%d6,%%d4\n\t"
        "move.b  %%d4,(%%a1)+\n\t"
        "and.w   #7,%%d3\n\t"
        "move.b  0(%%a3,%%d3.w),%%d2\n\t"
        "ext.w   %%d2\n\t"
        "add.w   %%d2,%1\n\t"
        "bpl.s   29f\n\t"
        "moveq   #0,%1\n\t"
        "bra.s   30f\n\t"
        "29:\n\t"
        "cmp.w   #96,%1\n\t"
        "ble.s   30f\n\t"
        "moveq   #96,%1\n\t"
        "30:\n\t"
        "dbra    %%d7,10b\n\t"
        "movem.l (%%sp)+,%%d2-%%d7/%%a2-%%a4\n\t"
        : "+d" (est), "+d" (sidx2)
        : "a" (args)
        : "a0", "a1", "cc", "memory"
    );
    *est_io = est;
    *sidx_io = (int8_t)(sidx2 >> 1);
#else
    int p;
    int16_t est = *est_io;
    int8_t sidx = *sidx_io;
    for (p = 0; p < n_pairs; p++) {
        uint8_t byte = 0;
        int k;
        for (k = 0; k < 2; k++) {
            int16_t diff = (src[p * 2 + k] >> 4) - est;
            uint8_t code = 0;
            if (diff < 0) { code = 8; diff = -diff; }
            int16_t step = ADPCM_STEP[sidx];
            int16_t delta = step >> 3;
            if (diff >= step) { code |= 4; diff -= step; delta += step; }
            step >>= 1;
            if (diff >= step) { code |= 2; diff -= step; delta += step; }
            step >>= 1;
            if (diff >= step) { code |= 1; delta += step; }
            if (code & 8) est -= delta; else est += delta;
            if (est > 2047) est = 2047; else if (est < -2048) est = -2048;
            sidx += ADPCM_DIFF[code & 7];
            if (sidx < 0) sidx = 0; else if (sidx > 48) sidx = 48;
            if (k == 0) byte = code & 0x0F;
            else byte |= (uint8_t)((code & 0x0F) << 4);
        }
        dst[p] = byte;
    }
    *est_io = est;
    *sidx_io = sidx;
#endif
}

static void adpcm_push_block(AdpcmEnc *e, const int16_t *src, int n) {
    int i = 0;
    if (e->nibble_hi && n > 0) {
        adpcm_push_sample(e, src[0]);
        i = 1;
    }
    int rem = n - i;
    int pairs = rem >> 1;
    if (pairs > 0) {
        int max_pairs = (int)(ADPCM_BUF_SIZE - e->out_bytes);
        if (pairs > max_pairs) pairs = max_pairs;
        if (pairs > 0) {
            adpcm_enc_pairs_68k(src + i, e->buf + e->out_bytes, pairs, &e->est, &e->step_idx);
            e->out_bytes += (uint32_t)pairs;
            i += pairs << 1;
        }
    }
    while (i < n) adpcm_push_sample(e, src[i++]);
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
    uint32_t r = 0, bit;
    if (n < 65536UL)         bit = 1UL << 14;
    else if (n < (1UL << 24)) bit = 1UL << 22;
    else                      bit = 1UL << 30;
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

static int text_to_ids_pit(const char *input, uint8_t *ids, uint8_t *pit, int max_toks) {
    static uint32_t raw[MAX_CHARS];
    static uint32_t ph_buf[MAX_CHARS];
    static int ph_off[64], ph_len[64], ph_sep[64];
    static Mora moras[MAX_TOKS];
    static uint8_t high[MAX_TOKS], brk[MAX_TOKS], falls_end[MAX_TOKS];

    static char dic_sjis[1024];
    int raw_n;
    if (g_dic.loaded) {
        int rep = dic_preprocess_sjis(input, dic_sjis, (int)sizeof(dic_sjis));
        raw_n = awa_g2p_convert_cp_ex(dic_sjis, raw, MAX_CHARS, rep > 0);
    } else {
        raw_n = awa_g2p_convert_cp_ex(input, raw, MAX_CHARS, 0);
    }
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

static inline int16_t inv_rms_q12_68k(uint32_t rms_q8) {
    if (rms_q8 <= 32) return 32767;
#ifdef __m68k__
    /* 1048576 / rms_q8: since rms_q8 > 32, quotient < 32768, fits in 16-bit DIVU.W! */
    uint32_t q = 1048576UL;
    uint16_t d = (uint16_t)rms_q8;
    __asm__ ("divu.w %1,%0" : "+d" (q) : "dm" (d) : "cc");
    return (int16_t)(uint16_t)q;
#else
    return (int16_t)(1048576UL / rms_q8);
#endif
}

static inline int16_t mul_q15_68k(int16_t a, int16_t b) {
#ifdef __m68k__
    int32_t t = (int32_t)a * (int32_t)b;
    __asm__ ("add.l %0,%0\n\tswap %0" : "+d" (t) : : "cc");
    return (int16_t)t;
#else
    return (int16_t)(((int32_t)a * (int32_t)b) >> 15);
#endif
}

static inline uint32_t udiv_D_68k(uint32_t s, int D) {
    if (D == 16) return s >> 4;
#ifdef __m68k__
    if (s < 780000UL) { /* fits in 16-bit DIVU.W for any D >= 12 (65535 * 12 = 786420) */
        uint32_t q = s;
        uint16_t d = (uint16_t)D;
        __asm__ ("divu.w %1,%0" : "+d" (q) : "dm" (d) : "cc");
        return (uint32_t)(uint16_t)q;
    }
#endif
    return s / (uint32_t)D;
}

static inline uint32_t sum_sq_q8_68k(const int16_t *v, int D) {
#ifdef __m68k__
    uint32_t s = 0;
    int32_t tmp;
    int16_t n = (int16_t)(D - 1);
    __asm__ __volatile__ (
        "1:\n\t"
        "move.w  (%1)+,%2\n\t"
        "asr.w   #2,%2\n\t"
        "muls.w  %2,%2\n\t"
        "add.l   %2,%0\n\t"
        "dbra    %3,1b\n\t"
        : "+d" (s), "+a" (v), "=&d" (tmp), "+d" (n)
        :
        : "cc"
    );
    return s;
#else
    uint32_t s = 0;
    int d;
    for (d = 0; d < D; d++) {
        int16_t q = v[d] >> 2;
        s += (uint32_t)((int32_t)q * (int32_t)q);
    }
    return s;
#endif
}

static inline void rms_affine_apply_68k(const int16_t *ht_r, int16_t *rt,
                                        const int16_t *g, const int16_t *b_q10,
                                        int16_t inv_q12, int D) {
#ifdef __m68k__
    int16_t n = (int16_t)(D - 1);
    int32_t d0, d1;
    int32_t sh12 = 12;
    __asm__ __volatile__ (
        "1:\n\t"
        "move.w  (%0)+,%5\n\t"
        "muls.w  %7,%5\n\t"
        "asr.l   %8,%5\n\t"
        "muls.w  (%2)+,%5\n\t"
        "asr.l   %8,%5\n\t"
        "move.w  (%3)+,%6\n\t"
        "ext.l   %6\n\t"
        "add.l   %6,%5\n\t"
        "move.w  %5,%6\n\t"
        "ext.l   %6\n\t"
        "cmp.l   %5,%6\n\t"
        "beq.s   2f\n\t"
        "tst.l   %5\n\t"
        "smi     %5\n\t"
        "ext.w   %5\n\t"
        "eor.w   #0x7FFF,%5\n\t"
        "2:\n\t"
        "move.w  %5,(%1)+\n\t"
        "dbra    %4,1b\n\t"
        : "+a" (ht_r), "+a" (rt), "+a" (g), "+a" (b_q10), "+d" (n),
          "=&d" (d0), "=&d" (d1)
        : "d" (inv_q12), "d" (sh12)
        : "cc", "memory"
    );
#else
    int d;
    for (d = 0; d < D; d++) {
        int16_t rn = (int16_t)(((int32_t)ht_r[d] * (int32_t)inv_q12) >> 12);
        int32_t val = (((int32_t)rn * (int32_t)g[d]) >> 12) + (int32_t)b_q10[d];
        rt[d] = sat16(val);
    }
#endif
}

static void rms_norm_q10(int16_t *x, int T, int D) {
    int t, d;
    int16_t *v = x;
    for (t = 0; t < T; t++, v += D) {
        uint32_t s = sum_sq_q8_68k(v, D);
        uint32_t rms_q8 = isqrt32(udiv_D_68k(s, D));
        int16_t inv_q12 = inv_rms_q12_68k(rms_q8);
        for (d = 0; d < D; d++) {
            v[d] = sat16(((int32_t)v[d] * (int32_t)inv_q12) >> 12);
        }
    }
}

static int16_t g_r[MAX_FRAMES * AWA_D];
static int16_t g_c[AWA_D];

static inline void dw_conv7_interior_68k(const int16_t *r_base, const int16_t *dw_q12,
                                         int16_t *c_out, int D, int16_t stride_b) {
#ifdef __m68k__
    int16_t n = (int16_t)(D - 1);
    const int16_t *rp;
    int32_t acc, tmp;
    int32_t sh12 = 12;
    __asm__ __volatile__ (
        "1:\n\t"
        "movea.l %0,%4\n\t"
        "addq.l  #2,%0\n\t"
        "move.w  (%4),%5\n\t"
        "muls.w  (%1)+,%5\n\t"
        "adda.w  %7,%4\n\t"
        "move.w  (%4),%6\n\t"
        "muls.w  (%1)+,%6\n\t"
        "add.l   %6,%5\n\t"
        "adda.w  %7,%4\n\t"
        "move.w  (%4),%6\n\t"
        "muls.w  (%1)+,%6\n\t"
        "add.l   %6,%5\n\t"
        "adda.w  %7,%4\n\t"
        "move.w  (%4),%6\n\t"
        "muls.w  (%1)+,%6\n\t"
        "add.l   %6,%5\n\t"
        "adda.w  %7,%4\n\t"
        "move.w  (%4),%6\n\t"
        "muls.w  (%1)+,%6\n\t"
        "add.l   %6,%5\n\t"
        "adda.w  %7,%4\n\t"
        "move.w  (%4),%6\n\t"
        "muls.w  (%1)+,%6\n\t"
        "add.l   %6,%5\n\t"
        "adda.w  %7,%4\n\t"
        "move.w  (%4),%6\n\t"
        "muls.w  (%1)+,%6\n\t"
        "add.l   %6,%5\n\t"
        "asr.l   %8,%5\n\t"
        "move.w  %5,%6\n\t"
        "ext.l   %6\n\t"
        "cmp.l   %5,%6\n\t"
        "beq.s   2f\n\t"
        "tst.l   %5\n\t"
        "smi     %5\n\t"
        "ext.w   %5\n\t"
        "eor.w   #0x7FFF,%5\n\t"
        "2:\n\t"
        "move.w  %5,(%2)+\n\t"
        "dbra    %3,1b\n\t"
        : "+a" (r_base), "+a" (dw_q12), "+a" (c_out), "+d" (n),
          "=&a" (rp), "=&d" (acc), "=&d" (tmp)
        : "d" (stride_b), "d" (sh12)
        : "cc", "memory"
    );
#else
    int d, j;
    int dil_D = stride_b >> 1;
    for (d = 0; d < D; d++, dw_q12 += 7) {
        int32_t acc = 0;
        const int16_t *rp = r_base + d;
        for (j = 0; j < 7; j++, rp += dil_D) acc += (int32_t)(*rp) * (int32_t)dw_q12[j];
        c_out[d] = sat16(acc >> 12);
    }
#endif
}

static inline int32_t sparse_dot16_68k(const int16_t *x, const int16_t *sp, int cnt) {
    if (cnt <= 0) return 0;
#ifdef __m68k__
    int32_t acc = 0;
    int16_t tmp_off;
    int32_t tmp_val;
    int16_t n = (int16_t)(cnt - 1);
    __asm__ __volatile__ (
        "1:\n\t"
        "move.w  (%1)+,%2\n\t"
        "move.w  0(%5,%2.w),%3\n\t"
        "muls.w  (%1)+,%3\n\t"
        "add.l   %3,%0\n\t"
        "dbra    %4,1b\n\t"
        : "+d" (acc), "+a" (sp), "=&d" (tmp_off), "=&d" (tmp_val), "+d" (n)
        : "a" (x)
        : "cc"
    );
    return acc;
#else
    int32_t acc = 0;
    int k;
    for (k = 0; k < cnt; k++) {
        int16_t boff = sp[0];
        int16_t w = sp[1];
        sp += 2;
        acc += (int32_t)x[boff >> 1] * (int32_t)w;
    }
    return acc;
#endif
}

static inline void sparse_axpy16_68k(int32_t *out_acc, const int16_t *sp, int cnt, int16_t a_j) {
    if (cnt <= 0) return;
#ifdef __m68k__
    int16_t tmp_off;
    int32_t tmp_val;
    int16_t n = (int16_t)(cnt - 1);
    __asm__ __volatile__ (
        "1:\n\t"
        "move.w  (%0)+,%2\n\t"
        "move.w  %5,%3\n\t"
        "muls.w  (%0)+,%3\n\t"
        "add.l   %3,0(%4,%2.w)\n\t"
        "dbra    %1,1b\n\t"
        : "+a" (sp), "+d" (n), "=&d" (tmp_off), "=&d" (tmp_val)
        : "a" (out_acc), "d" (a_j)
        : "cc", "memory"
    );
#else
    int k;
    for (k = 0; k < cnt; k++) {
        int16_t boff = sp[0];
        int16_t w = sp[1];
        sp += 2;
        out_acc[boff >> 2] += (int32_t)a_j * (int32_t)w;
    }
#endif
}

static int16_t g_act_w1_sp[AWA_DH * AWA_D * 2];
static int16_t g_act_w2_sp[AWA_DH * AWA_D * 2];

static void run_stack_q10(int16_t *h, int T, int D, int H, int ksz, int loop_off, int loops,
                          const int16_t *gb_g_q12, const int16_t *gb_b_q12,
                          const int16_t *dw_q12,
                          const uint8_t *w1_cnt, const int8_t *w1_sp, int16_t w1_sc_q14,
                          const uint8_t *w2_cnt, const int8_t *w2_sp, const int16_t *w2_sc_q14) {
    /* Transpose W2 to row-major + compact dead neurons + widen to int16 pairs */
    uint8_t w2_rcnt[AWA_DH];
    uint8_t act_w1_cnt[AWA_DH], act_w2_cnt[AWA_DH];
    int8_t  j_to_act[AWA_DH];
    uint16_t act_w2_off[AWA_DH];
    int l, t, d, j, k;

    memset(w2_rcnt, 0, (size_t)H);
    {
        const int8_t *p = w2_sp;
        for (d = 0; d < D; d++) {
            int cnt = w2_cnt[d];
            for (k = 0; k < cnt; k++, p += 2) {
                w2_rcnt[((uint8_t)p[0]) >> 1]++;
            }
        }
    }
    int H_act = 0;
    uint16_t w1_pos = 0, w2_pos = 0;
    {
        const int8_t *p1 = w1_sp;
        for (j = 0; j < H; j++) {
            int c1 = w1_cnt[j];
            if (c1 > 0 && w2_rcnt[j] > 0) {
                j_to_act[j] = (int8_t)H_act;
                act_w1_cnt[H_act] = (uint8_t)c1;
                for (k = 0; k < c1; k++, p1 += 2) {
                    g_act_w1_sp[w1_pos++] = (int16_t)(uint8_t)p1[0];
                    g_act_w1_sp[w1_pos++] = (int16_t)p1[1];
                }
                act_w2_cnt[H_act] = w2_rcnt[j];
                act_w2_off[H_act] = w2_pos;
                w2_pos = (uint16_t)(w2_pos + (uint16_t)w2_rcnt[j] * 2);
                H_act++;
            } else {
                j_to_act[j] = -1;
                p1 += c1 * 2;
            }
        }
    }
    {
        const int8_t *p2 = w2_sp;
        for (d = 0; d < D; d++) {
            int cnt = w2_cnt[d];
            int16_t doff4 = (int16_t)(d << 2);
            for (k = 0; k < cnt; k++, p2 += 2) {
                int a = j_to_act[((uint8_t)p2[0]) >> 1];
                if (a >= 0) {
                    uint16_t pos = act_w2_off[a];
                    g_act_w2_sp[pos]     = doff4;
                    g_act_w2_sp[pos + 1] = (int16_t)p2[1];
                    act_w2_off[a] = (uint16_t)(pos + 2);
                }
            }
        }
    }

    int hk = ksz / 2;
    int16_t b_q10[AWA_D];
    int32_t out_acc[AWA_D];
    for (l = 0; l < loops; l++) {
        int dil = 1 << (l % 3);
        int dil_D = dil * D;
        int16_t stride_b = (int16_t)(dil_D << 1);
        int t_in_lo = hk * dil;
        int t_in_hi = T - hk * dil;
        const int16_t *g = gb_g_q12 + (loop_off + l) * D;
        const int16_t *b = gb_b_q12 + (loop_off + l) * D;
        for (d = 0; d < D; d++) b_q10[d] = b[d] >> 2;

        const int16_t *ht_r = h;
        int16_t *rt = g_r;
        for (t = 0; t < T; t++, ht_r += D, rt += D) {
            uint32_t s = sum_sq_q8_68k(ht_r, D);
            uint32_t rms_q8 = isqrt32(udiv_D_68k(s, D));
            int16_t inv_q12 = inv_rms_q12_68k(rms_q8);
            rms_affine_apply_68k(ht_r, rt, g, b_q10, inv_q12, D);
        }

        int16_t *ht = h;
        const int16_t *r_base = g_r - hk * dil_D;
        for (t = 0; t < T; t++, ht += D, r_base += D) {
            if (ksz == 7 && t >= t_in_lo && t < t_in_hi) {
                dw_conv7_interior_68k(r_base, dw_q12, g_c, D, stride_b);
            } else {
                const int16_t *dwd = dw_q12;
                int s0 = t - hk * dil;
                for (d = 0; d < D; d++, dwd += ksz) {
                    int32_t acc = 0;
                    const int16_t *rp = r_base + d;
                    int s = s0;
                    for (j = 0; j < ksz; j++, s += dil, rp += dil_D) {
                        if (s >= 0 && s < T) acc += (int32_t)(*rp) * (int32_t)dwd[j];
                    }
                    g_c[d] = sat16(acc >> 12);
                }
            }

            memset(out_acc, 0, (size_t)D * sizeof(int32_t));
            const int16_t *sp1 = g_act_w1_sp;
            const int16_t *sp2 = g_act_w2_sp;
            for (j = 0; j < H_act; j++) {
                int c1 = act_w1_cnt[j];
                int c2 = act_w2_cnt[j];
                int32_t acc = sparse_dot16_68k(g_c, sp1, c1);
                sp1 += c1 * 2;
                if (acc > 0) {
                    int16_t a_j = sat16(((int32_t)sat16(acc >> 4) * (int32_t)w1_sc_q14) >> 10);
                    if (a_j != 0) {
                        sparse_axpy16_68k(out_acc, sp2, c2, a_j);
                    }
                }
                sp2 += c2 * 2;
            }
            for (d = 0; d < D; d++) {
                int32_t acc = out_acc[d];
                if (acc != 0) {
                    int32_t delta = ((int32_t)sat16(acc >> 4) * (int32_t)w2_sc_q14[d]) >> 10;
                    ht[d] = sat16((int32_t)ht[d] + delta);
                }
            }
        }
    }
    rms_norm_q10(h, T, D);
}

/* ==========================================================================
 * 16-bit Radix-2 FFT + Real-FFT with MC68000 ASM butterfly & direct LUT_SIN512
 * ========================================================================== */
static inline int16_t cmul_r_q15(int16_t rv, int16_t iv, int16_t wr, int16_t wi) {
#ifdef __m68k__
    int32_t t1 = (int32_t)rv * (int32_t)wr;
    int32_t t2 = (int32_t)iv * (int32_t)wi;
    t1 -= t2;
    __asm__ ("add.l %0,%0\n\tswap %0" : "+d" (t1) : : "cc");
    return (int16_t)t1;
#else
    return (int16_t)(((int32_t)rv * (int32_t)wr - (int32_t)iv * (int32_t)wi) >> 15);
#endif
}

static inline int16_t cmul_i_q15(int16_t rv, int16_t iv, int16_t wr, int16_t wi) {
#ifdef __m68k__
    int32_t t1 = (int32_t)rv * (int32_t)wi;
    int32_t t2 = (int32_t)iv * (int32_t)wr;
    t1 += t2;
    __asm__ ("add.l %0,%0\n\tswap %0" : "+d" (t1) : : "cc");
    return (int16_t)t1;
#else
    return (int16_t)(((int32_t)rv * (int32_t)wi + (int32_t)iv * (int32_t)wr) >> 15);
#endif
}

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
        if (len == 4) {
            for (i = 0; i < n; i += 4) {
                int32_t u0r = re[i], u0i = im[i], v0r = re[i + 2], v0i = im[i + 2];
                int32_t u1r = re[i + 1], u1i = im[i + 1], v1r = re[i + 3], v1i = im[i + 3];
                /* j=1: w = (0, inv ? +1 : -1) -> tr = -/+ v1i, ti = +/- v1r */
                int32_t t1r = inv ? -v1i : v1i;
                int32_t t1i = inv ? v1r : -v1r;
                if (do_sh) {
                    re[i]     = (int16_t)((u0r + v0r) >> 1); im[i]     = (int16_t)((u0i + v0i) >> 1);
                    re[i + 2] = (int16_t)((u0r - v0r) >> 1); im[i + 2] = (int16_t)((u0i - v0i) >> 1);
                    re[i + 1] = (int16_t)((u1r + t1r) >> 1); im[i + 1] = (int16_t)((u1i + t1i) >> 1);
                    re[i + 3] = (int16_t)((u1r - t1r) >> 1); im[i + 3] = (int16_t)((u1i - t1i) >> 1);
                } else {
                    re[i]     = sat16(u0r + v0r); im[i]     = sat16(u0i + v0i);
                    re[i + 2] = sat16(u0r - v0r); im[i + 2] = sat16(u0i - v0i);
                    re[i + 1] = sat16(u1r + t1r); im[i + 1] = sat16(u1i + t1i);
                    re[i + 3] = sat16(u1r - t1r); im[i + 3] = sat16(u1i - t1i);
                }
            }
            continue;
        }
        int step512 = 512 / len;
        int idx = 0;
        if (do_sh) {
            for (j = 0; j < half; j++, idx += step512) {
                int16_t wr = LUT_SIN512[(idx + 128) & 511];
                int16_t wi = inv ? LUT_SIN512[idx & 511] : (int16_t)(-LUT_SIN512[idx & 511]);
                int16_t *pu_r = re + j, *pu_i = im + j;
                int16_t *pv_r = pu_r + half, *pv_i = pu_i + half;
                int cnt = n / len;
#ifdef __m68k__
                int16_t stride_b = (int16_t)(len << 1);
                int16_t db = (int16_t)(cnt - 1);
                int32_t t1, t2;
                int16_t ur, ui;
                __asm__ __volatile__ (
                    "1:\n\t"
                    "move.w  (%2),%5\n\t"
                    "move.w  (%3),%6\n\t"
                    "move.w  %5,%7\n\t"
                    "move.w  %6,%8\n\t"
                    "muls.w  %9,%5\n\t"
                    "muls.w  %10,%6\n\t"
                    "sub.l   %6,%5\n\t"
                    "add.l   %5,%5\n\t"
                    "swap    %5\n\t"
                    "muls.w  %10,%7\n\t"
                    "muls.w  %9,%8\n\t"
                    "add.l   %8,%7\n\t"
                    "add.l   %7,%7\n\t"
                    "swap    %7\n\t"
                    "move.w  (%0),%8\n\t"
                    "move.w  %8,%6\n\t"
                    "sub.w   %5,%6\n\t"
                    "asr.w   #1,%6\n\t"
                    "move.w  %6,(%2)\n\t"
                    "add.w   %5,%8\n\t"
                    "asr.w   #1,%8\n\t"
                    "move.w  %8,(%0)\n\t"
                    "move.w  (%1),%8\n\t"
                    "move.w  %8,%6\n\t"
                    "sub.w   %7,%6\n\t"
                    "asr.w   #1,%6\n\t"
                    "move.w  %6,(%3)\n\t"
                    "add.w   %7,%8\n\t"
                    "asr.w   #1,%8\n\t"
                    "move.w  %8,(%1)\n\t"
                    "adda.w  %11,%0\n\t"
                    "adda.w  %11,%1\n\t"
                    "adda.w  %11,%2\n\t"
                    "adda.w  %11,%3\n\t"
                    "dbra    %4,1b\n\t"
                    : "+a" (pu_r), "+a" (pu_i), "+a" (pv_r), "+a" (pv_i), "+d" (db),
                      "=&d" (t1), "=&d" (t2), "=&d" (ur), "=&d" (ui)
                    : "d" (wr), "d" (wi), "d" (stride_b)
                    : "cc", "memory"
                );
#else
                for (i = 0; i < cnt; i++) {
                    int16_t rv = *pv_r, iv = *pv_i;
                    int16_t tr = cmul_r_q15(rv, iv, wr, wi);
                    int16_t ti = cmul_i_q15(rv, iv, wr, wi);
                    int32_t ur = *pu_r, ui = *pu_i;
                    *pv_r = (int16_t)((ur - tr) >> 1); *pv_i = (int16_t)((ui - ti) >> 1);
                    *pu_r = (int16_t)((ur + tr) >> 1); *pu_i = (int16_t)((ui + ti) >> 1);
                    pu_r += len; pu_i += len; pv_r += len; pv_i += len;
                }
#endif
            }
        } else {
            for (j = 0; j < half; j++, idx += step512) {
                int16_t wr = LUT_SIN512[(idx + 128) & 511];
                int16_t wi = inv ? LUT_SIN512[idx & 511] : (int16_t)(-LUT_SIN512[idx & 511]);
                int16_t *pu_r = re + j, *pu_i = im + j;
                int16_t *pv_r = pu_r + half, *pv_i = pu_i + half;
                int cnt = n / len;
#ifdef __m68k__
                int16_t stride_b = (int16_t)(len << 1);
                int16_t db = (int16_t)(cnt - 1);
                int32_t t1, t2;
                int16_t ur, ui;
                __asm__ __volatile__ (
                    "1:\n\t"
                    "move.w  (%2),%5\n\t"
                    "move.w  (%3),%6\n\t"
                    "move.w  %5,%7\n\t"
                    "move.w  %6,%8\n\t"
                    "muls.w  %9,%5\n\t"
                    "muls.w  %10,%6\n\t"
                    "sub.l   %6,%5\n\t"
                    "add.l   %5,%5\n\t"
                    "swap    %5\n\t"
                    "muls.w  %10,%7\n\t"
                    "muls.w  %9,%8\n\t"
                    "add.l   %8,%7\n\t"
                    "add.l   %7,%7\n\t"
                    "swap    %7\n\t"
                    "move.w  (%0),%8\n\t"
                    "move.w  %8,%6\n\t"
                    "sub.w   %5,%6\n\t"
                    "move.w  %6,(%2)\n\t"
                    "add.w   %5,%8\n\t"
                    "move.w  %8,(%0)\n\t"
                    "move.w  (%1),%8\n\t"
                    "move.w  %8,%6\n\t"
                    "sub.w   %7,%6\n\t"
                    "move.w  %6,(%3)\n\t"
                    "add.w   %7,%8\n\t"
                    "move.w  %8,(%1)\n\t"
                    "adda.w  %11,%0\n\t"
                    "adda.w  %11,%1\n\t"
                    "adda.w  %11,%2\n\t"
                    "adda.w  %11,%3\n\t"
                    "dbra    %4,1b\n\t"
                    : "+a" (pu_r), "+a" (pu_i), "+a" (pv_r), "+a" (pv_i), "+d" (db),
                      "=&d" (t1), "=&d" (t2), "=&d" (ur), "=&d" (ui)
                    : "d" (wr), "d" (wi), "d" (stride_b)
                    : "cc", "memory"
                );
#else
                for (i = 0; i < cnt; i++) {
                    int16_t rv = *pv_r, iv = *pv_i;
                    int16_t tr = cmul_r_q15(rv, iv, wr, wi);
                    int16_t ti = cmul_i_q15(rv, iv, wr, wi);
                    int32_t ur = *pu_r, ui = *pu_i;
                    *pv_r = sat16(ur - tr); *pv_i = sat16(ui - ti);
                    *pu_r = sat16(ur + tr); *pu_i = sat16(ui + ti);
                    pu_r += len; pu_i += len; pv_r += len; pv_i += len;
                }
#endif
            }
        }
    }
}

/* Real FFT: real x[0..N-1] -> complex out_re[0..N/2], out_im[0..N/2]
 * Uses N/2-point complex FFT (halves FFT work!).
 * scale_mask applies to the N/2-point FFT stages (0..7 for N=512, 0..6 for N=256).
 * Unpack itself divides by 2 (1 extra >>1), so total scale = popcount(scale_mask) + 1. */
static void rfft_i16(const int16_t *x, int n, int16_t *out_re, int16_t *out_im, uint16_t scale_mask) {
    int m = n >> 1, k;
    static int16_t zr[256], zi[256];
    for (k = 0; k < m; k++) { zr[k] = x[2 * k]; zi[k] = x[2 * k + 1]; }
    fft_i16_ex(zr, zi, m, 0, scale_mask);
    out_re[0] = (int16_t)(((int32_t)zr[0] + (int32_t)zi[0]) >> 1);
    out_im[0] = 0;
    out_re[m] = (int16_t)(((int32_t)zr[0] - (int32_t)zi[0]) >> 1);
    out_im[m] = 0;
    int step512 = 512 / n;
    int mh = m >> 1;
    for (k = 1; k <= mh; k++) {
        int km = m - k;
        int16_t zkr = zr[k], zki = zi[k], zmr = zr[km], zmi = zi[km];
        int16_t er = (int16_t)(((int32_t)zkr + zmr) >> 1);
        int16_t ei = (int16_t)(((int32_t)zki - zmi) >> 1);
        int16_t or_ = (int16_t)(((int32_t)zki + zmi) >> 1);
        int16_t oi = (int16_t)(((int32_t)zmr - zkr) >> 1);
        int idx = (k * step512) & 511;
        int16_t wr = LUT_SIN512[(idx + 128) & 511];
        int16_t wi = (int16_t)(-LUT_SIN512[idx]);
        int16_t tr = cmul_r_q15(or_, oi, wr, wi);
        int16_t ti = cmul_i_q15(or_, oi, wr, wi);
        out_re[k]  = (int16_t)(((int32_t)er + tr) >> 1);
        out_im[k]  = (int16_t)(((int32_t)ei + ti) >> 1);
        out_re[km] = (int16_t)(((int32_t)er - tr) >> 1);
        out_im[km] = (int16_t)(((int32_t)ti - ei) >> 1);
    }
}

/* Inverse Real FFT: complex in_re[0..N/2], in_im[0..N/2] -> real out[0..N-1]
 * Pack does NOT divide by 2; scale_mask applies to N/2-point IFFT stages. */
static void irfft_i16(const int16_t *in_re, const int16_t *in_im, int n, int16_t *out, uint16_t scale_mask) {
    int m = n >> 1, k;
    static int16_t zr[256], zi[256];
    zr[0] = sat16((int32_t)in_re[0] + (int32_t)in_re[m]);
    zi[0] = sat16((int32_t)in_re[0] - (int32_t)in_re[m]);
    int step512 = 512 / n;
    int mh = m >> 1;
    for (k = 1; k <= mh; k++) {
        int km = m - k;
        int16_t xkr = in_re[k], xki = in_im[k], xmr = in_re[km], xmi = in_im[km];
        int16_t er = (int16_t)(((int32_t)xkr + xmr) >> 1);
        int16_t ei = (int16_t)(((int32_t)xki - xmi) >> 1);
        int16_t dr = (int16_t)(((int32_t)xkr - xmr) >> 1);
        int16_t di = (int16_t)(((int32_t)xki + xmi) >> 1);
        int idx = (k * step512) & 511;
        int16_t wr = LUT_SIN512[(idx + 128) & 511];
        int16_t wi = LUT_SIN512[idx];
        /* Z_odd = j * W_inv * (X_k - X_{m-k}^*) */
        int16_t tr = cmul_r_q15(dr, di, wr, wi);
        int16_t ti = cmul_i_q15(dr, di, wr, wi);
        /* j * (tr + j*ti) = -ti + j*tr */
        zr[k]  = sat16((int32_t)er - ti);
        zi[k]  = sat16((int32_t)ei + tr);
        zr[km] = sat16((int32_t)er + ti);
        zi[km] = sat16((int32_t)tr - ei);
    }
    fft_i16_ex(zr, zi, m, 1, scale_mask);
    for (k = 0; k < m; k++) { out[2 * k] = zr[k]; out[2 * k + 1] = zi[k]; }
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

static int16_t g_sinw256[256];
static int16_t g_sinw128[128];

static void init_windows(void) {
    int i;
    for (i = 0; i < 256; i++) g_sinw256[i] = lut_sin_q15((uint16_t)(i * 128));
    for (i = 0; i < 128; i++) g_sinw128[i] = lut_sin_q15((uint16_t)(i * 256));
}

static inline int32_t dot_i16_68k(const int16_t *a, const int16_t *b, int n) {
#ifdef __m68k__
    int32_t acc = 0;
    int32_t tmp = 0;
    int16_t cnt = (int16_t)(n - 1);
    __asm__ __volatile__ (
        "1:\n\t"
        "move.w  (%1)+,%3\n\t"
        "muls.w  (%2)+,%3\n\t"
        "add.l   %3,%0\n\t"
        "dbra    %4,1b\n\t"
        : "+d" (acc), "+a" (a), "+a" (b), "=&d" (tmp), "+d" (cnt)
        :
        : "cc"
    );
    return acc;
#else
    int32_t acc = 0;
    int i;
    for (i = 0; i < n; i++) acc += (int32_t)a[i] * (int32_t)b[i];
    return acc;
#endif
}

/* Fast exp(x_q12) -> Q16 using direct 256-entry LUT (0.023 dB accuracy, zero multiply) */
static inline uint32_t exp_q12_to_q16_fast(int32_t x_q12) {
    if (x_q12 < -57344) x_q12 = -57344;
    if (x_q12 > 24576)  x_q12 = 24576;
    int32_t t_q12 = (int32_t)(((int32_t)(x_q12 >> 2) * 23637L) >> 12);
    int32_t ip = t_q12 >> 12;
    uint32_t v = LUT_EXP2_FRAC[(uint32_t)(t_q12 & 4095) >> 4];
    int sh = ip + 1;
    if (sh >= 0) {
        if (sh > 15) return 0x7FFFFFFFu;
        return v << sh;
    } else {
        int rsh = -sh;
        return (rsh >= 31) ? 0 : (v >> rsh);
    }
}

/* Fused hd(22) -> minphase filter H_r, H_i (Q12) at 15.625 kHz (eliminates zh/zn matmul for 2KB!) */
static void compute_minphase_from_hd(const int16_t *hdt, const int16_t *wcep_q13, const int16_t *cmean_q10,
                                     int cb_len, int n_fft, int add_gphase, int16_t *hr_q12, int16_t *hi_q12) {
    static int16_t cep[256];
    static int16_t cr[129], ci[129];
    int h = n_fft >> 1, q, k, i;
    memset(cep, 0, (size_t)n_fft * sizeof(int16_t));
    for (q = 0; q < cb_len; q++) {
        int32_t acc = dot_i16_68k(hdt, wcep_q13 + q * AWA_D, AWA_D);
        cep[q] = sat16((acc >> 13) + cmean_q10[q]); /* Q10 * Q13 >> 13 = Q10 */
    }
    if (add_gphase) {
        for (i = 0; i < 11; i++) {
            int16_t gp = AWA_GPHASE_Q12[i] >> 2;
            cep[1 + i] -= gp;
            cep[n_fft - 1 - i] += gp;
        }
    }
    rfft_i16(cep, n_fft, cr, ci, 0x0000u);
    for (k = 0; k <= h; k++) {
        uint32_t g_q16 = exp_q12_to_q16_fast((int32_t)cr[k] << 3);
        uint16_t ph = (uint16_t)(((int32_t)ci[k] * 10430L) >> 9);
        uint16_t idx = ph >> 7;
        int16_t cs = LUT_SIN512[(idx + 128) & 511];
        int16_t sn = (k == 0 || k == h) ? 0 : LUT_SIN512[idx & 511];
        int32_t g_q12 = (int32_t)(g_q16 >> 4);
        if (g_q12 > 32767) g_q12 = 32767;
        hr_q12[k] = mul_q15_68k((int16_t)g_q12, cs);
        hi_q12[k] = mul_q15_68k((int16_t)g_q12, sn);
    }
}

/* General z(ch/cn) -> minphase filter H_r, H_i (Q12) at 15.625 kHz (for 754B A5V2 with spectral prior) */
static void compute_minphase_from_z(const int16_t *z_q10, const int16_t *cb_q13, int z_dim,
                                    int cb_len, int n_fft, const int16_t *gphase_q12, int n_phase,
                                    int16_t *hr_q12, int16_t *hi_q12) {
    static int16_t cep[256];
    static int16_t cr[129], ci[129];
    int h = n_fft >> 1, q, k, i;
    memset(cep, 0, (size_t)n_fft * sizeof(int16_t));
    for (q = 0; q < cb_len; q++) {
        int32_t acc = dot_i16_68k(z_q10, cb_q13 + q * z_dim, z_dim);
        cep[q] = sat16(acc >> 13); /* Q10 * Q13 >> 13 = Q10 */
    }
    if (gphase_q12) {
        int np = n_phase < 11 ? n_phase : 11;
        for (i = 0; i < np; i++) {
            int16_t gp = gphase_q12[i] >> 2;
            cep[1 + i] -= gp;
            cep[n_fft - 1 - i] += gp;
        }
    }
    rfft_i16(cep, n_fft, cr, ci, 0x0000u);
    for (k = 0; k <= h; k++) {
        uint32_t g_q16 = exp_q12_to_q16_fast((int32_t)cr[k] << 3);
        uint16_t ph = (uint16_t)(((int32_t)ci[k] * 10430L) >> 9);
        uint16_t idx = ph >> 7;
        int16_t cs = LUT_SIN512[(idx + 128) & 511];
        int16_t sn = (k == 0 || k == h) ? 0 : LUT_SIN512[idx & 511];
        int32_t g_q12 = (int32_t)(g_q16 >> 4);
        if (g_q12 > 32767) g_q12 = 32767;
        hr_q12[k] = mul_q15_68k((int16_t)g_q12, cs);
        hi_q12[k] = mul_q15_68k((int16_t)g_q12, sn);
    }
}

typedef struct {
    int D, eh, dh, el, dl, ek, dk, ch, cn, n_phase;
    int16_t durb1_q12, f0_bias_q12;
    const int16_t *art_emb_q12, *pros_proj_q12, *gb_g_q12, *gb_b_q12;
    const int16_t *base_dur_q12, *dur_w_q12, *dur_lin_q12, *pos_q12;
    const int16_t *f0_h_q12, *f0_lin_q12, *f0_d_q12, *f0_kern_q14;
    const int16_t *out_v_q12, *out_n_q12, *mcep_mean_q10, *gphase_q12;
    const int16_t *edw_q12, *ew2_sc_q14;
    const uint8_t *ew1_cnt, *ew2_cnt;
    const int8_t  *ew1_sp,  *ew2_sp;
    int16_t        ew1_sc_q14;
    const int16_t *ddw_q12, *dw2_sc_q14;
    const uint8_t *dw1_cnt, *dw2_cnt;
    const int8_t  *dw1_sp,  *dw2_sp;
    int16_t        dw1_sc_q14;
    const int16_t *prior_h_q10, *prior_n_q10;
    const int16_t *cbh15_q13, *cbn15_q13;
    int            coart_prior;
} AwaModelDesc;

static const AwaModelDesc MODEL_2KB = {
    AWA_D, AWA_EH, AWA_DH, AWA_EL, AWA_DL, AWA_EK, AWA_DK, AWA_CH, AWA_CN, AWA_NPHASE,
    AWA_DURB1_Q12, AWA_F0_BIAS_Q12,
    AWA_ART_EMB_Q12, AWA_PROS_PROJ_Q12, AWA_GB_G_Q12, AWA_GB_B_Q12,
    AWA_BASE_DUR_Q12, AWA_DUR_W_Q12, AWA_DUR_LIN_Q12, AWA_POS_Q12,
    AWA_F0_H_Q12, AWA_F0_LIN_Q12, AWA_F0_D_Q12, AWA_F0_KERN_Q14,
    AWA_OUT_V_Q12, AWA_OUT_N_Q12, AWA_MCEP_MEAN_Q10, AWA_GPHASE_Q12,
    AWA_EDW_Q12, AWA_EW2_SC_Q14, AWA_EW1_CNT, AWA_EW2_CNT, AWA_EW1_SP, AWA_EW2_SP, AWA_EW1_SC_Q14,
    AWA_DDW_Q12, AWA_DW2_SC_Q14, AWA_DW1_CNT, AWA_DW2_CNT, AWA_DW1_SP, AWA_DW2_SP, AWA_DW1_SC_Q14,
    NULL, NULL, NULL, NULL, 0
};

static const AwaModelDesc MODEL_754B = {
    A5_D, A5_H, A5_H, A5_EL, A5_DL, A5_K, A5_K, A5_CH, A5_CN, A5_NPHASE,
    A5_DURB1_Q12, A5_F0_BIAS_Q12,
    A5_ART_EMB_Q12, A5_PROS_PROJ_Q12, A5_GB_G_Q12, A5_GB_B_Q12,
    A5_BASE_DUR_Q12, A5_DUR_W_Q12, A5_DUR_LIN_Q12, A5_POS_Q12,
    A5_F0_H_Q12, A5_F0_LIN_Q12, A5_F0_D_Q12, A5_F0_KERN_Q14,
    A5_OUT_V_Q12, A5_OUT_N_Q12, A5_MCEP_MEAN_Q10, A5_GPHASE_Q12,
    A5_DW_Q12, A5_W2_SC_Q14, A5_W1_CNT, A5_W2_CNT, A5_W1_SP, A5_W2_SP, A5_W1_SC_Q14,
    A5_DW_Q12, A5_W2_SC_Q14, A5_W1_CNT, A5_W2_CNT, A5_W1_SP, A5_W2_SP, A5_W1_SC_Q14,
    A5_PRIOR_H_Q10, A5_PRIOR_N_Q10, A5_CBH15_Q13, A5_CBN15_Q13, 0
};

static const AwaModelDesc MODEL_500B = {
    A5HF_D, A5HF_H, A5HF_H, A5HF_EL, A5HF_DL, A5HF_K, A5HF_K, A5HF_CH, A5HF_CN, A5HF_NPHASE,
    A5HF_DURB1_Q12, A5HF_F0_BIAS_Q12,
    A5HF_ART_EMB_Q12, A5HF_PROS_PROJ_Q12, A5HF_GB_G_Q12, A5HF_GB_B_Q12,
    A5HF_BASE_DUR_Q12, A5HF_DUR_W_Q12, A5HF_DUR_LIN_Q12, A5HF_POS_Q12,
    A5HF_F0_H_Q12, A5HF_F0_LIN_Q12, A5HF_F0_D_Q12, A5HF_F0_KERN_Q14,
    A5HF_OUT_V_Q12, A5HF_OUT_N_Q12, A5HF_MCEP_MEAN_Q10, A5HF_GPHASE_Q12,
    A5HF_DW_Q12, A5HF_W2_SC_Q14, A5HF_W1_CNT, A5HF_W2_CNT, A5HF_W1_SP, A5HF_W2_SP, A5HF_W1_SC_Q14,
    A5HF_DW_Q12, A5HF_W2_SC_Q14, A5HF_W1_CNT, A5HF_W2_CNT, A5HF_W1_SP, A5HF_W2_SP, A5HF_W1_SC_Q14,
    A5HF_PRIOR_H_Q10, A5HF_PRIOR_N_Q10, A5HF_CBH15_Q13, A5HF_CBN15_Q13, 1
};

static const AwaModelDesc MODEL_252B = {
    A26_D, A26_H, A26_H, A26_EL, A26_DL, A26_K, A26_K, A26_CH, A26_CN, A26_NPHASE,
    A26_DURB1_Q12, A26_F0_BIAS_Q12,
    A26_ART_EMB_Q12, A26_PROS_PROJ_Q12, A26_GB_G_Q12, A26_GB_B_Q12,
    A26_BASE_DUR_Q12, A26_DUR_W_Q12, A26_DUR_LIN_Q12, A26_POS_Q12,
    A26_F0_H_Q12, A26_F0_LIN_Q12, A26_F0_D_Q12, A26_F0_KERN_Q14,
    A26_OUT_V_Q12, A26_OUT_N_Q12, A26_MCEP_MEAN_Q10, A26_GPHASE_Q12,
    A26_DW_Q12, A26_W2_SC_Q14, A26_W1_CNT, A26_W2_CNT, A26_W1_SP, A26_W2_SP, A26_W1_SC_Q14,
    A26_DW_Q12, A26_W2_SC_Q14, A26_W1_CNT, A26_W2_CNT, A26_W1_SP, A26_W2_SP, A26_W1_SC_Q14,
    A26_PRIOR_H_Q10, A26_PRIOR_N_Q10, A26_CBH15_Q13, A26_CBN15_Q13, 2
};

static inline int awa_spring_cls(int id) {
    if ((id >= 8 && id <= 12) || id == 24 || (id >= 28 && id <= 31) || id == 35 || (id >= 45 && id <= 47)) return 0;
    if (id == 18 || id == 19 || id == 22 || id == 23 || id == 26 || id == 27 || id == 33 || id == 36 ||
        (id >= 38 && id <= 41) || id == 43 || id == 44 || (id >= 49 && id <= 52)) return 2;
    return 1;
}

static const int16_t AWA_COART_K[4][5] = {
    {26, 56,  92, 56, 26}, /* 500B fixed coarticulated kernel (sum=256) */
    {31, 59,  76, 59, 31}, /* 252B spring cls 0: vowel/nasal */
    {15, 46, 134, 46, 15}, /* 252B spring cls 1: fricative/other */
    { 5, 26, 194, 26,  5}, /* 252B spring cls 2: plosive/cl */
};

#ifdef __m68k__
static int g_g2p_cs = 0, g_dec_cs = 0, g_voc_cs = 0;
#endif

/* ==========================================================================
 * Tier 2 Zero-FFT Vocoder (15.625 kHz): 64-sample Wavetable + Dual Biquad LFSR
 * ZERO FFTs, ZERO <math.h>, MC68000 ASM wavetable & Mel-DCT, zero 32x32 mul!
 * ========================================================================== */
static int32_t eval_mel_dct_q10(const int16_t *z, int ch, int freq_hz) {
    /* bin = freq_hz * 127 / 7812 -> (freq_hz * 1066) >> 16 (single mulu.w, zero div!) */
    int bin = (int)(((uint32_t)(uint16_t)freq_hz * 1066UL) >> 16);
    if (bin > 127) bin = 127;
    int16_t th_b = (int16_t)((uint16_t)AWA_MEL_TH15_U8[bin] << 1); /* byte step in LUT_SIN512 */
    int32_t acc = (int32_t)z[0] << 15;
#ifdef __m68k__
    const int16_t *zp = z + 1;
    const int16_t *lut = LUT_SIN512;
    int16_t cnt = (int16_t)(ch - 2);
    int16_t ang_b = (int16_t)((th_b + 256) & 1022);
    int16_t mask = 1022;
    int32_t tmp;
    __asm__ __volatile__ (
        "1:\n\t"
        "move.w  0(%4,%2.w),%5\n\t"
        "muls.w  (%1)+,%5\n\t"
        "add.l   %5,%0\n\t"
        "add.w   %6,%2\n\t"
        "and.w   %7,%2\n\t"
        "dbra    %3,1b\n\t"
        : "+d" (acc), "+a" (zp), "+d" (ang_b), "+d" (cnt), "+a" (lut), "=&d" (tmp)
        : "d" (th_b), "d" (mask)
        : "cc"
    );
#else
    int k, ang = (int)(th_b >> 1);
    for (k = 1; k < ch; k++, ang += (int)(th_b >> 1)) {
        acc += (int32_t)z[k] * (int32_t)LUT_SIN512[(ang + 128) & 511];
    }
#endif
    return acc >> 15; /* Q10 */
}

static inline void wt_add_harm_68k(int32_t *wt32, int16_t amp16, int ph_idx, int step512) {
#ifdef __m68k__
    const int16_t *lut = LUT_SIN512;
    int16_t ph_b = (int16_t)(((ph_idx + 128) & 511) << 1);
    int16_t st_b = (int16_t)((step512 & 511) << 1);
    int16_t mask = 1022;
    int16_t cnt = 63;
    int32_t tmp;
    __asm__ __volatile__ (
        "1:\n\t"
        "move.w  0(%1,%2.w),%4\n\t"
        "muls.w  %5,%4\n\t"
        "add.l   %4,(%0)+\n\t"
        "add.w   %6,%2\n\t"
        "and.w   %7,%2\n\t"
        "dbra    %3,1b\n\t"
        : "+a" (wt32), "+a" (lut), "+d" (ph_b), "+d" (cnt), "=&d" (tmp)
        : "d" (amp16), "d" (st_b), "d" (mask)
        : "cc", "memory"
    );
#else
    int i;
    for (i = 0; i < 64; i++, ph_idx += step512) {
        wt32[i] += (int32_t)amp16 * (int32_t)LUT_SIN512[(ph_idx + 128) & 511];
    }
#endif
}

static void mk_biquad_bp_q14(int fc_hz, int q_x100, int16_t *b0_o, int16_t *a1_o, int16_t *a2_o) {
    /* w0 = 2*pi * fc / 15625 -> index in 512: fc * 512 / 15625 = (fc * 2147) >> 16 */
    int idx = (int)(((uint32_t)(uint16_t)fc_hz * 2147UL) >> 16) & 511;
    int32_t sw = LUT_SIN512[idx];                  /* Q15 */
    int32_t cw = LUT_SIN512[(idx + 128) & 511];    /* Q15 */
    /* alpha = sw / (2 * Q) in Q15 = (sw * 50) / q_x100 */
    int32_t al = (sw * 50L) / q_x100;              /* Q15 */
    if (al < 16) al = 16;
    int32_t den = 32768L + al;                     /* Q15 */
    *b0_o = (int16_t)((al * 16384L) / den);
    *a1_o = (int16_t)((-2L * cw * 16384L) / den);
    *a2_o = (int16_t)(((32768L - al) * 16384L) / den);
}

static void voc_voiced_68k(const int16_t *wt_prev, const int16_t *wt_cur, int32_t *acc_buf,
                           int n_samp, uint32_t *ph_io, uint32_t step_q16, uint16_t alpha_step) {
#ifdef __m68k__
    register uint16_t ph __asm__("d0") = (uint16_t)(*ph_io);
    const void *args[6] = {
        wt_prev, wt_cur, acc_buf,
        (const void *)(long)(uint16_t)step_q16,
        (const void *)(long)alpha_step,
        (const void *)(long)(n_samp - 1)
    };
    __asm__ __volatile__ (
        "movem.l %%d1-%%d7/%%a2-%%a3,-(%%sp)\n\t"
        "move.l  %1,%%a3\n\t"
        "move.l  0(%%a3),%%a0\n\t"  /* wt_prev (65 entries) */
        "move.l  4(%%a3),%%a1\n\t"  /* wt_cur  (65 entries) */
        "move.l  8(%%a3),%%a2\n\t"  /* acc_buf */
        "move.l  12(%%a3),%%d1\n\t" /* step_q16 (low 16) */
        "move.l  16(%%a3),%%d2\n\t" /* alpha_step (low 16) */
        "move.l  20(%%a3),%%d7\n\t" /* n_samp - 1 */
        "moveq   #0,%%d3\n\t"       /* alpha_q8 */
        "1:\n\t"
        "add.w   %%d1,%0\n\t"       /* ph += step_q16 (mod 65536) */
        "move.w  %0,%%d4\n\t"
        "rol.w   #7,%%d4\n\t"
        "and.w   #0x7E,%%d4\n\t"    /* d4 = i0 * 2 */
        "move.w  %0,%%d5\n\t"
        "lsr.w   #2,%%d5\n\t"
        "and.w   #255,%%d5\n\t"     /* d5 = fr (0..255) */
        /* vp = wt_prev[i0] + ((wt_prev[i0+1] - wt_prev[i0]) * fr) >> 8 */
        "move.w  2(%%a0,%%d4.w),%%d6\n\t"
        "sub.w   0(%%a0,%%d4.w),%%d6\n\t"
        "muls.w  %%d5,%%d6\n\t"
        "asr.l   #8,%%d6\n\t"
        "add.w   0(%%a0,%%d4.w),%%d6\n\t" /* d6.w = vp */
        /* vc = wt_cur[i0] + ((wt_cur[i0+1] - wt_cur[i0]) * fr) >> 8 */
        "move.w  2(%%a1,%%d4.w),%%a3\n\t" /* temp via d4? wait: use stack/reg! */
        "move.w  0(%%a1,%%d4.w),%%d4\n\t" /* d4.w = wt_cur[i0] */
        "exg     %%d4,%%a3\n\t"           /* d4.w = wt_cur[i0+1], a3 = wt_cur[i0] */
        "sub.w   %%a3,%%d4\n\t"           /* d4.w = d_c */
        "muls.w  %%d5,%%d4\n\t"
        "asr.l   #8,%%d4\n\t"
        "add.w   %%a3,%%d4\n\t"           /* d4.w = vc */
        /* voiced = (int32_t)vp + (((int32_t)(int16_t)(vc - vp) * alpha) >> 8) */
        "sub.w   %%d6,%%d4\n\t"           /* d4.w = dv = vc - vp */
        "move.w  %%d3,%%d5\n\t"
        "lsr.w   #8,%%d5\n\t"             /* d5.w = alpha */
        "muls.w  %%d5,%%d4\n\t"
        "asr.l   #8,%%d4\n\t"
        "ext.l   %%d6\n\t"
        "add.l   %%d6,%%d4\n\t"
        "move.l  %%d4,(%%a2)+\n\t"
        "add.w   %%d2,%%d3\n\t"           /* alpha_q8 += alpha_step */
        "dbra    %%d7,1b\n\t"
        "movem.l (%%sp)+,%%d1-%%d7/%%a2-%%a3\n\t"
        : "+d" (ph)
        : "a" (args)
        : "a0", "a1", "cc", "memory"
    );
    *ph_io = (uint32_t)ph;
#else
    uint32_t ph_q16 = *ph_io;
    uint16_t alpha_q8 = 0;
    int j;
    for (j = 0; j < n_samp; j++, alpha_q8 += alpha_step) {
        ph_q16 = (ph_q16 + step_q16) & 0xFFFFu;
        int i0 = (int)(ph_q16 >> 10);
        int16_t fr = (int16_t)((ph_q16 >> 2) & 255);
        int16_t d_p = (int16_t)(wt_prev[i0 + 1] - wt_prev[i0]);
        int16_t d_c = (int16_t)(wt_cur[i0 + 1]  - wt_cur[i0]);
        int16_t vp = (int16_t)(wt_prev[i0] + (((int32_t)d_p * (int32_t)fr) >> 8));
        int16_t vc = (int16_t)(wt_cur[i0]  + (((int32_t)d_c * (int32_t)fr) >> 8));
        int16_t alpha = (int16_t)(alpha_q8 >> 8);
        int16_t dv = (int16_t)(vc - vp);
        acc_buf[j] = (int32_t)vp + (((int32_t)dv * (int32_t)alpha) >> 8);
    }
    *ph_io = ph_q16;
#endif
}

static void voc_lfsr_68k(int16_t *wnbuf, int n_samp, uint32_t *lfsr_io) {
#ifdef __m68k__
    uint32_t lfsr = *lfsr_io;
    uint32_t poly = 0xD0000001u;
    int16_t gain = 7094;
    int16_t cnt = (int16_t)(n_samp - 1);
    int32_t tmp;
    __asm__ __volatile__ (
        "1:\n\t"
        "lsr.l   #1,%0\n\t"
        "bcc.s   2f\n\t"
        "eor.l   %4,%0\n\t"
        "2:\n\t"
        "move.l  %0,%3\n\t"
        "swap    %3\n\t"
        "muls.w  %5,%3\n\t"
        "add.l   %3,%3\n\t"
        "swap    %3\n\t"
        "move.w  %3,(%1)+\n\t"
        "dbra    %2,1b\n\t"
        : "+d" (lfsr), "+a" (wnbuf), "+d" (cnt), "=&d" (tmp)
        : "d" (poly), "d" (gain)
        : "cc", "memory"
    );
    *lfsr_io = lfsr;
#else
    uint32_t lfsr = *lfsr_io;
    int j;
    for (j = 0; j < n_samp; j++) {
        uint32_t lsb = lfsr & 1u;
        lfsr >>= 1;
        if (lsb) lfsr ^= 0xD0000001u;
        wnbuf[j] = (int16_t)(((int32_t)(int16_t)(lfsr >> 16) * (int32_t)(int16_t)7094) >> 15);
    }
    *lfsr_io = lfsr;
#endif
}

static void voc_biquad_add_68k(const int16_t *wnbuf, int32_t *acc_buf, int n_samp,
                               int16_t b0, int16_t a1, int16_t a2, int16_t g_q12,
                               int16_t *st) {
#ifdef __m68k__
    int16_t c[4] = { b0, a1, a2, g_q12 };
    const void *args[5] = { wnbuf, acc_buf, c, st, (const void *)(long)(n_samp - 1) };
    __asm__ __volatile__ (
        "movem.l %%d0-%%d7/%%a0-%%a3,-(%%sp)\n\t"
        "move.l  %0,%%a3\n\t"
        "move.l  0(%%a3),%%a0\n\t"  /* wnbuf */
        "move.l  4(%%a3),%%a1\n\t"  /* acc_buf */
        "move.l  8(%%a3),%%a2\n\t"  /* c[4] = {b0, a1, a2, g_q12} */
        "move.l  16(%%a3),%%d4\n\t" /* n_samp - 1 */
        "move.l  12(%%a3),%%a3\n\t" /* st[4] = {x1, x2, y1, y2} */
        "move.w  0(%%a3),%%d0\n\t"  /* x1 */
        "move.w  2(%%a3),%%d1\n\t"  /* x2 */
        "move.w  4(%%a3),%%d2\n\t"  /* y1 */
        "move.w  6(%%a3),%%d3\n\t"  /* y2 */
        "1:\n\t"
        "move.w  (%%a0)+,%%d7\n\t"  /* wn */
        "move.w  %%d7,%%d5\n\t"
        "sub.w   %%d1,%%d5\n\t"     /* dx = wn - x2 */
        "muls.w  0(%%a2),%%d5\n\t"  /* b0 * dx */
        "move.w  %%d2,%%d6\n\t"
        "muls.w  2(%%a2),%%d6\n\t"  /* a1 * y1 */
        "sub.l   %%d6,%%d5\n\t"
        "move.w  %%d3,%%d6\n\t"
        "muls.w  4(%%a2),%%d6\n\t"  /* a2 * y2 */
        "sub.l   %%d6,%%d5\n\t"
        "asr.l   #8,%%d5\n\t"
        "asr.l   #6,%%d5\n\t"       /* y0 >> 14 */
        "move.w  %%d5,%%d6\n\t"
        "ext.l   %%d6\n\t"
        "cmp.l   %%d5,%%d6\n\t"
        "beq.s   2f\n\t"
        "tst.l   %%d5\n\t"
        "smi     %%d5\n\t"
        "ext.w   %%d5\n\t"
        "eor.w   #0x7FFF,%%d5\n\t"
        "2:\n\t"
        "move.w  %%d0,%%d1\n\t"     /* x2 = x1 */
        "move.w  %%d7,%%d0\n\t"     /* x1 = wn */
        "move.w  %%d2,%%d3\n\t"     /* y2 = y1 */
        "move.w  %%d5,%%d2\n\t"     /* y1 = y0s */
        "muls.w  6(%%a2),%%d5\n\t"  /* y0s * g_q12 */
        "asr.l   #8,%%d5\n\t"
        "asr.l   #4,%%d5\n\t"       /* >> 12 */
        "add.l   %%d5,(%%a1)+\n\t"
        "dbra    %%d4,1b\n\t"
        "move.w  %%d0,0(%%a3)\n\t"
        "move.w  %%d1,2(%%a3)\n\t"
        "move.w  %%d2,4(%%a3)\n\t"
        "move.w  %%d3,6(%%a3)\n\t"
        "movem.l (%%sp)+,%%d0-%%d7/%%a0-%%a3\n\t"
        :
        : "a" (args)
        : "cc", "memory"
    );
#else
    int16_t x1 = st[0], x2 = st[1], y1 = st[2], y2 = st[3];
    int j;
    for (j = 0; j < n_samp; j++) {
        int16_t wn = wnbuf[j];
        int16_t dx = (int16_t)(wn - x2);
        int32_t y0 = ((int32_t)b0 * (int32_t)dx - (int32_t)a1 * (int32_t)y1 - (int32_t)a2 * (int32_t)y2) >> 14;
        int16_t y0s = sat16(y0);
        x2 = x1; x1 = wn; y2 = y1; y1 = y0s;
        acc_buf[j] += ((int32_t)y0s * (int32_t)g_q12) >> 12;
    }
    st[0] = x1; st[1] = x2; st[2] = y1; st[3] = y2;
#endif
}

static void voc_finalize_68k(const int32_t *acc_buf, int16_t *fbuf, int n_samp) {
#ifdef __m68k__
    int16_t cnt = (int16_t)(n_samp - 1);
    int32_t d0, d1;
    __asm__ __volatile__ (
        "1:\n\t"
        "move.l  (%0)+,%3\n\t"
        "asl.l   #2,%3\n\t"
        "move.w  %3,%4\n\t"
        "ext.l   %4\n\t"
        "cmp.l   %3,%4\n\t"
        "beq.s   2f\n\t"
        "tst.l   %3\n\t"
        "smi     %3\n\t"
        "ext.w   %3\n\t"
        "eor.w   #0x7FFF,%3\n\t"
        "2:\n\t"
        "move.w  %3,(%1)+\n\t"
        "dbra    %2,1b\n\t"
        : "+a" (acc_buf), "+a" (fbuf), "+d" (cnt), "=&d" (d0), "=&d" (d1)
        :
        : "cc", "memory"
    );
#else
    int j;
    for (j = 0; j < n_samp; j++) fbuf[j] = sat16(acc_buf[j] << 2);
#endif
}

static void vocode_zero_fft_15k(int T, int out_sr, const AwaModelDesc *M) {
    /* 10 coarse Mel noise anchors in 700..7400 Hz (5 in Band 1, 5 in Band 2) */
    static const int16_t N_HZ[10] = { 750, 1200, 1750, 2400, 3200, 4100, 4900, 5700, 6500, 7300 };
    static int32_t wt32[64];
    static int16_t wt_prev[65], wt_cur[65];
    static int16_t zh[32], zn[16];
    static int32_t acc_buf[176];
    static int16_t wnbuf[176];
    int D = M->D, ch = M->ch, cn = M->cn, n_phase = M->n_phase;
    const int16_t *out_v_q12 = M->out_v_q12, *out_n_q12 = M->out_n_q12;
    const int16_t *mcep_mean_q10 = M->mcep_mean_q10, *gphase_q12 = M->gphase_q12;
    const int16_t *prior_h_q10 = M->prior_h_q10, *prior_n_q10 = M->prior_n_q10;
    int t, i, k, d, m;

    memset(wt_prev, 0, sizeof(wt_prev));
    int prev_voiced = 0;
    uint32_t ph_q16 = 0;
    uint32_t lfsr = 0xACE1u;
    int16_t bq1_st[4] = {0, 0, 0, 0};
    int16_t bq2_st[4] = {0, 0, 0, 0};
    int32_t samp_acc = 0; /* rational accumulator for 166.667 samples/frame (500/3) */
    uint32_t rs_pos = 0;
    uint32_t rs_inc = (out_sr == 15625) ? 65536UL : ((15625UL << 16) / (uint32_t)out_sr);
    int16_t prev_s = 0;
    int16_t fbuf[176];
    const int16_t *hdt = g_hd;

    for (t = 0; t < T; t++, hdt += D) {
        if ((t & 15) == 0) { putchar('.'); fflush(stdout); }
        int fid = g_ids[g_ix[t]];

        /* 1. Project zh (ch) & zn (cn) in Q10 (+ optional analytic / coarticulated / spring prior) */
        const int16_t *ck = (M->coart_prior == 2) ? AWA_COART_K[1 + awa_spring_cls(fid)] : AWA_COART_K[0];
        int fids[5];
        if (M->coart_prior) {
            int o;
            for (o = -2; o <= 2; o++) {
                int s = t + o; if (s < 0) s = 0; else if (s >= T) s = T - 1;
                fids[o + 2] = g_ids[g_ix[s]];
            }
        }
        const int16_t *ph_row = (prior_h_q10 && !M->coart_prior) ? (prior_h_q10 + fid * ch) : NULL;
        for (k = 0; k < ch; k++) {
            int32_t s = 0;
            const int16_t *ov = out_v_q12 + k;
            for (d = 0; d < D; d++, ov += ch) s += (int32_t)hdt[d] * (int32_t)(*ov);
            int32_t v = (s >> 12) + mcep_mean_q10[k];
            if (M->coart_prior) {
                int32_t pr = 0; int o;
                for (o = 0; o < 5; o++) pr += (int32_t)ck[o] * (int32_t)prior_h_q10[fids[o] * ch + k];
                v += pr >> 8;
            } else if (ph_row) {
                v += ph_row[k];
            }
            zh[k] = sat16(v);
        }
        const int16_t *pn_row = (prior_n_q10 && !M->coart_prior) ? (prior_n_q10 + fid * cn) : NULL;
        for (k = 0; k < cn; k++) {
            int32_t s = 0;
            const int16_t *on = out_n_q12 + k;
            for (d = 0; d < D; d++, on += cn) s += (int32_t)hdt[d] * (int32_t)(*on);
            int32_t v = (s >> 12) + mcep_mean_q10[ch + k];
            if (M->coart_prior) {
                int32_t pr = 0; int o;
                for (o = 0; o < 5; o++) pr += (int32_t)ck[o] * (int32_t)prior_n_q10[fids[o] * cn + k];
                v += pr >> 8;
            } else if (pn_row) {
                v += pn_row[k];
            }
            zn[k] = sat16(v);
        }

        /* 2. F0 in Hz */
        uint32_t hz_q8 = (exp_q12_to_q16_fast(g_f0[t]) >> 8) * 200UL;
        if (hz_q8 < (50UL << 8)) hz_q8 = 50UL << 8;
        else if (hz_q8 > (1100UL << 8)) hz_q8 = 1100UL << 8;
        int f_cur = (int)(hz_q8 >> 8);
        uint32_t step_q16 = (hz_q8 << 8) / 15625UL;

        /* 3. Build 64-sample single-cycle wavetable directly from zh (ZERO FFT!) */
        int cur_voiced = (zh[0] > -11776);
        if (cur_voiced) {
            memset(wt32, 0, sizeof(wt32));
            int h_nyq = 7188 / f_cur; /* 0.46 * 15625 = 7187.5 */
            if (h_nyq < 1) h_nyq = 1;
            int n_harm = h_nyq > 24 ? 24 : h_nyq;
            /* norm_h = sqrt(2 / h_nyq) in Q12 = isqrt32((2 << 24) / h_nyq) */
            int16_t norm_h_q12 = (int16_t)isqrt32((2UL << 24) / (uint32_t)h_nyq);
            int np = n_phase < 8 ? n_phase : 8;
            int fh = f_cur;
            for (m = 1; m <= n_harm; m++, fh += f_cur) {
                if (fh >= 7600) break;
                int32_t lm_q10 = eval_mel_dct_q10(zh, ch, fh);
                uint32_t ex_q16 = exp_q12_to_q16_fast(lm_q10 << 2);
                uint16_t ex16 = (ex_q16 >> 4) > 65535UL ? 65535U : (uint16_t)(ex_q16 >> 4);
                int32_t amp_q12 = (int32_t)(((uint32_t)ex16 * (uint16_t)norm_h_q12) >> 12);
                if (amp_q12 < 2) continue;
                if (amp_q12 > 16384) amp_q12 = 16384;
                int16_t amp16 = (int16_t)amp_q12;

                /* Glottal phase dispersion + quadratic chirp 0.14*m*(m-1) */
                int32_t gp_512 = (int32_t)(m * (m - 1)) * 11L; /* 0.14 * 512 / 2pi = 11.4 */
                /* bin512 = fh * 512 / 24000 = (fh * 1398) >> 16 (zero div!) */
                int bin512 = (int)(((uint32_t)(uint16_t)fh * 1398UL) >> 16);
                int b_acc = bin512;
                for (i = 0; i < np; i++, b_acc += bin512) {
                    int16_t sv = LUT_SIN512[b_acc & 511]; /* Q15 */
                    gp_512 += (((int32_t)gphase_q12[i] * (int32_t)sv) >> 20);
                }
                wt_add_harm_68k(wt32, amp16, (int)(gp_512 & 511), m << 3);
            }
            for (i = 0; i < 64; i++) wt_cur[i] = sat16(wt32[i] >> 15);
            wt_cur[64] = wt_cur[0];
        } else {
            memset(wt_cur, 0, sizeof(wt_cur));
        }
        if (t == 0) {
            memcpy(wt_prev, wt_cur, sizeof(wt_prev));
            prev_voiced = cur_voiced;
        }

        /* 4. 2-Band noise energy & centroids -> Dual RBJ Biquad Bandpass */
        int16_t b0_1 = 0, a1_1 = 0, a2_1 = 0, b0_2 = 0, a1_2 = 0, a2_2 = 0;
        int16_t g1_q12 = 0, g2_q12 = 0;
        if (zn[0] > -11264) {
            uint32_t p1 = 1, p2 = 1;
            uint32_t f1 = 0, f2 = 0;
            for (k = 0; k < 10; k++) {
                int32_t lm_q10 = eval_mel_dct_q10(zn, cn, N_HZ[k]);
                uint32_t pw = exp_q12_to_q16_fast(lm_q10 << 3) >> 4; /* exp(2*lm) in Q12 */
                if (pw > 65535UL) pw = 65535UL;
                uint32_t fp = (uint32_t)(uint16_t)pw * (uint16_t)N_HZ[k];
                if (k < 5) { p1 += pw; f1 += fp; }
                else       { p2 += pw; f2 += fp; }
            }
            int fc1 = (int)(f1 / p1); if (fc1 < 700) fc1 = 700; else if (fc1 > 3600) fc1 = 3600;
            int fc2 = (int)(f2 / p2); if (fc2 < 4000) fc2 = 4000; else if (fc2 > 7200) fc2 = 7200;
            /* g = sqrt(p / 5) * 1.45 in Q12: (isqrt32 * 371) >> 8 (1.45 * 256 = 371.2) */
            int32_t g1 = ((int32_t)(uint16_t)isqrt32((p1 << 12) / 5UL) * 371L) >> 8;
            int32_t g2 = ((int32_t)(uint16_t)isqrt32((p2 << 12) / 5UL) * 371L) >> 8;
            g1_q12 = (g1 > 16384) ? 16384 : (int16_t)g1;
            g2_q12 = (g2 > 16384) ? 16384 : (int16_t)g2;
            if (g1_q12 >= 4) mk_biquad_bp_q14(fc1, 125, &b0_1, &a1_1, &a2_1);
            if (g2_q12 >= 4) mk_biquad_bp_q14(fc2, 115, &b0_2, &a1_2, &a2_2);
        }

        /* 5. Render ~167 samples (exact 500/3 per frame) at 15.625 kHz (68000 ASM!) */
        int32_t next_acc = samp_acc + 500;
        int n_samp = (int)((next_acc / 3) - (samp_acc / 3));
        samp_acc = next_acc;
        int do_n1 = (g1_q12 >= 4), do_n2 = (g2_q12 >= 4);
        /* alpha in Q8 increments by (256<<8)/n_samp = 393 (for 167) or 395 (for 166) */
        uint16_t alpha_step = (n_samp == 167) ? 393U : 395U;

        if (cur_voiced || prev_voiced) {
            voc_voiced_68k(wt_prev, wt_cur, acc_buf, n_samp, &ph_q16, step_q16, alpha_step);
        } else {
            memset(acc_buf, 0, (size_t)n_samp * sizeof(int32_t));
            ph_q16 = (ph_q16 + step_q16 * (uint32_t)n_samp) & 0xFFFFu;
        }
        if (do_n1 || do_n2) {
            voc_lfsr_68k(wnbuf, n_samp, &lfsr);
            if (do_n1) voc_biquad_add_68k(wnbuf, acc_buf, n_samp, b0_1, a1_1, a2_1, g1_q12, bq1_st);
            if (do_n2) voc_biquad_add_68k(wnbuf, acc_buf, n_samp, b0_2, a1_2, a2_2, g2_q12, bq2_st);
        }
        voc_finalize_68k(acc_buf, fbuf, n_samp);
        memcpy(wt_prev, wt_cur, sizeof(wt_prev));
        prev_voiced = cur_voiced;

        if (out_sr == 15625) {
            adpcm_push_block(&g_adpcm, fbuf, n_samp);
        } else {
            while (rs_pos < ((uint32_t)n_samp << 16)) {
                int idx = (int)(rs_pos >> 16);
                int16_t frac = (int16_t)((rs_pos & 0xFFFFu) >> 8);
                int16_t s0 = (idx == 0) ? prev_s : fbuf[idx - 1];
                int16_t s1 = fbuf[idx];
                int16_t ds = (int16_t)(s1 - s0);
                adpcm_push_sample(&g_adpcm, (int16_t)(s0 + (((int32_t)ds * (int32_t)frac) >> 8)));
                rs_pos += rs_inc;
            }
            prev_s = fbuf[n_samp - 1];
            rs_pos -= ((uint32_t)n_samp << 16);
        }
    }
    adpcm_flush(&g_adpcm);
}

static const char *awa_model_name(int sel) {
    if (sel == 3) return "252B";
    if (sel == 2) return "500B";
    if (sel == 1) return "754B";
    return "2KB";
}

static int synthesize_awa_x68k(const char *text, int out_sr, int use_yomi, int use_fast, int model_sel) {
    const AwaModelDesc *M = (model_sel == 3) ? &MODEL_252B :
                            (model_sel == 2) ? &MODEL_500B :
                            (model_sel == 1) ? &MODEL_754B : &MODEL_2KB;
    int D = M->D;
#ifdef __m68k__
    struct iocs_time tg0 = _iocs_ontime();
#endif
    int L = 0;
    if (use_yomi) {
        static int y_ids[MAX_TOKS], y_pit[MAX_TOKS];
        int k;
        printf("G2P (mame-yomi)... ");
        fflush(stdout);
        L = yomi_sjis_to_phonemes(text, y_ids, y_pit, MAX_TOKS);
        printf("%d tokens\n", L);
        for (k = 0; k < L; k++) {
            g_ids[k] = (uint8_t)y_ids[k];
            g_pit[k] = (uint8_t)y_pit[k];
        }
    } else {
        L = text_to_ids_pit(text, g_ids, g_pit, MAX_TOKS);
    }
    if (L <= 0) return 0;

#ifdef __m68k__
    struct iocs_time td0 = _iocs_ontime();
    g_g2p_cs = td0.sec - tg0.sec;
    if (g_g2p_cs < 0) g_g2p_cs += 8640000;
#endif
    compute_prosody_q12(g_ids, g_pit, L, g_pros);

    int i, d, j, k, t;
    for (i = 0; i < L; i++) {
        const int16_t *ae = M->art_emb_q12 + g_ids[i] * D;
        const int16_t *pi = g_pros + i * AWA_N_PROS;
        for (d = 0; d < D; d++) {
            int32_t s = (int32_t)ae[d] << 12;
            for (j = 0; j < AWA_N_PROS; j++) s += (int32_t)pi[j] * (int32_t)M->pros_proj_q12[j * D + d];
            g_h[i * D + d] = sat16(s >> 14);
        }
    }
    rms_norm_q10(g_h, L, D);
    run_stack_q10(g_h, L, D, M->eh, M->ek, 0, M->el,
                  M->gb_g_q12, M->gb_b_q12,
                  M->edw_q12, M->ew1_cnt, M->ew1_sp, M->ew1_sc_q14, M->ew2_cnt, M->ew2_sp, M->ew2_sc_q14);

    int T = 0;
    for (i = 0; i < L; i++) {
        int32_t d0 = (int32_t)M->base_dur_q12[g_ids[i]] << 10;
        int32_t d1 = (int32_t)M->durb1_q12 << 10;
        for (d = 0; d < D; d++) {
            d0 += (int32_t)g_h[i * D + d] * (int32_t)M->dur_w_q12[d * 2];
            d1 += (int32_t)g_h[i * D + d] * (int32_t)M->dur_w_q12[d * 2 + 1];
        }
        int32_t p0 = 0, p1 = 0;
        for (j = 0; j < AWA_N_PROS; j++) {
            p0 += (int32_t)g_pros[i * AWA_N_PROS + j] * (int32_t)M->dur_lin_q12[j * 2];
            p1 += (int32_t)g_pros[i * AWA_N_PROS + j] * (int32_t)M->dur_lin_q12[j * 2 + 1];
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
            for (d = 0; d < D; d++) {
                int32_t s = (int32_t)g_h[i * D + d] << 14;
                for (k = 0; k < 4; k++) s += xp[k] * (int32_t)M->pos_q12[k * D + d];
                g_hd[cur * D + d] = sat16(s >> 14);
            }
        }
    }
    rms_norm_q10(g_hd, T, D);
    run_stack_q10(g_hd, T, D, M->dh, M->dk, M->el, M->dl,
                  M->gb_g_q12, M->gb_b_q12,
                  M->ddw_q12, M->dw1_cnt, M->dw1_sp, M->dw1_sc_q14, M->dw2_cnt, M->dw2_sp, M->dw2_sc_q14);

    for (i = 0; i < L; i++) {
        for (k = 0; k < 3; k++) {
            int32_t sp = 0, sh = 0;
            for (j = 0; j < AWA_N_PROS; j++) sp += (int32_t)g_pros[i * AWA_N_PROS + j] * (int32_t)M->f0_lin_q12[j * 3 + k];
            for (d = 0; d < D; d++) sh += (int32_t)g_h[i * D + d] * (int32_t)M->f0_h_q12[d * 3 + k];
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
            if (s >= 0 && s < T) sm += (int32_t)g_f0_macro[s] * (int32_t)M->f0_kern_q14[k];
        }
        int32_t fd = 0;
        for (d = 0; d < D; d++) fd += (int32_t)g_hd[t * D + d] * (int32_t)M->f0_d_q12[d];
        g_f0[t] = sat16((sm >> 14) + (fd >> 10) + M->f0_bias_q12);
    }
#ifdef __m68k__
    struct iocs_time td1 = _iocs_ontime();
    g_dec_cs = td1.sec - td0.sec;
    if (g_dec_cs < 0) g_dec_cs += 8640000;
    struct iocs_time tv0 = td1;
#endif

    printf("Synthesizing %d frames (%d Hz, %s, %s)", T, out_sr,
           awa_model_name(model_sel),
           use_fast ? "Zero-FFT" : "HQ-FFT");
    fflush(stdout);

    adpcm_init(&g_adpcm);
    if (use_fast) {
        vocode_zero_fft_15k(T, out_sr, M);
#ifdef __m68k__
        struct iocs_time tv1 = _iocs_ontime();
        g_voc_cs = tv1.sec - tv0.sec;
        if (g_voc_cs < 0) g_voc_cs += 8640000;
#endif
        printf(" done! (%lu ADPCM bytes)\n", (unsigned long)g_adpcm.out_bytes);
        return T;
    }

    /* ---------------- Direct 15.625 kHz Streaming Vocoder (256-pt H / 128-pt N) ---------------- */
    init_windows();

    static int16_t pulse_ring[256];
    static int16_t noise_ring[128];
    static int16_t ola_h[128];
    static int16_t ola_n[64];
    static int16_t hr_h[129], hi_h[129];
    static int16_t hr_n[65],  hi_n[65];
    static int16_t win_buf[256];
    static int16_t sp_r[129], sp_i[129];
    static int32_t out_buf[128];

    memset(pulse_ring, 0, sizeof(pulse_ring));
    memset(noise_ring, 0, sizeof(noise_ring));
    memset(ola_h, 0, sizeof(ola_h));
    memset(ola_n, 0, sizeof(ola_n));

    uint32_t ph_q16 = 0;
    uint32_t rng = 0x12345678u;
    int32_t total_samp = ((int32_t)T * 500L) / 3; /* exact 15625 / 93.75 = 166.667 samp/frame */
    int last_t = -1;
    int harm_active = 0, noise_active = 0;
    uint32_t step_q16 = 0;
    const int16_t *ptbl = LUT_PULSE[0];
    uint32_t rs_pos = 0;
    uint32_t rs_inc = (out_sr == 15625) ? 65536UL : ((15625UL << 16) / (uint32_t)out_sr);
    int16_t prev_s = 0;

    int32_t pos;
    for (pos = 0; pos < total_samp; pos += 128) {
        t = (int)((pos * 3L) / 500);
        if (t >= T) t = T - 1;
        if (t != last_t) {
            if ((t & 15) == 0 && t > last_t) { putchar('.'); fflush(stdout); }
            last_t = t;
            const int16_t *hdt = g_hd + t * D;

            uint32_t ex_f0 = exp_q12_to_q16_fast(g_f0[t]);
            uint32_t hz_q8 = (ex_f0 >> 8) * 200UL;
            if (hz_q8 < (50UL << 8)) hz_q8 = 50UL << 8;
            else if (hz_q8 > (1100UL << 8)) hz_q8 = 1100UL << 8;
            step_q16 = (hz_q8 << 8) / 15625UL;
            int h_int = (int)((7344UL << 8) / hz_q8); /* 0.47 * 15625 = 7344 */
            if (h_int < 1) h_int = 1;
            int ti = 0;
            while (ti < LUT_PULSE_BANDS - 1 && h_int > ((int)LUT_PULSE_NH[ti] + (int)LUT_PULSE_NH[ti + 1]) / 2) ti++;
            ptbl = LUT_PULSE[ti];

            if (model_sel == 0) {
                int16_t zh0 = sat16((dot_i16_68k(hdt, AWA_OUT_V0_Q12, AWA_D) >> 12) + AWA_MCEP_MEAN_Q10[0]);
                harm_active = (zh0 > -11776);
                if (harm_active) {
                    compute_minphase_from_hd(hdt, AWA_WCEP_H_Q13, AWA_CMEAN_H_Q10, AWA_CBH15_LEN, 256, 1, hr_h, hi_h);
                }
                int16_t zn0 = sat16((dot_i16_68k(hdt, AWA_OUT_N0_Q12, AWA_D) >> 12) + AWA_MCEP_MEAN_Q10[AWA_CH]);
                noise_active = (zn0 > -11264);
                if (noise_active) {
                    compute_minphase_from_hd(hdt, AWA_WCEP_N_Q13, AWA_CMEAN_N_Q10, AWA_CBN15_LEN, 128, 0, hr_n, hi_n);
                }
            } else {
                static int16_t zh[32], zn[16];
                int fid = g_ids[g_ix[t]];
                const int16_t *ck = (M->coart_prior == 2) ? AWA_COART_K[1 + awa_spring_cls(fid)] : AWA_COART_K[0];
                int fids[5];
                if (M->coart_prior) {
                    int o;
                    for (o = -2; o <= 2; o++) {
                        int s = t + o; if (s < 0) s = 0; else if (s >= T) s = T - 1;
                        fids[o + 2] = g_ids[g_ix[s]];
                    }
                }
                for (k = 0; k < M->ch; k++) {
                    int32_t s = 0, pr = 0;
                    for (d = 0; d < D; d++) s += (int32_t)hdt[d] * (int32_t)M->out_v_q12[d * M->ch + k];
                    if (M->coart_prior) {
                        int o;
                        for (o = 0; o < 5; o++) pr += (int32_t)ck[o] * (int32_t)M->prior_h_q10[fids[o] * M->ch + k];
                        pr >>= 8;
                    } else {
                        pr = M->prior_h_q10[fid * M->ch + k];
                    }
                    zh[k] = sat16((s >> 12) + M->mcep_mean_q10[k] + pr);
                }
                harm_active = (zh[0] > -11776);
                if (harm_active) {
                    compute_minphase_from_z(zh, M->cbh15_q13, M->ch, AWA_CBH15_LEN, 256,
                                            M->gphase_q12, M->n_phase, hr_h, hi_h);
                }
                for (k = 0; k < M->cn; k++) {
                    int32_t s = 0, pr = 0;
                    for (d = 0; d < D; d++) s += (int32_t)hdt[d] * (int32_t)M->out_n_q12[d * M->cn + k];
                    if (M->coart_prior) {
                        int o;
                        for (o = 0; o < 5; o++) pr += (int32_t)ck[o] * (int32_t)M->prior_n_q10[fids[o] * M->cn + k];
                        pr >>= 8;
                    } else {
                        pr = M->prior_n_q10[fid * M->cn + k];
                    }
                    zn[k] = sat16((s >> 12) + M->mcep_mean_q10[M->ch + k] + pr);
                }
                noise_active = (zn[0] > -11264);
                if (noise_active) {
                    compute_minphase_from_z(zn, M->cbn15_q13, M->cn, AWA_CBN15_LEN, 128,
                                            NULL, 0, hr_n, hi_n);
                }
            }
        }

        /* 1. Generate 128 samples of Dirichlet pulse excitation @ 15.625 kHz */
        memmove(pulse_ring, pulse_ring + 128, 128 * sizeof(int16_t));
        for (j = 0; j < 128; j++) {
            ph_q16 = (ph_q16 + step_q16) & 0xFFFFu;
            uint16_t idx = (uint16_t)(ph_q16 >> 8);
            uint16_t frac = (uint16_t)(ph_q16 & 255);
            int32_t a = ptbl[idx], b = ptbl[(idx + 1) & 255];
            pulse_ring[128 + j] = (int16_t)(a + (((b - a) * (int32_t)frac) >> 8));
        }

        /* 2. Harmonic 256-pt Real-FFT OLA (128-pt complex FFT, 50% sine window) */
        for (i = 0; i < 128; i++) out_buf[i] = ola_h[i];
        if (harm_active) {
            for (i = 0; i < 256; i++) {
                win_buf[i] = mul_q15_68k(pulse_ring[i], g_sinw256[i]);
            }
            /* rfft256: 3 shifts in 128-pt FFT (0x0007) + 1 in unpack = >>4 (/16) */
            rfft_i16(win_buf, 256, sp_r, sp_i, 0x0007u);
            for (k = 0; k <= 128; k++) {
                int16_t yr = sat16(((int32_t)sp_r[k] * (int32_t)hr_h[k] - (int32_t)sp_i[k] * (int32_t)hi_h[k]) >> 12);
                int16_t yi = (k == 0 || k == 128) ? 0 : sat16(((int32_t)sp_r[k] * (int32_t)hi_h[k] + (int32_t)sp_i[k] * (int32_t)hr_h[k]) >> 12);
                sp_r[k] = yr; sp_i[k] = yi;
            }
            /* irfft256: 3 shifts in 128-pt IFFT (0x0070) + 1 in pack = >>4 (/16), net /256 */
            irfft_i16(sp_r, sp_i, 256, win_buf, 0x0070u);
            for (i = 0; i < 128; i++) {
                out_buf[i] += mul_q15_68k(win_buf[i], g_sinw256[i]);
                ola_h[i] = mul_q15_68k(win_buf[128 + i], g_sinw256[128 + i]);
            }
        } else {
            memset(ola_h, 0, sizeof(ola_h));
        }

        /* 3. Noise 128-pt Real-FFT OLA (two 64-sample halves, 64-pt complex FFT) */
        int sub;
        for (sub = 0; sub < 2; sub++) {
            memmove(noise_ring, noise_ring + 64, 64 * sizeof(int16_t));
            for (j = 0; j < 64; j++) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                noise_ring[64 + j] = LUT_GAUSS512[rng & 511];
            }
            int base = sub * 64;
            for (i = 0; i < 64; i++) out_buf[base + i] += ola_n[i];
            if (noise_active) {
                for (i = 0; i < 128; i++) {
                    win_buf[i] = mul_q15_68k(noise_ring[i], g_sinw128[i]);
                }
                /* rfft128: 3 shifts in 64-pt FFT (0x0007) + 1 in unpack = >>4 (/16) */
                rfft_i16(win_buf, 128, sp_r, sp_i, 0x0007u);
                for (k = 0; k <= 64; k++) {
                    int16_t yr = sat16(((int32_t)sp_r[k] * (int32_t)hr_n[k] - (int32_t)sp_i[k] * (int32_t)hi_n[k]) >> 12);
                    int16_t yi = (k == 0 || k == 64) ? 0 : sat16(((int32_t)sp_r[k] * (int32_t)hi_n[k] + (int32_t)sp_i[k] * (int32_t)hr_n[k]) >> 12);
                    sp_r[k] = yr; sp_i[k] = yi;
                }
                /* irfft128: 2 shifts in 64-pt IFFT (0x0030) + 1 in pack = >>3 (/8), net /128 */
                irfft_i16(sp_r, sp_i, 128, win_buf, 0x0030u);
                for (i = 0; i < 64; i++) {
                    out_buf[base + i] += mul_q15_68k(win_buf[i], g_sinw128[i]);
                    ola_n[i] = mul_q15_68k(win_buf[64 + i], g_sinw128[64 + i]);
                }
            } else {
                memset(ola_n, 0, sizeof(ola_n));
            }
        }

        /* 4. Direct ADPCM output at 15.625 kHz (or linear decimate for -10k) */
        int cnt = (pos + 128 <= total_samp) ? 128 : (int)(total_samp - pos);
        if (out_sr == 15625) {
            for (i = 0; i < cnt; i++) adpcm_push_sample(&g_adpcm, sat16(out_buf[i] << 2));
        } else {
            while (rs_pos < ((uint32_t)cnt << 16)) {
                int idx = (int)(rs_pos >> 16);
                int32_t frac = (int32_t)((rs_pos & 0xFFFFu) >> 8);
                int16_t s0 = (idx == 0) ? prev_s : sat16(out_buf[idx - 1] << 2);
                int16_t s1 = sat16(out_buf[idx] << 2);
                adpcm_push_sample(&g_adpcm, (int16_t)(s0 + (((int32_t)(s1 - s0) * frac) >> 8)));
                rs_pos += rs_inc;
            }
            prev_s = sat16(out_buf[cnt - 1] << 2);
            rs_pos -= ((uint32_t)cnt << 16);
        }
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

static void print_help(void) {
    printf("awa-tts for X68000 v1.5.0 (2KB / 754B / 500B / 252B + Zero-FFT-ASM & DIC.DAT)\n");
    printf("Usage: awa68k.x [options] [text]\n");
    printf("Options:\n");
    printf("  -2kb      Use 2 KB K2FN model (default, highest quality)\n");
    printf("  -754b     Use 754 B A5V2 model (ultra-fast decoder, ~3x lighter!)\n");
    printf("  -500b     Use 500 B A5HF model (Hopfield FFN, < 1 FDD sector!)\n");
    printf("  -252b     Use 252 B A26 model (Physics-First CABAC, smallest & fastest!)\n");
    printf("  -hq       Use HQ 15.625 kHz Real-FFT vocoder (default)\n");
    printf("  -fast     Use Zero-FFT wavetable + Biquad vocoder (5-6x faster voc!)\n");
    printf("  -awa      Use awa-g2p (+ optional DIC.DAT, 0.05s, default)\n");
    printf("  -yomi     Use mame-yomi G2P (5,330 kanji, requires YOMI.DAT)\n");
    printf("  -dicfile <path>  Specify external dictionary file (default: DIC.DAT)\n");
    printf("  -15k      Output 15.625 kHz ADPCM (default)\n");
    printf("  -10k      Output 10.417 kHz ADPCM (smaller buffer)\n");
    printf("  -o <path> Save raw OKI ADPCM output to file\n");
    printf("  -silent   Skip ADPCM playback (-silence, -noplay alias)\n");
    printf("  -help     Show this help message\n");
    printf("Examples:\n");
    printf("  awa68k.x\n");
    printf("  awa68k.x -500b -fast <SJIS text>\n");
    printf("  awa68k.x -754b -fast <SJIS text>\n");
    printf("  awa68k.x -yomi -754b -fast <SJIS text>\n");
}

int main(int argc, char **argv) {
    const char *text = (const char *)DEFAULT_SJIS;
    int sr = 15625;
    int adpcm_mode = 0x0403;
    int use_yomi = 0;
    int use_fast = 0;
    int model_sel = 0; /* 0: 2KB, 1: 754B, 2: 500B, 3: 252B */
    const char *dic_path = "DIC.DAT";
    const char *out_path = NULL;
    int silent_mode = 0;

    int i;
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-help") == 0 || strcmp(argv[i], "-h") == 0 ||
            strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-?") == 0) {
            print_help();
            return 0;
        } else if (strcmp(argv[i], "-10k") == 0) {
            sr = 10417;
            adpcm_mode = 0x0303;
        } else if (strcmp(argv[i], "-15k") == 0) {
            sr = 15625;
            adpcm_mode = 0x0403;
        } else if (strcmp(argv[i], "-yomi") == 0 || strcmp(argv[i], "-mame") == 0) {
            use_yomi = 1;
        } else if (strcmp(argv[i], "-awa") == 0) {
            use_yomi = 0;
        } else if ((strcmp(argv[i], "-dicfile") == 0 || strcmp(argv[i], "-df") == 0) && i + 1 < argc) {
            dic_path = argv[++i];
            use_yomi = 0;
        } else if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "-out") == 0) && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "-silent") == 0 || strcmp(argv[i], "-silence") == 0 || strcmp(argv[i], "-noplay") == 0) {
            silent_mode = 1;
        } else if (strcmp(argv[i], "-fast") == 0 || strcmp(argv[i], "-zerofft") == 0) {
            use_fast = 1;
        } else if (strcmp(argv[i], "-hq") == 0) {
            use_fast = 0;
        } else if (strcmp(argv[i], "-252b") == 0 || strcmp(argv[i], "-a26") == 0) {
            model_sel = 3;
        } else if (strcmp(argv[i], "-500b") == 0 || strcmp(argv[i], "-hf") == 0) {
            model_sel = 2;
        } else if (strcmp(argv[i], "-754b") == 0 || strcmp(argv[i], "-mini") == 0) {
            model_sel = 1;
        } else if (strcmp(argv[i], "-2kb") == 0) {
            model_sel = 0;
        } else {
            text = argv[i];
        }
    }

    if (!use_yomi) dic_load(dic_path);
    printf("awa-tts for X68000 v1.5.1 (%s + %s + %s, %d Hz ADPCM)\n",
           awa_model_name(model_sel),
           use_yomi ? "mame-yomi" : (g_dic.loaded ? "awa-g2p+DIC" : "awa-g2p"),
           use_fast ? "Zero-FFT" : "HQ-FFT", sr);
#ifdef __m68k__
    struct iocs_time t0 = _iocs_ontime();
    synthesize_awa_x68k(text, sr, use_yomi, use_fast, model_sel);
    struct iocs_time t1 = _iocs_ontime();
    int elapsed_cs = t1.sec - t0.sec;
    if (elapsed_cs < 0) elapsed_cs += 8640000;
    printf("Synthesis time: %d.%02d sec (g2p: %d.%02ds, dec: %d.%02ds, voc: %d.%02ds)\n",
           elapsed_cs / 100, elapsed_cs % 100,
           g_g2p_cs / 100, g_g2p_cs % 100,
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
    (void)silent_mode;
    synthesize_awa_x68k(text, sr, use_yomi, use_fast, model_sel);
    const char *save_p = out_path ? out_path : "out_awa_x68k.pcm";
    FILE *fp = fopen(save_p, "wb");
    if (fp) {
        fwrite(g_adpcm.buf, 1, g_adpcm.out_bytes, fp);
        fclose(fp);
    }
#endif
    return 0;
}
