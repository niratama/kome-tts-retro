/*
 * kana_to_phonemes.h - Fast Shift-JIS G2P (awa-g2p + optional DIC.DAT) -> 56-phoneme IDs & pitch
 * Shared frontend for kome68k.x (-dic / -awa option).
 */
#ifndef KANA_TO_PHONEMES_H
#define KANA_TO_PHONEMES_H

#include <stdint.h>
#include <string.h>
#include "../awa/src/awa_g2p_sjis.h"
#include "dic_g2p_sjis.h"

enum {
    KP_PAD=0, KP_BOS=1, KP_EOS=2, KP_SP=3, KP_UNK=4, KP_PAU=5, KP_Q=6, KP_EX=7,
    KP_A=8, KP_I=9, KP_U=10, KP_E=11, KP_O=12,
    KP_UA=13, KP_UI=14, KP_UU=15, KP_UE=16, KP_UO=17,
    KP_K=18, KP_G=19, KP_S=20, KP_Z=21, KP_T=22, KP_D=23, KP_N0=24, KP_H=25, KP_B=26, KP_P=27,
    KP_M=28, KP_Y=29, KP_R=30, KP_W=31, KP_F=32, KP_J=33, KP_V=34, KP_N=35, KP_CL=36,
    KP_SH=37, KP_CH=38, KP_TS=39, KP_KY=40, KP_GY=41, KP_HY=42, KP_BY=43, KP_PY=44,
    KP_MY=45, KP_NY=46, KP_RY=47, KP_FY=48, KP_TY=49, KP_DY=50, KP_KW=51, KP_GW=52
};

typedef struct { int8_t p[2]; int8_t n; } KpMora;

static int kp_is_vowel(int id) { return id >= KP_A && id <= KP_O; }
static int kp_is_break(int id) { return id == KP_BOS || id == KP_EOS || id == KP_SP || id == KP_PAU || id == KP_Q || id == KP_EX; }
static int kp_is_vless_c(int id) {
    return id==KP_K||id==KP_S||id==KP_T||id==KP_H||id==KP_P||id==KP_F||
           id==KP_SH||id==KP_CH||id==KP_TS||id==KP_KY||id==KP_HY||id==KP_PY||id==KP_FY||id==KP_TY||id==KP_KW;
}
static int kp_is_fric(int id) { return id==KP_S||id==KP_SH||id==KP_H||id==KP_F||id==KP_HY||id==KP_FY; }
static int kp_is_mora_end(int id) { return (id >= KP_A && id <= KP_UO) || id == KP_N || id == KP_CL; }
static int kp_is_small(uint32_t c) {
    return c==0x30A1||c==0x30A3||c==0x30A5||c==0x30A7||c==0x30A9||c==0x30E3||c==0x30E5||c==0x30E7||c==0x30EE;
}

static int kp_kana_one(uint32_t c, KpMora *m) {
    static const int8_t C1[90] = {
        KP_A,KP_A,KP_I,KP_I,KP_U,KP_U,KP_E,KP_E,KP_O,KP_O,
        KP_K,KP_G,KP_K,KP_G,KP_K,KP_G,KP_K,KP_G,KP_K,KP_G,
        KP_S,KP_Z,KP_SH,KP_J,KP_S,KP_Z,KP_S,KP_Z,KP_S,KP_Z,
        KP_T,KP_D,KP_CH,KP_J,KP_CL,KP_TS,KP_Z,KP_T,KP_D,KP_T,KP_D,
        KP_N0,KP_N0,KP_N0,KP_N0,KP_N0,
        KP_H,KP_B,KP_P,KP_H,KP_B,KP_P,KP_F,KP_B,KP_P,KP_H,KP_B,KP_P,KP_H,KP_B,KP_P,
        KP_M,KP_M,KP_M,KP_M,KP_M,
        KP_Y,KP_Y,KP_Y,KP_Y,KP_Y,KP_Y,
        KP_R,KP_R,KP_R,KP_R,KP_R,
        KP_W,KP_W,KP_I,KP_E,KP_O,KP_N,KP_V,
        KP_K,KP_K,KP_V,KP_V,KP_V,KP_V
    };
    static const int8_t C2[90] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        KP_A,KP_A,KP_I,KP_I,KP_U,KP_U,KP_E,KP_E,KP_O,KP_O,
        KP_A,KP_A,KP_I,KP_I,KP_U,KP_U,KP_E,KP_E,KP_O,KP_O,
        KP_A,KP_A,KP_I,KP_I,-1,KP_U,KP_U,KP_E,KP_E,KP_O,KP_O,
        KP_A,KP_I,KP_U,KP_E,KP_O,
        KP_A,KP_A,KP_A,KP_I,KP_I,KP_I,KP_U,KP_U,KP_U,KP_E,KP_E,KP_E,KP_O,KP_O,KP_O,
        KP_A,KP_I,KP_U,KP_E,KP_O,
        KP_A,KP_A,KP_U,KP_U,KP_O,KP_O,
        KP_A,KP_I,KP_U,KP_E,KP_O,
        KP_A,KP_A,-1,-1,-1,-1,KP_U,
        KP_A,KP_E,KP_A,KP_I,KP_E,KP_O
    };
    if (c < 0x30A1 || c > 0x30FA) return 0;
    int idx = (int)(c - 0x30A1);
    m->p[0] = C1[idx];
    if (C2[idx] >= 0) { m->p[1] = C2[idx]; m->n = 2; } else { m->n = 1; }
    return 1;
}

static int kp_kana_two(uint32_t h, uint32_t s, KpMora *m) {
    int sv = -1;
    if (s == 0x30E3) sv = KP_A; else if (s == 0x30E5) sv = KP_U;
    else if (s == 0x30E7) sv = KP_O; else if (s == 0x30A7) sv = KP_E;
    if (sv >= 0) {
        int th = -1;
        switch (h) {
            case 0x30AD: th = KP_KY; break; case 0x30AE: th = KP_GY; break;
            case 0x30B7: th = KP_SH; break; case 0x30B8: th = KP_J;  break;
            case 0x30C1: th = KP_CH; break; case 0x30C2: th = KP_J;  break;
            case 0x30CB: th = KP_NY; break; case 0x30D2: th = KP_HY; break;
            case 0x30D3: th = KP_BY; break; case 0x30D4: th = KP_PY; break;
            case 0x30DF: th = KP_MY; break; case 0x30EA: th = KP_RY; break;
        }
        if (th >= 0) { m->p[0] = (int8_t)th; m->p[1] = (int8_t)sv; m->n = 2; return 1; }
    }
    int v5 = -1;
    if (s == 0x30A1) v5 = KP_A; else if (s == 0x30A3) v5 = KP_I; else if (s == 0x30A5) v5 = KP_U;
    else if (s == 0x30A7) v5 = KP_E; else if (s == 0x30A9) v5 = KP_O;
    if (h == 0x30D5) {
        if (v5 >= 0 && v5 != KP_U) { m->p[0] = KP_F; m->p[1] = (int8_t)v5; m->n = 2; return 1; }
        if (s == 0x30E3 || s == 0x30E5 || s == 0x30E7) { m->p[0] = KP_FY; m->p[1] = (int8_t)(s==0x30E3?KP_A:(s==0x30E5?KP_U:KP_O)); m->n = 2; return 1; }
    } else if (h == 0x30C6 || h == 0x30C7) {
        int c0 = (h == 0x30C6) ? KP_T : KP_D, cy = (h == 0x30C6) ? KP_TY : KP_DY;
        if (s == 0x30A3) { m->p[0] = (int8_t)c0; m->p[1] = KP_I; m->n = 2; return 1; }
        if (s == 0x30E3 || s == 0x30E5 || s == 0x30E7) { m->p[0] = (int8_t)cy; m->p[1] = (int8_t)(s==0x30E3?KP_A:(s==0x30E5?KP_U:KP_O)); m->n = 2; return 1; }
    } else if (h == 0x30C8 && s == 0x30A5) { m->p[0] = KP_T; m->p[1] = KP_U; m->n = 2; return 1; }
    else if (h == 0x30C9 && s == 0x30A5) { m->p[0] = KP_D; m->p[1] = KP_U; m->n = 2; return 1; }
    else if (h == 0x30A6 && (s == 0x30A3 || s == 0x30A7 || s == 0x30A9)) { m->p[0] = KP_W; m->p[1] = (int8_t)v5; m->n = 2; return 1; }
    else if (h == 0x30F4 && v5 >= 0 && v5 != KP_U) { m->p[0] = KP_V; m->p[1] = (int8_t)v5; m->n = 2; return 1; }
    else if (h == 0x30C4 && v5 >= 0 && v5 != KP_U) { m->p[0] = KP_TS; m->p[1] = (int8_t)v5; m->n = 2; return 1; }
    else if (h == 0x30B9 && s == 0x30A3) { m->p[0] = KP_S; m->p[1] = KP_I; m->n = 2; return 1; }
    else if (h == 0x30BA && s == 0x30A3) { m->p[0] = KP_Z; m->p[1] = KP_I; m->n = 2; return 1; }
    else if (h == 0x30A4 && s == 0x30A7) { m->p[0] = KP_Y; m->p[1] = KP_E; m->n = 2; return 1; }
    else if ((h == 0x30AF || h == 0x30B0) && (v5 >= 0 || s == 0x30EE)) {
        m->p[0] = (h == 0x30AF) ? KP_KW : KP_GW;
        m->p[1] = (int8_t)(s == 0x30EE ? KP_A : v5);
        m->n = 2; return 1;
    }
    return 0;
}

static int kp_moras_of(const uint32_t *s, int len, KpMora *out, int max_out) {
    int i = 0, n = 0;
    while (i < len && n < max_out) {
        KpMora m;
        if (i + 1 < len && kp_is_small(s[i + 1]) && kp_kana_two(s[i], s[i + 1], &m)) {
            out[n++] = m; i += 2; continue;
        }
        if (s[i] == 0x30FC) {
            if (n > 0 && out[n - 1].n == 1 && out[n - 1].p[0] == KP_N) {
                m.p[0] = KP_N; m.n = 1; out[n++] = m;
            } else {
                int last_v = -1, k, j;
                for (k = n - 1; k >= 0 && last_v < 0; k--)
                    for (j = out[k].n - 1; j >= 0; j--)
                        if (kp_is_vowel(out[k].p[j])) { last_v = out[k].p[j]; break; }
                if (last_v >= 0) { m.p[0] = (int8_t)last_v; m.n = 1; out[n++] = m; }
            }
        } else if (kp_kana_one(s[i], &m)) {
            out[n++] = m;
        }
        i++;
    }
    return n;
}

static int dic_sjis_to_phonemes(const char *input, int *ids, int *pit, int max_toks) {
    static char dic_sjis[1024];
    static uint32_t raw[256], ph_buf[256];
    static int ph_off[64], ph_len[64], ph_sep[64];
    static KpMora moras[200];
    static uint8_t high[200], brk[200], falls_end[200];

    int raw_n;
    if (g_dic.loaded) {
        int rep = dic_preprocess_sjis(input, dic_sjis, (int)sizeof(dic_sjis));
        raw_n = awa_g2p_convert_cp_ex(dic_sjis, raw, 256, rep > 0);
    } else {
        raw_n = awa_g2p_convert_cp_ex(input, raw, 256, 0);
    }

    int fin = 0, i;
    for (i = raw_n - 1; i >= 0; i--) {
        uint32_t c = raw[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x3000) continue;
        if (c == '?' || c == 0xFF1F) { fin = KP_Q; break; }
        if (c == '!' || c == 0xFF01) { fin = KP_EX; break; }
        if (c == 0x3002 || c == '.') { fin = KP_PAU; break; }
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
            if (buf_pos < 256) ph_buf[buf_pos++] = c;
        }
    }
    if (buf_pos > cur_start && n_ph < 64) {
        ph_off[n_ph] = cur_start; ph_len[n_ph] = buf_pos - cur_start; ph_sep[n_ph] = 0; n_ph++;
    }

    int n_mora = 0, pi;
    for (pi = 0; pi < n_ph; pi++) {
        const uint32_t *ps = ph_buf + ph_off[pi];
        int plen = ph_len[pi];
        uint32_t plain[256], pre[256];
        int pn = 0, pren = 0, at = -1;
        for (i = 0; i < plen; i++) {
            if (ps[i] == '\'') { if (at < 0) at = i; }
            else { plain[pn++] = ps[i]; if (at < 0) pre[pren++] = ps[i]; }
        }
        if (pn == 0) continue;
        KpMora pm[200];
        int n = kp_moras_of(plain, pn, pm, 200);
        if (n == 0) continue;
        int nucleus = n;
        if (at > 0) {
            KpMora pre_m[200];
            nucleus = kp_moras_of(pre, pren, pre_m, 200);
        }
        if (nucleus >= n) nucleus = 0;
        int j;
        for (j = 0; j < n && n_mora < 200; j++) {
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
    ids[L] = KP_BOS; pit[L++] = 0;
    for (j = 0; j < n_mora && L < max_toks - 4; j++) {
        int last_of_phrase = (brk[j] != 0) || (j + 1 == n_mora);
        int val = !high[j] ? 1 : ((!last_of_phrase && !high[j + 1]) ? 3 : 2);
        if (falls_end[j]) val = 3;
        for (k = 0; k < moras[j].n; k++) { ids[L] = moras[j].p[k]; pit[L++] = val; }
        if (brk[j] == 1) { ids[L] = KP_SP; pit[L++] = 0; }
        else if (brk[j] == 2) { ids[L] = KP_PAU; pit[L++] = 0; }
    }
    if (fin) { ids[L] = fin; pit[L++] = 0; }
    ids[L] = KP_EOS; pit[L++] = 0;

    typedef struct { int onset0, onset_last, end_idx, p, after; } KpDM;
    static KpDM dm[200];
    static uint8_t done[200];
    int n_dm = 0, o0 = -1, ol = -1;
    for (i = 0; i < L; i++) {
        int s = ids[i];
        if (s == KP_SP || s == KP_PAU || s == KP_Q || s == KP_EX || s == KP_EOS) {
            if (n_dm > 0 && (dm[n_dm - 1].after == 0 || dm[n_dm - 1].after == KP_SP)) dm[n_dm - 1].after = s;
        } else if (kp_is_mora_end(s)) {
            dm[n_dm].onset0 = o0; dm[n_dm].onset_last = ol;
            dm[n_dm].end_idx = i; dm[n_dm].p = pit[i]; dm[n_dm].after = 0;
            n_dm++; o0 = ol = -1;
        } else if (!kp_is_break(s) && s != KP_PAD && s != KP_UNK) {
            if (o0 < 0) o0 = s;
            ol = s;
        }
    }
    memset(done, 0, (size_t)n_dm);
    for (k = 0; k < n_dm; ) {
        int v = ids[dm[k].end_idx];
        int cand_k = (v == KP_I || v == KP_U) && dm[k].onset_last >= 0 && kp_is_vless_c(dm[k].onset_last);
        int is_last_k = (dm[k].after == KP_PAU || dm[k].after == KP_Q || dm[k].after == KP_EX || dm[k].after == KP_EOS);
        int can_k = (k + 1 < n_dm && !is_last_k)
            ? (dm[k].p != 3 && ids[dm[k + 1].end_idx] != KP_CL && dm[k + 1].onset0 >= 0 && kp_is_vless_c(dm[k + 1].onset0))
            : (dm[k].onset_last == KP_S && v == KP_U);
        if (!cand_k || (k > 0 && done[k - 1]) || !can_k) { k++; continue; }
        if (k + 1 < n_dm && !is_last_k && dm[k + 1].onset0 >= 0 && kp_is_fric(dm[k + 1].onset0)) {
            int v1 = ids[dm[k + 1].end_idx];
            int cand_1 = (v1 == KP_I || v1 == KP_U) && dm[k + 1].onset_last >= 0 && kp_is_vless_c(dm[k + 1].onset_last);
            int is_last_1 = (dm[k + 1].after == KP_PAU || dm[k + 1].after == KP_Q || dm[k + 1].after == KP_EX || dm[k + 1].after == KP_EOS);
            int can_1 = (k + 2 < n_dm && !is_last_1)
                ? (dm[k + 1].p != 3 && ids[dm[k + 2].end_idx] != KP_CL && dm[k + 2].onset0 >= 0 && kp_is_vless_c(dm[k + 2].onset0))
                : (dm[k + 1].onset_last == KP_S && v1 == KP_U);
            if (cand_1 && can_1) { done[k + 1] = 1; k += 2; continue; }
        }
        done[k] = 1; k++;
    }
    for (k = 0; k < n_dm; k++) {
        if (done[k]) {
            int idx = dm[k].end_idx;
            if (ids[idx] == KP_I) ids[idx] = KP_UI;
            else if (ids[idx] == KP_U) ids[idx] = KP_UU;
        }
    }
    return L;
}

#endif /* KANA_TO_PHONEMES_H */
