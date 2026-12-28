/*
 * yomi_sjis.h - Shift-JIS (CP932) native fixed-point Japanese G2P + Accent engine
 * Port of mame-yomi (shunmoridev/mame-tts, Apache-2.0) for X68000 / retro CPUs.
 *
 * Input:  Shift-JIS Japanese text (kanji + kana + punctuation)
 * Output: kome-min.tts phoneme IDs (0..52) and pitch contour (0..3), with devoicing!
 * Zero <math.h>, zero float/double, zero malloc, zero Unicode table!
 */
#ifndef YOMI_SJIS_H
#define YOMI_SJIS_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "yomi_layout.h"

/* External YOMI.DAT buffer in .bss (0 bytes in .x executable on disk!) */
static uint8_t g_yomi_blob[YOMI_DAT_SIZE];
static int g_yomi_loaded = 0;

#define YOMI_CHARS     ((const YomiChar *)(g_yomi_blob + OFF_YOMI_CHARS))
#define YOMI_READ_OFFS ((const uint16_t *)(g_yomi_blob + OFF_YOMI_READ_OFFS))
#define YOMI_MEM       ((const uint16_t *)(g_yomi_blob + OFF_YOMI_MEM))
#define YOMI_EMB_S     ((const int16_t  *)(g_yomi_blob + OFF_YOMI_EMB_S))
#define YOMI_PE_S      ((const int16_t  *)(g_yomi_blob + OFF_YOMI_PE_S))
#define YOMI_UP_S      ((const int16_t  *)(g_yomi_blob + OFF_YOMI_UP_S))
#define YOMI_OUT_S     ((const int16_t  *)(g_yomi_blob + OFF_YOMI_OUT_S))
#define YOMI_ACC_S     ((const int16_t  *)(g_yomi_blob + OFF_YOMI_ACC_S))
#define YOMI_W1_0_S    ((const int16_t  *)(g_yomi_blob + OFF_YOMI_W1_0_S))
#define YOMI_W2_0_S    ((const int16_t  *)(g_yomi_blob + OFF_YOMI_W2_0_S))
#define YOMI_W1_1_S    ((const int16_t  *)(g_yomi_blob + OFF_YOMI_W1_1_S))
#define YOMI_W2_1_S    ((const int16_t  *)(g_yomi_blob + OFF_YOMI_W2_1_S))
#define YOMI_DW0       ((const int16_t  *)(g_yomi_blob + OFF_YOMI_DW0))
#define YOMI_DW1       ((const int16_t  *)(g_yomi_blob + OFF_YOMI_DW1))
#define YOMI_G         ((const int16_t  *)(g_yomi_blob + OFF_YOMI_G))
#define YOMI_B         ((const int16_t  *)(g_yomi_blob + OFF_YOMI_B))
#define YOMI_KANA_POOL ((const uint8_t  *)(g_yomi_blob + OFF_YOMI_KANA_POOL))
#define YOMI_BIAS_Q2   ((const int8_t   *)(g_yomi_blob + OFF_YOMI_BIAS_Q2))
#define YOMI_EMB_Q     ((const uint8_t  *)(g_yomi_blob + OFF_YOMI_EMB_Q))
#define YOMI_PE_Q      ((const uint8_t  *)(g_yomi_blob + OFF_YOMI_PE_Q))
#define YOMI_UP_Q      ((const uint8_t  *)(g_yomi_blob + OFF_YOMI_UP_Q))
#define YOMI_OUT_Q     ((const uint8_t  *)(g_yomi_blob + OFF_YOMI_OUT_Q))
#define YOMI_ACC_Q     ((const uint8_t  *)(g_yomi_blob + OFF_YOMI_ACC_Q))
#define YOMI_W1_0_Q    ((const uint8_t  *)(g_yomi_blob + OFF_YOMI_W1_0_Q))
#define YOMI_W2_0_Q    ((const uint8_t  *)(g_yomi_blob + OFF_YOMI_W2_0_Q))
#define YOMI_W1_1_Q    ((const uint8_t  *)(g_yomi_blob + OFF_YOMI_W1_1_Q))
#define YOMI_W2_1_Q    ((const uint8_t  *)(g_yomi_blob + OFF_YOMI_W2_1_Q))

static int yomi_ensure_loaded(void) {
    if (g_yomi_loaded) return 1;
    static const char *PATHS[] = { "YOMI.DAT", "yomi.dat", "bin/YOMI.DAT" };
    FILE *fp = NULL;
    for (int i = 0; i < 3 && !fp; i++) fp = fopen(PATHS[i], "rb");
    if (!fp) {
        printf("\nError: YOMI.DAT not found! Place YOMI.DAT in the current directory.\n");
        return 0;
    }
    size_t nr = fread(g_yomi_blob, 1, YOMI_DAT_SIZE, fp);
    fclose(fp);
    if (nr != YOMI_DAT_SIZE || memcmp(g_yomi_blob, "YOMI", 4) != 0) {
        printf("\nError: Invalid YOMI.DAT (expected %d bytes).\n", YOMI_DAT_SIZE);
        return 0;
    }
#ifndef __m68k__
    /* Host is little-endian: byte-swap big-endian 16-bit fields once on load */
    {
        uint8_t *p = g_yomi_blob + OFF_YOMI_CHARS;
        for (int i = 0; i < YOMI_NCHARS; i++, p += 10) {
            for (int f = 0; f < 8; f += 2) {
                uint8_t t = p[f]; p[f] = p[f + 1]; p[f + 1] = t;
            }
        }
        for (int off = YOMI_U16_START; off < YOMI_U16_END; off += 2) {
            uint8_t t = g_yomi_blob[off];
            g_yomi_blob[off] = g_yomi_blob[off + 1];
            g_yomi_blob[off + 1] = t;
        }
    }
#endif
    g_yomi_loaded = 1;
    return 1;
}

#define YOMI_MAX_CHARS 64

/* KANA ID mapping from mame-yomi:
 * 1=ァ,2=ア,3=ィ,4=イ,5=ゥ,6=ウ,7=ェ,8=エ,9=ォ,10=オ,
 * 11=カ,12=ガ,13=キ,14=ギ,15=ク,16=グ,17=ケ,18=ゲ,19=コ,20=ゴ,
 * 21=サ,22=ザ,23=シ,24=ジ,25=ス,26=ズ,27=セ,28=ゼ,29=ソ,30=ゾ,
 * 31=タ,32=ダ,33=チ,34=ヂ,35=ッ,36=ツ,37=ヅ,38=テ,39=デ,40=ト,41=ド,
 * 42=ナ,43=ニ,44=ヌ,45=ネ,46=ノ,
 * 47=ハ,48=バ,49=パ,50=ヒ,51=ビ,52=ピ,53=フ,54=ブ,55=プ,56=ヘ,57=ベ,58=ペ,59=ホ,60=ボ,61=ポ,
 * 62=マ,63=ミ,64=ム,65=メ,66=モ,
 * 67=ャ,68=ヤ,69=ュ,70=ユ,71=ョ,72=ヨ,
 * 73=ラ,74=リ,75=ル,76=レ,77=ロ,
 * 78=ヮ,79=ワ,80=ヰ,81=ヱ,82=ヲ,83=ン,84=ヴ,85=ヵ,86=ヶ, ..., 91=ー
 */
#define KANA_PROLONG 91

/* kome-min.tts symbol IDs (layout ja-l1-1) */
enum {
    SYM_PAD=0, SYM_BOS=1, SYM_EOS=2, SYM_SP=3, SYM_UNK=4, SYM_PAU=5, SYM_Q=6, SYM_E=7,
    SYM_A=8, SYM_I=9, SYM_U=10, SYM_E_V=11, SYM_O=12,
    SYM_VA=13, SYM_VI=14, SYM_VU=15, SYM_VE=16, SYM_VO=17,
    SYM_K=18, SYM_G=19, SYM_S=20, SYM_Z=21, SYM_T=22, SYM_D=23, SYM_N=24, SYM_H=25,
    SYM_B=26, SYM_P=27, SYM_M=28, SYM_Y=29, SYM_R=30, SYM_W=31,
    SYM_F=32, SYM_J=33, SYM_V=34, SYM_NN=35, SYM_CL=36, SYM_SH=37, SYM_CH=38, SYM_TS=39,
    SYM_KY=40, SYM_GY=41, SYM_HY=42, SYM_BY=43, SYM_PY=44, SYM_MY=45, SYM_NY=46, SYM_RY=47,
    SYM_FY=48, SYM_TY=49, SYM_DY=50, SYM_KW=51, SYM_GW=52
};

typedef struct {
    int32_t h[YOMI_MAX_CHARS + 2][YOMI_D];   /* Q8 int32: never clips! (42 KB) */
    int16_t r[YOMI_MAX_CHARS + 2][YOMI_D];   /* Q8 int16 (after RMSNorm, ~+-4) */
    int16_t z[YOMI_MAX_CHARS + 2][YOMI_DO];  /* Q8 int16 */
    int16_t ac[YOMI_MAX_CHARS + 2][9];       /* Q8 int16 */
} YomiWork;

static YomiWork g_yomi_work;

static inline int16_t y_sat16(int32_t x) {
    if (x > 32767) return 32767;
    if (x < -32768) return -32768;
    return (int16_t)x;
}

static inline int32_t y_muls16(int16_t a, int16_t b) {
    return (int32_t)a * (int32_t)b;
}

static const YomiChar *yomi_find_sjis(uint16_t sjis) {
    int lo = 0, hi = YOMI_NCHARS - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        uint16_t k = YOMI_CHARS[mid].sjis;
        if (k == sjis) return &YOMI_CHARS[mid];
        if (k < sjis) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

/* Convert SJIS hiragana/katakana/prolong to mame-yomi 1-byte kana ID (0 if not kana) */
static uint8_t sjis_to_kana_id(uint16_t sjis) {
    if (sjis == 0x815B) return KANA_PROLONG; /* ー */
    /* Hiragana: 0x829F (ぁ) .. 0x82F1 (ん) -> KANA 1..83 */
    if (sjis >= 0x829F && sjis <= 0x82F1) return (uint8_t)(sjis - 0x829F + 1);
    /* Katakana: 0x8340 (ァ) .. 0x8396 (ヶ), skipping 0x837F */
    if (sjis >= 0x8340 && sjis <= 0x8396 && sjis != 0x837F) {
        int off = (sjis < 0x837F) ? (sjis - 0x8340) : (sjis - 0x8340 - 1);
        return (uint8_t)(off + 1);
    }
    return 0;
}

static int sjis_is_punct(uint16_t sjis) {
    return (sjis == 0x8141 || sjis == 0x8142 || sjis == 0x8143 || sjis == 0x8144 ||
            sjis == 0x8148 || sjis == 0x8149 || sjis == 0x8140 ||
            sjis == ',' || sjis == '.' || sjis == '!' || sjis == '?' || sjis == ' ');
}

static int sjis_is_kanji(uint16_t sjis) {
    return (sjis >= 0x889F);
}

/* ---- Fixed-point 2-bit NN primitives (Q8 activations: 1.0 = 256, range +-128!) ---- */

/* RMSNorm from int32_t Q8 -> int16_t Q8 (zero clipping regardless of magnitude!) */
static void yomi_rms_norm_i32(const int32_t *r, int16_t *o, int d) {
    int32_t mx = 0;
    for (int j = 0; j < d; j++) {
        int32_t a = r[j] < 0 ? -r[j] : r[j];
        if (a > mx) mx = a;
    }
    int sh = 0;
    while ((mx >> sh) > 4096) sh++; /* keep v <= 4096 so 160 * v^2 < UINT32_MAX */
    uint32_t sum = 0;
    for (int j = 0; j < d; j++) {
        int16_t v = (int16_t)(r[j] >> sh);
        sum += (uint32_t)y_muls16(v, v);
    }
    /* (sum / d) is Q(16 - 2*sh); rms_sh is Q(8 - sh) */
    uint32_t n = (sum / (uint32_t)d) + 1;
    uint32_t res = 0, bit = 1UL << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0) {
        if (n >= res + bit) { n -= res + bit; res = (res >> 1) + bit; }
        else res >>= 1;
        bit >>= 2;
    }
    uint32_t rms_sh = res ? res : 1;
    /* We want (r[j] >> sh) * inv_q12 >> 12 == (r[j] / rms) * 256 (Q8)
     * Since r[j]>>sh is Q(8-sh) and rms_sh is Q(8-sh), ratio * 256 = (256 * 4096) / rms_sh -> Q12! */
    int32_t inv = (int32_t)(1048576UL / rms_sh);
    if (inv > 32767) inv = 32767;
    for (int j = 0; j < d; j++) {
        int16_t v = (int16_t)(r[j] >> sh);
        o[j] = y_sat16(y_muls16(v, (int16_t)inv) >> 12);
    }
}

/* Unpack one row of 2-bit embedding (row-wise half-scale Q12) -> Q8 */
static void yomi_unpack_2bit_row(
    const uint8_t *wq, const int16_t *ws_q12, int row, int d, int16_t *out
) {
    int base = row * d;
    int16_t s = ws_q12[row];
    for (int j = 0; j < d; j++) {
        int idx = base + j;
        uint8_t q = (wq[idx >> 2] >> ((idx & 3) << 1)) & 3;
        int16_t w2 = (int16_t)((q << 1) - 3); /* -3,-1,+1,+3 */
        out[j] = y_sat16(y_muls16(w2, s) >> 4); /* Q12 >> 4 = Q8 */
    }
}

/*
 * 2-bit matvec: (k) [int32 Q8] x (k, m) [2-bit packed, col half-scale Q12] -> (m) [int32 Q8]
 * Uses x_odd[4] = {-3x, -x, +x, +3x}: ZERO multiply in inner loop, ZERO clipping!
 */
#ifdef __m68k__
/*
 * MC68000 16-bit register-resident block-4 2-bit matvec kernel:
 * - Pre-compressed non-zero rows: (x1, x3, skip_bytes) computed ONCE per matvec
 * - 16-bit ADD.W / SUB.W / MOVE.W (matches 68000 16-bit bus, half the cycles of 32-bit!)
 * - MSB-first add.b %d0,%d0 (4 cyc vs lsr.b 6 cyc)
 * - ZERO MULS.W, ZERO memory traffic for acc[4] (resident in d4..d7)
 */
#define YOMI_2BIT_WSTEP(reg, l1, l2, l3, l4) \
    "add.b   %%d0,%%d0\n\t" \
    "bcs.s   " #l1 "f\n\t" \
    "add.b   %%d0,%%d0\n\t" \
    "bcs.s   " #l2 "f\n\t" \
    "sub.w   %%d2," reg "\n\t" \
    "bra.s   " #l3 "f\n" \
    #l2 ":\n\t" \
    "sub.w   %%d1," reg "\n\t" \
    "bra.s   " #l3 "f\n" \
    #l1 ":\n\t" \
    "add.b   %%d0,%%d0\n\t" \
    "bcs.s   " #l4 "f\n\t" \
    "add.w   %%d1," reg "\n\t" \
    "bra.s   " #l3 "f\n" \
    #l4 ":\n\t" \
    "add.w   %%d2," reg "\n" \
    #l3 ":\n\t"

typedef struct {
    int16_t x1;
    int16_t x3;
    int16_t skip;
} YomiNzRow;

static void yomi_matvec_2bit_blk4_16_68k(
    const YomiNzRow *nz, int nnz, const uint8_t *wp, int16_t *out4
) {
    register const YomiNzRow *a_nz __asm__("a0") = nz;
    register const uint8_t *a_wp __asm__("a1") = wp;
    register int16_t d_cnt __asm__("d3") = (int16_t)(nnz - 1);
    register int16_t d_a0 __asm__("d4") = 0;
    register int16_t d_a1 __asm__("d5") = 0;
    register int16_t d_a2 __asm__("d6") = 0;
    register int16_t d_a3 __asm__("d7") = 0;

    __asm__ __volatile__ (
        "9:\n\t"
        "move.w  (%%a0)+,%%d1\n\t"
        "move.w  (%%a0)+,%%d2\n\t"
        "adda.w  (%%a0)+,%%a1\n\t"
        "move.b  (%%a1),%%d0\n\t"
        YOMI_2BIT_WSTEP("%%d7", 1, 2, 3, 4)
        YOMI_2BIT_WSTEP("%%d6", 1, 2, 3, 4)
        YOMI_2BIT_WSTEP("%%d5", 1, 2, 3, 4)
        YOMI_2BIT_WSTEP("%%d4", 1, 2, 3, 4)
        "dbra    %%d3,9b\n\t"
        : "+a" (a_nz), "+a" (a_wp), "+d" (d_cnt),
          "+d" (d_a0), "+d" (d_a1), "+d" (d_a2), "+d" (d_a3)
        :
        : "d0", "d1", "d2", "cc"
    );
    out4[0] = d_a0;
    out4[1] = d_a1;
    out4[2] = d_a2;
    out4[3] = d_a3;
}
#endif

static void yomi_matvec_2bit_i32(
    const int32_t *ar, int k,
    const uint8_t *wq, const int16_t *ws_q12, int m,
    int32_t *yr, int relu
) {
#ifdef __m68k__
    if ((m & 3) == 0 && k > 0) {
        /* Auto-scale input so max(|ar[j]>>in_sh|) <= 32 -> 320*3*32 = 30720 < 32767 (zero int16 overflow!) */
        int32_t mx = 0;
        for (int j = 0; j < k; j++) {
            int32_t a = ar[j] < 0 ? -ar[j] : ar[j];
            if (a > mx) mx = a;
        }
        int32_t limit = (k <= 160) ? 64 : 32;
        int in_sh = 0;
        while ((mx >> in_sh) > limit) in_sh++;

        static YomiNzRow nz[YOMI_DX];
        int stride = m >> 2;
        int nnz = 0, prev_j = 0;
        for (int j = 0; j < k; j++) {
            int16_t x1 = (int16_t)(ar[j] >> in_sh);
            if (x1 == 0) continue;
            nz[nnz].x1 = x1;
            nz[nnz].x3 = (int16_t)((x1 << 1) + x1);
            nz[nnz].skip = (int16_t)((j - prev_j) * stride);
            prev_j = j;
            nnz++;
        }
        if (nnz == 0) {
            memset(yr, 0, (size_t)m * sizeof(int32_t));
            return;
        }
        int16_t acc16[YOMI_DX];
        for (int c = 0; c < m; c += 4) {
            yomi_matvec_2bit_blk4_16_68k(nz, nnz, wq + (c >> 2), acc16 + c);
        }
        int rsh = 12 - in_sh;
        for (int c = 0; c < m; c++) {
            int32_t v = y_muls16(acc16[c], ws_q12[c]);
            v = (rsh >= 0) ? (v >> rsh) : (v << (-rsh));
            if (relu && v < 0) v = 0;
            yr[c] = v;
        }
        return;
    }
#endif
    {
        int32_t acc[YOMI_DX];
        int32_t xo[4];
        memset(acc, 0, (size_t)m * sizeof(int32_t));

        for (int j = 0; j < k; j++) {
            int32_t x1 = ar[j];
            if (x1 == 0) continue;
            int32_t x3 = (x1 << 1) + x1;
            xo[0] = -x3; xo[1] = -x1; xo[2] = x1; xo[3] = x3;

            int base = j * m;
            if ((base & 3) == 0 && (m & 3) == 0) {
                const uint8_t *wp = wq + (base >> 2);
                int32_t *ap = acc;
                for (int c = 0; c < m; c += 4) {
                    uint8_t byte = *wp++;
                    *ap++ += xo[byte & 3];
                    *ap++ += xo[(byte >> 2) & 3];
                    *ap++ += xo[(byte >> 4) & 3];
                    *ap++ += xo[(byte >> 6) & 3];
                }
            } else {
                for (int c = 0; c < m; c++) {
                    int idx = base + c;
                    uint8_t q = (wq[idx >> 2] >> ((idx & 3) << 1)) & 3;
                    acc[c] += xo[q];
                }
            }
        }
        for (int c = 0; c < m; c++) {
            int32_t a = acc[c];
            int sh = 0;
            int32_t aa = a < 0 ? -a : a;
            while ((aa >> sh) > 32767) sh++;
            int32_t v = y_muls16((int16_t)(a >> sh), ws_q12[c]);
            int rsh = 12 - sh;
            v = (rsh >= 0) ? (v >> rsh) : (v << (-rsh));
            if (relu && v < 0) v = 0;
            yr[c] = v;
        }
    }
}

static void yomi_matvec_2bit_i16_in(
    const int16_t *ar, int k,
    const uint8_t *wq, const int16_t *ws_q12, int m,
    int32_t *yr, int relu
) {
    int32_t tmp[YOMI_D];
    for (int j = 0; j < k; j++) tmp[j] = ar[j];
    yomi_matvec_2bit_i32(tmp, k, wq, ws_q12, m, yr, relu);
}

/* 64-bit SplitMix hash matching mame-yomi.js recall() */
static uint64_t yomi_mix64(uint64_t h) {
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ULL;
    return h ^ (h >> 32);
}

static int yomi_recall(const uint16_t *x, int len, int p) {
    static const int8_t TPL[12][2] = {
        {0,1},{1,0},{1,1},{0,2},{2,0},{1,2},{2,1},{0,3},{3,0},{2,2},{1,3},{3,1}
    };
    const uint64_t M = 0x9E3779B97F4A7C15ULL;
    const uint32_t seg = YOMI_MEM_SEG;
    const uint32_t fp_mask = (1UL << YOMI_MEM_FP) - 1;

    for (int t = 11; t >= 0; t--) {
        int a = TPL[t][0], b = TPL[t][1];
        if (p - a < 0 || p + b >= len) continue;
        uint64_t h = (uint64_t)(t + 1);
        for (int o = -a; o <= b; o++) {
            h = yomi_mix64((h + (uint64_t)x[p + o] + 1ULL) * M);
        }
        h = yomi_mix64(h + ((uint64_t)YOMI_MEM_SEED * M));
        uint32_t st = (uint32_t)(((h >> 32) * (uint64_t)(YOMI_MEM_CNT * seg)) >> 32);
        uint64_t g = yomi_mix64(h ^ M);
        uint16_t r = YOMI_MEM[st];
        for (int k = 1; k < 4; k++) {
            uint32_t idx = (st + (uint32_t)k * seg) ^ (uint32_t)((g >> (16 * (k - 1))) & (seg - 1));
            r ^= YOMI_MEM[idx];
        }
        if ((uint32_t)(r >> 4) == (uint32_t)((yomi_mix64(g + M) >> 20) & fp_mask)) {
            return (int)(r & 15);
        }
    }
    return -1;
}

/* ---- Kana ID + Accent -> kome-min.tts phoneme IDs & pitch ---- */

static int is_small_yoon(uint8_t k) {
    /* ァ=1,ィ=3,ゥ=5,ェ=7,ォ=9,ャ=67,ュ=69,ョ=71,ヮ=78 */
    return (k == 1 || k == 3 || k == 5 || k == 7 || k == 9 ||
            k == 67 || k == 69 || k == 71 || k == 78);
}

static int is_voiceless_cons(int sym) {
    return (sym == SYM_K || sym == SYM_S || sym == SYM_T || sym == SYM_H ||
            sym == SYM_P || sym == SYM_F || sym == SYM_SH || sym == SYM_CH ||
            sym == SYM_TS || sym == SYM_KY || sym == SYM_HY || sym == SYM_PY ||
            sym == SYM_FY || sym == SYM_TY || sym == SYM_KW);
}

static int is_fricative(int sym) {
    return (sym == SYM_S || sym == SYM_SH || sym == SYM_H ||
            sym == SYM_F || sym == SYM_HY || sym == SYM_FY);
}

/* Convert one mora (kana k1 + optional small k2) into 1 or 2 kome-tts symbol IDs */
static int mora_to_syms(uint8_t k1, uint8_t k2, int prev_vowel, int *out_syms) {
    if (k1 == KANA_PROLONG) {
        out_syms[0] = prev_vowel ? prev_vowel : SYM_A;
        return 1;
    }
    if (k1 == 35) { out_syms[0] = SYM_CL; return 1; } /* ッ */
    if (k1 == 83) { out_syms[0] = SYM_NN; return 1; } /* ン */

    /* Small vowel/yoon modifier (k2 != 0) */
    if (k2) {
        int v = (k2 == 67 || k2 == 1 || k2 == 78) ? SYM_A :
                (k2 == 3)  ? SYM_I :
                (k2 == 69 || k2 == 5) ? SYM_U :
                (k2 == 7)  ? SYM_E_V : SYM_O;
        int c = -1;
        switch (k1) {
            case 13: c = SYM_KY; break; /* キ */
            case 14: c = SYM_GY; break; /* ギ */
            case 23: c = SYM_SH; break; /* シ */
            case 24: c = SYM_J;  break; /* ジ */
            case 33: c = SYM_CH; break; /* チ */
            case 34: c = SYM_J;  break; /* ヂ */
            case 38: c = (k2 == 3) ? SYM_T : SYM_TY; break; /* ティ/テュ */
            case 39: c = (k2 == 3) ? SYM_D : SYM_DY; break; /* ディ/デュ */
            case 43: c = SYM_NY; break; /* ニ */
            case 50: c = SYM_HY; break; /* ヒ */
            case 51: c = SYM_BY; break; /* ビ */
            case 52: c = SYM_PY; break; /* ピ */
            case 53: c = (k2 == 67 || k2 == 69 || k2 == 71) ? SYM_FY : SYM_F; break; /* ファ/フィ/フェ/フォ/フュ */
            case 63: c = SYM_MY; break; /* ミ */
            case 74: c = SYM_RY; break; /* リ */
            case 84: c = SYM_V;  break; /* ヴァ.. */
            case 6:  c = SYM_W;  break; /* ウィ/ウェ/ウォ */
            case 15: c = SYM_KW; break; /* クァ.. */
            case 16: c = SYM_GW; break; /* グァ.. */
            default: break;
        }
        if (c >= 0) {
            out_syms[0] = c; out_syms[1] = v;
            return 2;
        }
    }

    /* Standard single kana -> (consonant, vowel) */
    int c = -1, v = SYM_A;
    switch (k1) {
        case 1: case 2:   v = SYM_A; break;
        case 3: case 4:   v = SYM_I; break;
        case 5: case 6:   v = SYM_U; break;
        case 7: case 8:   v = SYM_E_V; break;
        case 9: case 10:  v = SYM_O; break;
        case 11: case 85: c = SYM_K; v = SYM_A; break;
        case 12: c = SYM_G; v = SYM_A; break;
        case 13: c = SYM_K; v = SYM_I; break;
        case 14: c = SYM_G; v = SYM_I; break;
        case 15: c = SYM_K; v = SYM_U; break;
        case 16: c = SYM_G; v = SYM_U; break;
        case 17: case 86: c = SYM_K; v = SYM_E_V; break;
        case 18: c = SYM_G; v = SYM_E_V; break;
        case 19: c = SYM_K; v = SYM_O; break;
        case 20: c = SYM_G; v = SYM_O; break;
        case 21: c = SYM_S; v = SYM_A; break;
        case 22: c = SYM_Z; v = SYM_A; break;
        case 23: c = SYM_SH; v = SYM_I; break;
        case 24: c = SYM_J; v = SYM_I; break;
        case 25: c = SYM_S; v = SYM_U; break;
        case 26: c = SYM_Z; v = SYM_U; break;
        case 27: c = SYM_S; v = SYM_E_V; break;
        case 28: c = SYM_Z; v = SYM_E_V; break;
        case 29: c = SYM_S; v = SYM_O; break;
        case 30: c = SYM_Z; v = SYM_O; break;
        case 31: c = SYM_T; v = SYM_A; break;
        case 32: c = SYM_D; v = SYM_A; break;
        case 33: c = SYM_CH; v = SYM_I; break;
        case 34: c = SYM_J; v = SYM_I; break;
        case 36: c = SYM_TS; v = SYM_U; break;
        case 37: c = SYM_Z; v = SYM_U; break;
        case 38: c = SYM_T; v = SYM_E_V; break;
        case 39: c = SYM_D; v = SYM_E_V; break;
        case 40: c = SYM_T; v = SYM_O; break;
        case 41: c = SYM_D; v = SYM_O; break;
        case 42: c = SYM_N; v = SYM_A; break;
        case 43: c = SYM_N; v = SYM_I; break;
        case 44: c = SYM_N; v = SYM_U; break;
        case 45: c = SYM_N; v = SYM_E_V; break;
        case 46: c = SYM_N; v = SYM_O; break;
        case 47: c = SYM_H; v = SYM_A; break;
        case 48: c = SYM_B; v = SYM_A; break;
        case 49: c = SYM_P; v = SYM_A; break;
        case 50: c = SYM_H; v = SYM_I; break;
        case 51: c = SYM_B; v = SYM_I; break;
        case 52: c = SYM_P; v = SYM_I; break;
        case 53: c = SYM_F; v = SYM_U; break;
        case 54: c = SYM_B; v = SYM_U; break;
        case 55: c = SYM_P; v = SYM_U; break;
        case 56: c = SYM_H; v = SYM_E_V; break;
        case 57: c = SYM_B; v = SYM_E_V; break;
        case 58: c = SYM_P; v = SYM_E_V; break;
        case 59: c = SYM_H; v = SYM_O; break;
        case 60: c = SYM_B; v = SYM_O; break;
        case 61: c = SYM_P; v = SYM_O; break;
        case 62: c = SYM_M; v = SYM_A; break;
        case 63: c = SYM_M; v = SYM_I; break;
        case 64: c = SYM_M; v = SYM_U; break;
        case 65: c = SYM_M; v = SYM_E_V; break;
        case 66: c = SYM_M; v = SYM_O; break;
        case 67: case 68: c = SYM_Y; v = SYM_A; break;
        case 69: case 70: c = SYM_Y; v = SYM_U; break;
        case 71: case 72: c = SYM_Y; v = SYM_O; break;
        case 73: c = SYM_R; v = SYM_A; break;
        case 74: c = SYM_R; v = SYM_I; break;
        case 75: c = SYM_R; v = SYM_U; break;
        case 76: c = SYM_R; v = SYM_E_V; break;
        case 77: c = SYM_R; v = SYM_O; break;
        case 78: case 79: c = SYM_W; v = SYM_A; break;
        case 80: v = SYM_I; break;
        case 81: v = SYM_E_V; break;
        case 82: v = SYM_O; break;
        case 84: c = SYM_V; v = SYM_U; break;
        default: return 0;
    }
    if (c >= 0) { out_syms[0] = c; out_syms[1] = v; return 2; }
    out_syms[0] = v; return 1;
}

/*
 * Main entry point: Shift-JIS text -> kome-min.tts (ids[], pitch[])
 * Returns number of tokens (including <bos> and <eos>), or 0 if empty.
 */
static int yomi_sjis_to_phonemes(
    const char *sjis_str, int *out_ids, int *out_pitch, int max_tok
) {
    if (!yomi_ensure_loaded()) return 0;

    /* 1. Parse Shift-JIS bytes into characters */
    uint16_t chars[YOMI_MAX_CHARS];
    const YomiChar *ents[YOMI_MAX_CHARS];
    uint8_t chosen_r[YOMI_MAX_CHARS];
    uint8_t single_kana[YOMI_MAX_CHARS];
    int n_ch = 0;

    const uint8_t *p = (const uint8_t *)sjis_str;
    while (*p && n_ch < YOMI_MAX_CHARS) {
        uint16_t code;
        if ((*p >= 0x81 && *p <= 0x9F) || (*p >= 0xE0 && *p <= 0xFC)) {
            if (!p[1]) break;
            code = (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
            p += 2;
        } else {
            code = *p++;
        }
        if (sjis_is_punct(code)) {
            if (n_ch > 0 && chars[n_ch - 1] != 0x8141) {
                chars[n_ch] = 0x8141; /* normalize to 、 */
                ents[n_ch] = NULL;
                chosen_r[n_ch] = 0;
                single_kana[n_ch] = 0;
                n_ch++;
            }
            continue;
        }
        chars[n_ch] = code;
        ents[n_ch] = yomi_find_sjis(code);
        chosen_r[n_ch] = 0;
        single_kana[n_ch] = sjis_to_kana_id(code);
        n_ch++;
    }
    if (n_ch == 0) return 0;

    /* 2. Build input ID sequence x[0..n_ch+1] with BOS=0, EOS=0 */
    uint16_t x[YOMI_MAX_CHARS + 2];
    int n_seq = n_ch + 2;
    x[0] = 0;
    for (int i = 0; i < n_ch; i++) {
        if (chars[i] == 0x8141) x[i + 1] = 1;
        else if (ents[i] && ents[i]->id) x[i + 1] = ents[i]->id;
        else x[i + 1] = sjis_is_kanji(chars[i]) ? 2 : 3;
    }
    x[n_ch + 1] = 0;

    /* 3. Run 2-bit Looped 1D-CNN context encoder (int32 Q8 residual: zero clipping!) */
    YomiWork *wk = &g_yomi_work;
    int16_t emb_row[YOMI_DE];
    int16_t rn_tmp[YOMI_D];
    for (int i = 0; i < n_seq; i++) {
        yomi_unpack_2bit_row(YOMI_EMB_Q, YOMI_EMB_S, x[i], YOMI_DE, emb_row);
        yomi_matvec_2bit_i16_in(emb_row, YOMI_DE, YOMI_UP_Q, YOMI_UP_S, YOMI_D, wk->h[i], 0);
        yomi_rms_norm_i32(wk->h[i], rn_tmp, YOMI_D);
        for (int j = 0; j < YOMI_D; j++) wk->h[i][j] = rn_tmp[j];
    }

    int32_t y_vec[YOMI_D], a_vec[YOMI_DX], z_vec[YOMI_D];
    int t_layer = 0;
    for (int l = 0; l < YOMI_LOOPS; l++) {
        for (int b = 0; b < 2; b++, t_layer++) {
            const int16_t *dw  = (b == 0) ? YOMI_DW0  : YOMI_DW1;
            const uint8_t *w1q = (b == 0) ? YOMI_W1_0_Q : YOMI_W1_1_Q;
            const int16_t *w1s = (b == 0) ? YOMI_W1_0_S : YOMI_W1_1_S;
            const uint8_t *w2q = (b == 0) ? YOMI_W2_0_Q : YOMI_W2_1_Q;
            const int16_t *w2s = (b == 0) ? YOMI_W2_0_S : YOMI_W2_1_S;

            for (int i = 0; i < n_seq; i++) {
                yomi_rms_norm_i32(wk->h[i], wk->r[i], YOMI_D);
                for (int j = 0; j < YOMI_D; j++) {
                    int32_t v = (y_muls16(wk->r[i][j], YOMI_G[t_layer * YOMI_D + j]) >> 12)
                              + (YOMI_B[t_layer * YOMI_D + j] >> 4);
                    wk->r[i][j] = y_sat16(v);
                }
            }
            for (int i = 0; i < n_seq; i++) {
                int32_t sum[YOMI_D];
                memset(sum, 0, sizeof(sum));
                for (int k = 0; k < 7; k++) {
                    int s = i + k - 3;
                    if (s < 0 || s >= n_seq) continue;
                    const int16_t *src = wk->r[s];
                    const int16_t *wt = dw + k * YOMI_D;
                    for (int j = 0; j < YOMI_D; j++) sum[j] += y_muls16(src[j], wt[j]);
                }
                for (int j = 0; j < YOMI_D; j++) y_vec[j] = sum[j] >> 12;
                yomi_matvec_2bit_i32(y_vec, YOMI_D, w1q, w1s, YOMI_DX, a_vec, 1);
                yomi_matvec_2bit_i32(a_vec, YOMI_DX, w2q, w2s, YOMI_D, z_vec, 0);
                for (int j = 0; j < YOMI_D; j++) wk->h[i][j] += z_vec[j];
            }
        }
    }

    int32_t out_tmp[YOMI_DO], acc_tmp[9];
    for (int i = 0; i < n_seq; i++) {
        yomi_rms_norm_i32(wk->h[i], rn_tmp, YOMI_D);
        yomi_matvec_2bit_i16_in(rn_tmp, YOMI_D, YOMI_OUT_Q, YOMI_OUT_S, YOMI_DO, out_tmp, 0);
        for (int j = 0; j < YOMI_DO; j++) wk->z[i][j] = y_sat16(out_tmp[j]);
        yomi_matvec_2bit_i16_in(rn_tmp, YOMI_D, YOMI_ACC_Q, YOMI_ACC_S, 9, acc_tmp, 0);
        for (int j = 0; j < 9; j++) wk->ac[i][j] = y_sat16(acc_tmp[j]);
    }

    /* 4. Disambiguate ambiguous kanji readings + exception memory recall */
    int16_t pe_row[YOMI_DO];
    for (int i = 0; i < n_ch; i++) {
        const YomiChar *e = ents[i];
        if (!e || e->nr <= 1) continue;
        int32_t best_s = 0, second_s = -1000000;
        int best_k = 0;
        for (int k = 1; k < e->nr; k++) {
            int pe_idx = e->pe_off + k - 1;
            yomi_unpack_2bit_row(YOMI_PE_Q, YOMI_PE_S, pe_idx, YOMI_DO, pe_row);
            /* bias is Q2 (z/4 - 10) -> << 6 gives Q8 */
            int32_t score_q8 = (int32_t)YOMI_BIAS_Q2[pe_idx] << 6;
            int32_t dot = 0;
            for (int j = 0; j < YOMI_DO; j++) dot += y_muls16(pe_row[j], wk->z[i + 1][j]);
            score_q8 += dot >> 8; /* Q8*Q8 >> 8 = Q8 */
            if (score_q8 > best_s) { second_s = best_s; best_s = score_q8; best_k = k; }
            else if (score_q8 > second_s) { second_s = score_q8; }
        }
        chosen_r[i] = (uint8_t)best_k;
        if (best_s - second_s <= YOMI_TH_Q8) {
            int mem_v = yomi_recall(x, n_seq, i + 1);
            if (mem_v >= 0 && mem_v < e->nr) chosen_r[i] = (uint8_t)mem_v;
        }
    }

    /* 5. Group into accent phrases and emit kome-tts phonemes + pitch */
    int n_out = 0;
    out_ids[n_out] = SYM_BOS; out_pitch[n_out] = 0; n_out++;

    uint8_t phr_kana[64];
    int phr_len = 0;
    int phr_fall = -1;
    int phr_pause = 0;
    int first_phrase = 1;
    int pending_pause = 0;

    for (int i = 0; i <= n_ch; i++) {
        int flush = (i == n_ch);
        int head = 0, fall = 0;
        uint8_t r_buf[16];
        int r_len = 0;

        if (!flush) {
            if (chars[i] == 0x8141) {
                if (phr_len > 0) pending_pause = 1;
                continue;
            }
            if (ents[i] && ents[i]->nr > 0) {
                uint16_t off = YOMI_READ_OFFS[ents[i]->r_off + chosen_r[i]];
                while (YOMI_KANA_POOL[off] && r_len < 15) r_buf[r_len++] = YOMI_KANA_POOL[off++];
            } else if (single_kana[i]) {
                r_buf[r_len++] = single_kana[i];
            }
            if (r_len == 0) continue;

            /* Accent head (0..1) and fall (0..6): ac is Q8, YOMI_AB_Q10 >> 2 = Q8 */
            const int16_t *ac = wk->ac[i + 1];
            head = (ac[1] + (YOMI_AB_Q10[1] >> 2) > ac[0] + (YOMI_AB_Q10[0] >> 2)) ? 1 : 0;
            int best_f = 2;
            for (int k = 3; k < 9; k++) {
                if (ac[k] + (YOMI_AB_Q10[k] >> 2) > ac[best_f] + (YOMI_AB_Q10[best_f] >> 2)) best_f = k;
            }
            fall = best_f - 2;
            if (phr_len > 0 && (pending_pause || head)) flush = 1;
        }

        if (flush && phr_len > 0) {
            /* Emit separator before phrase (except first) */
            if (!first_phrase && n_out < max_tok - 2) {
                out_ids[n_out] = phr_pause ? SYM_PAU : SYM_SP;
                out_pitch[n_out] = 0;
                n_out++;
            }
            first_phrase = 0;

            /* Convert phrase kana -> moras */
            int mora_sym[64][2];
            int mora_ns[64];
            int n_mora = 0;
            int fall_mora = -1;
            int prev_v = SYM_A;

            for (int k = 0; k < phr_len && n_mora < 64; ) {
                uint8_t k1 = phr_kana[k];
                uint8_t k2 = (k + 1 < phr_len && is_small_yoon(phr_kana[k + 1])) ? phr_kana[k + 1] : 0;
                int adv = k2 ? 2 : 1;
                if (phr_fall > 0 && fall_mora < 0 && k + adv >= phr_fall) fall_mora = n_mora + 1;
                int ns = mora_to_syms(k1, k2, prev_v, mora_sym[n_mora]);
                if (ns > 0) {
                    int last_s = mora_sym[n_mora][ns - 1];
                    if (last_s >= SYM_A && last_s <= SYM_O) prev_v = last_s;
                    mora_ns[n_mora] = ns;
                    n_mora++;
                }
                k += adv;
            }

            /* Assign Tokyo pitch accent (1=L, 2=H, 3=kernel) + devoicing */
            int mora_p[64];
            for (int m = 0; m < n_mora; m++) {
                int idx1 = m + 1;
                if (fall_mora == 1) mora_p[m] = (idx1 == 1) ? 3 : 1;
                else if (fall_mora > 1) mora_p[m] = (idx1 == 1) ? 1 : (idx1 < fall_mora ? 2 : (idx1 == fall_mora ? 3 : 1));
                else mora_p[m] = (idx1 == 1) ? 1 : 2;
            }

            /* Simple devoicing pass (matching front.rs) */
            int prev_dev = 0;
            for (int m = 0; m < n_mora; m++) {
                int dev = 0;
                if (!prev_dev && mora_ns[m] == 2 && is_voiceless_cons(mora_sym[m][0]) &&
                    (mora_sym[m][1] == SYM_I || mora_sym[m][1] == SYM_U)) {
                    if (m + 1 < n_mora) {
                        if (mora_p[m] != 3 && mora_sym[m + 1][0] != SYM_CL && is_voiceless_cons(mora_sym[m + 1][0])) {
                            if (!(m + 1 < n_mora && is_fricative(mora_sym[m + 1][0]) && mora_ns[m + 1] == 2 &&
                                  (mora_sym[m + 1][1] == SYM_I || mora_sym[m + 1][1] == SYM_U))) {
                                dev = 1;
                            }
                        }
                    } else if (i == n_ch && mora_sym[m][0] == SYM_S && mora_sym[m][1] == SYM_U) {
                        dev = 1; /* sentence-final "su" */
                    }
                }
                if (dev) {
                    mora_sym[m][1] = (mora_sym[m][1] == SYM_I) ? SYM_VI : SYM_VU;
                }
                prev_dev = dev;
                for (int s = 0; s < mora_ns[m] && n_out < max_tok - 1; s++) {
                    out_ids[n_out] = mora_sym[m][s];
                    out_pitch[n_out] = mora_p[m];
                    n_out++;
                }
            }

            phr_len = 0;
            phr_fall = -1;
            phr_pause = 0;
        }

        if (i < n_ch) {
            if (phr_len == 0) { phr_pause = pending_pause; pending_pause = 0; }
            if (fall > 0 && phr_fall < 0) {
                int fk = (fall < r_len) ? fall : r_len;
                if (fk < r_len && is_small_yoon(r_buf[fk])) fk++;
                phr_fall = phr_len + fk;
            }
            for (int k = 0; k < r_len && phr_len < 63; k++) phr_kana[phr_len++] = r_buf[k];
        }
    }

    out_ids[n_out] = SYM_EOS; out_pitch[n_out] = 0; n_out++;
    return n_out;
}

#endif /* YOMI_SJIS_H */
