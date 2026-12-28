/* Auto-generated layout header for external YOMI.DAT (MC68000 big-endian native) */
#ifndef YOMI_LAYOUT_H
#define YOMI_LAYOUT_H
#include <stdint.h>

#define YOMI_DE       48
#define YOMI_D        160
#define YOMI_DX       320
#define YOMI_DO       24
#define YOMI_LOOPS    3
#define YOMI_NCHARS   5330
#define YOMI_TH_Q8    1536
#define YOMI_MEM_SEED 1
#define YOMI_MEM_SEG  256
#define YOMI_MEM_CNT  51
#define YOMI_MEM_FP   12
#define YOMI_DAT_SIZE 317866
#define YOMI_U16_START 53308
#define YOMI_U16_END   143336

static const int16_t YOMI_AB_Q10[9] = { 88, -89, 889, -81, 296, -1252, -1416, -4664, -3124 };

typedef struct {
    uint16_t sjis;
    uint16_t id;
    uint16_t r_off;
    uint16_t pe_off;
    uint8_t  nr;
    uint8_t  pad;
} YomiChar;

#define OFF_YOMI_CHARS      8
#define OFF_YOMI_READ_OFFS  53308
#define OFF_YOMI_MEM        80206
#define OFF_YOMI_EMB_S      107854
#define OFF_YOMI_PE_S       116472
#define OFF_YOMI_UP_S       132710
#define OFF_YOMI_OUT_S      133030
#define OFF_YOMI_ACC_S      133078
#define OFF_YOMI_W1_0_S     133096
#define OFF_YOMI_W2_0_S     133736
#define OFF_YOMI_W1_1_S     134056
#define OFF_YOMI_W2_1_S     134696
#define OFF_YOMI_DW0        135016
#define OFF_YOMI_DW1        137256
#define OFF_YOMI_G          139496
#define OFF_YOMI_B          141416
#define OFF_YOMI_KANA_POOL  143336
#define OFF_YOMI_BIAS_Q2    154884
#define OFF_YOMI_EMB_Q      163003
#define OFF_YOMI_PE_Q       214711
#define OFF_YOMI_UP_Q       263425
#define OFF_YOMI_OUT_Q      265345
#define OFF_YOMI_ACC_Q      266305
#define OFF_YOMI_W1_0_Q     266665
#define OFF_YOMI_W2_0_Q     279465
#define OFF_YOMI_W1_1_Q     292265
#define OFF_YOMI_W2_1_Q     305065

#endif /* YOMI_LAYOUT_H */
