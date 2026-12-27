/*
 * yomi_test.c - Host verification test for Shift-JIS mame-yomi C frontend.
 * Takes a Shift-JIS string via stdin/argv or built-in SJIS byte test cases.
 */
#include <stdio.h>
#include <stdlib.h>
#include "yomi_sjis.h"

static const char *SYM_NAMES[53] = {
    "<pad>","<bos>","<eos>","<sp>","<unk>","_","?","!",
    "a","i","u","e","o","A","I","U","E","O",
    "k","g","s","z","t","d","n","h","b","p","m","y","r","w",
    "f","j","v","N","cl","sh","ch","ts",
    "ky","gy","hy","by","py","my","ny","ry","fy","ty","dy","kw","gw"
};

int main(int argc, char **argv) {
    char buf[512];
    const char *input = NULL;
    if (argc > 1) {
        input = argv[1];
    } else {
        size_t n = fread(buf, 1, sizeof(buf) - 1, stdin);
        buf[n] = '\0';
        input = buf;
    }
    int ids[256], pitch[256];
    int n = yomi_sjis_to_phonemes(input, ids, pitch, 256);
    printf("Tokens (%d): ", n);
    for (int i = 0; i < n; i++) {
        printf("%s/%d ", SYM_NAMES[ids[i]], pitch[i]);
    }
    printf("\n");
    return 0;
}
