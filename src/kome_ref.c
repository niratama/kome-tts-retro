/*
 * kome_ref.c - Reference pure-C (float32/float64) implementation of kome-min.tts
 * Based on kome-tts / mame-tts / chibi-tts / tiny-voca (Apache-2.0).
 *
 * Build: gcc -O2 -o kome_ref.exe src/kome_ref.c -lm
 * Run:   ./kome_ref.exe out_ref.wav
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_ref.h"

#define SR  24000.0
#define HOP 256
#define PI  3.14159265358979323846
#define MIO_VOICE 1
#define MIO_MID   0.778f

static const char *SYMBOLS[KOME_VOCAB] = {
    "<pad>", "<bos>", "<eos>", "<sp>", "<unk>", "_", "?", "!",
    "a", "i", "u", "e", "o", "A", "I", "U", "E", "O",
    "k", "g", "s", "z", "t", "d", "n", "h", "b", "p", "m", "y", "r", "w",
    "f", "j", "v", "N", "cl", "sh", "ch", "ts",
    "ky", "gy", "hy", "by", "py", "my", "ny", "ry", "fy", "ty", "dy", "kw", "gw",
    /* safety padding if vocab < 56 */
    "", "", ""
};

static int find_symbol(const char *s) {
    for (int i = 0; i < KOME_VOCAB; i++) {
        if (SYMBOLS[i][0] && strcmp(SYMBOLS[i], s) == 0) return i;
    }
    return 4; /* <unk> */
}

/* ---- Neural network primitives ---- */

static void rms_norm(const float *in, float *out, int n, int d) {
    for (int i = 0; i < n; i++) {
        const float *r = in + i * d;
        float *o = out + i * d;
        float sum = 0.0f;
        for (int j = 0; j < d; j++) sum += r[j] * r[j];
        float s = 1.0f / sqrtf(sum / (float)d + 1.2e-7f);
        for (int j = 0; j < d; j++) o[j] = r[j] * s;
    }
}

/* (n, k) x (k, m) -> (n, m) */
static void matmul(const float *a, int n, int k, const float *b, int m, float *out) {
    memset(out, 0, (size_t)n * (size_t)m * sizeof(float));
    for (int i = 0; i < n; i++) {
        const float *ar = a + i * k;
        float *yr = out + i * m;
        for (int j = 0; j < k; j++) {
            float v = ar[j];
            if (v == 0.0f) continue;
            const float *br = b + j * m;
            for (int c = 0; c < m; c++) yr[c] += v * br[c];
        }
    }
}

static void run_flow(
    const float *g, const float *b,
    const float *dw, const float *w1, const float *w2,
    int loops, float *h, int n
) {
    const int d = KOME_D;
    const int ex = KOME_EX;
    float *r = (float *)malloc((size_t)n * d * sizeof(float));
    float *y = (float *)malloc((size_t)n * d * sizeof(float));
    float *a = (float *)malloc((size_t)n * ex * sizeof(float));
    float *z = (float *)malloc((size_t)n * d * sizeof(float));
    float turned[7 * KOME_D];
    for (int k = 0; k < 7; k++) {
        for (int j = 0; j < d; j++) turned[k * d + j] = dw[j * 7 + k];
    }

    for (int t = 0; t < loops; t++) {
        int far = 1 << (t % 3);
        rms_norm(h, r, n, d);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < d; j++) {
                r[i * d + j] = r[i * d + j] * g[t * d + j] + b[t * d + j];
            }
        }
        memset(y, 0, (size_t)n * d * sizeof(float));
        for (int i = 0; i < n; i++) {
            float *to = y + i * d;
            for (int k = 0; k < 7; k++) {
                int s = i + (k - 3) * far;
                if (s < 0 || s >= n) continue;
                const float *src = r + s * d;
                const float *wt = turned + k * d;
                for (int j = 0; j < d; j++) to[j] += src[j] * wt[j];
            }
        }
        matmul(y, n, d, w1, ex, a);
        for (int i = 0; i < n * ex; i++) if (a[i] < 0.0f) a[i] = 0.0f;
        matmul(a, n, ex, w2, d, z);
        for (int i = 0; i < n * d; i++) h[i] += z[i];
    }
    rms_norm(h, r, n, d);
    memcpy(h, r, (size_t)n * d * sizeof(float));

    free(r); free(y); free(a); free(z);
}

/* ---- PRNG (SplitMix64 + Box-Muller, matching voice.rs) ---- */

static double rng_next(uint64_t *state) {
    *state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (double)((z ^ (z >> 31)) >> 11) / (double)(1ULL << 53);
}

static void rng_gauss(uint64_t *state, double *out, int n) {
    int i = 0;
    while (i < n) {
        double u1 = 1.0 - rng_next(state);
        if (u1 < 1e-15) u1 = 1e-15;
        double u2 = rng_next(state);
        double r = sqrt(-2.0 * log(u1));
        double a = 2.0 * PI * u2;
        out[i++] = r * cos(a);
        if (i < n) out[i++] = r * sin(a);
    }
}

/* ---- Radix-2 FFT ---- */

typedef struct {
    int n;
    double *c, *s;
    int *rev;
} Fft;

static void fft_init(Fft *f, int n) {
    f->n = n;
    f->c = (double *)malloc((size_t)(n / 2) * sizeof(double));
    f->s = (double *)malloc((size_t)(n / 2) * sizeof(double));
    f->rev = (int *)malloc((size_t)n * sizeof(int));
    int bits = 0;
    while ((1 << bits) < n) bits++;
    for (int i = 0; i < n / 2; i++) {
        double ang = 2.0 * PI * i / n;
        f->c[i] = cos(ang);
        f->s[i] = -sin(ang);
    }
    for (int i = 0; i < n; i++) {
        int r = 0, x = i;
        for (int b = 0; b < bits; b++) { r = (r << 1) | (x & 1); x >>= 1; }
        f->rev[i] = r;
    }
}

static void fft_free(Fft *f) { free(f->c); free(f->s); free(f->rev); }

static void fft_run(const Fft *f, double *re, double *im) {
    int n = f->n;
    for (int i = 0; i < n; i++) {
        int j = f->rev[i];
        if (j > i) {
            double t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int h = 1, st = n / 2; h < n; h *= 2, st /= 2) {
        for (int i = 0; i < n; i += 2 * h) {
            for (int j = 0; j < h; j++) {
                int a = i + j, b = i + j + h, w = j * st;
                double x = re[b] * f->c[w] - im[b] * f->s[w];
                double y = re[b] * f->s[w] + im[b] * f->c[w];
                re[b] = re[a] - x; im[b] = im[a] - y;
                re[a] += x;        im[a] += y;
            }
        }
    }
}

static double lift_fn(int i) {
    return (i == 0) ? 2.0 : 1.0 / (1.0 + (double)i / 4.0);
}

static void shape_filter(
    const double *src, int len, int n, int hop,
    const float *v, int t_all, int is_noise,
    double *out
) {
    Fft fft;
    fft_init(&fft, n);
    int h = n / 2;
    double *w = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) w[i] = 0.5 - 0.5 * cos(2.0 * PI * i / n);

    double *acc = (double *)calloc((size_t)(len + 2 * n), sizeof(double));
    double *sum = (double *)calloc((size_t)(len + 2 * n), sizeof(double));
    double *a = (double *)malloc((size_t)n * sizeof(double));
    double *b = (double *)malloc((size_t)n * sizeof(double));
    double *x = (double *)malloc((size_t)n * sizeof(double));
    double *y = (double *)malloc((size_t)n * sizeof(double));

    int pieces = len / hop + 3;
    for (int j = 0; j < pieces; j++) {
        int at = j * hop;
        memset(a, 0, (size_t)n * sizeof(double));
        memset(b, 0, (size_t)n * sizeof(double));
        if (!is_noise) {
            int s = j < 2 * t_all - 1 ? j : 2 * t_all - 1;
            int p = s >> 1;
            int q = ((s + 1) >> 1) < t_all - 1 ? ((s + 1) >> 1) : t_all - 1;
            for (int i = 0; i < 80; i++) {
                a[i] = 0.5 * ((double)v[p * KOME_OUT + 1 + i] + (double)v[q * KOME_OUT + 1 + i]) * lift_fn(i);
            }
            for (int i = 0; i < 16; i++) {
                a[511 - i] = 0.5 * ((double)v[p * KOME_OUT + 81 + i] + (double)v[q * KOME_OUT + 81 + i]) * lift_fn(i + 1);
            }
            a[0] += (double)v[p * KOME_OUT + 97 + (s & 1)];
        } else {
            int s = j < 4 * t_all - 1 ? j : 4 * t_all - 1;
            int p = s >> 2;
            for (int i = 0; i < 32; i++) {
                a[i] = (double)v[p * KOME_OUT + 99 + i] * lift_fn(i);
            }
            a[0] += (double)v[p * KOME_OUT + 131 + (s & 3)];
        }
        fft_run(&fft, a, b);

        for (int i = 0; i < n; i++) {
            int s = at + i;
            x[i] = (s >= h && s - h < len) ? src[s - h] * w[i] : 0.0;
            y[i] = 0.0;
        }
        fft_run(&fft, x, y);

        for (int i = 0; i <= h; i++) {
            double av = a[i];
            if (av < -14.0) av = -14.0;
            if (av > 6.0) av = 6.0;
            double g = exp(av);
            double c = g * cos(b[i]);
            double s = g * sin(b[i]);
            double r = x[i] * c - y[i] * s;
            double m = (i > 0 && i < h) ? (x[i] * s + y[i] * c) : 0.0;
            x[i] = r;
            y[i] = -m;
            if (i > 0 && i < h) { x[n - i] = r; y[n - i] = m; }
        }
        fft_run(&fft, x, y);

        for (int i = 0; i < n; i++) {
            acc[at + i] += x[i] / (double)n * w[i];
            sum[at + i] += w[i] * w[i];
        }
    }
    for (int i = 0; i < len; i++) {
        out[i] = (sum[h + i] > 0.0) ? acc[h + i] / sum[h + i] : 0.0;
    }

    free(w); free(acc); free(sum); free(a); free(b); free(x); free(y);
    fft_free(&fft);
}

static double *vocode(const float *v, int t_all, uint64_t seed, int *out_len) {
    int len = t_all * HOP;
    *out_len = len;
    double *pulse = (double *)malloc((size_t)len * sizeof(double));
    double phase = 0.0;
    for (int t = 0; t < t_all; t++) {
        double f0_a = 200.0 * exp((double)v[t * KOME_OUT]);
        if (f0_a < 50.0) f0_a = 50.0;
        if (f0_a > 1100.0) f0_a = 1100.0;
        int tn = (t + 1 < t_all) ? t + 1 : t_all - 1;
        double f0_b = 200.0 * exp((double)v[tn * KOME_OUT]);
        if (f0_b < 50.0) f0_b = 50.0;
        if (f0_b > 1100.0) f0_b = 1100.0;
        double la = log(f0_a), lb = log(f0_b);
        for (int i = 0; i < HOP; i++) {
            double f = exp(la + (lb - la) * (double)i / (double)HOP);
            phase += f / SR;
            phase -= floor(phase);
            double th = 2.0 * PI * phase;
            double h = 0.47 * SR / f;
            if (h < 1.0) h = 1.0;
            double nh = floor(h);
            double d = 2.0 * sin(th * 0.5);
            double s = (fabs(d) < 1e-6) ? nh : (sin((nh + 0.5) * th) / d - 0.5);
            pulse[t * HOP + i] = (s + (h - nh) * cos((nh + 1.0) * th)) * sqrt(2.0 / h);
        }
    }

    double *out = (double *)malloc((size_t)len * sizeof(double));
    shape_filter(pulse, len, 512, 128, v, t_all, 0, out);

    double *noise = (double *)malloc((size_t)len * sizeof(double));
    double *hiss = (double *)malloc((size_t)len * sizeof(double));
    uint64_t rng = seed;
    rng_gauss(&rng, noise, len);
    shape_filter(noise, len, 256, 64, v, t_all, 1, hiss);

    for (int i = 0; i < len; i++) out[i] += hiss[i];
    free(pulse); free(noise); free(hiss);
    return out;
}

/* ---- Full synthesis ---- */

static double fade_fn(double z) {
    if (z < 0.0) z = 0.0;
    if (z > 1.0) z = 1.0;
    return 0.5 - 0.5 * cos(PI * z);
}

static float *synthesize(const int *ids, const int *pitch, int n_tok, float speed, int *out_len) {
    const int d = KOME_D;
    float *h = (float *)malloc((size_t)n_tok * d * sizeof(float));
    for (int i = 0; i < n_tok; i++) {
        for (int j = 0; j < d; j++) {
            h[i * d + j] = W_tok[ids[i] * d + j] + W_pit[pitch[i] * d + j] + W_v1[MIO_VOICE * d + j];
        }
    }
    float *e = (float *)malloc((size_t)n_tok * d * sizeof(float));
    rms_norm(h, e, n_tok, d);
    run_flow(W_enc_g, W_enc_b, W_enc_dw_0, W_enc_w1_0, W_enc_w2_0, KOME_EL, e, n_tok);

    float *u = (float *)malloc((size_t)n_tok * 2 * sizeof(float));
    matmul(e, n_tok, d, W_dur, 2, u);

    int *durs = (int *)malloc((size_t)n_tok * sizeof(int));
    int total_frames = 0;
    for (int i = 0; i < n_tok; i++) {
        int id = ids[i];
        int on = (id == 1 || id == 2 || id == 4 || id >= 8 || (u[i * 2 + 1] + W_durb[1] > 0.0f));
        int t = 0;
        if (on) {
            float val = u[i * 2] + W_durb[0];
            if (val < 0.0f) val = 0.0f;
            if (val > 6.0f) val = 6.0f;
            t = (int)lroundf(expm1f(val) / speed);
            if (t < 1) t = 1;
        }
        durs[i] = t;
        total_frames += t;
    }

    float *x = (float *)malloc((size_t)total_frames * d * sizeof(float));
    int frame = 0;
    for (int i = 0; i < n_tok; i++) {
        int t = durs[i];
        for (int k = 0; k < t; k++) {
            float r = ((float)k + 0.5f) / (float)t;
            int edge = k < (t - 1 - k) ? k : (t - 1 - k);
            if (edge > 8) edge = 8;
            float f[4] = { r, 1.0f - r, log1pf((float)t) / 4.0f, (float)edge / 8.0f };
            for (int j = 0; j < d; j++) {
                float pos = 0.0f;
                for (int q = 0; q < 4; q++) pos += f[q] * W_pos[q * d + j];
                x[frame * d + j] = e[i * d + j] + W_v2[MIO_VOICE * d + j] + pos;
            }
            frame++;
        }
    }

    float *dec_h = (float *)malloc((size_t)total_frames * d * sizeof(float));
    rms_norm(x, dec_h, total_frames, d);
    run_flow(W_dec_g, W_dec_b, W_dec_dw_0, W_dec_w1_0, W_dec_w2_0, KOME_DL, dec_h, total_frames);

    float *v = (float *)malloc((size_t)total_frames * KOME_OUT * sizeof(float));
    matmul(dec_h, total_frames, d, W_out, KOME_OUT, v);
    for (int i = 0; i < total_frames; i++) {
        float *row = v + i * KOME_OUT;
        for (int k = 0; k < KOME_OUT; k++) {
            row[k] = (row[k] + W_outb[k]) * W_std[k] + W_mean[k];
        }
        row[0] = MIO_MID + (row[0] - MIO_MID);
    }

    int len = 0;
    double *y = vocode(v, total_frames, 12345ULL, &len);
    float *pcm = (float *)malloc((size_t)len * sizeof(float));
    double a = (double)(durs[0] * HOP) / 4.0;
    double b = (double)(durs[n_tok - 1] * HOP) / 4.0;
    for (int i = 0; i < len; i++) {
        double g = fade_fn(((double)i - a) / a) * fade_fn(((double)len - b - (double)i) / b);
        pcm[i] = (float)(y[i] * g);
    }
    *out_len = len;
    printf("Synthesized %d tokens -> %d frames -> %d samples (%.2f sec)\n",
           n_tok, total_frames, len, (double)len / SR);

    free(h); free(e); free(u); free(durs); free(x); free(dec_h); free(v); free(y);
    return pcm;
}

static void write_wav(const char *path, const float *pcm, int len, int sr) {
    FILE *fp = fopen(path, "wb");
    if (!fp) { perror(path); exit(1); }
    uint32_t data_size = (uint32_t)len * 2;
    uint32_t riff_size = 36 + data_size;
    uint16_t fmt = 1, ch = 1, bits = 16, align = 2;
    uint32_t fmt_size = 16, sample_rate = (uint32_t)sr, byte_rate = (uint32_t)sr * 2;

    fwrite("RIFF", 1, 4, fp); fwrite(&riff_size, 4, 1, fp); fwrite("WAVE", 1, 4, fp);
    fwrite("fmt ", 1, 4, fp); fwrite(&fmt_size, 4, 1, fp); fwrite(&fmt, 2, 1, fp);
    fwrite(&ch, 2, 1, fp);    fwrite(&sample_rate, 4, 1, fp); fwrite(&byte_rate, 4, 1, fp);
    fwrite(&align, 2, 1, fp); fwrite(&bits, 2, 1, fp);
    fwrite("data", 1, 4, fp); fwrite(&data_size, 4, 1, fp);

    /* Normalize gently to avoid clipping */
    float peak = 0.0f;
    for (int i = 0; i < len; i++) {
        float a = fabsf(pcm[i]);
        if (a > peak) peak = a;
    }
    float gain = (peak > 0.95f) ? (0.95f / peak) : 1.0f;
    for (int i = 0; i < len; i++) {
        float s = pcm[i] * gain;
        if (s > 1.0f) s = 1.0f;
        if (s < -1.0f) s = -1.0f;
        int16_t v = (int16_t)(s * 32767.0f);
        fwrite(&v, 2, 1, fp);
    }
    fclose(fp);
    printf("Wrote %s (peak=%.3f, gain=%.3f)\n", path, peak, gain);
}

/* Parse "h/1 a/1 j/2 i/2 m/2 e/2 m/3 a/3 sh/1 I/1 t/1 e/1" */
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
    const char *out_path = (argc > 1) ? argv[1] : "out_ref.wav";
    /* 「はじめまして。わたしは、とてもちいさなおんせいごうせいです。」 */
    const char *sample = (argc > 2) ? argv[2] :
        "h/1 a/1 j/2 i/2 m/2 e/2 m/3 a/3 sh/1 I/1 t/1 e/1 _/0 "
        "w/1 a/1 t/2 a/2 sh/2 i/2 w/2 a/2 _/0 "
        "t/1 o/1 t/2 e/2 m/2 o/2 <sp>/0 "
        "ch/1 i/1 i/2 s/2 a/2 n/2 a/2 <sp>/0 "
        "o/1 N/2 s/2 e/2 e/2 g/3 o/3 o/1 s/1 e/1 e/1 d/1 e/1 s/1 U/1";

    int ids[256], pitch[256];
    int n = parse_phonemes(sample, ids, pitch, 256);
    int len = 0;
    float *pcm = synthesize(ids, pitch, n, 1.0f, &len);
    write_wav(out_path, pcm, len, (int)SR);
    free(pcm);
    return 0;
}
