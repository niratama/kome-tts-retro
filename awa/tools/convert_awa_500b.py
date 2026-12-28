#!/usr/bin/env python3
"""
Decode awa-voice-500b.a5hf (A5HF 500 B Tied-Sign Hopfield FFN) and generate
fixed-point C header awa/src/awa_model_500b.h for MC68000 / X68000.
"""
import math
import os
import struct

from convert_awa_model import (
    VOCAB, N_BASE, N_ART, N_PROS, LOG_STEP_B,
    f16_to_f32, build_cdf, range_decode, build_articulatory, expand_base_dur,
    q16, fmt_arr,
)
from convert_awa_754b import build_analytic_spectral_prior

HF_CFG = [
    dict(tied=True,  D=16, H=28, art_r=5, pr_r=3),  # O1_tied_d16_h28
    dict(tied=True,  D=14, H=24, art_r=5, pr_r=3),  # O2_tied_d14_h24 (500 B flagship!)
    dict(tied=False, D=12, H=16, art_r=5, pr_r=3),  # O3_untied_d12_h16
]


def load_a5hf(path):
    data = open(path, 'rb').read()
    assert data[:4] == b'A5HF', f"Expected A5HF, got {data[:4]}"
    aid = data[4]
    hc = HF_CFG[aid]
    D, H, art_r, pr_r = hc['D'], hc['H'], hc['art_r'], hc['pr_r']
    c = dict(sep=False, D=D, eh=H, dh=H, el=4, dl=8, ek=7, dk=7, gb_r=6, ch=18, cn=10, n_phase=12)
    nl = c['el'] + c['dl']
    ch, cn = c['ch'], c['cn']

    at = 5
    def rd_u16():
        nonlocal at
        v = struct.unpack_from('<H', data, at)[0]
        at += 2
        return v
    def rd_i8():
        nonlocal at
        v = struct.unpack_from('<b', data, at)[0]
        at += 1
        return v

    durb = [f16_to_f32(rd_u16()), f16_to_f32(rd_u16())]
    f0_bias = f16_to_f32(rd_u16())
    mcep_dc = [f16_to_f32(rd_u16()), f16_to_f32(rd_u16())]
    f0_tau = [rd_i8() * (4.0 / 127.0), rd_i8() * (4.0 / 127.0)]
    alpha_prior = [max(-1.5, min(1.5, rd_i8() * (1.5 / 127.0))),
                   max(-1.5, min(1.5, rd_i8() * (1.5 / 127.0)))]
    alpha_pros = [max(-2.0, min(2.0, rd_i8() * (2.0 / 127.0))),
                  max(-2.0, min(2.0, rd_i8() * (2.0 / 127.0)))]
    psc = f16_to_f32(rd_u16())
    glottal_phase = [0.0] * 12
    for i in range(0, 12, 2):
        b = data[at]; at += 1
        glottal_phase[i]     = ((b & 0x0F) - 8) * psc
        glottal_phase[i + 1] = (((b >> 4) & 0x0F) - 8) * psc

    ts = [
        # Group 0 (dense heads)
        ('mcep_ac', ch + cn, 1, 1, 0, -1),
        ('f0_lin', N_PROS, 3, 1, 0, -1),
        ('dw', D, 1, c['dk'], 0, -1),
        ('film_w', 3, 2 * D, 1, 0, -1),
        ('pos', 4, D, 1, 0, -1),
        ('dur_w', D, 2, 1, 0, -1),
        ('f0_h', D, 3, 1, 0, -1),
        ('f0_d', D, 1, 1, 0, -1),
    ]
    if hc['tied']:
        ts.append(('ffn_s', H, 1, 1, 0, -1))
    # Group 1 (5-bit sparse matrices)
    ts += [
        ('art_u', N_ART, art_r, 1, 1, -1),
        ('art_v', art_r, D, 1, 1, -1),
        ('pros_u', N_PROS, pr_r, 1, 1, -1),
        ('pros_v', pr_r, D, 1, 1, -1),
        ('w1', D, H, 1, 1, -1),
    ]
    if not hc['tied']:
        ts.append(('w2', H, D, 1, 1, -1))
    ts += [
        ('out_v', D, ch, 1, 1, 0),  # 4-bit delta-packed per-channel scales!
        ('out_n', D, cn, 1, 1, -1),
    ]

    scales = {}
    n_syms = [0, 0]
    for name, d0, d1, d2, grp, dim in ts:
        if dim < 0:
            sc = [math.exp(rd_i8() * LOG_STEP_B)]
        else:
            base = rd_i8()
            nch = d1 * d2
            sc = []
            for _ in range(0, nch, 2):
                b = data[at]; at += 1
                sc.append(math.exp((base + (b & 0x0F) - 8) * LOG_STEP_B))
                sc.append(math.exp((base + ((b >> 4) & 0x0F) - 8) * LOG_STEP_B))
        scales[name] = sc
        n_syms[grp] += d0 * d1 * d2

    p0_0, b_0, p0_1, b_1 = data[at], data[at + 1], data[at + 2], data[at + 3]
    at += 4
    len0 = rd_u16()
    cdf0 = build_cdf(p0_0, b_0)
    cdf1 = build_cdf(p0_1, b_1)
    syms0 = range_decode(data[at:at + len0], n_syms[0], cdf0)
    syms1 = range_decode(data[at + len0:], n_syms[1], cdf1)

    sp = [0, 0]
    tensors = {}
    qsyms = {}
    for name, d0, d1, d2, grp, dim in ts:
        cnt = d0 * d1 * d2
        sy = syms0 if grp == 0 else syms1
        q = sy[sp[grp]:sp[grp] + cnt]
        sp[grp] += cnt
        sc = scales[name]
        vals = [q[idx] * (sc[0] if dim < 0 else sc[idx % (d1 * d2)]) for idx in range(cnt)]
        tensors[name] = vals
        qsyms[name] = q
        nz = sum(1 for x in q if x != 0)
        mx = max((abs(x) for x in vals), default=0.0)
        print(f"  {name:10s}: shape=({d0:2d},{d1:2d},{d2:2d}) cnt={cnt:4d} nz={nz:4d} ({100*nz/cnt:5.1f}%) max={mx:.4f}")

    # 1. Fold art_u @ art_v -> art_proj, pros_u @ pros_v -> pros_proj
    art_u, art_v = tensors['art_u'], tensors['art_v']
    art_proj = [sum(art_u[i * art_r + r] * art_v[r * D + d] for r in range(art_r))
                for i in range(N_ART) for d in range(D)]
    pros_u, pros_v = tensors['pros_u'], tensors['pros_v']
    pros_proj = [sum(pros_u[i * pr_r + r] * pros_v[r * D + d] for r in range(pr_r))
                 for i in range(N_PROS) for d in range(D)]

    # 2. Fold Tied-Sign Hopfield FFN (ffn_s * w1^T) -> w2 (H x D)
    if hc['tied']:
        ffn_s = tensors['ffn_s']
        w1 = tensors['w1']
        w2 = [ffn_s[j] * w1[d * H + j] for j in range(H) for d in range(D)]
    else:
        w2 = tensors['w2']
    tensors['w2'] = w2

    # 3. Fold 0-byte Chebyshev L_emb (12x3) & film_w (3x2D) -> gb_g, gb_b
    film_w = tensors['film_w']
    gb_g, gb_b = [], []
    for l in range(nl):
        tv = -1.0 + 2.0 * l / (nl - 1)
        c0, c1, c2 = 1.0, tv, 2.0 * tv * tv - 1.0
        for d in range(D):
            g = c0 * film_w[0 * (2 * D) + d] + c1 * film_w[1 * (2 * D) + d] + c2 * film_w[2 * (2 * D) + d]
            b = c0 * film_w[0 * (2 * D) + D + d] + c1 * film_w[1 * (2 * D) + D + d] + c2 * film_w[2 * (2 * D) + D + d]
            gb_g.append(1.0 + g)
            gb_b.append(b)

    # 4. Fold 0-byte duration prior & pre-pause hold -> base_dur, dur_lin
    base_dur = [-0.60] * N_BASE
    base_dur[0] = base_dur[1] = 1.05
    base_dur[2] = -0.20
    base_dur[3] = base_dur[4] = base_dur[5] = 1.70
    for v in range(6, 11):
        base_dur[v] = 0.60
    for idx in (13, 18, 25, 30, 31, 32):
        base_dur[idx] = -0.48
    base_dur[28] = base_dur[29] = 0.35
    base_dur[33] = -0.20
    base_dur[34] = base_dur[35] = 0.0
    dur_lin = [0.0] * (N_PROS * 2)
    dur_lin[12 * 2 + 0] = alpha_pros[1]

    # 5. Fold 0-byte Fujisaki F0 prior linearly into f0_lin (16 x 3) -> ZERO runtime overhead!
    f0_lin = list(tensors['f0_lin'])
    ap0 = alpha_pros[0]
    for k in range(3):
        f0_lin[4 * 3 + k] += ap0 * (-0.14)
        f0_lin[8 * 3 + k] += ap0 * (-0.12)
        f0_lin[9 * 3 + k] += ap0 * (-0.08)
    f0_lin[1 * 3 + 0] += ap0 * (-0.08); f0_lin[2 * 3 + 0] += ap0 * (0.10); f0_lin[3 * 3 + 0] += ap0 * (0.16)
    f0_lin[1 * 3 + 1] += ap0 * (-0.08); f0_lin[2 * 3 + 1] += ap0 * (0.12); f0_lin[3 * 3 + 1] += ap0 * (0.14); f0_lin[10 * 3 + 1] += ap0 * (0.4 * 0.28)
    f0_lin[1 * 3 + 2] += ap0 * (-0.09); f0_lin[2 * 3 + 2] += ap0 * (0.10); f0_lin[3 * 3 + 2] += ap0 * (-0.04); f0_lin[10 * 3 + 2] += ap0 * (0.28)
    tensors['f0_lin'] = f0_lin
    tensors['dur_lin'] = dur_lin
    tensors['base_dur'] = base_dur

    # 6. Fold mcep_ac * scale_mu + mcep_dc -> mcep_mean
    mcep_ac = tensors['mcep_ac']
    mcep_mean = [0.0] * (ch + cn)
    for k in range(ch):
        sc = 3.0 if k == 0 else (1.5 / (1.0 + 0.25 * k))
        mcep_mean[k] = mcep_ac[k] * sc + (mcep_dc[0] if k == 0 else 0.0)
    for k in range(cn):
        sc = 2.5 if k == 0 else (1.2 / (1.0 + 0.28 * k))
        mcep_mean[ch + k] = mcep_ac[ch + k] * sc + (mcep_dc[1] if k == 0 else 0.0)

    prior_h, prior_n = build_analytic_spectral_prior(ch, cn)
    prior_h_scaled = [x * alpha_prior[0] for x in prior_h]
    prior_n_scaled = [x * alpha_prior[1] for x in prior_n]

    return dict(
        c=c, durb=durb, f0_bias=f0_bias, f0_tau=f0_tau,
        alpha_prior=alpha_prior, alpha_pros=alpha_pros,
        mcep_mean=mcep_mean, glottal_phase=glottal_phase,
        art_proj=art_proj, pros_proj=pros_proj, gb_g=gb_g, gb_b=gb_b,
        prior_h=prior_h_scaled, prior_n=prior_n_scaled,
        tensors=tensors, qsyms=qsyms, scales=scales,
    )


def main():
    m = load_a5hf("awa/models/awa-voice-500b.a5hf")
    c = m['c']
    D, H, nl = c['D'], c['dh'], c['el'] + c['dl']
    ch, cn = c['ch'], c['cn']
    t = m['tensors']
    q = m['qsyms']
    sc = m['scales']

    # Precompute art_emb[56][D] = art @ art_proj
    art = build_articulatory()
    art_proj = m['art_proj']
    art_emb = [sum(art[i][j] * art_proj[j * D + d] for j in range(N_ART))
               for i in range(VOCAB) for d in range(D)]

    # Precompute base_dur[56] + durb[0]
    bd56 = [x + m['durb'][0] for x in expand_base_dur(t['base_dur'])]

    # Precompute F0 smoothing kernel (11 taps)
    def softplus_clamp(x):
        v = x if x > 20.0 else math.log1p(math.exp(x))
        return max(0.15, min(5.0, v))
    tf = softplus_clamp(m['f0_tau'][0])
    tb = softplus_clamp(m['f0_tau'][1])
    kern = [math.exp(-(5 - k) / tf) for k in range(5)] + [1.0] + [math.exp(-(k + 1) / tb) for k in range(5)]
    ksum = sum(kern)
    kern = [x / ksum for x in kern]

    # Fold spectral output scaling into out_v, out_n
    out_v_folded = [t['out_v'][d * ch + k] * (3.0 if k == 0 else (1.5 / (1.0 + 0.25 * k)))
                    for d in range(D) for k in range(ch)]
    out_n_folded = [t['out_n'][d * cn + k] * (2.5 if k == 0 else (1.2 / (1.0 + 0.28 * k)))
                    for d in range(D) for k in range(cn)]

    # Glottal phase pre-divided by (1 + (i+1)/4)
    gphase = [m['glottal_phase'][i] / (1.0 + (i + 1) / 4.0) for i in range(c['n_phase'])]

    # Sparse (byte_off, weight) lists for w1 (exact 5-bit qsyms) and w2 (7-bit per-col quantized Hopfield product)
    def build_sparse_q(qmat, rows, cols):
        cnts, pairs = [], []
        for j in range(cols):
            c_nz = 0
            for i in range(rows):
                w = qmat[i * cols + j]
                if w != 0:
                    pairs.append(i * 2)
                    pairs.append(w)
                    c_nz += 1
            cnts.append(c_nz)
        return cnts, pairs

    w1_cnt, w1_sp = build_sparse_q(q['w1'], D, H)

    # Quantize folded w2 (H x D) per-output-column to 5-bit [-15..15] (matches run_stack_q10 headroom!)
    w2_f = t['w2']
    w2_cnt, w2_sp, w2_sc_vec = [], [], []
    for d in range(D):
        col = [w2_f[j * D + d] for j in range(H)]
        mx = max((abs(v) for v in col), default=0.0)
        s = (mx / 15.0) if mx > 1e-9 else 0.0
        w2_sc_vec.append(s)
        c_nz = 0
        for j in range(H):
            qw = int(round(col[j] / s)) if mx > 1e-9 else 0
            qw = max(-15, min(15, qw))
            if qw != 0:
                w2_sp.append(j * 2)
                w2_sp.append(qw)
                c_nz += 1
        w2_cnt.append(c_nz)

    # 15.625 kHz Mel-DCT -> minphase cepstrum bases for HQ-FFT mode (ch=18 -> 80, cn=10 -> 48)
    mel_max = math.log1p(12000.0 / 700.0)
    def build_cep_basis_flat(ch_cnt, n_fft, q_cut, fmax=7812.5):
        h = n_fft // 2
        b_mat = [[math.cos(k * (math.log1p((fmax * i / h) / 700.0) / mel_max) * math.pi)
                  for i in range(h + 1)] for k in range(ch_cnt)]
        out = []
        for qq in range(q_cut):
            for k in range(ch_cnt):
                b = b_mat[k]
                s = b[0] + b[h] * (1.0 if qq % 2 == 0 else -1.0)
                for i in range(1, h):
                    s += 2.0 * b[i] * math.cos(2.0 * math.pi * qq * i / n_fft)
                cv = s / n_fft
                if 0 < qq < h:
                    cv *= 2.0
                out.append(cv)
        return out

    cbh15 = build_cep_basis_flat(ch, 256, 80, 7812.5)
    cbn15 = build_cep_basis_flat(cn, 128, 48, 7812.5)

    lines = [
        "/* Auto-generated by awa/tools/convert_awa_500b.py from awa-voice-500b.a5hf (500 B) */",
        "#ifndef AWA_MODEL_500B_H",
        "#define AWA_MODEL_500B_H",
        "#include <stdint.h>",
        "",
        f"#define A5HF_D        {D}",
        f"#define A5HF_H        {H}",
        f"#define A5HF_EL       {c['el']}",
        f"#define A5HF_DL       {c['dl']}",
        f"#define A5HF_NL       {nl}",
        f"#define A5HF_K        {c['dk']}",
        f"#define A5HF_CH       {ch}",
        f"#define A5HF_CN       {cn}",
        f"#define A5HF_NPHASE   {c['n_phase']}",
        f"#define A5HF_DURB1_Q12   {int(round(m['durb'][1] * 4096))}",
        f"#define A5HF_F0_BIAS_Q12 {int(round(m['f0_bias'] * 4096))}",
        f"#define A5HF_W1_SC_Q14   {int(round(sc['w1'][0] * 16384))}",
        "",
        fmt_arr("int16_t", "A5HF_ART_EMB_Q12", q16(art_emb, 12)),
        fmt_arr("int16_t", "A5HF_PROS_PROJ_Q12", q16(m['pros_proj'], 12)),
        fmt_arr("int16_t", "A5HF_GB_G_Q12", q16(m['gb_g'], 12)),
        fmt_arr("int16_t", "A5HF_GB_B_Q12", q16(m['gb_b'], 12)),
        fmt_arr("int16_t", "A5HF_BASE_DUR_Q12", q16(bd56, 12)),
        fmt_arr("int16_t", "A5HF_DUR_W_Q12", q16(t['dur_w'], 12)),
        fmt_arr("int16_t", "A5HF_DUR_LIN_Q12", q16(t['dur_lin'], 12)),
        fmt_arr("int16_t", "A5HF_POS_Q12", q16(t['pos'], 12)),
        fmt_arr("int16_t", "A5HF_F0_H_Q12", q16(t['f0_h'], 12)),
        fmt_arr("int16_t", "A5HF_F0_LIN_Q12", q16(t['f0_lin'], 12)),
        fmt_arr("int16_t", "A5HF_F0_D_Q12", q16(t['f0_d'], 12)),
        fmt_arr("int16_t", "A5HF_F0_KERN_Q14", q16(kern, 14)),
        fmt_arr("int16_t", "A5HF_OUT_V_Q12", q16(out_v_folded, 12)),
        fmt_arr("int16_t", "A5HF_OUT_N_Q12", q16(out_n_folded, 12)),
        fmt_arr("int16_t", "A5HF_MCEP_MEAN_Q10", q16(m['mcep_mean'], 10)),
        fmt_arr("int16_t", "A5HF_GPHASE_Q12", q16(gphase, 12)),
        "",
        "/* Shared ConvNeXt weights (Encoder 4 loops + Decoder 8 loops, Hopfield w2 folded) */",
        fmt_arr("int16_t", "A5HF_DW_Q12", q16(t['dw'], 12)),
        fmt_arr("uint8_t", "A5HF_W1_CNT", w1_cnt),
        fmt_arr("int8_t",  "A5HF_W1_SP",  w1_sp),
        fmt_arr("uint8_t", "A5HF_W2_CNT", w2_cnt),
        fmt_arr("int8_t",  "A5HF_W2_SP",  w2_sp),
        fmt_arr("int16_t", "A5HF_W2_SC_Q14", q16(w2_sc_vec, 14)),
        "",
        "/* Pre-scaled analytic physical spectral prior (alpha_prior * prior) in Q10 */",
        fmt_arr("int16_t", "A5HF_PRIOR_H_Q10", q16(m['prior_h'], 10)),
        fmt_arr("int16_t", "A5HF_PRIOR_N_Q10", q16(m['prior_n'], 10)),
        "",
        "/* 15.625 kHz Mel-DCT -> minphase cepstrum bases (Q13) for HQ-FFT mode */",
        fmt_arr("int16_t", "A5HF_CBH15_Q13", q16(cbh15, 13)),
        fmt_arr("int16_t", "A5HF_CBN15_Q13", q16(cbn15, 13)),
        "",
        "#endif /* AWA_MODEL_500B_H */",
        "",
    ]
    out_path = "awa/src/awa_model_500b.h"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out_path} ({os.path.getsize(out_path)} bytes), alpha_prior={m['alpha_prior']}, alpha_pros={m['alpha_pros']}")


if __name__ == "__main__":
    main()
