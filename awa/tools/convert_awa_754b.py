#!/usr/bin/env python3
"""
Decode awa-voice-754b.a5v2 (A5V2) and generate fixed-point C header awa/src/awa_model_754b.h
for MC68000 / X68000 (supports both HQ 15.625 kHz Real-FFT and Fast Zero-FFT vocoders).
"""
import math
import os
import struct

from convert_awa_model import (
    VOCAB, N_BASE, N_ART, N_PROS, QMAX, N_SYM, CDF_TOT, LOG_STEP_B,
    f16_to_f32, build_cdf, range_decode, build_articulatory, expand_base_dur,
    q16, fmt_arr,
)

A5_CFG = [
    dict(sep=False, D=12, eh=20, dh=20, el=4, dl=8, ek=7, dk=7, gb_r=3, ch=18, cn=10, n_phase=12),
    dict(sep=False, D=14, eh=24, dh=24, el=4, dl=8, ek=7, dk=7, gb_r=4, ch=20, cn=10, n_phase=12),
    dict(sep=False, D=16, eh=28, dh=28, el=4, dl=8, ek=7, dk=7, gb_r=4, ch=20, cn=12, n_phase=12),
]

def build_analytic_spectral_prior(ch, cn):
    mel_max = math.log1p(12000.0 / 700.0)
    def hz_to_mn(hz):
        return math.log1p(hz / 700.0) / mel_max
    def bump(hz, c_hz, bw, amp):
        d = (hz_to_mn(hz) - hz_to_mn(c_hz)) / bw
        return amp * math.exp(-0.5 * d * d)
    def solve_pinv(K, M, B):
        # B is K x M; returns Bpinv = (B @ B^T)^-1 @ B (K x M)
        A = [[0.0] * (2 * K) for _ in range(K)]
        for i in range(K):
            for j in range(K):
                A[i][j] = sum(B[i][m] * B[j][m] for m in range(M))
            A[i][K + i] = 1.0
        for i in range(K):
            piv = A[i][i]
            for j in range(2 * K):
                A[i][j] /= piv
            for r in range(K):
                if r != i:
                    f = A[r][i]
                    for j in range(2 * K):
                        A[r][j] -= f * A[i][j]
        Bpinv = [[0.0] * M for _ in range(K)]
        for i in range(K):
            for m in range(M):
                Bpinv[i][m] = sum(A[i][K + j] * B[j][m] for j in range(K))
        return Bpinv

    hz_h = [700.0 * math.expm1(mel_max * m / 63.0) for m in range(64)]
    mh_n = [m / 63.0 for m in range(64)]
    Bh = [[math.cos(k * mh_n[m] * math.pi) for m in range(64)] for k in range(ch)]
    hz_n = [700.0 * math.expm1(mel_max * m / 31.0) for m in range(32)]
    mn_n = [m / 31.0 for m in range(32)]
    Bn = [[math.cos(k * mn_n[m] * math.pi) for m in range(32)] for k in range(cn)]
    Bh_pinv = solve_pinv(ch, 64, Bh)
    Bn_pinv = solve_pinv(cn, 32, Bn)

    sh = [[0.0] * 64 for _ in range(VOCAB)]
    sn = [[0.0] * 32 for _ in range(VOCAB)]
    for idx in (0, 1, 2, 3, 4, 5, 6, 7, 36):
        sh[idx] = [-5.5] * 64
        sn[idx] = [-4.5] * 32
    VF = [(820, 1400, 2850), (320, 2550, 3300), (370, 1450, 2650), (540, 2150, 2950), (520, 980, 2750)]
    for v in range(5):
        vid = 8 + v
        for m in range(64):
            sh[vid][m] = (1.6 - 3.6 * mh_n[m]
                          + bump(hz_h[m], VF[v][0], 0.065, 2.2)
                          + bump(hz_h[m], VF[v][1], 0.075, 1.7)
                          + bump(hz_h[m], VF[v][2], 0.08, 0.9))
            sh[vid + 5][m] = -4.0
        for m in range(32):
            sn[vid][m] = -1.8 + 0.8 * mn_n[m] + bump(hz_n[m], VF[v][1], 0.12, 0.7)
            sn[vid + 5][m] = (-1.2 + 1.2 * mn_n[m]
                              + bump(hz_n[m], VF[v][1], 0.12, 1.4)
                              + bump(hz_n[m], VF[v][2], 0.12, 1.0))
    for idx in (24, 28, 35, 45, 46):
        for m in range(64):
            sh[idx][m] = 1.0 - 4.8 * mh_n[m] + bump(hz_h[m], 300, 0.08, 2.2) + bump(hz_h[m], 1200, 0.10, 0.8)
        for m in range(32):
            sn[idx][m] = -2.8 - 0.5 * mn_n[m]
    for idx in (29, 30, 31, 47):
        for m in range(64):
            sh[idx][m] = 0.8 - 3.8 * mh_n[m] + bump(hz_h[m], 420, 0.09, 1.5) + bump(hz_h[m], 1650, 0.11, 1.1)
        for m in range(32):
            sn[idx][m] = -2.2 + 0.3 * mn_n[m]
    for idx in (19, 21, 23, 26, 33, 34, 41, 43, 50, 52):
        ff = 5200.0 if idx == 21 else (3600.0 if idx == 33 else 2200.0)
        for m in range(64):
            sh[idx][m] = -0.8 - 4.2 * mh_n[m] + bump(hz_h[m], 280, 0.09, 1.6)
        for m in range(32):
            sn[idx][m] = -1.6 + bump(hz_n[m], ff, 0.14, 1.8)
    for idx in (18, 22, 27, 40, 44, 49, 51):
        bf = 2600.0 if idx in (18, 40, 51) else (4200.0 if idx in (22, 49) else 1500.0)
        for m in range(64):
            sh[idx][m] = -4.2
        for m in range(32):
            sn[idx][m] = -1.4 + bump(hz_n[m], bf, 0.16, 1.8)
    for idx, cf in ((20, 6800), (39, 6200), (37, 3800), (38, 4000), (25, 2200), (42, 3200), (32, 2600), (48, 3000)):
        for m in range(64):
            sh[idx][m] = -4.6
        for m in range(32):
            sn[idx][m] = -1.0 + 1.0 * mn_n[m] + bump(hz_n[m], cf, 0.15, 2.8)

    prior_h = [0.0] * (VOCAB * ch)
    for k in range(ch):
        vals = [sum(sh[idx][m] * Bh_pinv[k][m] for m in range(64)) for idx in range(VOCAB)]
        mean = sum(vals) / VOCAB
        for idx in range(VOCAB):
            prior_h[idx * ch + k] = vals[idx] - mean

    prior_n = [0.0] * (VOCAB * cn)
    for k in range(cn):
        vals = [sum(sn[idx][m] * Bn_pinv[k][m] for m in range(32)) for idx in range(VOCAB)]
        mean = sum(vals) / VOCAB
        for idx in range(VOCAB):
            prior_n[idx * cn + k] = vals[idx] - mean

    return prior_h, prior_n


def load_a5v2(path):
    data = open(path, 'rb').read()
    assert data[:4] == b'A5V2', f"Expected A5V2, got {data[:4]}"
    aid = data[4]
    c = A5_CFG[aid]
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
    psc = f16_to_f32(rd_u16())
    glottal_phase = [0.0] * 12
    for i in range(0, 12, 2):
        b = data[at]; at += 1
        glottal_phase[i]     = ((b & 0x0F) - 8) * psc
        glottal_phase[i + 1] = (((b >> 4) & 0x0F) - 8) * psc

    D, H, nl, pr_r = c['D'], c['dh'], c['el'] + c['dl'], 4
    ch, cn = c['ch'], c['cn']
    ts = [
        # Group 0 (dense heads)
        ('mcep_ac', ch + cn, 1, 1, 0, -1),
        ('base_dur', N_BASE, 1, 1, 0, -1),
        ('f0_lin', N_PROS, 3, 1, 0, -1),
        ('dur_lin', N_PROS, 2, 1, 0, -1),
        ('dw', D, 1, c['dk'], 0, -1),
        ('gb_u', nl * 2, c['gb_r'], 1, 0, -1),
        ('gb_v', c['gb_r'], D, 1, 0, -1),
        ('pos', 4, D, 1, 0, -1),
        ('dur_w', D, 2, 1, 0, -1),
        ('f0_h', D, 3, 1, 0, -1),
        ('f0_d', D, 1, 1, 0, -1),
        # Group 1 (sparse matrices)
        ('art_proj', N_ART, D, 1, 1, -1),
        ('pros_u', N_PROS, pr_r, 1, 1, -1),
        ('pros_v', pr_r, D, 1, 1, -1),
        ('w1', D, H, 1, 1, -1),
        ('w2', H, D, 1, 1, -1),
        ('out_v', D, ch, 1, 1, 0),
        ('out_n', D, cn, 1, 1, -1),
    ]

    scales = {}
    n_syms = [0, 0]
    for name, d0, d1, d2, grp, dim in ts:
        nsc = 1 if dim < 0 else (d1 * d2)
        sc = [math.exp(rd_i8() * LOG_STEP_B) for _ in range(nsc)]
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

    # Fold mcep_ac * scale_mu + mcep_dc into mcep_mean
    mcep_ac = tensors['mcep_ac']
    mcep_mean = [0.0] * (ch + cn)
    for k in range(ch):
        sc = 3.0 if k == 0 else (1.5 / (1.0 + 0.25 * k))
        mcep_mean[k] = mcep_ac[k] * sc + (mcep_dc[0] if k == 0 else 0.0)
    for k in range(cn):
        sc = 2.5 if k == 0 else (1.2 / (1.0 + 0.28 * k))
        mcep_mean[ch + k] = mcep_ac[ch + k] * sc + (mcep_dc[1] if k == 0 else 0.0)

    # Fold pros_u @ pros_v -> pros_proj
    pros_u, pros_v = tensors['pros_u'], tensors['pros_v']
    pros_proj = [sum(pros_u[i * pr_r + r] * pros_v[r * D + d] for r in range(pr_r))
                 for i in range(N_PROS) for d in range(D)]

    prior_h, prior_n = build_analytic_spectral_prior(ch, cn)
    prior_h_scaled = [x * alpha_prior[0] for x in prior_h]
    prior_n_scaled = [x * alpha_prior[1] for x in prior_n]

    return dict(
        c=c, durb=durb, f0_bias=f0_bias, f0_tau=f0_tau,
        alpha_prior=alpha_prior, mcep_mean=mcep_mean, glottal_phase=glottal_phase,
        pros_proj=pros_proj, prior_h=prior_h_scaled, prior_n=prior_n_scaled,
        tensors=tensors, qsyms=qsyms, scales=scales,
    )


def main():
    m = load_a5v2("awa/models/awa-voice-754b.a5v2")
    c = m['c']
    D, H, nl = c['D'], c['dh'], c['el'] + c['dl']
    ch, cn = c['ch'], c['cn']
    t = m['tensors']
    q = m['qsyms']
    sc = m['scales']

    # Precompute art_emb[56][D] = art @ art_proj
    art = build_articulatory()
    art_proj = t['art_proj']
    art_emb = [sum(art[i][j] * art_proj[j * D + d] for j in range(N_ART))
               for i in range(VOCAB) for d in range(D)]

    # Precompute gb_g = 1 + gb[0..nl-1], gb_b = gb[nl..2*nl-1]
    gb_u, gb_v, r = t['gb_u'], t['gb_v'], c['gb_r']
    gb = [sum(gb_u[i * r + k] * gb_v[k * D + d] for k in range(r))
          for i in range(2 * nl) for d in range(D)]
    gb_g = [1.0 + gb[i * D + d] for i in range(nl) for d in range(D)]
    gb_b = [gb[(nl + i) * D + d] for i in range(nl) for d in range(D)]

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

    # Sparse (byte_off, weight) lists for shared ConvNeXt w1(D x H) and w2(H x D)
    def build_sparse(qmat, rows, cols):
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

    w1_cnt, w1_sp = build_sparse(q['w1'], D, H)
    w2_cnt, w2_sp = build_sparse(q['w2'], H, D)
    w2_sc_vec = [sc['w2'][0]] * D

    # 15.625 kHz Mel-DCT -> minphase cepstrum bases for HQ-FFT mode (ch=20 -> 80, cn=12 -> 48)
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
        "/* Auto-generated by awa/tools/convert_awa_754b.py from awa-voice-754b.a5v2 (754 B) */",
        "#ifndef AWA_MODEL_754B_H",
        "#define AWA_MODEL_754B_H",
        "#include <stdint.h>",
        "",
        f"#define A5_D        {D}",
        f"#define A5_H        {H}",
        f"#define A5_EL       {c['el']}",
        f"#define A5_DL       {c['dl']}",
        f"#define A5_NL       {nl}",
        f"#define A5_K        {c['dk']}",
        f"#define A5_CH       {ch}",
        f"#define A5_CN       {cn}",
        f"#define A5_NPHASE   {c['n_phase']}",
        f"#define A5_DURB1_Q12   {int(round(m['durb'][1] * 4096))}",
        f"#define A5_F0_BIAS_Q12 {int(round(m['f0_bias'] * 4096))}",
        f"#define A5_W1_SC_Q14   {int(round(sc['w1'][0] * 16384))}",
        "",
        fmt_arr("int16_t", "A5_ART_EMB_Q12", q16(art_emb, 12)),
        fmt_arr("int16_t", "A5_PROS_PROJ_Q12", q16(m['pros_proj'], 12)),
        fmt_arr("int16_t", "A5_GB_G_Q12", q16(gb_g, 12)),
        fmt_arr("int16_t", "A5_GB_B_Q12", q16(gb_b, 12)),
        fmt_arr("int16_t", "A5_BASE_DUR_Q12", q16(bd56, 12)),
        fmt_arr("int16_t", "A5_DUR_W_Q12", q16(t['dur_w'], 12)),
        fmt_arr("int16_t", "A5_DUR_LIN_Q12", q16(t['dur_lin'], 12)),
        fmt_arr("int16_t", "A5_POS_Q12", q16(t['pos'], 12)),
        fmt_arr("int16_t", "A5_F0_H_Q12", q16(t['f0_h'], 12)),
        fmt_arr("int16_t", "A5_F0_LIN_Q12", q16(t['f0_lin'], 12)),
        fmt_arr("int16_t", "A5_F0_D_Q12", q16(t['f0_d'], 12)),
        fmt_arr("int16_t", "A5_F0_KERN_Q14", q16(kern, 14)),
        fmt_arr("int16_t", "A5_OUT_V_Q12", q16(out_v_folded, 12)),
        fmt_arr("int16_t", "A5_OUT_N_Q12", q16(out_n_folded, 12)),
        fmt_arr("int16_t", "A5_MCEP_MEAN_Q10", q16(m['mcep_mean'], 10)),
        fmt_arr("int16_t", "A5_GPHASE_Q12", q16(gphase, 12)),
        "",
        "/* Shared ConvNeXt weights (Encoder 4 loops + Decoder 8 loops) */",
        fmt_arr("int16_t", "A5_DW_Q12", q16(t['dw'], 12)),
        fmt_arr("uint8_t", "A5_W1_CNT", w1_cnt),
        fmt_arr("int8_t",  "A5_W1_SP",  w1_sp),
        fmt_arr("uint8_t", "A5_W2_CNT", w2_cnt),
        fmt_arr("int8_t",  "A5_W2_SP",  w2_sp),
        fmt_arr("int16_t", "A5_W2_SC_Q14", q16(w2_sc_vec, 14)),
        "",
        "/* Pre-scaled analytic physical spectral prior (alpha_prior * prior) in Q10 */",
        fmt_arr("int16_t", "A5_PRIOR_H_Q10", q16(m['prior_h'], 10)),
        fmt_arr("int16_t", "A5_PRIOR_N_Q10", q16(m['prior_n'], 10)),
        "",
        "/* 15.625 kHz Mel-DCT -> minphase cepstrum bases (Q13) for HQ-FFT mode */",
        fmt_arr("int16_t", "A5_CBH15_Q13", q16(cbh15, 13)),
        fmt_arr("int16_t", "A5_CBN15_Q13", q16(cbn15, 13)),
        "",
        "#endif /* AWA_MODEL_754B_H */",
        "",
    ]
    out_path = "awa/src/awa_model_754b.h"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out_path} ({os.path.getsize(out_path)} bytes), alpha_prior={m['alpha_prior']}")

if __name__ == "__main__":
    main()
