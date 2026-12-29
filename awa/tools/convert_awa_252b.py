#!/usr/bin/env python3
"""
Decode awa-voice-252b.a26 (A26 252 B Physics-First CABAC) and generate
fixed-point C header awa/src/awa_model_252b.h for MC68000 / X68000.
"""
import math
import os
import struct

from convert_awa_model import (
    VOCAB, N_BASE, N_ART, N_PROS, QMAX, N_SYM, CDF_TOT, LOG_STEP_B,
    build_cdf, build_articulatory, expand_base_dur, q16, fmt_arr,
)

PI = math.pi


def range_decode_cabac(buf, n_syms, cdf0, cdf1):
    TOP, HALF, QTR = 1 << 30, 1 << 29, 1 << 28
    bi = 0
    nb = len(buf) * 8

    def next_bit():
        nonlocal bi
        if bi < nb:
            bit = (buf[bi >> 3] >> (7 - (bi & 7))) & 1
            bi += 1
            return bit
        return 0

    val = 0
    for _ in range(30):
        val = (val << 1) | next_bit()
    lo, hi = 0, TOP - 1
    prev_nz = 0
    out = []
    for _ in range(n_syms):
        cdf = cdf1 if prev_nz else cdf0
        rng = hi - lo + 1
        scaled = ((val - lo + 1) * CDF_TOT - 1) // rng
        l, r = 0, N_SYM - 1
        while l < r:
            mid = (l + r + 1) >> 1
            if cdf[mid] <= scaled:
                l = mid
            else:
                r = mid - 1
        out.append(l - QMAX)
        hi = lo + (rng * cdf[l + 1]) // CDF_TOT - 1
        lo = lo + (rng * cdf[l]) // CDF_TOT
        while True:
            if hi < HALF:
                pass
            elif lo >= HALF:
                val -= HALF; lo -= HALF; hi -= HALF
            elif lo >= QTR and hi < 3 * QTR:
                val -= QTR; lo -= QTR; hi -= QTR
            else:
                break
            lo <<= 1
            hi = (hi << 1) | 1
            val = (val << 1) | next_bit()
        prev_nz = 1 if l != QMAX else 0
    return out


def build_spectral_prior_mel_vtln(ch, cn, vt_warp, vt_tilt, vt_curve, vt_fq):
    mel_max = math.log1p(12000.0 / 700.0)
    def hz_to_mn(hz): return math.log1p(hz / 700.0) / mel_max
    def bump(hz, c_hz, bw, amp):
        d = (hz_to_mn(hz) - hz_to_mn(c_hz)) / bw
        return amp * math.exp(-0.5 * d * d)

    hz_h = [700.0 * math.expm1(mel_max * m / 63.0) for m in range(64)]
    mh_n = [m / 63.0 for m in range(64)]
    hz_n = [700.0 * math.expm1(mel_max * m / 31.0) for m in range(32)]
    mn_n = [m / 31.0 for m in range(32)]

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

    # Zero-mean across N_ACTIVE_SYMS=53 (matches build_analytic_spectral_prior_mel!)
    N_ACTIVE = 53
    sh64 = [[0.0] * 64 for _ in range(VOCAB)]
    sn32 = [[0.0] * 32 for _ in range(VOCAB)]
    for m in range(64):
        mu = sum(sh[i][m] for i in range(N_ACTIVE)) / N_ACTIVE
        for i in range(N_ACTIVE):
            sh64[i][m] = sh[i][m] - mu
    for m in range(32):
        mu = sum(sn[i][m] for i in range(N_ACTIVE)) / N_ACTIVE
        for i in range(N_ACTIVE):
            sn32[i][m] = sn[i][m] - mu

    # Apply 4-byte Speaker Physics VTLN in-place
    def apply_vtln(tbl, F_bins, warp, tilt, curve, fq):
        fm1 = float(F_bins - 1)
        for idx in range(VOCAB):
            row = tbl[idx]
            tmp = [0.0] * F_bins
            for m in range(F_bins):
                u = m + fm1 * warp * math.sin((m / fm1) * PI)
                u = max(0.0, min(fm1 - 1e-4, u))
                i0 = int(u)
                i1 = min(i0 + 1, F_bins - 1)
                fr = u - i0
                tmp[m] = row[i0] * (1.0 - fr) + row[i1] * fr
            mu_f = sum(tmp) / F_bins
            for m in range(F_bins):
                tg = m / fm1 - 0.5
                cg = tg * tg - (1.0 / 12.0)
                row[m] = mu_f + fq * (tmp[m] - mu_f) + tilt * tg + curve * cg

    apply_vtln(sh64, 64, vt_warp, vt_tilt, vt_curve, vt_fq)
    apply_vtln(sn32, 32, vt_warp * 0.6, vt_tilt * 0.4, vt_curve * 0.4, 1.0 + 0.5 * (vt_fq - 1.0))

    # Project mel prior -> MCEP (ch=14, cn=6) via DCT pinv
    def solve_pinv(K, M):
        B = [[math.cos(k * (m / (M - 1)) * PI) for m in range(M)] for k in range(K)]
        A = [[0.0] * (2 * K) for _ in range(K)]
        for i in range(K):
            for j in range(K):
                A[i][j] = sum(B[i][m] * B[j][m] for m in range(M))
            A[i][K + i] = 1.0
        for i in range(K):
            piv = A[i][i]
            for j in range(2 * K): A[i][j] /= piv
            for r in range(K):
                if r != i:
                    f = A[r][i]
                    for j in range(2 * K): A[r][j] -= f * A[i][j]
        return [[sum(A[i][K + j] * B[j][m] for j in range(K)) for m in range(M)] for i in range(K)]

    Bh_pinv = solve_pinv(ch, 64)
    Bn_pinv = solve_pinv(cn, 32)
    prior_h = [sum(sh64[idx][m] * Bh_pinv[k][m] for m in range(64)) for idx in range(VOCAB) for k in range(ch)]
    prior_n = [sum(sn32[idx][m] * Bn_pinv[k][m] for m in range(32)) for idx in range(VOCAB) for k in range(cn)]
    return prior_h, prior_n


def load_a26(path):
    data = open(path, 'rb').read()
    assert data[:3] == b'A26', f"Expected A26, got {data[:3]}"
    aid = data[3]
    learn_dw = aid >= 1
    ortho_core = aid == 2
    D, H, el, dl, ch, cn, n_phase, in_r = 12, 20, 4, 8, 14, 6, 12, 2
    nl = el + dl

    def u8r(b, lo, hi): return lo + (b / 255.0) * (hi - lo)
    def u4p(b, lo0, hi0, lo1, hi1):
        return (lo0 + ((b & 0x0F) / 15.0) * (hi0 - lo0),
                lo1 + (((b >> 4) & 0x0F) / 15.0) * (hi1 - lo1))

    at = 4
    def rd_u8():
        nonlocal at
        v = data[at]; at += 1; return v
    def rd_i8():
        nonlocal at
        v = struct.unpack_from('<b', data, at)[0]; at += 1; return v

    durb = [u8r(rd_u8(), 0.0, 3.5), u8r(rd_u8(), -3.0, 3.0)]
    f0_bias = u8r(rd_u8(), 0.0, 2.0)
    mcep_dc = [u8r(rd_u8(), -9.0, 0.0), u8r(rd_u8(), -9.0, 0.0)]
    vt_warp  = u8r(rd_u8(), -0.25, 0.25)
    vt_tilt  = u8r(rd_u8(), -3.0, 3.0)
    vt_curve = u8r(rd_u8(), -2.5, 2.5)
    vt_fq    = u8r(rd_u8(), 0.4, 1.8)
    f0_tau      = list(u4p(rd_u8(), 0.3, 5.0, 0.3, 5.0))
    alpha_prior = list(u4p(rd_u8(), 0.0, 1.6, 0.0, 1.6))
    alpha_pros  = list(u4p(rd_u8(), 0.0, 2.0, 0.0, 2.0))
    gp_a = rd_i8()
    gp_bp = rd_u8()
    ga = gp_a * (8.0 / 127.0)
    gb = ((gp_bp & 0x0F) / 15.0) * (PI * 0.55)
    gphi = -PI * 0.5 + (((gp_bp >> 4) & 0x0F) / 15.0) * PI
    glottal_phase = [ga * math.cos(gb * k + gphi) * math.exp(-0.20 * k) for k in range(12)]
    grp_s = [math.exp(rd_i8() * LOG_STEP_B) for _ in range(5)]
    outv_slope = u8r(rd_u8(), -0.8, 0.8)
    c_core = u8r(rd_u8(), 0.0, 0.6) if ortho_core else 0.0

    p00, b00, p01, b01 = rd_u8(), rd_u8(), rd_u8(), rd_u8()
    cdf0 = build_cdf(p00, b00)
    cdf1 = build_cdf(p01, b01)

    ts = [
        ('mcep_ac', ch + cn, 1, 0, 0.55, False, False),
        ('f0_lin',  N_PROS,  3, 0, 0.45, True,  False),
        ('dur_w',   D,       2, 0, 0.70, True,  False),
        ('f0_h',    D,       3, 0, 0.65, True,  False),
        ('f0_d',    D,       1, 0, 0.50, False, False),
        ('film_w',  3,   2 * D, 1, 1.00, False, False),
        ('pos',     4,       D, 1, 1.25, False, False),
    ]
    if learn_dw:
        ts.append(('dw_mix', D, 3, 1, 0.65, True, False))
    ts += [
        ('in_u', N_ART + N_PROS, in_r, 2, 0.75, True,  False),
        ('in_v', in_r,           D,    2, 1.10, False, False),
        ('w1',   D,              H,    2, 1.00, True,  False),
        ('out_v', D,            ch,    3, 1.00, True,  True),
        ('out_n', D,            cn,    4, 1.00, True,  False),
    ]
    n_tot = sum(r * col for _, r, col, *_ in ts)
    syms = range_decode_cabac(data[at:], n_tot, cdf0, cdf1)

    sp = 0
    tensors = {}
    for name, r, col, sk, ratio, col_maj, is_outv in ts:
        base_s = grp_s[sk] * ratio
        vals = [0.0] * (r * col)
        nz = 0
        if col_maj and col > 1:
            for cc in range(col):
                sc = base_s * (math.exp(outv_slope * (cc / (col - 1))) if is_outv else 1.0)
                for rr in range(r):
                    q = syms[sp]; sp += 1
                    if q != 0: nz += 1
                    vals[rr * col + cc] = q * sc
        else:
            for idx in range(r * col):
                q = syms[sp]; sp += 1
                if q != 0: nz += 1
                vals[idx] = q * base_s
        tensors[name] = vals
        print(f"  {name:10s}: shape=({r:2d},{col:2d}) cnt={r*col:4d} nz={nz:4d} ({100*nz/(r*col):5.1f}%)")

    # 1. Fold 0-byte orthogonal DCT R_in + in_u @ in_v -> in_proj (40 x 12)
    in_u, in_v = tensors['in_u'], tensors['in_v']
    sc_in = math.sqrt(2.0 / (N_ART + N_PROS))
    in_proj = []
    for i in range(N_ART + N_PROS):
        for d in range(D):
            r_in = math.cos(PI * (i + 0.5) * (d + 0.5) / (N_ART + N_PROS)) * sc_in
            ad = sum(in_u[i * in_r + r] * in_v[r * D + d] for r in range(in_r))
            in_proj.append(r_in + ad)
    art_proj = in_proj[:N_ART * D]
    pros_proj = in_proj[N_ART * D:]

    # 2. Fold 0-byte Fixed Bi-EMA dw (+ optional dw_mix)
    BI_EMA = [
        [0.00, 0.00, 0.00, 0.55, 0.27, 0.12, 0.06],
        [0.06, 0.12, 0.27, 0.55, 0.00, 0.00, 0.00],
        [0.00, 0.00, 0.00, 0.36, 0.28, 0.21, 0.15],
        [0.15, 0.21, 0.28, 0.36, 0.00, 0.00, 0.00],
        [0.05, 0.12, 0.21, 0.24, 0.21, 0.12, 0.05],
        [0.00, 0.00,-0.50, 0.00, 0.50, 0.00, 0.00],
        [0.00, 0.00,-0.35, 0.70,-0.35, 0.00, 0.00],
        [0.00, 0.00, 0.20, 0.60, 0.20, 0.00, 0.00],
        [0.00, 0.00, 0.00, 0.70, 0.30, 0.00, 0.00],
        [0.00, 0.00, 0.30, 0.70, 0.00, 0.00, 0.00],
        [-0.25,-0.25,0.00, 0.00, 0.00, 0.25, 0.25],
        [0.02, 0.08, 0.20, 0.40, 0.20, 0.08, 0.02],
    ]
    DW_B3 = [
        [0.00, 0.00, 0.00, 0.35, 0.30, 0.20, 0.15],
        [0.15, 0.20, 0.30, 0.35, 0.00, 0.00, 0.00],
        [0.00,-0.25,-0.25, 0.00, 0.25, 0.25, 0.00],
    ]
    dw = []
    for d in range(D):
        for k in range(7):
            v = BI_EMA[d][k]
            if learn_dw:
                v += sum(tensors['dw_mix'][d * 3 + b] * DW_B3[b][k] for b in range(3))
            dw.append(v)
    tensors['dw'] = dw

    # 3. Fold optional ortho_core + Fixed-Sign Hopfield w2
    w1 = list(tensors['w1'])
    if ortho_core:
        sc_c = math.sqrt(2.0 / D)
        for d in range(D):
            for j in range(H):
                w1[d * H + j] += c_core * math.cos(PI * (d + 0.5) * (j + 0.5) / D) * sc_c
    w2 = [(1.0 if j < H // 2 else -1.0) * w1[d * H + j] for j in range(H) for d in range(D)]
    tensors['w1'] = w1
    tensors['w2'] = w2

    # 4. Fold Chebyshev FiLM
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

    # 5. Default duration prior + Fujisaki F0 prior folded linearly into f0_lin
    base_dur = [-0.60] * N_BASE
    base_dur[0] = base_dur[1] = 1.05
    base_dur[2] = -0.20
    base_dur[3] = base_dur[4] = base_dur[5] = 1.70
    for v in range(6, 11): base_dur[v] = 0.60
    for idx in (13, 18, 25, 30, 31, 32): base_dur[idx] = -0.48
    base_dur[28] = base_dur[29] = 0.35
    base_dur[33] = -0.20; base_dur[34] = base_dur[35] = 0.0
    dur_lin = [0.0] * (N_PROS * 2)
    dur_lin[12 * 2 + 0] = alpha_pros[1]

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

    # 6. Fold mcep_mean
    mcep_ac = tensors['mcep_ac']
    mcep_mean = [0.0] * (ch + cn)
    for k in range(ch):
        sc = 3.0 if k == 0 else (1.5 / (1.0 + 0.25 * k))
        mcep_mean[k] = mcep_ac[k] * sc + (mcep_dc[0] if k == 0 else 0.0)
    for k in range(cn):
        sc = 2.5 if k == 0 else (1.2 / (1.0 + 0.28 * k))
        mcep_mean[ch + k] = mcep_ac[ch + k] * sc + (mcep_dc[1] if k == 0 else 0.0)

    # 7. VTLN-folded spectral prior (pre-scaled by alpha_prior)
    prior_h, prior_n = build_spectral_prior_mel_vtln(ch, cn, vt_warp, vt_tilt, vt_curve, vt_fq)
    prior_h = [x * alpha_prior[0] for x in prior_h]
    prior_n = [x * alpha_prior[1] for x in prior_n]

    return dict(
        D=D, H=H, el=el, dl=dl, nl=nl, ch=ch, cn=cn, n_phase=n_phase,
        durb=durb, f0_bias=f0_bias, f0_tau=f0_tau,
        mcep_mean=mcep_mean, glottal_phase=glottal_phase,
        art_proj=art_proj, pros_proj=pros_proj, gb_g=gb_g, gb_b=gb_b,
        prior_h=prior_h, prior_n=prior_n, tensors=tensors,
        alpha_prior=alpha_prior, alpha_pros=alpha_pros, aid=aid,
    )


def main():
    m = load_a26("awa/models/awa-voice-252b.a26")
    D, H, nl, ch, cn = m['D'], m['H'], m['nl'], m['ch'], m['cn']
    t = m['tensors']

    art = build_articulatory()
    art_proj = m['art_proj']
    art_emb = [sum(art[i][j] * art_proj[j * D + d] for j in range(N_ART))
               for i in range(VOCAB) for d in range(D)]
    bd56 = [x + m['durb'][0] for x in expand_base_dur(t['base_dur'])]

    def softplus_clamp(x):
        v = x if x > 20.0 else math.log1p(math.exp(x))
        return max(0.15, min(5.0, v))
    tf, tb = softplus_clamp(m['f0_tau'][0]), softplus_clamp(m['f0_tau'][1])
    kern = [math.exp(-(5 - k) / tf) for k in range(5)] + [1.0] + [math.exp(-(k + 1) / tb) for k in range(5)]
    ksum = sum(kern)
    kern = [x / ksum for x in kern]

    out_v_folded = [t['out_v'][d * ch + k] * (3.0 if k == 0 else (1.5 / (1.0 + 0.25 * k)))
                    for d in range(D) for k in range(ch)]
    out_n_folded = [t['out_n'][d * cn + k] * (2.5 if k == 0 else (1.2 / (1.0 + 0.28 * k)))
                    for d in range(D) for k in range(cn)]
    gphase = [m['glottal_phase'][i] / (1.0 + (i + 1) / 4.0) for i in range(m['n_phase'])]

    # Quantize w1 (D x H) with single tensor scale and w2 (H x D) per-col to 5-bit [-15..15]
    w1_f = t['w1']
    w1_mx = max((abs(v) for v in w1_f), default=0.0)
    w1_sc = (w1_mx / 15.0) if w1_mx > 1e-9 else 0.0
    w1_cnt, w1_sp = [], []
    for j in range(H):
        c_nz = 0
        for d in range(D):
            qw = max(-15, min(15, int(round(w1_f[d * H + j] / w1_sc)))) if w1_sc > 0 else 0
            if qw != 0:
                w1_sp.append(d * 2); w1_sp.append(qw); c_nz += 1
        w1_cnt.append(c_nz)

    w2_f = t['w2']
    w2_cnt, w2_sp, w2_sc_vec = [], [], []
    for d in range(D):
        col = [w2_f[j * D + d] for j in range(H)]
        mx = max((abs(v) for v in col), default=0.0)
        s = (mx / 15.0) if mx > 1e-9 else 0.0
        w2_sc_vec.append(s)
        c_nz = 0
        for j in range(H):
            qw = max(-15, min(15, int(round(col[j] / s)))) if s > 0 else 0
            if qw != 0:
                w2_sp.append(j * 2); w2_sp.append(qw); c_nz += 1
        w2_cnt.append(c_nz)

    mel_max = math.log1p(12000.0 / 700.0)
    def build_cep_basis_flat(ch_cnt, n_fft, q_cut, fmax=7812.5):
        h = n_fft // 2
        b_mat = [[math.cos(k * (math.log1p((fmax * i / h) / 700.0) / mel_max) * PI)
                  for i in range(h + 1)] for k in range(ch_cnt)]
        out = []
        for qq in range(q_cut):
            for k in range(ch_cnt):
                b = b_mat[k]
                s = b[0] + b[h] * (1.0 if qq % 2 == 0 else -1.0)
                for i in range(1, h):
                    s += 2.0 * b[i] * math.cos(2.0 * PI * qq * i / n_fft)
                cv = s / n_fft
                if 0 < qq < h: cv *= 2.0
                out.append(cv)
        return out

    cbh15 = build_cep_basis_flat(ch, 256, 80, 7812.5)
    cbn15 = build_cep_basis_flat(cn, 128, 48, 7812.5)

    lines = [
        "/* Auto-generated by awa/tools/convert_awa_252b.py from awa-voice-252b.a26 (252 B) */",
        "#ifndef AWA_MODEL_252B_H",
        "#define AWA_MODEL_252B_H",
        "#include <stdint.h>",
        "",
        f"#define A26_D        {D}",
        f"#define A26_H        {H}",
        f"#define A26_EL       {m['el']}",
        f"#define A26_DL       {m['dl']}",
        f"#define A26_NL       {nl}",
        f"#define A26_K        7",
        f"#define A26_CH       {ch}",
        f"#define A26_CN       {cn}",
        f"#define A26_NPHASE   {m['n_phase']}",
        f"#define A26_DURB1_Q12   {int(round(m['durb'][1] * 4096))}",
        f"#define A26_F0_BIAS_Q12 {int(round(m['f0_bias'] * 4096))}",
        f"#define A26_W1_SC_Q14   {int(round(w1_sc * 16384))}",
        "",
        fmt_arr("int16_t", "A26_ART_EMB_Q12", q16(art_emb, 12)),
        fmt_arr("int16_t", "A26_PROS_PROJ_Q12", q16(m['pros_proj'], 12)),
        fmt_arr("int16_t", "A26_GB_G_Q12", q16(m['gb_g'], 12)),
        fmt_arr("int16_t", "A26_GB_B_Q12", q16(m['gb_b'], 12)),
        fmt_arr("int16_t", "A26_BASE_DUR_Q12", q16(bd56, 12)),
        fmt_arr("int16_t", "A26_DUR_W_Q12", q16(t['dur_w'], 12)),
        fmt_arr("int16_t", "A26_DUR_LIN_Q12", q16(t['dur_lin'], 12)),
        fmt_arr("int16_t", "A26_POS_Q12", q16(t['pos'], 12)),
        fmt_arr("int16_t", "A26_F0_H_Q12", q16(t['f0_h'], 12)),
        fmt_arr("int16_t", "A26_F0_LIN_Q12", q16(t['f0_lin'], 12)),
        fmt_arr("int16_t", "A26_F0_D_Q12", q16(t['f0_d'], 12)),
        fmt_arr("int16_t", "A26_F0_KERN_Q14", q16(kern, 14)),
        fmt_arr("int16_t", "A26_OUT_V_Q12", q16(out_v_folded, 12)),
        fmt_arr("int16_t", "A26_OUT_N_Q12", q16(out_n_folded, 12)),
        fmt_arr("int16_t", "A26_MCEP_MEAN_Q10", q16(m['mcep_mean'], 10)),
        fmt_arr("int16_t", "A26_GPHASE_Q12", q16(gphase, 12)),
        "",
        fmt_arr("int16_t", "A26_DW_Q12", q16(t['dw'], 12)),
        fmt_arr("uint8_t", "A26_W1_CNT", w1_cnt),
        fmt_arr("int8_t",  "A26_W1_SP",  w1_sp),
        fmt_arr("uint8_t", "A26_W2_CNT", w2_cnt),
        fmt_arr("int8_t",  "A26_W2_SP",  w2_sp),
        fmt_arr("int16_t", "A26_W2_SC_Q14", q16(w2_sc_vec, 14)),
        "",
        fmt_arr("int16_t", "A26_PRIOR_H_Q10", q16(m['prior_h'], 10)),
        fmt_arr("int16_t", "A26_PRIOR_N_Q10", q16(m['prior_n'], 10)),
        "",
        fmt_arr("int16_t", "A26_CBH15_Q13", q16(cbh15, 13)),
        fmt_arr("int16_t", "A26_CBN15_Q13", q16(cbn15, 13)),
        "",
        "#endif /* AWA_MODEL_252B_H */",
        "",
    ]
    out_path = "awa/src/awa_model_252b.h"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out_path} ({os.path.getsize(out_path)} bytes), aid={m['aid']}, alpha_prior={m['alpha_prior']}, alpha_pros={m['alpha_pros']}")


if __name__ == "__main__":
    main()
