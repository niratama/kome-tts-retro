#!/usr/bin/env python3
"""
Decode awa-voice-2kb.k2fn (K2FN) and generate fixed-point C header awa/src/awa_model_fixed.h
for zero-math.h, zero-malloc fixed-point inference on retro CPUs (MC68000 / Z80).
"""
import math
import os
import struct
import sys

VOCAB = 56
N_BASE = 36
N_ART = 24
N_PROS = 16
QMAX = 15
N_SYM = 31
CDF_TOT = 16384
LOG_STEP_B = 0.038

FN_CFG = [
    dict(sep=False, D=24, eh=52, dh=52, el=4, dl=8, ek=7, dk=7, gb_r=6, ch=24, cn=12, n_phase=16),
    dict(sep=True,  D=22, eh=28, dh=48, el=4, dl=8, ek=5, dk=7, gb_r=6, ch=24, cn=12, n_phase=16),
    dict(sep=False, D=22, eh=42, dh=42, el=4, dl=8, ek=7, dk=7, gb_r=5, ch=22, cn=12, n_phase=16),
]

def f16_to_f32(h):
    return struct.unpack('<e', struct.pack('<H', h))[0]

def build_cdf(p0_b, beta_b):
    p0 = 0.05 + (p0_b / 255.0) * 0.90
    beta = 0.15 + (beta_b / 255.0) * 2.50
    w = [0.0 if (i - QMAX) == 0 else math.exp(-beta * abs(i - QMAX)) for i in range(N_SYM)]
    wsum = sum(w)
    counts = []
    for i in range(N_SYM):
        p = p0 if i == QMAX else (1.0 - p0) * (w[i] / wsum)
        c = int(round(p * (CDF_TOT - N_SYM)))
        if c < 1:
            c = 1
        counts.append(c)
    counts[QMAX] += CDF_TOT - sum(counts)
    if counts[QMAX] < 1:
        counts = [max(1, c) for c in counts]
        best = max(range(N_SYM), key=lambda i: counts[i])
        counts[best] += CDF_TOT - sum(counts)
    cdf = [0]
    for c in counts:
        cdf.append(cdf[-1] + c)
    return cdf

def range_decode(buf, n_syms, cdf):
    TOP = 1 << 30
    HALF = 1 << 29
    QTR = 1 << 28
    nb = len(buf) * 8
    bi = 0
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
    out = []
    for _ in range(n_syms):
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
    return out

def build_articulatory():
    art = [[0.0] * N_ART for _ in range(VOCAB)]
    VP = [
        [0.0,1.0,0.0,0.0,0.0], [1.0,0.0,1.0,0.0,0.0], [1.0,0.0,0.0,1.0,0.7],
        [0.0,0.3,1.0,0.0,0.0], [0.0,0.3,0.0,1.0,1.0]
    ]
    CPROPS = [
        (18,0,15,22,0),(19,1,15,22,0),(20,0,16,21,0),(21,1,16,21,0),(22,0,15,21,0),(23,1,15,21,0),
        (24,1,18,21,0),(25,0,16,0,0),(26,1,15,20,0),(27,0,15,20,0),(28,1,18,20,0),(29,1,19,22,1),
        (30,1,19,21,0),(31,1,19,20,0.5),(32,0,16,20,0),(33,1,17,22,1),(34,1,16,20,0),
        (37,0,16,22,1),(38,0,17,22,1),(39,0,17,21,0),(40,0,15,22,1),(41,1,15,22,1),
        (42,0,16,22,1),(43,1,15,20,1),(44,0,15,20,1),(45,1,18,20,1),(46,1,18,21,1),
        (47,1,19,21,1),(48,0,16,20,1),(49,0,15,21,1),(50,1,15,21,1),(51,0,15,22,0.5),(52,1,15,22,0.5)
    ]
    for i in range(5): art[i][0] = 1.0
    art[1][1] = 1.0; art[2][2] = 1.0; art[3][3] = 1.0
    art[5][3] = 1.0; art[6][3] = 1.0; art[6][4] = 1.0; art[7][3] = 1.0; art[7][5] = 1.0
    for v in range(5):
        art[8 + v][6] = 1.0; art[8 + v][14] = 1.0
        art[13 + v][6] = 1.0; art[13 + v][7] = 1.0
        for k in range(5):
            art[8 + v][8 + k] = VP[v][k]
            art[13 + v][8 + k] = VP[v][k]
    art[35][13] = 1.0; art[35][14] = 1.0; art[35][18] = 1.0; art[35][22] = 0.5; art[35][23] = -1.0
    art[36][13] = 1.0; art[36][15] = 1.0; art[36][23] = -0.5
    for cid, v, man, pl, pal in CPROPS:
        art[cid][13] = 1.0; art[cid][14] = float(v); art[cid][man] = 1.0
        if pl > 0: art[cid][pl] = 1.0
        art[cid][23] = pal
    for i in range(VOCAB):
        nm = math.sqrt(sum(x*x for x in art[i]))
        if nm > 1e-6:
            art[i] = [x / nm for x in art[i]]
    return art

def expand_base_dur(base):
    B0 = [
        2, 0, 1, 2, 2, 3, 4, 5,
        6, 7, 8, 9, 10,  6, 7, 8, 9, 10,
        11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,
        30,31,32, 11,12,18,19,20,21,17,23,25,15,16, 11,12, 2, 2, 2
    ]
    D1 = [
        -1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1, 33,33,33,33,33,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1, 34,34,34,34,34,34,34,34,34,34,34, 35,35, -1,-1,-1
    ]
    return [base[B0[i]] + (base[D1[i]] if D1[i] >= 0 else 0.0) for i in range(VOCAB)]

def load_k2fn(path):
    data = open(path, 'rb').read()
    assert data[:4] == b'K2FN'
    aid = data[4]
    c = FN_CFG[aid]
    at = 5
    def rd_u16():
        nonlocal at
        v = struct.unpack_from('<H', data, at)[0]
        at += 2
        return v
    def unpack_i8(cnt):
        nonlocal at
        sc = f16_to_f32(rd_u16())
        vals = [struct.unpack_from('<b', data, at + i)[0] * sc for i in range(cnt)]
        at += cnt
        return vals

    durb = [f16_to_f32(rd_u16()), f16_to_f32(rd_u16())]
    f0_bias = f16_to_f32(rd_u16())
    f0_tau = [struct.unpack_from('<b', data, at)[0] * (4.0 / 127.0),
              struct.unpack_from('<b', data, at + 1)[0] * (4.0 / 127.0)]
    at += 2
    mcep_mean = unpack_i8(c['ch'] + c['cn'])
    glottal_phase = unpack_i8(c['n_phase'])
    f0_lin = unpack_i8(N_PROS * 3)
    dur_lin = unpack_i8(N_PROS * 2)

    D, eh, dh, nl = c['D'], c['eh'], c['dh'], c['el'] + c['dl']
    ts = [
        ('base_dur', N_BASE, 1, 1, -1),
        ('in_proj', N_ART + N_PROS, D, 1, 0),
    ]
    if c['sep']:
        ts += [
            ('edw', D, 1, c['ek'], 2), ('ew1', D, eh, 1, -1), ('ew2', eh, D, 1, 0),
            ('ddw', D, 1, c['dk'], 2), ('dw1', D, dh, 1, -1), ('dw2', dh, D, 1, 0),
        ]
    else:
        ts += [
            ('dw', D, 1, c['dk'], 2), ('w1', D, dh, 1, -1), ('w2', dh, D, 1, 0),
        ]
    ts += [
        ('gb_u', nl * 2, c['gb_r'], 1, -1),
        ('gb_v', c['gb_r'], D, 1, -1),
        ('pos', 4, D, 1, -1),
        ('out_v', D, c['ch'], 1, 0),
        ('out_n', D, c['cn'], 1, 0),
        ('dur_w', D, 2, 1, 0),
        ('f0_h', D, 3, 1, 0),
        ('f0_d', D, 1, 1, -1),
    ]

    scales = {}
    n_syms = 0
    for name, d0, d1, d2, dim in ts:
        nsc = 1 if dim < 0 else (d1 * d2 if dim == 0 else d0 * d1)
        sc = [math.exp(struct.unpack_from('<b', data, at + k)[0] * LOG_STEP_B) for k in range(nsc)]
        at += nsc
        scales[name] = sc
        n_syms += d0 * d1 * d2

    p0_b, beta_b = data[at], data[at + 1]
    at += 2
    cdf = build_cdf(p0_b, beta_b)
    syms = range_decode(data[at:], n_syms, cdf)

    tensors = {}
    qsyms = {}
    sp = 0
    for name, d0, d1, d2, dim in ts:
        cnt = d0 * d1 * d2
        q = syms[sp:sp + cnt]
        sp += cnt
        sc = scales[name]
        vals = []
        for idx in range(cnt):
            if dim < 0: s = sc[0]
            elif dim == 0: s = sc[idx % (d1 * d2)]
            else: s = sc[idx // d2]
            vals.append(q[idx] * s)
        tensors[name] = vals
        qsyms[name] = q
        nz = sum(1 for x in q if x != 0)
        mx = max(abs(x) for x in vals)
        print(f"  {name:10s}: shape=({d0:2d},{d1:2d},{d2:2d}) cnt={cnt:4d} nz={nz:4d} ({100*nz/cnt:5.1f}%) max={mx:.4f}")

    return dict(c=c, durb=durb, f0_bias=f0_bias, f0_tau=f0_tau,
                mcep_mean=mcep_mean, glottal_phase=glottal_phase,
                f0_lin=f0_lin, dur_lin=dur_lin,
                tensors=tensors, qsyms=qsyms, scales=scales)

def q16(vals, shift):
    scale = 1 << shift
    out = []
    for v in vals:
        iv = int(round(v * scale))
        if iv < -32768 or iv > 32767:
            raise OverflowError(f"int16 overflow: {v} << {shift} = {iv}")
        out.append(iv)
    return out

def fmt_arr(ctype, name, vals, per_line=16):
    lines = [f"static const {ctype} {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(str(x) for x in vals[i:i+per_line])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)

def main():
    m = load_k2fn("awa/models/awa-voice-2kb.k2fn")
    c = m['c']
    D, eh, dh, nl = c['D'], c['eh'], c['dh'], c['el'] + c['dl']
    ch, cn = c['ch'], c['cn']
    t = m['tensors']
    q = m['qsyms']
    sc = m['scales']

    # Precompute art_emb[56][D] = art @ in_proj[:24, :]
    art = build_articulatory()
    in_proj = t['in_proj']
    art_emb = []
    for i in range(VOCAB):
        for d in range(D):
            art_emb.append(sum(art[i][j] * in_proj[j * D + d] for j in range(N_ART)))
    pros_proj = [in_proj[(N_ART + j) * D + d] for j in range(N_PROS) for d in range(D)]

    # Precompute gb_g = 1 + gb[0..nl-1], gb_b = gb[nl..2*nl-1]
    gb_u, gb_v, r = t['gb_u'], t['gb_v'], c['gb_r']
    gb = []
    for i in range(2 * nl):
        for d in range(D):
            gb.append(sum(gb_u[i * r + k] * gb_v[k * D + d] for k in range(r)))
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
    out_v_folded = []
    for d in range(D):
        for k in range(ch):
            s = 3.0 if k == 0 else (1.5 / (1.0 + 0.25 * k))
            out_v_folded.append(t['out_v'][d * ch + k] * s)
    out_n_folded = []
    for d in range(D):
        for k in range(cn):
            s = 2.5 if k == 0 else (1.2 / (1.0 + 0.28 * k))
            out_n_folded.append(t['out_n'][d * cn + k] * s)

    # Glottal phase pre-divided by (1 + (i+1)/4)
    gphase = [m['glottal_phase'][i] / (1.0 + (i + 1) / 4.0) for i in range(c['n_phase'])]

    # Check Mel-DCT bases Bh (24 x 257) and Bn (12 x 129) in Q14 int16 or Q7 int8
    mel_max = math.log1p(12000.0 / 700.0)
    bh_q12 = []
    for k in range(ch):
        for b in range(257):
            th = (math.log1p((12000.0 * b / 256.0) / 700.0) / mel_max) * math.pi
            bh_q12.append(int(round(math.cos(k * th) * 4096.0)))
    bn_q12 = []
    for k in range(cn):
        for b in range(129):
            th = (math.log1p((12000.0 * b / 128.0) / 700.0) / mel_max) * math.pi
            bn_q12.append(int(round(math.cos(k * th) * 4096.0)))

    # Write header
    out_lines = [
        "/* Auto-generated by awa/tools/convert_awa_model.py from awa-voice-2kb.k2fn */",
        "#ifndef AWA_MODEL_FIXED_H",
        "#define AWA_MODEL_FIXED_H",
        "#include <stdint.h>",
        "",
        f"#define AWA_D        {D}",
        f"#define AWA_EH       {eh}",
        f"#define AWA_DH       {dh}",
        f"#define AWA_EL       {c['el']}",
        f"#define AWA_DL       {c['dl']}",
        f"#define AWA_NL       {nl}",
        f"#define AWA_EK       {c['ek']}",
        f"#define AWA_DK       {c['dk']}",
        f"#define AWA_CH       {ch}",
        f"#define AWA_CN       {cn}",
        f"#define AWA_NPHASE   {c['n_phase']}",
        f"#define AWA_DURB1_Q12   {int(round(m['durb'][1] * 4096))}",
        f"#define AWA_F0_BIAS_Q12 {int(round(m['f0_bias'] * 4096))}",
        "",
        fmt_arr("int16_t", "AWA_ART_EMB_Q12", q16(art_emb, 12)),
        fmt_arr("int16_t", "AWA_PROS_PROJ_Q12", q16(pros_proj, 12)),
        fmt_arr("int16_t", "AWA_GB_G_Q12", q16(gb_g, 12)),
        fmt_arr("int16_t", "AWA_GB_B_Q12", q16(gb_b, 12)),
        fmt_arr("int16_t", "AWA_BASE_DUR_Q12", q16(bd56, 12)),
        fmt_arr("int16_t", "AWA_DUR_W_Q12", q16(t['dur_w'], 12)),
        fmt_arr("int16_t", "AWA_DUR_LIN_Q12", q16(m['dur_lin'], 12)),
        fmt_arr("int16_t", "AWA_POS_Q12", q16(t['pos'], 12)),
        fmt_arr("int16_t", "AWA_F0_H_Q12", q16(t['f0_h'], 12)),
        fmt_arr("int16_t", "AWA_F0_LIN_Q12", q16(m['f0_lin'], 12)),
        fmt_arr("int16_t", "AWA_F0_D_Q12", q16(t['f0_d'], 12)),
        fmt_arr("int16_t", "AWA_F0_KERN_Q14", q16(kern, 14)),
        fmt_arr("int16_t", "AWA_OUT_V_Q12", q16(out_v_folded, 12)),
        fmt_arr("int16_t", "AWA_OUT_N_Q12", q16(out_n_folded, 12)),
        fmt_arr("int16_t", "AWA_MCEP_MEAN_Q10", q16(m['mcep_mean'], 10)),
        fmt_arr("int16_t", "AWA_GPHASE_Q12", q16(gphase, 12)),
        "",
        "/* Quantized ConvNeXt weights (raw int8 in [-15..15] + scales in Q14) */",
        fmt_arr("int16_t", "AWA_EDW_Q12", q16(t['edw'], 12)),
        fmt_arr("int8_t",  "AWA_EW1_Q", q['ew1']),
        f"#define AWA_EW1_SC_Q14 {int(round(sc['ew1'][0] * 16384))}",
        fmt_arr("int8_t",  "AWA_EW2_Q", q['ew2']),
        fmt_arr("int16_t", "AWA_EW2_SC_Q14", q16(sc['ew2'], 14)),
        "",
        fmt_arr("int16_t", "AWA_DDW_Q12", q16(t['ddw'], 12)),
        fmt_arr("int8_t",  "AWA_DW1_Q", q['dw1']),
        f"#define AWA_DW1_SC_Q14 {int(round(sc['dw1'][0] * 16384))}",
        fmt_arr("int8_t",  "AWA_DW2_Q", q['dw2']),
        fmt_arr("int16_t", "AWA_DW2_SC_Q14", q16(sc['dw2'], 14)),
        "",
        "/* Mel-DCT bases in Q12 (Bh: 24x257, Bn: 12x129) */",
        fmt_arr("int16_t", "AWA_BH_Q12", bh_q12),
        fmt_arr("int16_t", "AWA_BN_Q12", bn_q12),
        "",
        "#endif /* AWA_MODEL_FIXED_H */",
        "",
    ]
    out_path = "awa/src/awa_model_fixed.h"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out_lines))
    print(f"Wrote {out_path} ({os.path.getsize(out_path)} bytes)")

    # Generate X68000-optimized header: sparse (byte_off, weight) lists + direct Mel-DCT->cepstrum bases
    def build_sparse(qmat, rows, cols):
        # qmat is row-major [rows][cols]; for each output col j, pack (row*2, weight) pairs
        cnts = []
        pairs = []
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

    ew1_cnt, ew1_sp = build_sparse(q['ew1'], D, eh)
    ew2_cnt, ew2_sp = build_sparse(q['ew2'], eh, D)
    dw1_cnt, dw1_sp = build_sparse(q['dw1'], D, dh)
    dw2_cnt, dw2_sp = build_sparse(q['dw2'], dh, D)

    # Fused hd(22) -> minphase cepstrum(80 / 48) at 15.625 kHz (eliminates zh/zn matmul!)
    def build_cep_basis_float(ch_cnt, n_fft, q_cut, fmax=7812.5):
        h = n_fft // 2
        basis = [[0.0] * ch_cnt for _ in range(q_cut)]
        for k in range(ch_cnt):
            b = [math.cos(k * (math.log1p((fmax * i / h) / 700.0) / mel_max) * math.pi) for i in range(h + 1)]
            for qq in range(q_cut):
                s = b[0] + b[h] * (1.0 if qq % 2 == 0 else -1.0)
                for i in range(1, h):
                    s += 2.0 * b[i] * math.cos(2.0 * math.pi * qq * i / n_fft)
                cv = s / n_fft
                if 0 < qq < h:
                    cv *= 2.0
                basis[qq][k] = cv
        return basis

    cbh15_f = build_cep_basis_float(ch, 256, 80, 7812.5)
    cbn15_f = build_cep_basis_float(cn, 128, 48, 7812.5)

    # W_CEP_H[q][d] = sum_k cbh15[q][k] * out_v_folded[d * ch + k]
    wcep_h = [sum(cbh15_f[qq][k] * out_v_folded[d * ch + k] for k in range(ch)) for qq in range(80) for d in range(D)]
    cmean_h = [sum(cbh15_f[qq][k] * m['mcep_mean'][k] for k in range(ch)) for qq in range(80)]
    wcep_n = [sum(cbn15_f[qq][k] * out_n_folded[d * cn + k] for k in range(cn)) for qq in range(48) for d in range(D)]
    cmean_n = [sum(cbn15_f[qq][k] * m['mcep_mean'][ch + k] for k in range(cn)) for qq in range(48)]
    out_v0 = [out_v_folded[d * ch + 0] for d in range(D)]
    out_n0 = [out_n_folded[d * cn + 0] for d in range(D)]

    # 128-entry Mel phase LUT for 0..7812.5 Hz (0..255 maps to 0..pi for LUT_SIN512!)
    mel_th15 = [int(round((math.log1p((7812.5 * i / 127.0) / 700.0) / mel_max) * 256.0)) for i in range(128)]
    mel_th15 = [min(255, max(0, x)) for x in mel_th15]

    x68k_lines = [
        "/* Auto-generated by awa/tools/convert_awa_model.py for MC68000 optimization */",
        "#ifndef AWA_MODEL_X68K_H",
        "#define AWA_MODEL_X68K_H",
        "#include <stdint.h>",
        "",
        "#define AWA_CBH15_LEN 80",
        "#define AWA_CBN15_LEN 48",
        "",
        fmt_arr("uint8_t", "AWA_MEL_TH15_U8", mel_th15),
        "",
        fmt_arr("uint8_t", "AWA_EW1_CNT", ew1_cnt),
        fmt_arr("int8_t",  "AWA_EW1_SP",  ew1_sp),
        fmt_arr("uint8_t", "AWA_EW2_CNT", ew2_cnt),
        fmt_arr("int8_t",  "AWA_EW2_SP",  ew2_sp),
        fmt_arr("uint8_t", "AWA_DW1_CNT", dw1_cnt),
        fmt_arr("int8_t",  "AWA_DW1_SP",  dw1_sp),
        fmt_arr("uint8_t", "AWA_DW2_CNT", dw2_cnt),
        fmt_arr("int8_t",  "AWA_DW2_SP",  dw2_sp),
        "",
        "/* Fused hd(22) -> 15.625 kHz minphase cepstrum (80 / 48) in Q13 + mean in Q10 */",
        fmt_arr("int16_t", "AWA_WCEP_H_Q13", wcep_h if False else q16(wcep_h, 13)),
        fmt_arr("int16_t", "AWA_CMEAN_H_Q10", q16(cmean_h, 10)),
        fmt_arr("int16_t", "AWA_WCEP_N_Q13", q16(wcep_n, 13)),
        fmt_arr("int16_t", "AWA_CMEAN_N_Q10", q16(cmean_n, 10)),
        fmt_arr("int16_t", "AWA_OUT_V0_Q12", q16(out_v0, 12)),
        fmt_arr("int16_t", "AWA_OUT_N0_Q12", q16(out_n0, 12)),
        "",
        "#endif /* AWA_MODEL_X68K_H */",
        "",
    ]
    x68k_path = "awa/src/awa_model_x68k.h"
    with open(x68k_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(x68k_lines))
    print(f"Wrote {x68k_path} ({os.path.getsize(x68k_path)} bytes)")

if __name__ == "__main__":
    main()
