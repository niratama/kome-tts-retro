#!/usr/bin/env python3
"""
Decode awa/models/awa-g2p.ag2u (1,200 kanji + accent G2P) into static C header
awa/src/awa_g2p_data.h with Shift-JIS (CP932) lookup support for MC68000/X68000.
Zero runtime decompression, zero malloc, zero <math.h>!
"""
import os
import struct

N_KANA = 92
CDF_TOT = 16384

def build_cdf_from_w(w):
    n = len(w)
    tot = sum(w)
    f = []
    best = 0
    for i in range(n):
        c = int(round(w[i] / tot * (CDF_TOT - n))) if tot > 0 else 1
        if c < 1: c = 1
        f.append(c)
        if c > f[best]: best = i
    f[best] += CDF_TOT - sum(f)
    if f[best] < 1:
        f = [max(1, c) for c in f]
        best = max(range(n), key=lambda i: f[i])
        f[best] += CDF_TOT - sum(f)
    cdf = [0]
    for c in f: cdf.append(cdf[-1] + c)
    return cdf

def build_u8_cdf(q):
    return build_cdf_from_w([float(x) * float(x) for x in q])

class BitReader:
    def __init__(self, data):
        self.d = data
        self.bi = 0
        self.nb = len(data) * 8
    def get_bit(self):
        if self.bi < self.nb:
            b = (self.d[self.bi >> 3] >> (7 - (self.bi & 7))) & 1
            self.bi += 1
            return b
        return 0
    def get_bits(self, n):
        v = 0
        for _ in range(n):
            v = (v << 1) | self.get_bit()
        return v
    def get_gr(self, cnt, k, base_off):
        out = []
        prev = -1
        for _ in range(cnt):
            q = 0
            while self.get_bit() == 1: q += 1
            r = self.get_bits(k)
            prev += 1 + ((q << k) | r)
            out.append(prev + base_off)
        return out

class ArithDec:
    def __init__(self, data):
        self.buf = data
        self.bi = 0
        self.nb = len(data) * 8
        self.lo = 0
        self.hi = (1 << 30) - 1
        self.val = 0
        for _ in range(30):
            self.val = (self.val << 1) | self.next_bit()
    def next_bit(self):
        if self.bi < self.nb:
            b = (self.buf[self.bi >> 3] >> (7 - (self.bi & 7))) & 1
            self.bi += 1
            return b
        return 0
    def decode(self, cdf, ns):
        HALF = 1 << 29
        QTR = 1 << 28
        rng = self.hi - self.lo + 1
        sc = ((self.val - self.lo + 1) * CDF_TOT - 1) // rng
        l, r = 0, ns - 1
        while l < r:
            mid = (l + r + 1) >> 1
            if cdf[mid] <= sc: l = mid
            else: r = mid - 1
        self.hi = self.lo + (rng * cdf[l + 1]) // CDF_TOT - 1
        self.lo = self.lo + (rng * cdf[l]) // CDF_TOT
        while True:
            if self.hi < HALF:
                pass
            elif self.lo >= HALF:
                self.val -= HALF; self.lo -= HALF; self.hi -= HALF
            elif self.lo >= QTR and self.hi < 3 * QTR:
                self.val -= QTR; self.lo -= QTR; self.hi -= QTR
            else:
                break
            self.lo <<= 1
            self.hi = (self.hi << 1) | 1
            self.val = (self.val << 1) | self.next_bit()
        return l

def load_ag2u(path):
    dp = open(path, 'rb').read()
    assert dp[:4] == b'AG2U'
    at = 4
    def rd16():
        nonlocal at
        v = struct.unpack_from('<H', dp, at)[0]
        at += 2
        return v
    n_k = rd16()
    ns = [rd16(), rd16(), rd16(), rd16()]
    n_suf = rd16()
    n_rid = rd16()
    n_ib = [rd16(), rd16(), rd16(), 0]
    n_ib[3] = n_rid - n_ib[0] - n_ib[1] - n_ib[2]
    n_ov2 = rd16()
    n_ov3 = rd16()
    n_ac = rd16()
    n_gr = rd16()
    _ = rd16()
    k_cp, k_ov2, k_ov3, k_ac = dp[at], dp[at+1], dp[at+2], dp[at+3]
    at += 4

    pr_q = dp[at:at+8]; at += 8
    sf_q = dp[at:at+N_KANA]; at += N_KANA
    nc_q = dp[at:at+4]; at += 4
    tr_q = dp[at:at+4]; at += 4
    gr_p = dp[at:at+n_gr]; at += n_gr

    br = BitReader(gr_p)
    cps = br.get_gr(n_k, k_cp, 0x4E00)
    ov2_keys = br.get_gr(n_ov2, k_ov2, 0)
    ov3_keys = br.get_gr(n_ov3, k_ov3, 0)
    ov3_vals = [br.get_bits(2) for _ in range(n_ov3)]
    ac_keys = br.get_gr(n_ac, k_ac, 0)
    ac_vals = [br.get_bits(3) for _ in range(n_ac)]

    pr_cdf = build_u8_cdf(pr_q)
    sf_cdf = build_u8_cdf(sf_q)
    nc_cdf = build_u8_cdf(nc_q)
    tr_cdf = build_u8_cdf(tr_q)
    tcdf = [build_cdf_from_w([1.0] * max(1, ns[t])) for t in range(4)]

    ad = ArithDec(dp[at:])
    n_rv = sum(ns)
    pref_s = [ad.decode(pr_cdf, 8) for _ in range(n_rv)]
    suf_s = [ad.decode(sf_cdf, N_KANA) for _ in range(n_suf)]

    r_buf = []
    r_off = []
    r_len = []
    si = 0; pi = 0
    for t in range(4):
        prev_off = 0; prev_len = 0
        for _ in range(ns[t]):
            p = min(pref_s[pi], prev_len)
            ro = len(r_buf)
            r_off.append(ro)
            for j in range(p):
                r_buf.append(r_buf[prev_off + j])
            while si < n_suf and suf_s[si] != 0:
                r_buf.append(suf_s[si])
                si += 1
            si += 1
            rl = len(r_buf) - ro
            r_len.append(rl)
            prev_off, prev_len = ro, rl
            pi += 1

    k_nc = [ad.decode(nc_cdf, 4) + 1 for _ in range(n_k)]
    tr_s = [ad.decode(tr_cdf, 4) for _ in range(n_rid)]
    ib = [[ad.decode(tcdf[t], max(1, ns[t])) for _ in range(n_ib[t])] for t in range(4)]
    offs = [0, ns[0], ns[0] + ns[1], ns[0] + ns[1] + ns[2]]
    ptrs = [0, 0, 0, 0]
    k_off = []
    k_rids = []
    ri = 0
    for i in range(n_k):
        k_off.append(ri)
        for _ in range(k_nc[i]):
            t = tr_s[ri]
            k_rids.append(offs[t] + ib[t][ptrs[t]])
            ptrs[t] += 1
            ri += 1

    return dict(cps=cps, r_buf=r_buf, r_off=r_off, r_len=r_len,
                k_nc=k_nc, k_off=k_off, k_rids=k_rids,
                ov2_keys=ov2_keys, ov3_keys=ov3_keys, ov3_vals=ov3_vals,
                ac_keys=ac_keys, ac_vals=ac_vals)

def fmt_arr(ctype, name, vals, per_line=16):
    lines = [f"static const {ctype} {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(str(x) for x in vals[i:i+per_line])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)

def main():
    m = load_ag2u("awa/models/awa-g2p.ag2u")
    cps = m['cps']

    # Build sorted Shift-JIS -> Unicode table for all kanji in model (+ JUKUS kanji)
    # Include all CP932 2-byte kanji present in model or JUKUS
    JUKUS_STR = (
        "二十歳二十日可愛い面白い大丈夫今日明日昨日今年日本大人一人二人友達時計眼鏡"
        "上手下手今朝田舎土産部屋笑顔紅葉梅雨相撲浴衣素敵綺麗以下以上以外以内音声"
        "合成場合大声二日三日四日五日六日七日八日九日十日"
    )
    uni_set = set(cps) | set(ord(ch) for ch in JUKUS_STR)
    sj_pairs = []
    for u in sorted(uni_set):
        try:
            b = chr(u).encode('cp932')
            if len(b) == 2:
                sj = (b[0] << 8) | b[1]
                sj_pairs.append((sj, u))
        except UnicodeEncodeError:
            pass
    sj_pairs.sort()
    sj_keys = [p[0] for p in sj_pairs]
    sj_unis = [p[1] for p in sj_pairs]

    total_bytes = (
        len(cps) * 2 + len(sj_keys) * 2 + len(sj_unis) * 2 +
        len(m['r_buf']) + len(m['r_off']) * 2 + len(m['r_len']) +
        len(m['k_nc']) + len(m['k_off']) * 2 + len(m['k_rids']) * 2 +
        len(m['ov2_keys']) * 2 + len(m['ov3_keys']) * 2 + len(m['ov3_vals']) +
        len(m['ac_keys']) * 2 + len(m['ac_vals'])
    )
    print(f"Decoded awa-g2p.ag2u: n_k={len(cps)} n_sj={len(sj_keys)} n_rv={len(m['r_off'])} "
          f"r_buf={len(m['r_buf'])} ov2={len(m['ov2_keys'])} ov3={len(m['ov3_keys'])} ac={len(m['ac_keys'])}")
    print(f"Total static ROM tables: {total_bytes} bytes ({total_bytes/1024:.2f} KB)")

    lines = [
        "/* Auto-generated by awa/tools/convert_awa_g2p.py from awa-g2p.ag2u */",
        "#ifndef AWA_G2P_DATA_H",
        "#define AWA_G2P_DATA_H",
        "#include <stdint.h>",
        "",
        f"#define G2P_N_K    {len(cps)}",
        f"#define G2P_N_SJ   {len(sj_keys)}",
        f"#define G2P_N_OV2  {len(m['ov2_keys'])}",
        f"#define G2P_N_OV3  {len(m['ov3_keys'])}",
        f"#define G2P_N_AC   {len(m['ac_keys'])}",
        "",
        fmt_arr("uint16_t", "G2P_SJ_KEY", sj_keys),
        fmt_arr("uint16_t", "G2P_SJ_UNI", sj_unis),
        fmt_arr("uint16_t", "G2P_CPS",    cps),
        fmt_arr("uint8_t",  "G2P_R_BUF",  m['r_buf']),
        fmt_arr("uint16_t", "G2P_R_OFF",  m['r_off']),
        fmt_arr("uint8_t",  "G2P_R_LEN",  m['r_len']),
        fmt_arr("uint8_t",  "G2P_K_NC",   m['k_nc']),
        fmt_arr("uint16_t", "G2P_K_OFF",  m['k_off']),
        fmt_arr("uint16_t", "G2P_K_RIDS", m['k_rids']),
        fmt_arr("uint16_t", "G2P_OV2_KEYS", m['ov2_keys']),
        fmt_arr("uint16_t", "G2P_OV3_KEYS", m['ov3_keys']),
        fmt_arr("uint8_t",  "G2P_OV3_VALS", m['ov3_vals']),
        fmt_arr("uint16_t", "G2P_AC_KEYS",  m['ac_keys']),
        fmt_arr("uint8_t",  "G2P_AC_VALS",  m['ac_vals']),
        "",
        "#endif /* AWA_G2P_DATA_H */",
        "",
    ]
    out_path = "awa/src/awa_g2p_data.h"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out_path} ({os.path.getsize(out_path)} bytes)")

if __name__ == "__main__":
    main()
