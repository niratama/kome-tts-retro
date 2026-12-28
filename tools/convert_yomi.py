#!/usr/bin/env python3
"""
Convert models/mame-yomi.bin (Apache-2.0, mame-tts) into a Shift-JIS (CP932)
native fixed-point C header: src/yomi_data.h.
Zero runtime Unicode conversion table needed on X68000 / MSX2!
"""
import json
import math
import os
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_PATH = os.path.join(ROOT, "models", "mame-yomi.bin")
OUT_H = os.path.join(ROOT, "src", "yomi_data.h")


def unpack_bits(buf, n, bits):
    mask = (1 << bits) - 1
    out = []
    blen = len(buf)
    for i in range(n):
        p = i * bits
        q = p >> 3
        word = buf[q]
        if q + 1 < blen:
            word |= buf[q + 1] << 8
        if q + 2 < blen:
            word |= buf[q + 2] << 16
        if q + 3 < blen:
            word |= buf[q + 3] << 24
        out.append((word >> (p & 7)) & mask)
    return out


def clamp_i16(v):
    return max(-32768, min(32767, int(round(v))))


def clamp_i8(v):
    return max(-128, min(127, int(round(v))))


def load_scales(S, h, name):
    sp = h[name][0]
    if len(h[name]) > 1:
        qs = unpack_bits(S[name + "s"], sp[0], 4)
        return [2.0 ** (h[name][1] + h[name][2] * z) for z in qs]
    raw = S[name + "s"]
    return list(struct.unpack(f"<{len(raw)//2}e", raw))


def main():
    with open(BIN_PATH, "rb") as f:
        raw = f.read()

    S = {}
    i = 0
    while i < len(raw):
        n = raw[i]
        k = raw[i + 1 : i + 1 + n].decode("utf-8")
        L = struct.unpack_from("<I", raw, i + 1 + n)[0]
        S[k] = raw[i + 5 + n : i + 5 + n + L]
        i += 5 + n + L

    h = json.loads(S["hdr"].decode("utf-8"))

    # Decode codepoints
    cps = []
    x = sh = acc = 0
    for b in S["cp"]:
        x |= (b & 127) << sh
        sh += 7
        if b < 128:
            acc += x
            cps.append(chr(acc))
            x = sh = 0

    # Decode reading strings (keep as raw 1-byte kana IDs: 1..90=ァ..ヶ, 91=ー, 0=end)
    # In mame-yomi.js: KANA[0]='', KANA[1..90]=0x30a1..0x30fa, KANA[91]='ー'
    rs_list = []
    cur = []
    for b in S["rs"]:
        if b == 0:
            rs_list.append(bytes(cur))
            cur = []
        else:
            cur.append(b)
    if cur:
        rs_list.append(bytes(cur))

    # Build packed kana string pool + offsets
    kana_pool = bytearray()
    rs_off = []
    for rbytes in rs_list:
        rs_off.append(len(kana_pool))
        kana_pool.extend(rbytes)
        kana_pool.append(0)

    # Build SJIS-keyed char entries
    entries = []
    read_offs = []  # flat array of uint16 offsets into kana_pool
    j = 0
    p = 0
    v = 4
    skipped = 0
    for idx, ch in enumerate(cps):
        f = S["nc"][idx]
        nr = f & 15
        cid = v if (f & 16) else 0
        if f & 16:
            v += 1
        r_indices = []
        for _ in range(nr):
            ri = S["ri"][j] | (S["rh"][j] << 8)
            r_indices.append(rs_off[ri])
            j += 1
        pe_off = p
        p += nr - 1

        try:
            enc = ch.encode("cp932")
        except UnicodeEncodeError:
            skipped += 1
            continue
        if len(enc) == 1:
            sjis = enc[0]
        elif len(enc) == 2:
            sjis = (enc[0] << 8) | enc[1]
        else:
            skipped += 1
            continue

        r_start = len(read_offs)
        read_offs.extend(r_indices)
        entries.append((sjis, cid, r_start, pe_off, nr))

    # Sort by SJIS code for binary search (dedup if any rare variant maps to same CP932)
    entries.sort(key=lambda e: e[0])
    dedup = []
    for e in entries:
        if not dedup or dedup[-1][0] != e[0]:
            dedup.append(e)
    entries = dedup
    print(f"SJIS chars: {len(entries)} (skipped {skipped} non-CP932), kana_pool={len(kana_pool)} B, read_offs={len(read_offs)}")

    # Unpack dw.0 and dw.1 to transposed [7, 160] Q12 int16
    dw_tables = {}
    for name in ["dw.0", "dw.1"]:
        sp = h[name][0]
        d = sp[0]
        q = unpack_bits(S[name], d * 7, 4)
        sc = load_scales(S, h, name)
        trans = [clamp_i16((q[ch * 7 + k] - 7.5) * sc[ch] * 4096.0) for k in range(7) for ch in range(d)]
        dw_tables[name] = trans

    # g and b -> Q12 int16
    gb_tables = {}
    for name in ["g", "b"]:
        if len(h[name]) > 1:
            raw_i8 = struct.unpack(f"<{len(S[name])}b", S[name])
            vals = [x * h[name][1] for x in raw_i8]
        else:
            vals = list(struct.unpack(f"<{len(S[name])//2}e", S[name]))
        gb_tables[name] = [clamp_i16(x * 4096.0) for x in vals]

    # bias (6-bit packed -> z/4 - 10) in Q8 int16 (or int8? range -10..+5.75 -> Q4 int8 fits! Keep Q8 int16 for exactness, 16KB -> or Q4 int8 8KB)
    n_pe = h["pe"][0][0]
    bias_q = unpack_bits(S["bias"], n_pe, 6)
    bias_q4_i8 = [clamp_i8(z - 40) for z in bias_q]  # EXACT! z/4 - 10 = (z - 40) / 4 (Q2!) -> zero loss, 1 byte each!

    # mem table (16-bit packed: 12-bit fp + 4-bit val = 16 bits exactly!)
    mem_cfg = h["mem"]
    mem_vals = unpack_bits(S["mem"], mem_cfg[3], mem_cfg[4] + 4)

    # Emit C header
    total_bytes = 0
    with open(OUT_H, "w", encoding="utf-8") as f:
        f.write("/* Auto-generated SJIS-native mame-yomi model (Apache-2.0, mame-tts) */\n")
        f.write("#ifndef YOMI_DATA_H\n#define YOMI_DATA_H\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write(f"#define YOMI_DE     {h['emb'][0][1]}\n")
        f.write(f"#define YOMI_D      {h['up'][0][1]}\n")
        f.write(f"#define YOMI_DX     {h['w1.0'][0][1]}\n")
        f.write(f"#define YOMI_DO     {h['out'][0][1]}\n")
        f.write(f"#define YOMI_LOOPS  {h['loops']}\n")
        f.write(f"#define YOMI_NCHARS {len(entries)}\n")
        f.write(f"#define YOMI_TH_Q8  {int(round(h['th'] * 256.0))}\n")
        f.write(f"#define YOMI_MEM_SEED {mem_cfg[0]}\n")
        f.write(f"#define YOMI_MEM_SEG  {mem_cfg[1]}\n")
        f.write(f"#define YOMI_MEM_CNT  {mem_cfg[2]}\n")
        f.write(f"#define YOMI_MEM_FP   {mem_cfg[4]}\n\n")

        # Accent bias ab[9] in Q10
        ab_q10 = [clamp_i16(x * 1024.0) for x in h["ab"]]
        f.write("static const int16_t YOMI_AB_Q10[9] = { " + ", ".join(str(x) for x in ab_q10) + " };\n\n")

        # Char entry struct (10 bytes each -> compact)
        f.write("typedef struct {\n")
        f.write("    uint16_t sjis;\n")
        f.write("    uint16_t id;\n")
        f.write("    uint16_t r_off;\n")
        f.write("    uint16_t pe_off;\n")
        f.write("    uint8_t  nr;\n")
        f.write("    uint8_t  pad;\n")
        f.write("} YomiChar;\n\n")

        total_bytes += len(entries) * 10
        f.write(f"static const YomiChar YOMI_CHARS[{len(entries)}] = {{\n")
        for i in range(0, len(entries), 4):
            chunk = ", ".join(f"{{{e[0]},{e[1]},{e[2]},{e[3]},{e[4]},0}}" for e in entries[i : i + 4])
            f.write(f"    {chunk},\n")
        f.write("};\n\n")

        def emit_u8(name, arr):
            nonlocal total_bytes
            total_bytes += len(arr)
            f.write(f"static const uint8_t {name}[{len(arr)}] = {{\n")
            for i in range(0, len(arr), 16):
                f.write("    " + ", ".join(f"0x{x:02x}" for x in arr[i : i + 16]) + ",\n")
            f.write("};\n\n")

        def emit_i8(name, arr):
            nonlocal total_bytes
            total_bytes += len(arr)
            f.write(f"static const int8_t {name}[{len(arr)}] = {{\n")
            for i in range(0, len(arr), 16):
                f.write("    " + ", ".join(f"{x:4d}" for x in arr[i : i + 16]) + ",\n")
            f.write("};\n\n")

        def emit_u16(name, arr):
            nonlocal total_bytes
            total_bytes += len(arr) * 2
            f.write(f"static const uint16_t {name}[{len(arr)}] = {{\n")
            for i in range(0, len(arr), 12):
                f.write("    " + ", ".join(f"{x:5d}" for x in arr[i : i + 12]) + ",\n")
            f.write("};\n\n")

        def emit_i16(name, arr):
            nonlocal total_bytes
            total_bytes += len(arr) * 2
            f.write(f"static const int16_t {name}[{len(arr)}] = {{\n")
            for i in range(0, len(arr), 12):
                f.write("    " + ", ".join(f"{x:6d}" for x in arr[i : i + 12]) + ",\n")
            f.write("};\n\n")

        emit_u8("YOMI_KANA_POOL", list(kana_pool))
        emit_u16("YOMI_READ_OFFS", read_offs)
        emit_i8("YOMI_BIAS_Q2", bias_q4_i8)
        emit_u16("YOMI_MEM", mem_vals)

        # 2-bit packed weights + Q12 half-scales (scale/2 * 4096 = scale * 2048)
        # Supports scale up to 16.0 without saturating int16 (up scale max is ~4.88)!
        for name in ["emb", "pe", "up", "out", "acc", "w1.0", "w2.0", "w1.1", "w2.1"]:
            cname = "YOMI_" + name.replace(".", "_").upper()
            sc = load_scales(S, h, name)
            sc_q12 = [clamp_i16(s * 2048.0) for s in sc]
            emit_u8(cname + "_Q", list(S[name]))
            emit_i16(cname + "_S", sc_q12)

        emit_i16("YOMI_DW0", dw_tables["dw.0"])
        emit_i16("YOMI_DW1", dw_tables["dw.1"])
        emit_i16("YOMI_G", gb_tables["g"])
        emit_i16("YOMI_B", gb_tables["b"])

        f.write(f"/* Total SJIS mame-yomi ROM footprint: {total_bytes} bytes ({total_bytes/1024:.2f} KB) */\n")
        f.write("#endif /* YOMI_DATA_H */\n")

    print(f"Wrote {OUT_H} ({total_bytes:,} bytes = {total_bytes/1024:.2f} KB)")

    # ---- Also emit external MC68000-native big-endian YOMI.DAT + tiny src/yomi_layout.h ----
    OUT_DAT = os.path.join(ROOT, "YOMI.DAT")
    OUT_LAY = os.path.join(ROOT, "src", "yomi_layout.h")
    blob = bytearray()
    offsets = {}

    def align2():
        if len(blob) & 1:
            blob.append(0)

    # 8-byte header: "YOMI" + uint32 total_size (patched at end)
    blob.extend(b"YOMI\x00\x00\x00\x00")

    # 1. YOMI_CHARS (5330 * 10 bytes, big-endian >HHHHBB)
    align2()
    offsets["YOMI_CHARS"] = len(blob)
    for e in entries:
        blob.extend(struct.pack(">HHHHBB", e[0], e[1], e[2], e[3], e[4], 0))

    # 2. All 16-bit arrays contiguously (so little-endian host can bswap16 in one range!)
    align2()
    u16_start = len(blob)

    def pack_u16(name, arr):
        align2()
        offsets[name] = len(blob)
        for v in arr:
            blob.extend(struct.pack(">H", v & 0xFFFF))

    def pack_i16(name, arr):
        align2()
        offsets[name] = len(blob)
        for v in arr:
            blob.extend(struct.pack(">h", v))

    pack_u16("YOMI_READ_OFFS", read_offs)
    pack_u16("YOMI_MEM", mem_vals)
    for name in ["emb", "pe", "up", "out", "acc", "w1.0", "w2.0", "w1.1", "w2.1"]:
        cname = "YOMI_" + name.replace(".", "_").upper()
        sc = load_scales(S, h, name)
        sc_q12 = [clamp_i16(s * 2048.0) for s in sc]
        pack_i16(cname + "_S", sc_q12)
    pack_i16("YOMI_DW0", dw_tables["dw.0"])
    pack_i16("YOMI_DW1", dw_tables["dw.1"])
    pack_i16("YOMI_G", gb_tables["g"])
    pack_i16("YOMI_B", gb_tables["b"])
    u16_end = len(blob)

    # 3. All 8-bit arrays
    def pack_u8(name, arr):
        offsets[name] = len(blob)
        blob.extend(bytes(x & 0xFF for x in arr))

    pack_u8("YOMI_KANA_POOL", list(kana_pool))
    pack_u8("YOMI_BIAS_Q2", [x & 0xFF for x in bias_q4_i8])
    for name in ["emb", "pe", "up", "out", "acc", "w1.0", "w2.0", "w1.1", "w2.1"]:
        cname = "YOMI_" + name.replace(".", "_").upper()
        pack_u8(cname + "_Q", list(S[name]))

    align2()
    dat_size = len(blob)
    struct.pack_into(">I", blob, 4, dat_size)

    with open(OUT_DAT, "wb") as f:
        f.write(blob)
    bin_dat = os.path.join(ROOT, "bin", "YOMI.DAT")
    os.makedirs(os.path.dirname(bin_dat), exist_ok=True)
    with open(bin_dat, "wb") as f:
        f.write(blob)

    with open(OUT_LAY, "w", encoding="utf-8", newline="\n") as f:
        f.write("/* Auto-generated layout header for external YOMI.DAT (MC68000 big-endian native) */\n")
        f.write("#ifndef YOMI_LAYOUT_H\n#define YOMI_LAYOUT_H\n#include <stdint.h>\n\n")
        f.write(f"#define YOMI_DE       {h['emb'][0][1]}\n")
        f.write(f"#define YOMI_D        {h['up'][0][1]}\n")
        f.write(f"#define YOMI_DX       {h['w1.0'][0][1]}\n")
        f.write(f"#define YOMI_DO       {h['out'][0][1]}\n")
        f.write(f"#define YOMI_LOOPS    {h['loops']}\n")
        f.write(f"#define YOMI_NCHARS   {len(entries)}\n")
        f.write(f"#define YOMI_TH_Q8    {int(round(h['th'] * 256.0))}\n")
        f.write(f"#define YOMI_MEM_SEED {mem_cfg[0]}\n")
        f.write(f"#define YOMI_MEM_SEG  {mem_cfg[1]}\n")
        f.write(f"#define YOMI_MEM_CNT  {mem_cfg[2]}\n")
        f.write(f"#define YOMI_MEM_FP   {mem_cfg[4]}\n")
        f.write(f"#define YOMI_DAT_SIZE {dat_size}\n")
        f.write(f"#define YOMI_U16_START {u16_start}\n")
        f.write(f"#define YOMI_U16_END   {u16_end}\n\n")
        f.write("static const int16_t YOMI_AB_Q10[9] = { " + ", ".join(str(x) for x in ab_q10) + " };\n\n")
        f.write("typedef struct {\n")
        f.write("    uint16_t sjis;\n")
        f.write("    uint16_t id;\n")
        f.write("    uint16_t r_off;\n")
        f.write("    uint16_t pe_off;\n")
        f.write("    uint8_t  nr;\n")
        f.write("    uint8_t  pad;\n")
        f.write("} YomiChar;\n\n")
        for k, v in offsets.items():
            f.write(f"#define OFF_{k:15s} {v}\n")
        f.write("\n#endif /* YOMI_LAYOUT_H */\n")

    print(f"Wrote {OUT_DAT} ({dat_size:,} bytes = {dat_size/1024:.2f} KB) and {OUT_LAY}")


if __name__ == "__main__":
    main()
