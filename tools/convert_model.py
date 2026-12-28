#!/usr/bin/env python3
"""
Convert kome-min.tts (voice-16kb.bin) into:
  1. src/model_ref.h   - float32 reference weights
  2. src/model_fixed.h - compact quantized / Q-format integer weights for 16-bit / 8-bit CPUs
Uses only Python's standard library.
"""
import json
import math
import os
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_PATH = os.path.join(ROOT, "models", "voice-16kb.bin")
OUT_REF_H = os.path.join(ROOT, "src", "model_ref.h")
OUT_FIX_H = os.path.join(ROOT, "src", "model_fixed.h")
OUT_X68K_W_H = os.path.join(ROOT, "src", "model_x68k_w.h")


def load_voice_bin(path):
    with open(path, "rb") as f:
        b = f.read()
    n = struct.unpack("<I", b[:4])[0]
    head = json.loads(b[4 : 4 + n])
    at = 4 + n
    tensors = {}
    raw_quant = {}
    meta = {}
    for name, shape, bits, ax in head["t"]:
        size = math.prod(shape)
        if bits == 16:
            vals = list(struct.unpack_from(f"<{size}e", b, at))
            at += 2 * size
            meta[name] = {"shape": shape, "bits": bits, "ax": ax}
            raw_quant[name] = None
        else:
            ns = size // shape[ax] if shape[ax] > 0 else 1
            scales = list(struct.unpack_from(f"<{ns}e", b, at))
            at += 2 * ns
            nb = (size * bits + 7) // 8
            raw = b[at : at + nb]
            at += nb
            per = math.prod(shape[1:]) if len(shape) > 1 else 1
            mask = (1 << bits) - 1
            half = mask / 2.0
            q_vals = []
            vals = []
            for i in range(size):
                p = i * bits
                bi = p >> 3
                word = raw[bi] | ((raw[bi + 1] << 8) if bi + 1 < nb else 0)
                q = (word >> (p & 7)) & mask
                s = scales[i // per] if ax > 0 else scales[i % ns]
                q_vals.append(q)
                vals.append((q - half) * s)
            meta[name] = {"shape": shape, "bits": bits, "ax": ax}
            raw_quant[name] = {"q": q_vals, "scales": scales, "bits": bits, "ax": ax}
        tensors[name] = vals
    return head["cfg"], tensors, raw_quant, meta


def c_name(name):
    return "W_" + name.replace(".", "_")


def write_ref_header(cfg, tensors, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("/* Auto-generated from models/voice-16kb.bin (Apache-2.0, kome-tts) */\n")
        f.write("#ifndef MODEL_REF_H\n#define MODEL_REF_H\n\n")
        f.write(f"#define KOME_D      {int(cfg['d'])}\n")
        f.write(f"#define KOME_EX     {int(cfg['d'] * cfg['ex'])}\n")
        f.write(f"#define KOME_EB     {int(cfg['eb'])}\n")
        f.write(f"#define KOME_EL     {int(cfg['el'])}\n")
        f.write(f"#define KOME_DB     {int(cfg['db'])}\n")
        f.write(f"#define KOME_DL     {int(cfg['dl'])}\n")
        f.write("#define KOME_VOCAB  56\n")
        f.write("#define KOME_OUT    135\n\n")
        for name, vals in tensors.items():
            cname = c_name(name)
            f.write(f"static const float {cname}[{len(vals)}] = {{\n")
            for i in range(0, len(vals), 8):
                chunk = ", ".join(f"{x:.7e}f" for x in vals[i : i + 8])
                f.write(f"    {chunk},\n")
            f.write("};\n\n")
        f.write("#endif /* MODEL_REF_H */\n")


def clamp_i16(v):
    iv = int(round(v))
    return max(-32768, min(32767, iv))


def pack_nibbles(q_vals):
    """Pack two 4-bit unsigned values (0..15) per byte: low nibble first."""
    out = []
    for i in range(0, len(q_vals), 2):
        lo = q_vals[i] & 0x0F
        hi = (q_vals[i + 1] & 0x0F) if (i + 1 < len(q_vals)) else 0
        out.append(lo | (hi << 4))
    return out


def write_fixed_header(cfg, tensors, raw_quant, meta, out_path):
    """
    Fixed-point model layout:
      - 3-bit matrices (w1, w2): 4-bit packed q (0..7 => signed 2*q-7 in {-7,-5,-3,-1,1,3,5,7})
        plus per-output-channel scale in Q14 (scale_f * 0.5 * 16384), so:
        real_val = (2*q - 7) * (scale_q14 / 16384.0)
      - 4-bit matrices (dur, out): 4-bit packed q (0..15 => 2*q-15) + Q14 scale/2
      - 4-bit depthwise (enc.dw.0, dec.dw.0): transposed to [7, D] in Q12 int16 (tiny: 336 entries each)
      - 4-bit embeddings (tok, pit): Q12 int16 or 4-bit packed + row scale Q14
        (we keep 4-bit packed + row scale Q14 to keep ROM compact!)
      - 16-bit params (v1[mio], v2[mio], pos, durb, outb, mean, std, enc.g/b, dec.g/b): Q12 int16
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    d = int(cfg["d"])
    total_rom_bytes = 0

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("/* Auto-generated fixed-point model from models/voice-16kb.bin (Apache-2.0) */\n")
        f.write("#ifndef MODEL_FIXED_H\n#define MODEL_FIXED_H\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write(f"#define KOME_D      {d}\n")
        f.write(f"#define KOME_EX     {int(d * cfg['ex'])}\n")
        f.write(f"#define KOME_EL     {int(cfg['el'])}\n")
        f.write(f"#define KOME_DL     {int(cfg['dl'])}\n")
        f.write("#define KOME_VOCAB  56\n")
        f.write("#define KOME_OUT    135\n\n")

        def emit_u8(cname, arr):
            nonlocal total_rom_bytes
            total_rom_bytes += len(arr)
            f.write(f"static const uint8_t {cname}[{len(arr)}] = {{\n")
            for i in range(0, len(arr), 16):
                f.write("    " + ", ".join(f"0x{x:02x}" for x in arr[i : i + 16]) + ",\n")
            f.write("};\n\n")

        def emit_i16(cname, arr):
            nonlocal total_rom_bytes
            total_rom_bytes += len(arr) * 2
            f.write(f"static const int16_t {cname}[{len(arr)}] = {{\n")
            for i in range(0, len(arr), 12):
                f.write("    " + ", ".join(f"{x:6d}" for x in arr[i : i + 12]) + ",\n")
            f.write("};\n\n")

        # 1. Quantized 3-bit / 4-bit matrices (packed 2 weights per byte)
        for name in ["enc.w1.0", "enc.w2.0", "dec.w1.0", "dec.w2.0", "dur", "out", "tok", "pit"]:
            rq = raw_quant[name]
            packed = pack_nibbles(rq["q"])
            # scale_half_q14 = (scale / 2.0) * 16384 = scale * 8192
            scales_q14 = [clamp_i16(s * 8192.0) for s in rq["scales"]]
            emit_u8(c_name(name) + "_q", packed)
            emit_i16(c_name(name) + "_s", scales_q14)

        # 2. Depthwise conv kernels transposed to [7, D] in Q12 int16 (672 bytes each)
        for name in ["enc.dw.0", "dec.dw.0"]:
            vals = tensors[name]
            trans = [clamp_i16(vals[j * 7 + k] * 4096.0) for k in range(7) for j in range(d)]
            emit_i16(c_name(name), trans)

        # 3. Single voice embeddings (mio = index 1) in Q12 int16
        for name in ["v1", "v2"]:
            vals = tensors[name][d : 2 * d]
            emit_i16(c_name(name), [clamp_i16(x * 4096.0) for x in vals])

        # 4. Remaining 16-bit tensors in Q12 int16
        for name in ["pos", "durb", "outb", "mean", "std", "enc.g", "enc.b", "dec.g", "dec.b"]:
            vals = tensors[name]
            emit_i16(c_name(name), [clamp_i16(x * 4096.0) for x in vals])

        f.write(f"/* Total ROM footprint: {total_rom_bytes} bytes */\n")
        f.write("#endif /* MODEL_FIXED_H */\n")

    return total_rom_bytes


def write_x68k_block6_header(raw_quant, meta, out_path):
    """
    Generate unpacked, block-6 reordered, pre-scaled (q * 4) byte tables
    for MC68000 register-resident matvec_3bit_q10 (D2..D7 accumulators).
    Layout: [m/6][k][6], each byte = q * 4 in {0,4,8,12,16,20,24,28}.
    """
    total_bytes = 0
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("/* Auto-generated block-6 offset weights for MC68000 asm matvec */\n")
        f.write("#ifndef MODEL_X68K_W_H\n#define MODEL_X68K_W_H\n\n")
        f.write("#include <stdint.h>\n\n")
        for name in ["enc.w1.0", "enc.w2.0", "dec.w1.0", "dec.w2.0", "out"]:
            k, m = meta[name]["shape"]
            m_pad = ((m + 5) // 6) * 6
            q = raw_quant[name]["q"]
            arr = []
            for b in range(m_pad // 6):
                c0 = b * 6
                for j in range(k):
                    base = j * m + c0
                    for u in range(6):
                        qv = q[base + u] if (c0 + u < m) else 0
                        arr.append(qv * 4)
            total_bytes += len(arr)
            cname = c_name(name) + "_blk6"
            f.write(f"static const uint8_t {cname}[{len(arr)}] = {{\n")
            for i in range(0, len(arr), 18):
                f.write("    " + ", ".join(f"{x:2d}" for x in arr[i : i + 18]) + ",\n")
            f.write("};\n\n")
        f.write(f"/* Total unpacked block-6 weight ROM: {total_bytes} bytes */\n")
        f.write("#endif /* MODEL_X68K_W_H */\n")
    return total_bytes


def main():
    cfg, tensors, raw_quant, meta = load_voice_bin(BIN_PATH)
    write_ref_header(cfg, tensors, OUT_REF_H)
    rom_bytes = write_fixed_header(cfg, tensors, raw_quant, meta, OUT_FIX_H)
    blk6_bytes = write_x68k_block6_header(raw_quant, meta, OUT_X68K_W_H)
    print(f"Wrote {OUT_REF_H}")
    print(f"Wrote {OUT_FIX_H} (ROM footprint: {rom_bytes:,} bytes = {rom_bytes/1024:.2f} KB)")
    print(f"Wrote {OUT_X68K_W_H} (Block-6 weights: {blk6_bytes:,} bytes = {blk6_bytes/1024:.2f} KB)")


if __name__ == "__main__":
    main()
