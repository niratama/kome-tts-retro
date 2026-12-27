#!/usr/bin/env python3
"""
Generate integer lookup tables (src/lut_fixed.h) for fixed-point kome-tts.
No <math.h> needed in the C runtime!
"""
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_LUT_H = os.path.join(ROOT, "src", "lut_fixed.h")


def clamp_i16(v):
    return max(-32768, min(32767, int(round(v))))


def main():
    os.makedirs(os.path.dirname(OUT_LUT_H), exist_ok=True)
    # 512-entry sine table in Q15 (-32767..+32767)
    sin512 = [clamp_i16(math.sin(2.0 * math.pi * i / 512.0) * 32767.0) for i in range(512)]
    # 256-entry 2^(i/256) in Q15 (32768..65359)
    exp2_frac = [int(round((2.0 ** (i / 256.0)) * 32768.0)) for i in range(256)]
    # Cepstral lifters in Q14 (max 2.0 -> 32768, clamp to 32767)
    lift80 = [32767 if i == 0 else clamp_i16((1.0 / (1.0 + i / 4.0)) * 16384.0) for i in range(80)]
    lift_p16 = [clamp_i16((1.0 / (1.0 + (i + 1) / 4.0)) * 16384.0) for i in range(16)]
    # log1p(t) / 4.0 for t = 0..127 in Q12 (for decoder positional feature)
    log1p_q12 = [clamp_i16((math.log1p(t) / 4.0) * 4096.0) for t in range(128)]

    total_bytes = (len(sin512) + len(exp2_frac) + len(lift80) + len(lift_p16) + len(log1p_q12)) * 2

    with open(OUT_LUT_H, "w", encoding="utf-8") as f:
        f.write("/* Auto-generated integer lookup tables for kome_fixed.c */\n")
        f.write("#ifndef LUT_FIXED_H\n#define LUT_FIXED_H\n\n")
        f.write("#include <stdint.h>\n\n")

        def emit_i16(name, arr):
            f.write(f"static const int16_t {name}[{len(arr)}] = {{\n")
            for i in range(0, len(arr), 12):
                f.write("    " + ", ".join(f"{x:6d}" for x in arr[i : i + 12]) + ",\n")
            f.write("};\n\n")

        def emit_u16(name, arr):
            f.write(f"static const uint16_t {name}[{len(arr)}] = {{\n")
            for i in range(0, len(arr), 12):
                f.write("    " + ", ".join(f"{x:6d}" for x in arr[i : i + 12]) + ",\n")
            f.write("};\n\n")

        emit_i16("LUT_SIN512", sin512)
        emit_u16("LUT_EXP2_FRAC", exp2_frac)
        emit_i16("LUT_LIFT80", lift80)
        emit_i16("LUT_LIFT_P16", lift_p16)
        emit_i16("LUT_LOG1P_Q12", log1p_q12)
        f.write(f"/* Total LUT ROM footprint: {total_bytes} bytes */\n")
        f.write("#endif /* LUT_FIXED_H */\n")

    print(f"Wrote {OUT_LUT_H} ({total_bytes:,} bytes)")


if __name__ == "__main__":
    main()
