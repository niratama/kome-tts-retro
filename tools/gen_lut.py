#!/usr/bin/env python3
"""
Generate integer lookup tables (src/lut_fixed.h) for fixed-point kome-tts.
Includes:
  - LUT_SIN512      : 512-entry Q15 sine table
  - LUT_EXP2_FRAC   : 256-entry Q15 2^(i/256) table
  - LUT_LIFT80/P16  : Q14 cepstral lifters
  - LUT_LOG1P_Q12   : Q12 log1p(t)/4 positional feature
  - LUT_PULSE_NH    : 12 harmonic-count bands for precomputed Dirichlet pulses
  - LUT_PULSE       : 12 x 256 Q12 band-limited pulse wavetables (zero divs.w!)
  - LUT_GAUSS512    : 512-entry Q12 precomputed Gaussian noise table
No <math.h> needed in the C runtime!
"""
import math
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_LUT_H = os.path.join(ROOT, "src", "lut_fixed.h")

PULSE_NH = [8, 12, 16, 20, 24, 28, 34, 40, 48, 58, 72, 96]


def clamp_i16(v):
    return max(-32768, min(32767, int(round(v))))


def build_pulse_table(nh, size=256):
    """Band-limited pulse wavetable (Dirichlet kernel * sqrt(2/nh)) in Q12."""
    norm = math.sqrt(2.0 / nh)
    tbl = []
    for i in range(size):
        th = 2.0 * math.pi * i / size
        d = 2.0 * math.sin(th * 0.5)
        if abs(d) < 1e-6:
            s = float(nh)
        else:
            s = math.sin((nh + 0.5) * th) / d - 0.5
        tbl.append(clamp_i16(s * norm * 4096.0))
    return tbl


def main():
    os.makedirs(os.path.dirname(OUT_LUT_H), exist_ok=True)
    sin512 = [clamp_i16(math.sin(2.0 * math.pi * i / 512.0) * 32767.0) for i in range(512)]
    exp2_frac = [int(round((2.0 ** (i / 256.0)) * 32768.0)) for i in range(256)]
    lift80 = [32767 if i == 0 else clamp_i16((1.0 / (1.0 + i / 4.0)) * 16384.0) for i in range(80)]
    lift_p16 = [clamp_i16((1.0 / (1.0 + (i + 1) / 4.0)) * 16384.0) for i in range(16)]
    log1p_q12 = [clamp_i16((math.log1p(t) / 4.0) * 4096.0) for t in range(128)]

    pulse_tables = [build_pulse_table(nh, 256) for nh in PULSE_NH]
    rng = random.Random(12345)
    gauss512 = [clamp_i16(rng.gauss(0.0, 1.0) * 4096.0) for _ in range(512)]

    total_bytes = (
        len(sin512)
        + len(exp2_frac)
        + len(lift80)
        + len(lift_p16)
        + len(log1p_q12)
        + len(PULSE_NH) * 256
        + len(gauss512)
    ) * 2 + len(PULSE_NH)

    with open(OUT_LUT_H, "w", encoding="utf-8") as f:
        f.write("/* Auto-generated integer lookup tables for kome_fixed / kome_x68k */\n")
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

        f.write(f"#define LUT_PULSE_BANDS {len(PULSE_NH)}\n")
        f.write("static const uint8_t LUT_PULSE_NH[LUT_PULSE_BANDS] = { "
                + ", ".join(str(x) for x in PULSE_NH) + " };\n\n")
        f.write("static const int16_t LUT_PULSE[LUT_PULSE_BANDS][256] = {\n")
        for tbl in pulse_tables:
            f.write("  {\n")
            for i in range(0, 256, 12):
                f.write("    " + ", ".join(f"{x:6d}" for x in tbl[i : i + 12]) + ",\n")
            f.write("  },\n")
        f.write("};\n\n")

        emit_i16("LUT_GAUSS512", gauss512)
        f.write(f"/* Total LUT ROM footprint: {total_bytes} bytes */\n")
        f.write("#endif /* LUT_FIXED_H */\n")

    print(f"Wrote {OUT_LUT_H} ({total_bytes:,} bytes = {total_bytes/1024:.2f} KB)")


if __name__ == "__main__":
    main()
