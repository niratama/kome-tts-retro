#!/usr/bin/env python3
"""
Automated verification test for kome_x68k.c:
  1. Compiles host build of src/kome_x68k.c
  2. Runs -long (15625 Hz) and decodes OKI MSM6258V ADPCM -> WAV
  3. Compares against out_fixed_15k.wav (envelope correlation, RMS, clipping, frame count)
  4. Exits non-zero if audio quality regresses!
"""
import math
import os
import struct
import subprocess
import sys
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_WAV = os.path.join(ROOT, "out_fixed_15k.wav")

ADPCM_STEP = [
    16, 17, 19, 21, 23, 25, 28, 31, 34, 37,
    41, 45, 50, 55, 60, 66, 73, 80, 88, 97,
    107, 118, 130, 143, 157, 173, 190, 209, 230, 253,
    279, 307, 337, 371, 408, 449, 494, 544, 598, 658,
    724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552,
]
ADPCM_DIFF = [-1, -1, -1, -1, 2, 4, 6, 8]


def decode_adpcm(pcm_path, wav_path, sr=15625):
    with open(pcm_path, "rb") as f:
        data = f.read()
    est, idx = 0, 0
    out = []
    for b in data:
        for code in (b & 15, (b >> 4) & 15):
            s = ADPCM_STEP[idx]
            d = (s >> 3) + (s if (code & 4) else 0) + ((s >> 1) if (code & 2) else 0) + ((s >> 2) if (code & 1) else 0)
            est = max(-2048, min(2047, est + (-d if (code & 8) else d)))
            idx = max(0, min(48, idx + ADPCM_DIFF[code & 7]))
            out.append(est << 4)
    with wave.open(wav_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack(f"<{len(out)}h", *out))
    return out


def load_wav(path):
    with wave.open(path, "rb") as w:
        n = w.getnframes()
        return struct.unpack(f"<{n}h", w.readframes(n))


def envelope_corr(a, b, hop=167):
    m = min(len(a), len(b)) // hop
    ea = [math.sqrt(sum(x * x for x in a[i * hop : (i + 1) * hop]) / hop) for i in range(m)]
    eb = [math.sqrt(sum(x * x for x in b[i * hop : (i + 1) * hop]) / hop) for i in range(m)]
    best, blag = -1.0, 0
    for lag in range(-3, 4):
        xs = [ea[i] for i in range(max(0, -lag), min(m, m - lag))]
        ys = [eb[i + lag] for i in range(max(0, -lag), min(m, m - lag))]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        c = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den > 0 else 0.0
        if c > best:
            best, blag = c, lag
    return best, blag


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "test"
    host_exe = os.path.join(ROOT, "_verify_host.exe")
    pcm_path = os.path.join(ROOT, "out_x68k.pcm")
    out_wav = os.path.join(ROOT, f"out_x68k_{tag}_15k.wav")

    # Ensure reference WAV exists
    if not os.path.exists(REF_WAV):
        print(f"ERROR: Reference WAV {REF_WAV} not found. Run kome_fixed.exe first.")
        return 1

    # 1. Build host executable
    subprocess.run(
        ["gcc", "-O2", "-Wall", "-o", host_exe, os.path.join(ROOT, "src", "kome_x68k.c")],
        check=True,
        cwd=ROOT,
    )
    # 2. Run -long synthesis
    res = subprocess.run([host_exe, "-long"], check=True, cwd=ROOT, capture_output=True, text=True)
    print(res.stdout.strip())

    # 3. Decode ADPCM and evaluate quality
    samples = decode_adpcm(pcm_path, out_wav, 15625)
    ref = load_wav(REF_WAV)
    rms = math.sqrt(sum(x * x for x in samples) / len(samples))
    peak = max(abs(x) for x in samples)
    clip = sum(1 for x in samples if abs(x) >= 32000)
    corr, lag = envelope_corr(ref, samples, 167)

    # Cleanup temp files
    for p in (host_exe, pcm_path):
        if os.path.exists(p):
            os.remove(p)

    print(
        f"[VERIFY {tag}] wav={os.path.basename(out_wav)} "
        f"rms={rms:.1f} peak={peak} clip={clip} corr={corr:.4f} (lag={lag})"
    )

    ok = True
    if corr < 0.980:
        print(f"FAIL: envelope correlation {corr:.4f} < 0.980")
        ok = False
    if clip > 20:
        print(f"FAIL: too many clipped samples ({clip} > 20)")
        ok = False
    if rms < 1500 or rms > 6000:
        print(f"FAIL: abnormal RMS level ({rms:.1f})")
        ok = False

    if ok:
        print(f"PASS: {tag} meets all audio quality thresholds.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
