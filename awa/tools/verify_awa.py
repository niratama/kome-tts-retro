#!/usr/bin/env python3
"""
Verify awa-tts fixed-point / X68000 builds against awa-tts C++ float reference.
Usage:
  python awa/tools/verify_awa.py <wav_path>
  python awa/tools/verify_awa.py --x68k <label>
"""
import math
import os
import struct
import subprocess
import sys
import wave

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tools.verify_x68k import decode_adpcm

def read_wav(path):
    with wave.open(path, 'rb') as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        data = struct.unpack('<' + 'h' * n, wf.readframes(n))
    return sr, data

def resample_linear(samples, src_sr, dst_sr):
    if src_sr == dst_sr:
        return samples
    out_n = int(round(len(samples) * dst_sr / src_sr))
    ratio = src_sr / dst_sr
    out = []
    n = len(samples)
    for i in range(out_n):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        a = samples[idx] if idx < n else 0
        b = samples[idx + 1] if idx + 1 < n else a
        out.append(a + (b - a) * frac)
    return out

def env_corr(a, b, win=160):
    na = len(a) // win
    nb = len(b) // win
    n = min(na, nb)
    ea = [math.sqrt(sum(x*x for x in a[i*win:(i+1)*win]) / win) for i in range(n)]
    eb = [math.sqrt(sum(x*x for x in b[i*win:(i+1)*win]) / win) for i in range(n)]
    ma = sum(ea) / n
    mb = sum(eb) / n
    num = sum((ea[i] - ma) * (eb[i] - mb) for i in range(n))
    da = math.sqrt(sum((ea[i] - ma) ** 2 for i in range(n)))
    db = math.sqrt(sum((eb[i] - mb) ** 2 for i in range(n)))
    return num / (da * db + 1e-12)

def verify_wav(test_wav, ref_wav="awa/ref/ref_kana.wav"):
    sr_r, ref = read_wav(ref_wav)
    sr_t, tst = read_wav(test_wav)

    rms = math.sqrt(sum(x * x for x in tst) / len(tst))
    peak = max(abs(x) for x in tst)
    clip = sum(1 for x in tst if abs(x) >= 32700)

    ref_rs = resample_linear(ref, sr_r, sr_t)
    corr = env_corr(ref_rs, tst, win=max(1, sr_t // 100))
    dur_r = len(ref) / sr_r
    dur_t = len(tst) / sr_t
    print(f"[VERIFY AWA] {test_wav}: sr={sr_t} dur={dur_t:.2f}s (ref={dur_r:.2f}s) rms={rms:.1f} peak={peak} clip={clip} env_corr={corr:.4f}")
    if clip == 0 and rms > 1000 and corr >= 0.90:
        print("PASS: awa-tts output meets all audio quality thresholds.")
        return 0
    print("FAIL: audio quality threshold not met!")
    return 1

def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--x68k":
        label = sys.argv[2]
        exe = "awa/_host_awa_x68k.exe"
        r = subprocess.run(["gcc", "-O2", "-Wall", "-o", exe, "awa/src/awa_x68k.c"])
        if r.returncode != 0:
            return r.returncode
        try:
            r = subprocess.run([f"./{exe}"])
            if r.returncode != 0:
                return r.returncode
            wav_path = f"awa/out_awa_{label}.wav"
            decode_adpcm("out_awa_x68k.pcm", wav_path)
        finally:
            for f in [exe, "out_awa_x68k.pcm"]:
                if os.path.exists(f):
                    os.remove(f)
        return verify_wav(wav_path)
    test_wav = sys.argv[1] if len(sys.argv) > 1 else "awa/out_awa_v1.wav"
    return verify_wav(test_wav)

if __name__ == "__main__":
    sys.exit(main())
