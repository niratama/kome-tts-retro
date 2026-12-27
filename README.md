# kome-tts-retro

[kome-tts](https://git.satoru.net/kome-tts/) の最小音響モデル `kome-min.tts`（15.8 KB / 約 3 万パラメータ）をベースに、X68000 Z / Z2 および MSX2 実機（＋Flash カートリッジ）での動作を目指して固定小数点・低サンプリングレート・ストリーミング化を進めているプロジェクトです。

## 構成

- `models/voice-16kb.lzma`, `models/voice-16kb.bin` — `kome-min.tts` 音響モデル（Apache-2.0, kome-tts）
- `tools/convert_model.py` — モデルを C ヘッダへ変換するスクリプト（Python 標準ライブラリのみ）
- `tools/gen_lut.py` — 固定小数点 LUT 生成スクリプト
- `src/model_ref.h`, `src/kome_ref.c` — リファレンス純 C 実装（float32/float64, 24 kHz）
- `src/model_fixed.h`（ROM **19.48 KB**）, `src/lut_fixed.h`（ROM **1.94 KB**）
- `src/kome_fixed.c` — `<math.h>`・浮動小数点ゼロのバッチ固定小数点版（24k / 15.6k / 12k / 8k Hz）
- `src/kome_stream.c` — **`malloc` ゼロ・静的 RAM 35.3 KB** の完全ストリーミング版（15.6k / 12k / 8k Hz）

## ビルドと実行

```powershell
# モデルと LUT の生成
python tools/convert_model.py
python tools/gen_lut.py

# リファレンス版（float, 24 kHz）
gcc -O2 -Wall -o kome_ref.exe src/kome_ref.c -lm
.\kome_ref.exe out_ref.wav

# ストリーミング省 RAM 版（完全整数・malloc ゼロ・静的 RAM 35.3 KB）
gcc -O2 -Wall -o kome_stream.exe src/kome_stream.c
.\kome_stream.exe out_stream_15k.wav 15625
.\kome_stream.exe out_stream_12k.wav 12000
```

## ロードマップ

1. **ステップ 1（完了）**: PC 上でリファレンス C 版 → 16bit 固定小数点＋乗算レス 3bit 積和＋LUT＋低サンプリングレート＋ゼロ malloc ストリーミング省 RAM 版（ROM 21.4 KB / RAM 35.3 KB）を実装・検証
2. **ステップ 2（次）**: X68000 Z / Z2 向けにビルドし、ADPCM（15.625 kHz）で実機発声
3. **ステップ 3**: MSX2 実機＋Flash カートリッジ（メガロム）向けに Z80 最適化＆PSG/SCC 出力
