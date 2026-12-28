# kome-tts-retro

超軽量日本語ニューラル音声合成モデル（**`kome-tts` 15.8 KB** / **`awa-tts` 2.0 KB**）および日本語漢字 G2P（**`mame-yomi`** / **`awa-g2p`**）を、**浮動小数点・`<math.h>`・`malloc` ゼロ**の純 C ＋ MC68000 アセンブリへ移植し、**SHARP X68000（Human68k / 10 MHz MC68000 / OKI MSM6258V ADPCM）単体**で Shift-JIS 漢字かな混じり文をそのまま喋らせるプロジェクトです。

## 特徴

- **X68000 単体で漢字かな混じり文をオフライン音声合成**: Human68k のコマンドラインから Shift-JIS の日本語を直接入力し、内蔵 ADPCM（15.625 kHz / 10.417 kHz）で再生します。
- **2 つの実行ファイルを収録**:
  - **`kome68k.x`**（`kome-min.tts` 15.8 KB ＋ `mame-yomi` 5,330 漢字 G2P）
  - **`awa68k.x`**（`awa-voice-2kb` 2.0 KB ＋ `awa-g2p` 1,200 漢字・英数 G2P / `-yomi` で `mame-yomi` へ切替可能）
- **Unicode 変換テーブルゼロの Shift-JIS ネイティブ設計**: ビルド時に辞書キーを CP932 へ事前変換し、実行時の文字コード変換コストを排除。
- **MC68000 特化最適化（音質トレードオフなし）**:
  - レジスタ常駐 3-bit / 2-bit 行列ベクトル積 ASM（乗算命令 `MULS.W` ゼロ）
  - スパース ConvNeXt 68k ASM（`awa-tts` の非ゼロ重み 31% のみ計算）
  - Real-FFT / Inverse Real-FFT ＋ 68k バタフライ ASM（`ADD.L` + `SWAP` による高速 `>> 15`）
  - Mel-DCT → 最小位相ケプストラム直接射影（IFFT を丸ごと削除）＋ 15.625 kHz 直接 256-pt/128-pt ボコーダ
  - Dirichlet パルス／ガウスノイズ事前計算 LUT、無音フレームスキップ

---

## X68000 (Human68k) での使い方

アーカイブ済みバイナリは `bin/` にバージョンごとに保存しています。最新版は **`v1.2.1`**（`bin/kome68k_1.2.1.x` / `bin/awa68k_1.2.0.x` / 共有辞書 `bin/YOMI.DAT`、または [GitHub Releases](https://github.com/niratama/kome-tts-retro/releases)）です。

> [!NOTE]
> `v1.2.0` より `mame-yomi` 辞書（310 KB）を外部ファイル **`YOMI.DAT`**（MC68000 ビッグエンディアンネイティブ形式）へ分離し、`kome68k.x`（119.6 KB）と `awa68k.x`（148.3 KB）で共有する構成にしました。`kome68k.x` の日本語入力や `awa68k.x -yomi` を使う場合は、同じディレクトリに `YOMI.DAT` を配置してください（`awa68k.x -awa` のみ使う場合は不要です）。

### `awa68k.x`（2 KB 音声モデル＋切替式 G2P）

```text
C>awa68k.x -help
C>awa68k.x おはようございます。今日もいい天気ですね。
C>awa68k.x awa-ttsは2.0KBの日本語TTSです。
C>awa68k.x -yomi 明日は仕事納めです
C>awa68k.x -10k 今日はいい天気ですね。
C>awa68k.x
```

| オプション | 説明 |
|---|---|
| `-awa` | `awa-g2p` を使用（1,200 漢字＋数字・英字対応、**超高速 0.05 秒**、デフォルト） |
| `-yomi` | `mame-yomi` を使用（5,330 漢字フル対応、高精度、`awa-v7` で 68k ASM 高速化済み） |
| `-15k` | 15.625 kHz ADPCM 出力（デフォルト） |
| `-10k` | 10.417 kHz ADPCM 出力（バッファ節約） |
| `-help` | ヘルプ表示（`-h`, `--help`, `-?` も可） |

### `kome68k.x`（15.8 KB 音声モデル＋`mame-yomi`）

```text
C>kome68k.x -help
C>kome68k.x 明日は仕事納めです
C>kome68k.x 橋の端で、箸を拾った。
C>kome68k.x -10k 今日はいい天気ですね。
C>kome68k.x "h/1 a/1 j/2 i/2 m/2 e/2 m/3 a/3 sh/1 I/1 t/1 e/1"
C>kome68k.x
```

| オプション | 説明 |
|---|---|
| `-15k` | 15.625 kHz ADPCM 出力（デフォルト） |
| `-10k` | 10.417 kHz ADPCM 出力（高速・省バッファ） |
| `-long` | 内蔵の長文デモフレーズを再生 |
| `-help` | ヘルプ表示（`-h`, `--help`, `-?` も可） |

- 引数に Shift-JIS バイトが含まれる場合は自動で `mame-yomi` G2P を実行し、ASCII のみの場合は音素＋ピッチ指定（無指定でベンチマーク用フレーズ）として動作します。

---

## 実測ベンチマーク（XM6 10 MHz / 100% 速度 / 15.625 kHz ADPCM）

### 1. `kome68k.x` 最適化の歩み（127 フレーム / 音素入力）

| バージョン | 主な最適化内容 | 合成時間 | 速度比 |
|---|---|---:|---:|
| `v2` | 初期 X68000 固定小数点移植 | 365.77s | 1.00× |
| `v5` | 50% Sine OLA・1フレーム1ケプストラム・オーバーフロー修正 | 188.58s | 1.94× |
| `v6` | Dirichlet パルス LUT・ガウス LUT・無音ノイズスキップ | 162.66s | 2.25× |
| `v7` | Real-FFT / Inverse Real-FFT 導入 | 143.24s | 2.55× |
| `v8` | MC68000 レジスタ常駐 block-6 3-bit 行列積 ASM | 97.07s | 3.77× |
| `v9` | `w1`/`w2`/`W_out` 全 ASM 化＋68k FFT バタフライ ASM＋無音スキップ | **73.82s** | **4.95×** |

### 2. 日本語 Shift-JIS 入力比較（「明日は仕事納めです」／「明日は仕事おさめです」）

| 実行ファイル | サイズ | フレーム | G2P | Decoder | Vocoder | 合計 |
|---|---:|---:|---:|---:|---:|---:|
| `kome68k.x` (`v10`, `mame-yomi` C版) | 427.6 KB | 187 | 45.02s | 56.33s | 46.78s | 157.04s |
| `kome68k.x` (`v1.0.0`, 32-bit `yomi` ASM) | 427.4 KB | 187 | 34.09s | 56.28s | 46.77s | 146.10s |
| `kome68k.x` (**`v1.1.0`**, 16-bit `yomi` ASM) | **427.0 KB** | 187 | **22.26s** | 56.40s | **46.70s** | **134.27s** |
| `awa68k.x` (`awa-v4`, 24 kHz 512-pt) | 139.4 KB | 155 | **0.03s** | **20.21s** | 106.30s | 126.55s |
| `awa68k.x` (`v1.0.0`, `-yomi` 32-bit ASM) | 457.7 KB | 177 | 34.15s | 23.07s | 66.01s | 123.24s |
| `awa68k.x` (**`v1.1.0`**, `-yomi` 16-bit ASM + 全FFT ASM) | 456.3 KB | 177 | **22.27s** | **23.00s** | **58.09s** | **103.37s** |
| `awa68k.x` (**`v1.1.0`**, `-awa` + 全FFT ASM) | 456.3 KB | 177 | **0.04s** | **23.00s** | **58.09s** | **81.14s** |
| *(参考: 25 MHz 動作, `v1.2.1`)* `awa68k.x -awa` / `-yomi` / `kome68k.x` | 148 / 124 KB + `YOMI.DAT` | 177 / 187 | 0.02s / 8.96s | 9.10s / 22.30s | 22.99s / 18.46s | **32.12s / 41.06s / 51.36s** |

---

## ビルド方法（Windows / PowerShell）

### 必要なツール
- **Python 3**（標準ライブラリのみ、外部パッケージ不要）
- **elf2x68k**（`m68k-xelf-gcc` / `m68k-xelf-ld.bfd` / `elf2x68k.py`）を `toolchains/m68k-xelf/` に配置
- ホスト検証用に `gcc`（MinGW-w64 等）

### X68000 実行ファイルのビルド

```powershell
# kome68k.x をビルド
.\build_x68k.ps1

# awa68k.x をビルド
.\build_awa_x68k.ps1
```

### モデルヘッダ・LUT の再生成と自動音質テスト

```powershell
# kome-tts モデル & LUT 生成 + 音質リグレッション検証
python tools/convert_model.py
python tools/gen_lut.py
python tools/convert_yomi.py
python tools/verify_x68k.py test

# awa-tts モデル & G2P 生成 + 音質リグレッション検証
python awa/tools/convert_awa_model.py
python awa/tools/convert_awa_g2p.py
python awa/tools/verify_awa.py --x68k test
```

---

## ディレクトリ構成

```text
├── README.md
├── LICENSE                    # Apache License 2.0
├── NOTICE                     # 元プロジェクトの帰属表示・改変履歴
├── build_x68k.ps1             # kome68k.x ビルドスクリプト（bash/WSL不要）
├── build_awa_x68k.ps1         # awa68k.x ビルドスクリプト
├── models/                    # kome-min.tts, mame-yomi.bin
├── src/
│   ├── kome_ref.c             # float リファレンス純C版
│   ├── kome_fixed.c           # 固定小数点バッチ版（ゼロ <math.h>）
│   ├── kome_stream.c          # 静的 RAM 35.3 KB ストリーミング版
│   ├── kome_x68k.c            # X68000 版 kome-tts（MC68000 ASM + ADPCM）
│   ├── yomi_sjis.h            # Shift-JIS ネイティブ mame-yomi（68k ASM 最適化）
│   ├── lut_fixed.h            # 整数 LUT（sin, exp2, pulse, gauss 等）
│   └── model_*.h / yomi_data.h
├── tools/                     # kome/yomi 変換スクリプト・音質検証ツール
├── awa/
│   ├── models/                # awa-voice-2kb.k2fn, awa-g2p*.ag2u
│   ├── ref/                   # 元 C++ リファレンスと基準 WAV
│   ├── src/
│   │   ├── awa_fixed.c        # 固定小数点純C版（env_corr=0.9989）
│   │   ├── awa_x68k.c         # X68000 版 awa-tts（切替式 G2P + 15.6kHz ボコーダ）
│   │   ├── awa_g2p_sjis.h     # Shift-JIS ネイティブ awa-g2p
│   │   └── awa_model_*.h / awa_g2p_data.h
│   └── tools/                 # awa 変換スクリプト・音質検証ツール
└── bin/                       # 各バージョンの X68000 ビルド済み .x バイナリ
```

---

## ライセンス・クレジット

本リポジトリは **Apache License 2.0**（[LICENSE](LICENSE)）のもとで公開しています。  
以下の素晴らしいオープンソースプロジェクトのモデルと実装をベースに移植・最適化しています（詳細は [NOTICE](NOTICE) を参照）：

- **[kome-tts](https://git.satoru.net/kome-tts/)** — `kome-min.tts`（Apache-2.0）
- **[mame-tts](https://github.com/shunmoridev/mame-tts)** — `mame-yomi`（Apache-2.0）
- **[awa-tts](https://github.com/sizumita/awa-tts)** — `awa-voice-2kb.k2fn` / `awa-g2p.ag2u`（Apache-2.0）
