# kome-tts-retro

超軽量日本語ニューラル音声合成モデル（**`kome-tts` 15.8 KB** / **`awa-tts` 2.0 KB・754 B・500 B・252 B**）および日本語漢字 G2P（**`mame-yomi`** / **`awa-g2p`**）を、**浮動小数点・`<math.h>`・`malloc` ゼロ**の純 C ＋ MC68000 アセンブリへ移植し、**SHARP X68000（Human68k / 10 MHz MC68000 / OKI MSM6258V ADPCM）単体**で Shift-JIS 漢字かな混じり文をそのまま喋らせるプロジェクトです。

## 特徴

- **X68000 単体で漢字かな混じり文をオフライン音声合成**: Human68k のコマンドラインから Shift-JIS の日本語を直接入力し、内蔵 ADPCM（15.625 kHz / 10.417 kHz）で再生します。
- **2 つの実行ファイルを収録**:
  - **`kome68k.x`**（`kome-min.tts` 15.8 KB ＋ `mame-yomi` 5,330 漢字 G2P）
  - **`awa68k.x`**（`2.0 KB` / `754 B` / `500 B` / `252 B` の 4 モデル切替式 ＋ HQ Real-FFT / Tier 2 Zero-FFT ボコーダ切替式 ＋ `awa-g2p`＋外部拡張辞書 `DIC.DAT` / `mame-yomi` 切替式）
- **Unicode 変換テーブルゼロの Shift-JIS ネイティブ設計**: ビルド時に辞書キーを CP932 へ事前変換し、実行時の文字コード変換コストを排除。
- **MC68000 特化最適化**:
  - レジスタ常駐 3-bit / 2-bit 行列ベクトル積 ASM（乗算命令 `MULS.W` ゼロ）
  - スパース ConvNeXt 68k ASM（行優先 W2 転置＋ReLU ゼロスキップ＋Dead-Neuron 圧縮＋7-tap Depthwise Conv ASM＋RMSNorm ASM）
  - **Tier 2 Zero-FFT ボコーダ（`-fast`）**: 64サンプル Wavetable 68k ASM 合成 ＋ レジスタ常駐 2バンド RBJ Biquad / LFSR / バッチ ADPCM ASM（FFT 完全廃止、**10 MHz で 14.68 秒 / 16 MHz で 8.93 秒 / 25 MHz で 5.93 秒**）
  - Real-FFT / Inverse Real-FFT ＋ 68k バタフライ ASM（`-hq`、音質重視モード）
  - Mel-DCT → 最小位相ケプストラム直接射影 ＋ 15.625 kHz 直接 256-pt/128-pt ボコーダ
  - Dirichlet パルス／ガウスノイズ事前計算 LUT、無音フレームスキップ

---

## X68000 (Human68k) での使い方

アーカイブ済みバイナリは `bin/` にバージョンごとに保存しています。最新版は **`v1.5.1`**（`bin/awa68k_1.5.1.x` / `bin/kome68k_1.3.3.x` / 共有辞書 `bin/DIC.DAT`・`bin/DIC_FULL.DAT`・`bin/YOMI.DAT`、または [GitHub Releases](https://github.com/niratama/kome-tts-retro/releases)）です。

> [!NOTE]
> - **`DIC.DAT`（124.8 KB、推奨・FDD 対応オンディスク検索）**: SudachiDict（Apache-2.0）由来の **6,964 熟語・動詞活用＋3,758 単漢字** を収録した軽量外部辞書です。全読み込みせず **3 KB 静的キャッシュ＋オンディスク二分探索** で引くため実機 FDD でも高速に動作します（`awa68k.x` デフォルトおよび `kome68k.x -dic` で自動読み込み）。
> - **`YOMI.DAT`（310 KB、高精度ニューラル G2P）**: `mame-yomi`（5,330 漢字）用の外部辞書です。`kome68k.x`（デフォルト）や `awa68k.x -yomi` を使う場合に配置してください。

### `awa68k.x`（2 KB / 754 B / 500 B / 252 B 切替式モデル＋Zero-FFT / HQ-FFT ボコーダ＋切替式 G2P）

```text
C>awa68k.x -help
C>awa68k.x おはようございます。今日もいい天気ですね。
C>awa68k.x -fast 明日は仕事納めです
C>awa68k.x -252b -fast 明日は仕事納めです
C>awa68k.x -754b -fast 明日は仕事納めです
C>awa68k.x -yomi -754b -fast 明日は仕事納めです
C>awa68k.x -10k 今日はいい天気ですね。
C>awa68k.x
```

| オプション | 説明 |
|---|---|
| `-2kb` | 2.0 KB `awa-voice-2kb.k2fn` モデルを使用（デフォルト、高音質） |
| `-754b` | 754 B `awa-voice-754b.a5v2` モデルを使用（`-mini` も可、**Decoder 2.4× 高速**） |
| `-500b` | 500 B `awa-voice-500b.a5hf` モデルを使用（`-hf` も可、Tied-Sign Hopfield FFN・フロッピー 1 セクタ未満！） |
| `-252b` | 252 B `awa-voice-252b.a26` モデルを使用（`-a26` も可、Physics-First CABAC ＋ 3段階音素適応スプリング事前分布） |
| `-hq` | 15.625 kHz Real-FFT 最小位相ボコーダを使用（デフォルト、高音質） |
| `-fast` | Tier 2 Zero-FFT Wavetable ＋ 2バンド Biquad ボコーダ（`-zerofft` も可、**Vocoder 約4× 高速**） |
| `-awa` | `awa-g2p`（＋ `DIC.DAT` 自動読み込み）を使用（デフォルト） |
| `-yomi` | `mame-yomi` を使用（5,330 漢字フル対応、要 `YOMI.DAT`） |
| `-dicfile <path>` | 外部辞書ファイルを指定（`-df` も可、例: `-dicfile DIC_FULL.DAT` / `D:\DIC.DAT`） |
| `-15k` | 15.625 kHz ADPCM 出力（デフォルト） |
| `-10k` | 10.417 kHz ADPCM 出力（バッファ節約） |
| `-o <path>` | 生成した生 OKI ADPCM データをファイルへ書き出し（`-out` も可） |
| `-silent` | ADPCM 再生をスキップ（`-silence`, `-noplay` も可。`-o` と併用でファイル保存のみ実行） |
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
| `-yomi` | `mame-yomi` ニューラル G2P を使用（5,330 漢字、要 `YOMI.DAT`、デフォルト） |
| `-dic` | 高速 `awa-g2p` ＋ 外部辞書 `DIC.DAT` を使用（**0.05 秒**、`-awa` も可） |
| `-dicfile <path>` | 指定した外部辞書（例: `DIC_FULL.DAT`）で高速 G2P を使用（`-df` も可） |
| `-15k` | 15.625 kHz ADPCM 出力（デフォルト） |
| `-10k` | 10.417 kHz ADPCM 出力（高速・省バッファ） |
| `-long` | 内蔵の長文デモフレーズを再生 |
| `-o <path>` | 生成した生 OKI ADPCM データをファイルへ書き出し（`-out` も可） |
| `-silent` | ADPCM 再生をスキップ（`-silence`, `-noplay` も可。`-o` と併用でファイル保存のみ実行） |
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

#### 10 MHz（初代 X68000 相当）

| 実行ファイル / モード | サイズ | フレーム | G2P | Decoder | Vocoder | 合計 |
|---|---:|---:|---:|---:|---:|---:|
| `kome68k.x` (`v10`, `mame-yomi` C版) | 427.6 KB | 187 | 45.02s | 56.33s | 46.78s | 157.04s |
| `kome68k.x` (**`v1.3.2`**, 外部 `YOMI.DAT` + ASM) | **123.6 KB** | 187 | **22.65s** | 56.27s | **46.72s** | **129.78s** |
| `awa68k.x` (**`v1.5.0`**, `-2kb -hq` 2KB + HQ-FFT) | 199.3 KB | 177 | 0.12s | 14.39s | 58.05s | **72.57s** |
| `awa68k.x` (**`v1.5.0`**, `-252b -hq` 252B + HQ-FFT) | 199.3 KB | 172 | 0.13s | 6.13s | 56.10s | **62.37s** |
| `awa68k.x` (**`v1.5.0`**, `-754b -hq` 754B + HQ-FFT) | 199.3 KB | 168 | 0.13s | 6.02s | 56.02s | **62.19s** |
| `awa68k.x` (**`v1.5.0`**, `-2kb -fast` 2KB + Zero-FFT) | 199.3 KB | 177 | 0.12s | 14.39s | **9.45s** | **23.97s** |
| `awa68k.x` (**`v1.5.0`**, `-500b -fast` 500B + Zero-FFT) | 199.3 KB | 177 | 0.12s | **5.91s** | 9.72s | **15.76s** |
| `awa68k.x` (**`v1.5.0`**, **`-252b -fast`** 252B + Zero-FFT) | 199.3 KB | 172 | 0.12s | 6.13s | **8.69s** | **14.95s** |
| `awa68k.x` (**`v1.5.0`**, **`-754b -fast`** 754B + Zero-FFT) | 199.3 KB | 168 | 0.13s | **6.02s** | **8.52s** | **14.68s** |

#### 16 MHz（XVI 相当） / 25 MHz（X68030 / Z 相当）

| クロック / モード | フレーム | G2P | Decoder | Vocoder | 合計 |
|---|---:|---:|---:|---:|---:|
| 16 MHz: `awa68k.x v1.5.0 -252b -hq` | 172 | 0.08s | 3.65s | 33.46s | 37.20s |
| 16 MHz: `awa68k.x v1.5.0` **`-252b -fast`** | 172 | **0.08s** | **3.65s** | **5.19s** | **8.93s** |
| 25 MHz: `kome68k.x v1.2.1` | 187 | 8.96s | 22.30s | 18.46s | 51.36s |
| 25 MHz: `awa68k.x v1.5.0 -252b -hq` | 172 | 0.04s | 2.43s | 22.21s | 24.69s |
| 25 MHz: `awa68k.x v1.5.0` **`-252b -fast`** | 172 | **0.05s** | **2.43s** | **3.44s** | **5.93s** |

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
- **[awa-tts](https://github.com/sizumita/awa-tts)** — `awa-voice-2kb.k2fn` / `awa-voice-754b.a5v2` / `awa-voice-500b.a5hf` / `awa-voice-252b.a26` / `awa-g2p.ag2u`（Apache-2.0）
- **[SudachiDict](https://github.com/WorksApplications/SudachiDict)** — 外部拡張辞書 `DIC.DAT` の元データ（Works Applications Co., Ltd., Apache-2.0）
