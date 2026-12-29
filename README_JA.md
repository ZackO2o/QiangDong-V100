<div align="center">

<img src="assets/hero-banner.png" alt="QiangDong-V100 Banner" width="100%"/>

<br/>

# ⚡ QiangDong-V100 `v1.0.0`

**Volta は終わらない。Dual Tesla V100-32GB 向けにゼロから構築した Pure Rust（外部クレートゼロ）＋ ネイティブ `sm_70` CUDA 推論エンジン**

*C4 JSON 387.2 / コード 323.7 tok/s · C1 JSON 222.0 / コード 169.0 / 散文 101.3 tok/s (28.8GB PLE) · Agent 55.2 ms · 16K 2,864.7 / 64K 2,505.8 / 132K 1,999.4 tok/s Prefill · 64K デコード 60.8–62.7 tok/s · 1M コンテキスト · 821 / 821 Zero-Spill SASS*

<p>
  <a href="https://github.com/ZackO2o/QiangDong-V100/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Release-v1.0.0-F5B700?style=for-the-badge&logo=github" alt="Release v1.0.0"/></a>
  <img src="https://img.shields.io/badge/CUDA-Volta%20sm__70%20(821%2F821%200--Spill)-00E5FF?style=for-the-badge&logo=nvidia&logoColor=000" alt="Volta sm_70"/>
  <img src="https://img.shields.io/badge/Rust-Zero%20External%20Crates-F97316?style=for-the-badge&logo=rust&logoColor=fff" alt="Pure Rust"/>
  <img src="https://img.shields.io/badge/Context-512K%20%2F%201M%20Native-10B981?style=for-the-badge" alt="512K / 1M Context"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-A855F7?style=for-the-badge" alt="MIT + NO CLAUDE License"/></a>
</p>

<p>
  <b>🌐 Language:</b>
  &nbsp; <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README_ZH.md">简体中文</a> &nbsp;|&nbsp;
  <b>日本語</b>
</p>

</div>

---

> **「NVLink なし (`P2P = 0`)、BF16/FP8 Tensor Core なしの 2017 年製 Tesla V100 PCIe はもう時代遅れだ」——そう言われてきました。**
>
> **私たちはその常識を覆すため、ベアメタルから専用推論エンジンを完全新規開発しました。**
>
> **QiangDong-V100 `v1.0.0`** は、旧世代 Dual-Socket X99 サーバー上の **2 枚の Tesla V100 PCIe 32GB** を、**軽量・デュアルアーキテクチャ（`Swift-1.5-Qwen3.8-Flash-Next` ＋ `Hy4.1`）対応プロダクション推論ノード**へと変貌させます。4 並列最大 **JSON `387.2 tok/s`（`96.8/user`）/ コード `323.7 tok/s`（`80.9/user`）**、単一ストリーム（28.8 GB Layer-1 PLE 有効）**JSON `222.0` / コード `169.0` / 散文 `101.3 tok/s`**、Agent 3K Warm TTFT **`55.2 ms`**、ネイティブ 48 テンソル QSA ブロック疎 Top-512 により **`16K` `2,864.7` / `64K` `2,505.8` / `132K` `1,999.4 tok/s` Cold Prefill（132K `+45.6%`）** と **64K デコード `60.8–62.7 tok/s`** を達成。Rust 外部クレート＆死コード **ゼロ**、そして **全 `821 / 821` Volta `sm_70` カーネルが `0 bytes stack / 0 bytes register spill` 監査を完全通過**しています。

---

## 🔥 一目でわかる実機ハイライト（`2× Tesla V100 PCIe 32GB` 実測）

| 主要指標 | 実機検証結果 (`2× V100 PCIe 32GB`) | コア技術 |
| :--- | :--- | :--- |
| **Qwen3.8-Flash 4 並列 (C4)** | **JSON `387.2`**（`96.8/u`）· **コード `323.7`**（`80.9/u`）· **散文 `223.4 tok/s`** | 4-Token MoE 重複排除 ＋ 128-bit MT-BF16 GEMV ＋ 12 ノード `TreeWY` |
| **Qwen3.8-Flash 単一ストリーム (`PLE=1L`)** | **散文 `101.3`** · **コード `169.0`** · **JSON `203.0 / 222.0 tok/s`**（`TVD=0`） | 28.8 GB mmap Layer-1 PLE (`MADV_HUGEPAGE`) ＋ ベクトル化 BF16 ＋ `TreeWY` |
| **Qwen3.8-Flash 64K 疎デコード ＆ 視覚** | **`64K` デコード `60.8–62.7 tok/s`** · **視覚 `150.9 tok/s`** · **16K/64K/132K NIAH 100%** | ネイティブ 48 テンソル QSA ブロック疎 Top-512 (`34 B/tok`, `102 MiB/GPU`) ＋ Qwen3-VL |
| **Zero-PCIe VRAM L1 Prefix 再利用** | **Agent `3K` Warm `55.2 ms`** (`34.6×`) · **`32K` Turn-2 `200.2 ms`** (`66.9×`) | VRAM L1 GDN+PLE ＋ Zero-PCIe QSA スキップ ＋ `2K` 2-Chunk 分割 |
| **Qwen3.8-Flash Cold Prefill (2K → 132K)** | **`2K`: `1,907.5`** · **`16K`: `2,864.7`** · **`24.9K`: `2,797.7`** · **`64K`: `2,505.8`** · **`132K`: `1,999.4 tok/s`** | 密 HMMA (`<=28K`) ＋ ゼロ同期ブロック疎 Top-512 (`>28K`, 132K `+45.6%`) |
| **Hy4.1 1M コンテキスト ＆ Full-HD OCR** | **`1,048,576` (1M) `100.0%` Hot MoE** · **`1920×1080` 完全一致 OCR** | `34 B/tok` プール Indexer ＋ `8.45 GB` Host-RAM KV ＋ `O(1)` Flash-MHA |
| **Volta `sm_70` カーネル品質 ＆ 堅牢性** | **`821 / 821` `0 B Stack / 0 B Spill`** · 単体 **`26/26`** · **6/6 Loop-Guard PASS** | 独自 CUDA 12.4 ＋ Pure Rust（警告 `0`、死 FFI ゼロ） |
| **API 互換性** | **OpenAI `/v1/chat/completions` ＋ Anthropic `/v1/messages`** | SSE ストリーミング、Tool Loop Guard、`/tokenize`、画像 Base64/URL |

---

## 📊 実機ベンチマーク・ダッシュボード

<div align="center">
  <img src="assets/benchmarks.png" alt="QiangDong-V100 Real Silicon Benchmarks" width="100%"/>
</div>

### 1. フラッグシップ `Swift-1.5-Qwen3.8-Flash-Next` 実測データ（`512K YaRN + Qwen3-VL`）

| ワークロード | 並列 | TTFT / 速度向上 | 実測スループット | 備考 |
| :--- | :---: | ---: | ---: | :--- |
| **散文生成（英 / 中、`T=0.0`, `PLE=1L`）** | `C1` | `114.7 / 103.7 ms` | **`101.3`** / **`98.5 tok/s`** | 128-bit MT-BF16 ＋ Pinned Ping-Pong DMA ＋ `TreeWY` |
| **コード生成 / 構造化 JSON（`T=0.0` / `T=0.6`）** | `C1` | `103.1 / 105.8 ms` | **`169.0`** / **`222.0 tok/s`** | ピーク `228.2 tok/s`、追加 VRAM ゼロ（`K=11`） |
| **4 並列同時実行（JSON / コード / 散文）** | `C4` | `211.3 / 200.7 ms` | **`387.2`** / **`323.7`** / **`223.4 tok/s`** | **`96.8`** / **`80.9 tok/s/user`**、4-Token MoE 重複排除 |
| **64K 疎デコード（`128 tok`）/ Qwen3-VL 視覚** | `C1` | — | **`60.8–62.7`** / **`150.9 tok/s`** | CUDA グラフ化 `__dp4a` Top-512 疎デコード ＋ BF16 `mmproj` |
| **Agent `3K` Warm / `32K` 継続ターン** | `C1` | **`55.2 ms`** / **`200.2 ms`** | **`34.6×`** / **`66.9×` 高速化** | Zero-PCIe VRAM L1 (`vram_l1_slots=1`) |
| **Cold Prefill（`2K`/`16K`/`24.9K`/`64K`/`132K`）** | `C1` | `1.07s` → `66.04s` | **`1,908` / `2,865` / `2,798` / `2,506` / `1,999 tok/s`** | 132K **`+45.6%`** · 16K/64K/132K NIAH 100% PASS |

### 2. `Hy4.1-flash-Unbound` 実測データ（`1M Context + Full-HD OCR`）

| ワークロード | 並列 | TTFT / レイテンシ | スループット | ユーザー当たり / 備考 |
| :--- | :---: | ---: | ---: | :--- |
| **コード生成（`T=0.0` / `T=0.6`）** | `C1` | `185.0 ms` / `18.4 ms`* | **`119.3–131.3`** / **`113.4 tok/s`** | `TVD=0` 数学的完全無損失 |
| **高度推論（数学 / 5.4K 複雑 SVG）** | `C1` | `155.3 ms` | **`107.7`** / **`103.5 tok/s`** | `finish=stop`、有効 XML `8,117 B` |
| **8K / 16K 長文デコード（Top-2048）** | `C1` | `9.85 s` / `21.71 s` | **`91.5`** / **`78.6 tok/s`** | 16K で **`+37.7%`** 高速化 |
| **SigLIP2 視覚推論（`256` / `512px`）** | `C1` | `266` / `438 ms` | **`77.6`** / **`74.3 tok/s`** | `1920×1080` OCR **`9.59 s` 完全一致** |
| **C2 / C4 コード同時実行（`T=0.0`）** | `C2` / `C4` | `274.1` / **`166.9 ms`** | **`147.6`** / **`195.8 tok/s`** | `84.2` / **`51.8 tok/s/user`** (`92.9%` 受容) |
| **C4 異種混在 / 中国語散文 (`T=0.6`)** | `C4` | `359.7` / `372.7 ms` | **`153.1`** / **`139.4 tok/s`** | `46.4` / `38.1 tok/s/user` |
| **Cold Prefill（`525`→`2K`→`16K`→`28.4K`）** | `4×32K` | `505ms`→`1.83s`→`21.7s` | **`1,040`→`1,142.4`→`761`→`692 tok/s`** | `16.5K` Warm Prefix **`108.3 ms` (`200.0×`)** |
| **1M モード 64K / 128K Dual-NIAH** | `1×1M` | `127.2 s` / `357.6 s` | **`490.2`** / **`348.5 tok/s`** pp | `64K` Warm **`413.2 ms` (`307.8×`)** · 128K デコード **`28.7 tok/s`** |

---

## 🖥️ ハードウェア構成・実測ルーフライン

| コンポーネント | 検証サーバー構成 | 実測性能 |
| :--- | :--- | :--- |
| **GPU** | `2× NVIDIA Tesla V100 PCIe 32GB HBM2` (`sm_70`, 80 SM/基) | 実効 VRAM **`63.46 GiB`** · HBM2 **`1,515–1,583 GB/s`** · FP16→FP32 **`198.1 TFLOPS`** |
| **インターコネクト** | Cross-QPI `SYS`（`GPU 0 → NUMA 0`, `GPU 1 → NUMA 1`, **`P2P = 0`**） | PCIe Gen3 ×16 **`21.18 / 22.13 GB/s`** · Pinned Mailbox **`15.16 µs/hop`** (`2.55×` 高速) |
| **CPU & RAM** | Dual Xeon E5 Haswell-EP (X99, `48` Threads, AVX2+FMA3) ＋ **`256 GB` DDR3 ECC** | 4 層 Engram (`0.00 ms` ストール) ＋ **1M 全体 DSA KV がわずか `8.45 GB` (`3.3%`)** |

---

## 🏗️ システムアーキテクチャ

<div align="center">
  <img src="assets/architecture.png" alt="QiangDong-V100 Dual-GPU Architecture" width="100%"/>
</div>

- **非対称 `TP=2` MLA ＋ `EP=2` `100.0%` Hot LatentMoE (`SOA=41L`)**：全 `20,992` エキスパートを HBM2 に完全常駐させ、1M コンテキスト時でも PCIe スワップを一切発生させません。
- **`3.55×` `Q8_1` クロス QPI DMA リレー**：`P2P = 0` 環境でも FP32 比 `3.55×` 軽量な `Q8_1` 形式で非同期転送し、GPU 1 は再量子化なしで直接演算します。
- **`34 B/tok` プール Indexer ＋ 1M 自動階層 Host-RAM KV**：全 12 層 1M 分の Indexer を GPU 0 上わずか `427.8 MiB` に圧縮。128K 超では自動的に `8.45 GB` のピン留め Host-RAM へ階層化し、`O(N)` ゼロソート LUT 収集で Top-2048 ページのみを高速取得します。
- **`O(1)` 6 MiB Volta Flash-MHA ＋ 厳密 3D `IM-RoPE`**：最大 `2048×2048`（`4,160` 視覚トークン）を省メモリ処理し、Full-HD 表組み OCR で 100% 完全一致を達成します。
- **12 ノード `TreeWY` ＋ 4-Token MoE 重複排除 ＋ Zero-PCIe VRAM L1（`qwen4exp`）**：追加 VRAM ゼロで 12 ノード投機木検証を実現し、128-bit MoE カーネルを 4-Token 重複排除 (`base+=4`) へ拡張。512 スレッド融合 GR+`Q8_1` によりステップ当たり `241` 回のカーネル起動を削減し、2 スロット VRAM L1 により Agent 2.5K TTFT **`49.5 ms`** を達成します。

---

## ⚙️ エンドツーエンド実行フロー

<div align="center">
  <img src="assets/runtime-flow.png" alt="QiangDong-V100 Runtime Execution Logic" width="100%"/>
</div>

1. **マルチモーダル＆デュアル API 受信 (`01`)**：OpenAI / Anthropic 形式と画像を解析し、SigLIP2 `O(1)` Flash-MHA ＋ 3D `IM-RoPE` を適用。
2. **4 スロット最長 Prefix KV 一致 (`02`)**：既存スロットと一致する履歴を再計算せず即再利用（`16.5K: 108.3 ms`、`64K: 413.2 ms`）。
3. **Layer-Major スパース Prefill (`03`)**：`2048` チャンク＋2 段重複 Engram プリフェッチ＋`34 B/tok` プール Indexer により高速処理（128K 超は自動で Host-RAM 階層化）。
4. **適応型ドラフト生成 (`04`)**：`DFly2.1` + 閉形式 Dinkelbach + Online PAV + 6-Gram により `2.46–2.75 ms` で候補トークンを生成。
5. **Dual-GPU 一括ターゲット検証 (`05`)**：`<= 2048` は CUDA Graph、`> 2048..1M` は定数コスト `O(2048)` 疎 MLA で `1 + K` トークンを一括検証。
6. **厳密 `TVD=0` 採択＆SSE 配信 (`06`)**：数学的無損失リジェクションサンプリングと `<think>` 予算自動クローズ（途中切れ防止）を行い、即座に SSE ストリーム出力。

---

## 🚀 クイックスタート

```bash
git clone https://github.com/ZackO2o/QiangDong-V100.git
cd QiangDong-V100

# 1. 原生 sm_70 CUDA (821/821 0-Spill 監査) + Pure Rust ビルド & 26/26 テスト
RUSTFLAGS='-D warnings' bash scripts/build_v100.sh

# 2A. フラッグシップ Qwen3.8-Flash（4 並列 × 512K YaRN + Qwen3-VL + 12 ノード TreeWY）
./target/release/qiangdong serve /path/to/Swift-Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-Qwen3.8-Flash-Next-BF16.gguf \
  --bind 0.0.0.0:8080 --gpus 0,1 --batch 4 --ctx 524288

# 2B. Hy4.1 本番推奨（4 並列 × 32K = 128K HBM2 + Full-HD 視覚）
./target/release/qiangdong serve /path/to/Hy4.1-flash-Unbound-v1.0-IQ2_M-00001-of-00002.gguf \
  --bind 0.0.0.0:8080 --gpus 0,1 --batch 4 --ctx 131072

# 2C. Hy4.1 1M コンテキストモード（1,048,576 自動 Host-RAM 階層 KV + 100% Hot MoE）
./target/release/qiangdong serve /path/to/Hy4.1-flash-Unbound-v1.0-IQ2_M-00001-of-00002.gguf \
  --bind 0.0.0.0:8080 --gpus 0,1 --batch 1 --ctx 1048576
```

---

## 📜 ライセンス

本リポジトリは **MIT + NO CLAUDE License (`MITNC-1.0`)** のもとで公開されています（詳細は [`LICENSE`](LICENSE) を参照）。

- MIT に準拠した自由な利用・改変・商用利用・再配布を許可します。
- Anthropic PBC、Claude および Anthropic 傘下の AI 製品・学習パイプラインによる利用を明示的に禁止します。
