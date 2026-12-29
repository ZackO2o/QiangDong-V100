<div align="center">

<img src="assets/hero-banner.png" alt="QiangDong-V100 Banner" width="100%"/>

<br/>

# ⚡ QiangDong-V100 `v1.0.0`

**Volta は終わらない。Dual Tesla V100-32GB 向けにゼロから構築した Pure Rust（外部クレートゼロ）＋ ネイティブ `sm_70` CUDA 推論エンジン**

*C4 並列 338.8 tok/s · C1 JSON 192.4 / コード 147.8 / 散文 92.3 tok/s (28.8GB PLE) · Agent 54.7 ms · 24.9K 2,766.8 / 60K 2,314.5 / 132K 1,519.4 tok/s Prefill · 1M コンテキスト · 785 / 785 Zero-Spill SASS*

<p>
  <a href="https://github.com/ZackO2o/QiangDong-V100/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Release-v1.0.0-F5B700?style=for-the-badge&logo=github" alt="Release v1.0.0"/></a>
  <img src="https://img.shields.io/badge/CUDA-Volta%20sm__70%20(785%2F785%200--Spill)-00E5FF?style=for-the-badge&logo=nvidia&logoColor=000" alt="Volta sm_70"/>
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
> **QiangDong-V100 `v1.0.0`** は、旧世代 Dual-Socket X99 サーバー上の **2 枚の Tesla V100 PCIe 32GB** を、**軽量・デュアルアーキテクチャ（`Swift-1.5-Qwen3.8-Flash-Next` ＋ `Hy4.1`）対応プロダクション推論ノード**へと変貌させます。4 並列最大 **`321.7 tok/s`（`80.4 tok/s/user`）**、単一ストリーム **JSON `241.4` / コード `174.9` / 散文 `134.5 tok/s`**、Agent 2.5K 新規セッション TTFT **`46.9 ms`**、**1,048,576（1M）コンテキスト**＆**1920×1080 Full-HD OCR** を実現。Rust 外部クレート＆死コード **ゼロ**、50 リクエスト連続負荷テスト **VRAM リーク 0**、そして **全 `785 / 785` Volta `sm_70` カーネルが `0 bytes stack / 0 bytes register spill` 監査を完全通過**しています。

---

## 🔥 一目でわかる実機ハイライト（`2× Tesla V100 PCIe 32GB` 実測）

| 主要指標 | 実機検証結果 (`2× V100 PCIe 32GB`) | コア技術 |
| :--- | :--- | :--- |
| **Qwen3.8-Flash 4 並列 (C4)** | **`321.7 tok/s`**（`80.4 tok/s/user`）· **`310.8 tok/s`**（50 回負荷後） | 4-Token 共有エキスパート重複排除 (`base+=4`) ＋ 12 ノード `TreeWY` |
| **Qwen3.8-Flash 単一ストリーム (C1)** | **散文 `134.5`** · **コード `174.9`** · **JSON `241.4 tok/s`** | 12 ノード `TreeWY` (`K=11`, 追加 VRAM 0) ＋ 512T 融合 GR+`Q8_1` |
| **Qwen3.8-Flash 視覚 ＆ `>8K` 長文** | **視覚 `150.9 tok/s`** · **`14.3K` 長文 `140.1 tok/s`**（Warm **`45.0 ms`**） | Qwen3-VL ＋ HMMA.884 FA2 (`M>=16`) ＋ 単一項目 LRU グラフ |
| **Zero-PCIe VRAM L1 Prefix 再利用** | **Agent `2.5K # Tools` `46.9 ms`** (`40.5×`) · **`32K` Turn-2 `200.2 ms`** (`66.9×`) | 2 スロット VRAM L1 ＋ `62%` 非対称 Dual-GPU 分割 (`99.4%` 重複) |
| **Qwen3.8-Flash Prefill ＋ NIAH** | **`24.9K`: `2,766.8 tok/s`** · **`60K`: `2,314.5 tok/s`** · **`132K`: `1,519.4 tok/s`** (NIAH 100%) | 単一 KV ヘッド cuBLAS `qb=1024 kv=2048` ＋ Layer-1 PLE ＋ `YaRN=1.00x` |
| **Hy4.1 1M コンテキスト ＆ Full-HD OCR** | **`1,048,576` (1M) `100.0%` Hot MoE** · **`1920×1080` 完全一致 OCR** | `34 B/tok` プール Indexer ＋ `8.45 GB` Host-RAM KV ＋ `O(1)` Flash-MHA |
| **Volta `sm_70` カーネル品質 ＆ 長時間負荷** | **`785 / 785` `0 B Stack / 0 B Spill`** · 単体 **`25/25`** · **20 回並列負荷 0 エラー** | 独自 CUDA 12.4 ＋ Pure Rust（警告 `0`、死カーネルゼロ） |
| **API 互換性** | **OpenAI `/v1/chat/completions` ＋ Anthropic `/v1/messages`** | SSE ストリーミング、Tool Calling、`/tokenize`、画像 Base64/URL |

---

## 📊 実機ベンチマーク・ダッシュボード

<div align="center">
  <img src="assets/benchmarks.png" alt="QiangDong-V100 Real Silicon Benchmarks" width="100%"/>
</div>

### 1. フラッグシップ `Swift-1.5-Qwen3.8-Flash-Next` 実測データ（`512K YaRN + Qwen3-VL`）

| ワークロード | 並列 | TTFT / 速度向上 | 実測スループット | 備考 |
| :--- | :---: | ---: | ---: | :--- |
| **散文生成（`T=0.0` / `T=0.6`, `TVD=0`）** | `C1` | — | **`134.3`** / **`134.5 tok/s`** | 12 ノード `TreeWY` 厳密無損失 |
| **コード生成 / 構造化 JSON（標準 OAI / `T=0`）** | `C1` | — | **`174.9`** / **`241.4 tok/s`** | 追加 VRAM ゼロ（`K=11`） |
| **4 並列同時実行（`4×256`, 標準 / 50 回負荷後）** | `C4` | — | **`321.7`** / **`310.8 tok/s`** | **`80.4 tok/s/user`**、4-Token MoE 重複排除 |
| **Qwen3-VL 視覚 / `14.3K` 長文デコード** | `C1` | Warm **`45.0 ms`** | **`150.9`** / **`140.1 tok/s`** | HMMA.884 FA2 (`M>=16`) |
| **Agent `2.5K # Tools` / `32K` 継続ターン** | `C1` | **`46.9 ms`** / **`200.2 ms`** | **`40.5×`** / **`66.9×` 高速化** | Zero-PCIe VRAM L1 (`vram_l1_slots=2`) |
| **24.9K / 60K / 132K Cold Prefill ＋ NIAH** | `C1` | — | **`2,766.8`** / **`2,314.5`** / **`1,519.4 tok/s`** | 16K・60K ともに NIAH 100% PASS (PLE=1L + `YaRN=1.00x`) |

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

# 1. 原生 sm_70 CUDA (785/785 0-Spill 監査) + Pure Rust ビルド & 25/25 テスト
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
