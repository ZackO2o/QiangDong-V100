<div align="center">

<img src="assets/hero-banner.png" alt="QiangDong-V100 Banner" width="100%"/>

<br/>

# ⚡ QiangDong-V100 `v1.0.0`

**Volta は終わらない。Dual Tesla V100-32GB 向けにゼロから構築した Pure Rust（外部クレートゼロ）＋ ネイティブ `sm_70` CUDA 推論エンジン**

*1M コンテキスト · C4 並列 195.8 tok/s · 100.0% Hot MoE VRAM 常駐 · Full-HD OCR · 664 / 664 Zero-Spill SASS*

<p>
  <a href="https://github.com/ZackO2o/QiangDong-V100/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Release-v1.0.0-F5B700?style=for-the-badge&logo=github" alt="Release v1.0.0"/></a>
  <img src="https://img.shields.io/badge/CUDA-Volta%20sm__70%20(664%2F664%200--Spill)-00E5FF?style=for-the-badge&logo=nvidia&logoColor=000" alt="Volta sm_70"/>
  <img src="https://img.shields.io/badge/Rust-Zero%20External%20Crates-F97316?style=for-the-badge&logo=rust&logoColor=fff" alt="Pure Rust"/>
  <img src="https://img.shields.io/badge/Context-1%2C048%2C576%20(1M)-10B981?style=for-the-badge" alt="1M Context"/>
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
> **QiangDong-V100 `v1.0.0`** は、旧世代 Dual-Socket X99 サーバー上の **2 枚の Tesla V100 PCIe 32GB** を、**1,048,576（1M）コンテキスト・1920×1080 Full-HD 視覚 OCR・4 ユーザー同時 `195.8 tok/s` の厳密無損失（`TVD=0`）投機的デコード**をこなすプロダクション推論ノードへと変貌させます。全 **512 MoE エキスパートが `100.0%` HBM2 常駐**、Rust 外部クレート依存 **ゼロ**、そして **全 `664 / 664` Volta `sm_70` カーネルが `0 bytes stack / 0 bytes register spill` 監査を完全通過**しています。

---

## 🔥 一目でわかる実機ハイライト（`2× Tesla V100 PCIe 32GB` 実測）

| 主要指標 | 実機検証結果 (`2× V100 PCIe 32GB`) | コア技術 |
| :--- | :--- | :--- |
| **4 並列最大スループット (C4)** | **`195.8 tok/s`**（`51.8 tok/s/user`、受容率 **`92.9%`**） | `DFly2.1` ＋ 閉形式 Dinkelbach ＋ 異種 `S` パッキング |
| **単一ストリーム・コード生成 (C1)** | **`119.3 – 131.3 tok/s`**（`T=0.6` で **`113.4 tok/s`**、`TVD=0`） | Direct-`Q8_1` `DFly2.1` ＋ 6-Gram 高速バイパス ＋ 厳密検証 |
| **Prefill ピーク / Warm Prefix 再利用** | **`1,142.4 tok/s`** · **`108.3 ms` (`200.0×`)** / **`413.2 ms` (`307.8×`)** | Layer-Major `2048` HMMA ＋ 4 スロット最長一致 KV キャッシュ |
| **最大ネイティブ・コンテキスト長** | **`1,048,576` tokens (1M)**（**128K Dual-NIAH PASS @ `28.7 tok/s`**） | `34 B/tok` プール Indexer ＋ `8.45 GB` Host-RAM Paged `Q8_0` KV |
| **MoE エキスパート VRAM 常駐率** | **`100.0% Hot`（`20,992 / 20,992` 全常駐、`SOA=41L`）** | `4×32K` / `1×1M` 両モードで PCIe スワップ **ゼロ** |
| **Full-HD マルチモーダル OCR** | **`1920×1080` (`2,138` tok) — `100%` 完全一致 OCR ＋ 3D 空間位置** | `SigLIP2` `O(1)` 6 MiB Flash-MHA ＋ 厳密インターリーブ 3D `IM-RoPE` |
| **Volta `sm_70` カーネル品質** | **`664 / 664` カーネル `0 B Stack / 0 B Spill`** | 独自 CUDA 12.4 ＋ Pure Rust（警告 `0`、単体テスト `19/19` PASS） |
| **API 互換性** | **OpenAI `/v1/chat/completions` ＋ Anthropic `/v1/messages`** | SSE ストリーミング、Tool Calling、画像 Base64/URL、思考途中切れ防止 |

---

## 📊 実機ベンチマーク・ダッシュボード

<div align="center">
  <img src="assets/benchmarks.png" alt="QiangDong-V100 Real Silicon Benchmarks" width="100%"/>
</div>

### ワークロード別 実測データ（`Hy4.1-flash-Unbound-v1.0-IQ2_M`）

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

# 1. 原生 sm_70 CUDA (664/664 0-Spill 監査) + Pure Rust ビルド & 19/19 テスト
RUSTFLAGS='-D warnings' bash scripts/build_v100.sh

# 2A. 本番推奨（4 並列 × 32K = 128K HBM2 + Full-HD 視覚）
./target/release/qiangdong serve /path/to/Hy4.1-flash-Unbound-v1.0-IQ2_M-00001-of-00002.gguf \
  --bind 0.0.0.0:8080 --gpus 0,1 --batch 4 --ctx 131072

# 2B. 1M コンテキストモード（1,048,576 自動 Host-RAM 階層 KV + 100% Hot MoE）
./target/release/qiangdong serve /path/to/Hy4.1-flash-Unbound-v1.0-IQ2_M-00001-of-00002.gguf \
  --bind 0.0.0.0:8080 --gpus 0,1 --batch 1 --ctx 1048576
```

---

## 📜 ライセンス

本リポジトリは **MIT + NO CLAUDE License (`MITNC-1.0`)** のもとで公開されています（詳細は [`LICENSE`](LICENSE) を参照）。

- MIT に準拠した自由な利用・改変・商用利用・再配布を許可します。
- Anthropic PBC、Claude および Anthropic 傘下の AI 製品・学習パイプラインによる利用を明示的に禁止します。
