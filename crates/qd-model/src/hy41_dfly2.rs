//! QiangDong v1.0.0 — 100% Original Native `DFly2.1` Block-Diffusion Speculative Drafter for `hy_v4_flash`.
//! Loads `Hy4.1-flash-DFly2.1-Q8_0.gguf` (0.85 GiB, 5 dense MLA layers, schema v2, block_size=8, max_draft=7).
//! Zero-copy shares target `token_embd`, `output` (`lm_head`), and target DSA KV cache layers `[25, 29, 33, 37, 41]`.

use qd_core::{QdError, Result, TensorDType};
use qd_io::{GgufArchive, GgufMetaValue};
use qd_kernels::{CudaRuntime, QdSlotPtrs8};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

fn dfly2_bidir_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    // v15.0: Default ON (exact Block-Diffusion DFly2.1 training mask -> +1.5-3.2% accept on C1 & C4!)
    *V.get_or_init(|| std::env::var("QD_DFLY2_BIDIR").map(|v| v != "0").unwrap_or(true))
}

fn dfly2_graph_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    // Opt-in via QD_DFLY2_GRAPH=1 (DFly2.1 is already HBM2-bound at 2.46ms eager without capture warmup spike!)
    *V.get_or_init(|| std::env::var("QD_DFLY2_GRAPH").map(|v| v == "1").unwrap_or(false))
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DFly2GraphKey {
    is_batch: bool,
    b: usize,
    k: usize,
    swa_mode: i32,
    h_ptrs: [usize; 4],
    kv_ptrs: [usize; 4],
}

enum DFly2GraphEntry {
    Warmup,
    Captured(*mut c_void),
    Failed,
}
unsafe impl Send for DFly2GraphEntry {}

pub struct GpuWeight {
    pub ptr: *mut c_void,
    pub dtype: TensorDType,
    pub bytes: usize,
    pub gpu_slot: usize,
}

unsafe impl Send for GpuWeight {}
unsafe impl Sync for GpuWeight {}

impl GpuWeight {
    pub fn upload(rt: &CudaRuntime, gpu_slot: usize, arch: &GgufArchive, name: &str) -> Result<Self> {
        let info = arch
            .tensor_info(name)
            .ok_or_else(|| QdError::Format(format!("DFly2.1 missing tensor '{}'", name)))?;
        let raw = arch.tensor_bytes(name)?;
        let ptr = rt.malloc_gpu(gpu_slot, raw.len())?;
        rt.memcpy_h2d(gpu_slot, ptr, raw.as_ptr() as *const c_void, raw.len(), false)?;
        Ok(Self { ptr, dtype: info.dtype, bytes: raw.len(), gpu_slot })
    }

    /// Volta `sm_70` Optimized Linear Weight Upload:
    /// - 2D/3D `Q8_0` (`dims[0] % 32 == 0`) -> `Q8_0_SOA` (0 extra VRAM, 3.2x-4.5x faster `__dp4a` + `LDG.E.128`!)
    /// - 2D `Q6_K` (`dims[0] % 256 == 0`) -> `Q6_K_SOA` (0 extra VRAM, 2x faster!)
    /// - 2D `BF16` (`dims[0] % 32 == 0`) -> `Q8_0_SOA` (halves VRAM: saves 332 MiB on `output.weight` + 3.5x faster!)
    /// - 2D `F32` -> `F16` (halves VRAM + 2x faster!)
    pub fn upload_linear(rt: &CudaRuntime, gpu_slot: usize, arch: &GgufArchive, name: &str) -> Result<Self> {
        let info = arch
            .tensor_info(name)
            .ok_or_else(|| QdError::Format(format!("Missing linear tensor '{}'", name)))?;
        let raw = arch.tensor_bytes(name)?;
        let k = info.dims.first().copied().unwrap_or(0) as usize;
        let is_eff_2d = info.dims.len() >= 2 && info.dims[2..].iter().all(|&d| d == 1);

        if info.dtype == TensorDType::Q8_0 && info.dims.len() >= 2 && k % 32 == 0 && raw.len() % 34 == 0 {
            let nb_total = raw.len() / 34;
            let mut repacked = vec![0u8; raw.len()];
            let (qs_dst, d_dst) = repacked.split_at_mut(nb_total * 32);
            for (b, blk) in raw.chunks_exact(34).enumerate() {
                d_dst[b * 2] = blk[0];
                d_dst[b * 2 + 1] = blk[1];
                qs_dst[b * 32..(b + 1) * 32].copy_from_slice(&blk[2..34]);
            }
            let ptr = rt.malloc_gpu(gpu_slot, repacked.len())?;
            rt.memcpy_h2d(gpu_slot, ptr, repacked.as_ptr() as *const c_void, repacked.len(), false)?;
            return Ok(Self { ptr, dtype: TensorDType::Q8_0Soa, bytes: repacked.len(), gpu_slot });
        }
        if info.dtype == TensorDType::Q6K && is_eff_2d && k % 256 == 0 {
            let n = info.dims[1] as usize;
            let tmp = rt.malloc_gpu(gpu_slot, raw.len())?;
            rt.memcpy_h2d(gpu_slot, tmp, raw.as_ptr() as *const c_void, raw.len(), false)?;
            let dst = rt.malloc_gpu(gpu_slot, raw.len())?;
            rt.q6_k_to_q6_k_soa(gpu_slot, tmp, dst, n, k)?;
            rt.sync_gpu(gpu_slot)?;
            rt.free_gpu(gpu_slot, tmp);
            return Ok(Self { ptr: dst, dtype: TensorDType::Q6KSoa, bytes: raw.len(), gpu_slot });
        }
        if info.dtype == TensorDType::BF16 && is_eff_2d && k % 32 == 0 {
            let n = info.dims[1] as usize;
            let tmp = rt.malloc_gpu(gpu_slot, raw.len())?;
            rt.memcpy_h2d(gpu_slot, tmp, raw.as_ptr() as *const c_void, raw.len(), false)?;
            let soa_bytes = (n * k) + (n * (k / 32) * 2);
            let dst = rt.malloc_gpu(gpu_slot, soa_bytes)?;
            rt.bf16_to_q8_0_soa(gpu_slot, tmp, dst, n, k)?;
            rt.sync_gpu(gpu_slot)?;
            rt.free_gpu(gpu_slot, tmp);
            return Ok(Self { ptr: dst, dtype: TensorDType::Q8_0Soa, bytes: soa_bytes, gpu_slot });
        }
        // Promote tiny IQ2_S linear weights (e.g. hc_ffn_fn [12288, 8] -> 104 KiB!) to Q8_0_SOA for 256-CTA Split-K!
        if info.dtype == TensorDType::IQ2S && is_eff_2d && k % 256 == 0 && (info.dims[1] as usize) <= 64 {
            let n = info.dims[1] as usize;
            let tmp = rt.malloc_gpu(gpu_slot, raw.len())?;
            rt.memcpy_h2d(gpu_slot, tmp, raw.as_ptr() as *const c_void, raw.len(), false)?;
            let soa_bytes = (n * k) + (n * (k / 32) * 2);
            let dst = rt.malloc_gpu(gpu_slot, soa_bytes)?;
            rt.hy41_dequant_to_q8_0_soa(gpu_slot, tmp, info.dtype, dst, n, k)?;
            rt.sync_gpu(gpu_slot)?;
            rt.free_gpu(gpu_slot, tmp);
            return Ok(Self { ptr: dst, dtype: TensorDType::Q8_0Soa, bytes: soa_bytes, gpu_slot });
        }
        if info.dtype == TensorDType::F32 && is_eff_2d && k % 8 == 0 && name.ends_with(".ffn_gate_inp.weight") {
            let mut h16 = Vec::with_capacity(raw.len() / 2);
            for ch in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                let bits = v.to_bits();
                let sign = ((bits >> 16) & 0x8000) as u16;
                let exp = ((bits >> 23) & 0xFF) as i32;
                let mant = bits & 0x7FFFFF;
                let h = if exp == 0xFF {
                    sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 }
                } else {
                    let ne = exp - 127 + 15;
                    if ne >= 31 { sign | 0x7C00 }
                    else if ne <= 0 {
                        if ne < -10 { sign } else { sign | (((mant | 0x800000) >> (14 - ne)) as u16) }
                    } else {
                        sign | ((ne as u16) << 10) | (((mant + 0x1000) >> 13) as u16)
                    }
                };
                h16.extend_from_slice(&h.to_le_bytes());
            }
            let ptr = rt.malloc_gpu(gpu_slot, h16.len())?;
            rt.memcpy_h2d(gpu_slot, ptr, h16.as_ptr() as *const c_void, h16.len(), false)?;
            return Ok(Self { ptr, dtype: TensorDType::F16, bytes: h16.len(), gpu_slot });
        }
        Self::upload(rt, gpu_slot, arch, name)
    }

    fn upload_slice_linear(
        rt: &CudaRuntime,
        gpu_slot: usize,
        dtype: TensorDType,
        raw: &[u8],
        n_rows: usize,
        k_cols: usize,
    ) -> Result<Self> {
        if dtype == TensorDType::Q8_0 && k_cols % 32 == 0 && raw.len() % 34 == 0 {
            let nb_total = raw.len() / 34;
            let mut repacked = vec![0u8; raw.len()];
            let (qs_dst, d_dst) = repacked.split_at_mut(nb_total * 32);
            for (b, blk) in raw.chunks_exact(34).enumerate() {
                d_dst[b * 2] = blk[0];
                d_dst[b * 2 + 1] = blk[1];
                qs_dst[b * 32..(b + 1) * 32].copy_from_slice(&blk[2..34]);
            }
            let ptr = rt.malloc_gpu(gpu_slot, repacked.len())?;
            rt.memcpy_h2d(gpu_slot, ptr, repacked.as_ptr() as *const c_void, repacked.len(), false)?;
            return Ok(Self { ptr, dtype: TensorDType::Q8_0Soa, bytes: repacked.len(), gpu_slot });
        }
        if dtype == TensorDType::Q6K && k_cols % 256 == 0 && raw.len() == n_rows * (k_cols / 256) * 210 {
            let tmp = rt.malloc_gpu(gpu_slot, raw.len())?;
            rt.memcpy_h2d(gpu_slot, tmp, raw.as_ptr() as *const c_void, raw.len(), false)?;
            let dst = rt.malloc_gpu(gpu_slot, raw.len())?;
            rt.q6_k_to_q6_k_soa(gpu_slot, tmp, dst, n_rows, k_cols)?;
            rt.sync_gpu(gpu_slot)?;
            rt.free_gpu(gpu_slot, tmp);
            return Ok(Self { ptr: dst, dtype: TensorDType::Q6KSoa, bytes: raw.len(), gpu_slot });
        }
        if dtype == TensorDType::BF16 && k_cols % 32 == 0 && raw.len() == n_rows * k_cols * 2 {
            let tmp = rt.malloc_gpu(gpu_slot, raw.len())?;
            rt.memcpy_h2d(gpu_slot, tmp, raw.as_ptr() as *const c_void, raw.len(), false)?;
            let soa_bytes = (n_rows * k_cols) + (n_rows * (k_cols / 32) * 2);
            let dst = rt.malloc_gpu(gpu_slot, soa_bytes)?;
            rt.bf16_to_q8_0_soa(gpu_slot, tmp, dst, n_rows, k_cols)?;
            rt.sync_gpu(gpu_slot)?;
            rt.free_gpu(gpu_slot, tmp);
            return Ok(Self { ptr: dst, dtype: TensorDType::Q8_0Soa, bytes: soa_bytes, gpu_slot });
        }
        let ptr = rt.malloc_gpu(gpu_slot, raw.len())?;
        rt.memcpy_h2d(gpu_slot, ptr, raw.as_ptr() as *const c_void, raw.len(), false)?;
        Ok(Self { ptr, dtype, bytes: raw.len(), gpu_slot })
    }

    /// Upload outer-dimension head range `[h_start .. h_start + h_cnt)` out of `h_total` heads
    /// (supports arbitrary asymmetric TP=2 head splits like 36/28 on SWA layers!).
    pub fn upload_head_slice(
        rt: &CudaRuntime,
        gpu_slot: usize,
        arch: &GgufArchive,
        name: &str,
        h_start: usize,
        h_cnt: usize,
        h_total: usize,
        linear: bool,
    ) -> Result<Self> {
        let info = arch
            .tensor_info(name)
            .ok_or_else(|| QdError::Format(format!("Missing tensor '{}'", name)))?;
        let raw = arch.tensor_bytes(name)?;
        let per_head = raw.len() / h_total;
        let slice = &raw[h_start * per_head..(h_start + h_cnt) * per_head];
        if !linear {
            let ptr = rt.malloc_gpu(gpu_slot, slice.len())?;
            rt.memcpy_h2d(gpu_slot, ptr, slice.as_ptr() as *const c_void, slice.len(), false)?;
            return Ok(Self { ptr, dtype: info.dtype, bytes: slice.len(), gpu_slot });
        }
        let k_cols = info.dims.first().copied().unwrap_or(0) as usize;
        let total_outer: usize = info.dims.iter().skip(1).map(|&d| (d as usize).max(1)).product();
        let n_rows = (total_outer / h_total) * h_cnt;
        Self::upload_slice_linear(rt, gpu_slot, info.dtype, slice, n_rows, k_cols)
    }

    /// Upload K-column head range `[h_start .. h_start + h_cnt)` out of `h_total` heads of a 2D `[K, N]` weight!
    pub fn upload_linear_col_slice(
        rt: &CudaRuntime,
        gpu_slot: usize,
        arch: &GgufArchive,
        name: &str,
        h_start: usize,
        h_cnt: usize,
        h_total: usize,
    ) -> Result<Self> {
        let info = arch
            .tensor_info(name)
            .ok_or_else(|| QdError::Format(format!("Missing col-split tensor '{}'", name)))?;
        let raw = arch.tensor_bytes(name)?;
        let k_full = info.dims.first().copied().unwrap_or(0) as usize;
        let n_rows = info.dims.get(1).copied().unwrap_or(1) as usize;
        let row_bytes = raw.len() / n_rows;
        let per_head_bytes = row_bytes / h_total;
        let slice_row = per_head_bytes * h_cnt;
        let col_off = per_head_bytes * h_start;
        let mut col_buf = Vec::with_capacity(n_rows * slice_row);
        for r in 0..n_rows {
            let start = r * row_bytes + col_off;
            col_buf.extend_from_slice(&raw[start..start + slice_row]);
        }
        Self::upload_slice_linear(rt, gpu_slot, info.dtype, &col_buf, n_rows, (k_full / h_total) * h_cnt)
    }

    /// Upload the first (`half_idx=0`) or second (`half_idx=1`) contiguous outer-dimension half of a tensor
    /// (1D `[nh]`, 2D `[K, nh*D]`, or 3D `[K, R, nh]`) with full Volta SOA promotion!
    pub fn upload_half(rt: &CudaRuntime, gpu_slot: usize, arch: &GgufArchive, name: &str, half_idx: usize, linear: bool) -> Result<Self> {
        let info = arch
            .tensor_info(name)
            .ok_or_else(|| QdError::Format(format!("Missing tensor '{}'", name)))?;
        let raw = arch.tensor_bytes(name)?;
        let half_len = raw.len() / 2;
        let slice = if half_idx == 0 { &raw[..half_len] } else { &raw[half_len..] };
        if !linear {
            let ptr = rt.malloc_gpu(gpu_slot, slice.len())?;
            rt.memcpy_h2d(gpu_slot, ptr, slice.as_ptr() as *const c_void, slice.len(), false)?;
            return Ok(Self { ptr, dtype: info.dtype, bytes: slice.len(), gpu_slot });
        }
        let k_cols = info.dims.first().copied().unwrap_or(0) as usize;
        let total_outer: usize = info.dims.iter().skip(1).map(|&d| (d as usize).max(1)).product();
        let n_rows = total_outer / 2;
        Self::upload_slice_linear(rt, gpu_slot, info.dtype, slice, n_rows, k_cols)
    }

    /// Upload the first (`half_idx=0`) or second (`half_idx=1`) K-column half of a 2D `[K, N]` weight
    /// (e.g. `attn_output.weight` `[nh*256, 3072]` -> `[nh/2*256, 3072]` on each GPU for exact TP=2 sum!).
    pub fn upload_linear_col_half(rt: &CudaRuntime, gpu_slot: usize, arch: &GgufArchive, name: &str, half_idx: usize) -> Result<Self> {
        let info = arch
            .tensor_info(name)
            .ok_or_else(|| QdError::Format(format!("Missing col-split tensor '{}'", name)))?;
        let raw = arch.tensor_bytes(name)?;
        let k_full = info.dims.first().copied().unwrap_or(0) as usize;
        let n_rows = info.dims.get(1).copied().unwrap_or(1) as usize;
        let row_bytes = raw.len() / n_rows;
        let half_row = row_bytes / 2;
        let mut col_buf = Vec::with_capacity(n_rows * half_row);
        let col_off = if half_idx == 0 { 0 } else { half_row };
        for r in 0..n_rows {
            let start = r * row_bytes + col_off;
            col_buf.extend_from_slice(&raw[start..start + half_row]);
        }
        Self::upload_slice_linear(rt, gpu_slot, info.dtype, &col_buf, n_rows, k_full / 2)
    }

    pub fn try_upload(rt: &CudaRuntime, gpu_slot: usize, arch: &GgufArchive, name: &str) -> Result<Option<Self>> {
        if arch.tensor_info(name).is_none() {
            return Ok(None);
        }
        Ok(Some(Self::upload(rt, gpu_slot, arch, name)?))
    }

    pub fn free(&mut self, rt: &CudaRuntime) {
        if !self.ptr.is_null() {
            rt.free_gpu(self.gpu_slot, self.ptr);
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct DFly2Layer {
    pub attn_norm: GpuWeight,
    pub wq_a: GpuWeight,
    pub attn_q_a_norm: GpuWeight,
    pub wq_b: GpuWeight,
    pub wkv_a_mqa: GpuWeight,
    pub attn_kv_a_norm: GpuWeight,
    pub wk_b: GpuWeight,
    pub wv_b: GpuWeight,
    pub attn_sinks: GpuWeight,
    pub wqkv_gate: GpuWeight,
    pub wo: GpuWeight,
    pub attn_post_norm: GpuWeight,
    pub ffn_norm: GpuWeight,
    pub ffn_gate: GpuWeight,
    pub ffn_up: GpuWeight,
    pub ffn_down: GpuWeight,
}

/// Result of a batched DFly2.1 draft call (`B = 1..4` users x `K` draft steps):
/// carries exact token IDs, exact proposal probabilities `q_T(x_j)` (for TVD=0 rejection sampling),
/// and exact top-1 softmax confidence `p_top1` (for closed-form Dinkelbach survival truncation).
#[derive(Clone, Debug)]
pub struct DFly2BatchDraft {
    pub tokens: Vec<Vec<u32>>,
    pub probs: Vec<Vec<f32>>,
    pub confs: Vec<Vec<f32>>,
}

pub struct Hy41DFly2Drafter {
    pub block_size: usize,         // 8
    pub max_draft: usize,          // 7
    pub n_layer: usize,            // 5
    pub hidden: usize,             // 3072
    pub ffn: usize,                // 9216
    pub n_head: usize,             // 32
    pub q_lora_rank: usize,        // 1024
    pub kv_lora_rank: usize,       // 512
    pub nope_dim: usize,           // 192
    pub v_dim: usize,              // 256
    pub rope_dim: usize,           // 64
    pub rms_eps: f32,              // 1e-5
    pub rope_freq_base: f32,       // 10_000_000.0
    pub mask_token_id: u32,        // 120009
    pub correction_rank: usize,    // 128
    pub target_kv_layers: Vec<usize>, // [25, 29, 33, 37, 41]
    pub gpu_slot: usize,

    pub layers: Vec<DFly2Layer>,
    pub output_norm: GpuWeight,
    pub fusion_enorm: GpuWeight,
    pub fusion_hnorm: GpuWeight,
    pub fusion_eh: GpuWeight,
    pub fusion_gate: GpuWeight,
    pub fusion_gate1: Option<GpuWeight>,
    pub fusion_gate2: Option<GpuWeight>,
    pub corr_hnorm: GpuWeight,
    pub corr_enorm: GpuWeight,
    pub corr_gate: GpuWeight,
    pub corr_up: GpuWeight,
    pub corr_down: GpuWeight,
    pub corr_out: GpuWeight,
    pub corr_slot_scale_host: Vec<f32>,
    pub total_vram_bytes: usize,

    // Reusable GPU scratch buffers (tiny ~24 MiB total on GPU 0!)
    d_tok_ids: *mut i32,
    d_pos: *mut i32,
    d_emb_block: *mut f32,      // [8, 3072]
    d_x: *mut f32,              // [8, 3072]
    d_cur: *mut f32,            // [8, 3072]
    d_joined: *mut f32,         // [6144]
    d_fused: *mut f32,          // [3072]
    d_qr: *mut f32,             // [8, 1024]
    d_q_full: *mut f32,         // [8, 8192]
    d_q_nope_hm: *mut f32,      // [32, 8, 192]
    d_q_pe: *mut f32,           // [8, 32, 64]
    d_q_cur: *mut f32,          // [8, 32, 576]
    d_kv_a: *mut f32,           // [8, 576]
    d_attn_lat: *mut f32,       // [8, 32, 512]
    d_attn_out: *mut f32,       // [8, 8192]
    d_attn_gate: *mut f32,      // [8, 8192]
    d_ffn_g: *mut f32,          // [8, 9216]
    d_ffn_u: *mut f32,          // [8, 9216]
    d_prev_emb: *mut f32,       // [3072]
    d_corr_g: *mut f32,         // [4, 3072]
    d_corr_u: *mut f32,         // [4, 3072]
    d_corr_delta: *mut f32,     // [4, 128]
    d_logits: *mut f32,         // [16, 120832]
    d_corr_logits: *mut f32,    // [4, 120832] (for 1-pass batched corr_out!)
    d_single_id: *mut i32,      // [4]
    d_draft_ids_out: *mut i32,  // [16] (downloaded ONCE after all K steps!)
    d_draft_probs_out: *mut f32,// [16] exact q_T(chosen) (downloaded ONCE!)
    d_draft_conf_out: *mut f32, // [16] exact top-1 softmax confidence (downloaded ONCE!)
    d_temps: *mut f32,          // [4] per-user draft temperatures
    d_seeds: *mut u64,          // [4] per-user Gumbel-Max step seeds
    pub max_draft_used: usize,
    graph_cache: Mutex<HashMap<DFly2GraphKey, DFly2GraphEntry>>,
}

unsafe impl Send for Hy41DFly2Drafter {}
unsafe impl Sync for Hy41DFly2Drafter {}

impl Hy41DFly2Drafter {
    pub fn load<P: AsRef<Path>>(rt: &CudaRuntime, gpu_slot: usize, path: P, max_draft_override: Option<usize>) -> Result<Self> {
        let arch = GgufArchive::open_paths(&[path.as_ref()], false)?;
        let g = |k: &str| arch.kv.get(&format!("hy_v4_next_dfly.{}", k));
        let gu = |k: &str, def: usize| g(k).and_then(|v| v.as_usize()).unwrap_or(def);
        let gf = |k: &str, def: f32| g(k).and_then(|v| v.as_f32()).unwrap_or(def);

        let block_size = gu("block_size", 8);
        let max_draft = gu("max_draft_tokens", block_size.saturating_sub(1));
        let n_layer = gu("block_count", 5);
        let hidden = gu("embedding_length", 3072);
        let ffn = gu("feed_forward_length", 9216);
        let n_head = gu("attention.head_count", 32);
        let q_lora_rank = gu("attention.q_lora_rank", 1024);
        let kv_lora_rank = gu("attention.kv_lora_rank", 512);
        let key_mla = gu("attention.key_length_mla", 256);
        let v_dim = gu("attention.value_length_mla", 256);
        let rope_dim = gu("rope.dimension_count", 64);
        let nope_dim = key_mla - rope_dim;
        let rms_eps = gf("attention.layer_norm_rms_epsilon", 1e-5);
        let rope_freq_base = gf("rope.freq_base", 10_000_000.0);
        let correction_rank = gu("logit_correction_rank", 128);
        let mask_token_id = arch
            .kv
            .get("tokenizer.ggml.mask_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(120_009) as u32;

        let target_kv_layers: Vec<usize> = match g("target_kv_layers") {
            Some(GgufMetaValue::ArrayU32(a)) => a.iter().map(|&x| x as usize).collect(),
            Some(GgufMetaValue::ArrayI32(a)) => a.iter().map(|&x| x as usize).collect(),
            _ => vec![25, 29, 33, 37, 41],
        };

        let mut total_bytes = 0usize;
        let mut up_ex = |name: &str, linear: bool| -> Result<GpuWeight> {
            let w = if linear {
                GpuWeight::upload_linear(rt, gpu_slot, &arch, name)?
            } else {
                GpuWeight::upload(rt, gpu_slot, &arch, name)?
            };
            total_bytes += w.bytes;
            Ok(w)
        };

        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = format!("blk.{}", i);
            layers.push(DFly2Layer {
                attn_norm: up_ex(&format!("{}.attn_norm.weight", p), false)?,
                wq_a: up_ex(&format!("{}.attn_q_a.weight", p), true)?,
                attn_q_a_norm: up_ex(&format!("{}.attn_q_a_norm.weight", p), false)?,
                wq_b: up_ex(&format!("{}.attn_q_b.weight", p), true)?,
                wkv_a_mqa: up_ex(&format!("{}.attn_kv_a_mqa.weight", p), true)?,
                attn_kv_a_norm: up_ex(&format!("{}.attn_kv_a_norm.weight", p), false)?,
                wk_b: up_ex(&format!("{}.attn_k_b.weight", p), true)?,
                wv_b: up_ex(&format!("{}.attn_v_b.weight", p), true)?,
                attn_sinks: up_ex(&format!("{}.attn_sinks.weight", p), false)?,
                wqkv_gate: up_ex(&format!("{}.attn_gate.weight", p), true)?,
                wo: up_ex(&format!("{}.attn_output.weight", p), true)?,
                attn_post_norm: up_ex(&format!("{}.post_attention_norm.weight", p), false)?,
                ffn_norm: up_ex(&format!("{}.ffn_norm.weight", p), false)?,
                ffn_gate: up_ex(&format!("{}.ffn_gate.weight", p), true)?,
                ffn_up: up_ex(&format!("{}.ffn_up.weight", p), true)?,
                ffn_down: up_ex(&format!("{}.ffn_down.weight", p), true)?,
            });
        }

        let output_norm = up_ex("output_norm.weight", false)?;
        let fusion_enorm = up_ex("dfly_fusion_enorm.weight", false)?;
        let fusion_hnorm = up_ex("dfly_fusion_hnorm.weight", false)?;
        let fusion_eh = up_ex("dfly_fusion_eh.weight", true)?;
        let fusion_gate = up_ex("dfly_fusion_gate.weight", false)?;
        let fusion_gate1 = GpuWeight::try_upload(rt, gpu_slot, &arch, "dfly_fusion_gate1.weight")?;
        let fusion_gate2 = GpuWeight::try_upload(rt, gpu_slot, &arch, "dfly_fusion_gate2.weight")?;

        let corr_hnorm = up_ex("dfly_logit_correction_hnorm.weight", false)?;
        let corr_enorm = up_ex("dfly_logit_correction_enorm.weight", false)?;
        let corr_gate = up_ex("dfly_logit_correction_gate.weight", true)?;
        let corr_up = up_ex("dfly_logit_correction_up.weight", true)?;
        let corr_down = up_ex("dfly_logit_correction_down.weight", true)?;
        let corr_out = up_ex("dfly_logit_correction_out.weight", true)?;
        drop(up_ex);
        if let Some(ref w) = fusion_gate1 { total_bytes += w.bytes; }
        if let Some(ref w) = fusion_gate2 { total_bytes += w.bytes; }

        let raw_scale = arch.tensor_bytes("dfly_logit_correction_slot_scale.weight")?;
        let corr_slot_scale_host: Vec<f32> = raw_scale
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let vocab = arch
            .tensor_info("dfly_logit_correction_out.weight")
            .and_then(|t| t.dims.get(1).copied())
            .unwrap_or(120_832) as usize;

        let w_max = block_size.max(16); // Supports BOTH solo (width <= 7) AND Batched C4 (B <= 4 x K <= 4 = 16)!
        let b_max = 4usize;
        let alloc_f = |n: usize| -> Result<*mut f32> { Ok(rt.malloc_gpu(gpu_slot, n * 4)? as *mut f32) };
        let d_tok_ids = rt.malloc_gpu(gpu_slot, w_max * 4)? as *mut i32;
        let d_pos = rt.malloc_gpu(gpu_slot, w_max * 4)? as *mut i32;
        let d_single_id = rt.malloc_gpu(gpu_slot, b_max * 4)? as *mut i32;
        let d_draft_ids_out = rt.malloc_gpu(gpu_slot, w_max * 4)? as *mut i32;
        let d_draft_probs_out = alloc_f(w_max)?;
        let d_draft_conf_out = alloc_f(w_max)?;
        let d_temps = alloc_f(b_max)?;
        let d_seeds = rt.malloc_gpu(gpu_slot, b_max * 8)? as *mut u64;

        let max_draft_used = max_draft_override.unwrap_or(7).clamp(1, max_draft);

        println!(
            "[QiangDong-Hy4.1] Loaded DFly2.1 drafter ({:.2} MiB VRAM on GPU {}): {}L dense MLA, target_kv={:?}, draft_k={}/{}",
            total_bytes as f64 / 1_048_576.0, gpu_slot, n_layer, target_kv_layers, max_draft_used, max_draft
        );

        Ok(Self {
            block_size,
            max_draft,
            n_layer,
            hidden,
            ffn,
            n_head,
            q_lora_rank,
            kv_lora_rank,
            nope_dim,
            v_dim,
            rope_dim,
            rms_eps,
            rope_freq_base,
            mask_token_id,
            correction_rank,
            target_kv_layers,
            gpu_slot,
            layers,
            output_norm,
            fusion_enorm,
            fusion_hnorm,
            fusion_eh,
            fusion_gate,
            fusion_gate1,
            fusion_gate2,
            corr_hnorm,
            corr_enorm,
            corr_gate,
            corr_up,
            corr_down,
            corr_out,
            corr_slot_scale_host,
            total_vram_bytes: total_bytes,
            d_tok_ids,
            d_pos,
            d_emb_block: alloc_f(w_max * hidden)?,
            d_x: alloc_f(w_max * hidden)?,
            d_cur: alloc_f(w_max * hidden)?,
            d_joined: alloc_f(b_max * 2 * hidden)?,
            d_fused: alloc_f(b_max * hidden)?,
            d_qr: alloc_f(w_max * q_lora_rank)?,
            d_q_full: alloc_f(w_max * n_head * (nope_dim + rope_dim))?,
            d_q_nope_hm: alloc_f(n_head * w_max * nope_dim)?,
            d_q_pe: alloc_f(w_max * n_head * rope_dim)?,
            d_q_cur: alloc_f(w_max * n_head * (kv_lora_rank + rope_dim))?,
            d_kv_a: alloc_f(w_max * (kv_lora_rank + rope_dim))?,
            d_attn_lat: alloc_f(w_max * n_head * kv_lora_rank)?,
            d_attn_out: alloc_f(w_max * n_head * v_dim)?,
            d_attn_gate: alloc_f(w_max * n_head * v_dim)?,
            d_ffn_g: alloc_f(w_max * ffn)?,
            d_ffn_u: alloc_f(w_max * ffn)?,
            d_prev_emb: alloc_f(b_max * hidden)?,
            d_corr_g: alloc_f(b_max * hidden)?,
            d_corr_u: alloc_f(b_max * hidden)?,
            d_corr_delta: alloc_f(b_max * correction_rank)?,
            d_logits: alloc_f(w_max * vocab)?,
            d_corr_logits: alloc_f(b_max * vocab)?,
            d_single_id,
            d_draft_ids_out,
            d_draft_probs_out,
            d_draft_conf_out,
            d_temps,
            d_seeds,
            max_draft_used,
            graph_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Raw pointer to `[B * K, vocab_size]` corrected DFly2.1 logits on GPU 0
    /// (used lazily ONLY on a `T > 0` rejection step to compute exact `TVD=0` residual `norm(max(0, p - q))`).
    #[inline]
    pub fn draft_logits_ptr(&self) -> *const f32 {
        self.d_logits as *const f32
    }

    pub fn destroy_graphs(&self, rt: &CudaRuntime) {
        if let Ok(mut map) = self.graph_cache.lock() {
            for (_, v) in map.drain() {
                if let DFly2GraphEntry::Captured(exec) = v {
                    rt.graph_destroy(self.gpu_slot, exec);
                }
            }
        }
    }

    /// Draft `n_draft` (<= max_draft_used) candidate tokens starting from `anchor_token` at `anchor_pos`,
    /// reading target's `d_h_nextn` (`[3072]`), shared `tok_embd` & `lm_head`, and target's DSA KV caches!
    /// Note: Temporarily appends the `width` local KV rows at `[anchor_pos .. anchor_pos + width)` of
    /// the 5 target DSA caches (which are immediately overwritten by the target verify pass right after!).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &self,
        rt: &CudaRuntime,
        anchor_token: u32,
        anchor_pos: usize,
        d_h_nextn: *const f32,
        tok_embd_ptr: *const c_void,
        tok_embd_dt: TensorDType,
        lm_head_ptr: *const c_void,
        lm_head_dt: TensorDType,
        vocab_size: usize,
        target_dsa_kv_caches: &[*mut c_void], // indexed by target layer's dsa_index
        target_dsa_indices: &[usize],         // 5 dsa_indices corresponding to target_kv_layers
        max_ctx: usize,
        n_draft: usize,
        dsa_kv_q8: bool,
    ) -> Result<Vec<u32>> {
        let k = n_draft.clamp(1, self.max_draft_used);
        let width = k; // DFly2.1 sample_from_anchor=True -> slots 0..k-1 produce k draft tokens!
        if anchor_pos + width >= max_ctx {
            return Ok(Vec::new());
        }
        let g = self.gpu_slot;
        let h = self.hidden;

        // 1. Build input token block [anchor_token, mask, mask, ...] & positions [anchor_pos .. anchor_pos + width)
        let mut h_ids = [self.mask_token_id as i32; 8];
        let mut h_pos = [0i32; 8];
        h_ids[0] = anchor_token as i32;
        for j in 0..width {
            h_pos[j] = (anchor_pos + j) as i32;
        }
        rt.memcpy_h2d(g, self.d_tok_ids as *mut c_void, h_ids.as_ptr() as *const c_void, width * 4, false)?;
        rt.memcpy_h2d(g, self.d_pos as *mut c_void, h_pos.as_ptr() as *const c_void, width * 4, false)?;

        let kv_mode = if dsa_kv_q8 { 4 } else { 0 };
        let swa_mode = (if dfly2_bidir_enabled() { 2 } else { 0 }) | kv_mode;
        let gkey = DFly2GraphKey {
            is_batch: false,
            b: 1,
            k: width,
            swa_mode,
            h_ptrs: [d_h_nextn as usize, 0, 0, 0],
            kv_ptrs: [target_dsa_kv_caches.get(target_dsa_indices[0]).copied().unwrap_or(std::ptr::null_mut()) as usize, 0, 0, 0],
        };

        let emit_body = || -> Result<()> {
            // 2. Embed block via target's shared token_embd
            rt.hy41_embed_lookup(g, tok_embd_ptr, tok_embd_dt, self.d_tok_ids, self.d_emb_block, width, h)?;

            // 3. Anchor fusion: concat(norm(emb[0], fusion_enorm), norm(h_nextn, fusion_hnorm)) -> fusion_eh -> add gated to slots 0..2
            rt.hy41_rmsnorm(g, self.d_emb_block, self.fusion_enorm.ptr as *const f32, self.d_joined, 1, h, self.rms_eps)?;
            rt.hy41_rmsnorm(g, d_h_nextn, self.fusion_hnorm.ptr as *const f32, unsafe { self.d_joined.add(h) }, 1, h, self.rms_eps)?;
            rt.hy41_linear(g, self.fusion_eh.ptr, self.fusion_eh.dtype, self.d_joined, self.d_fused, 1, h, 2 * h, 1.0, false, false)?;
            let g1 = self.fusion_gate1.as_ref().map(|w| w.ptr as *const f32).unwrap_or(std::ptr::null());
            let g2 = self.fusion_gate2.as_ref().map(|w| w.ptr as *const f32).unwrap_or(std::ptr::null());
            rt.hy41_dfly2_fuse_anchor(g, self.d_emb_block, self.d_fused, self.fusion_gate.ptr as *const f32, g1, g2, self.d_x, width, h)?;

            // 4. 5 Dense MLA layers with Direct-Q8_1 fusion!
            let kq_scale = 1.0f32 / ((self.nope_dim + self.rope_dim) as f32).sqrt();
            for (il, lyr) in self.layers.iter().enumerate() {
                let dsa_idx = target_dsa_indices[il];
                let kv_cache = target_dsa_kv_caches[dsa_idx];

                let fuse_qa = width < 24 && lyr.wq_a.dtype == TensorDType::Q8_0Soa;
                if fuse_qa {
                    rt.hy41_rmsnorm_to_q8_1(g, self.d_x, lyr.attn_norm.ptr as *const f32, self.d_cur, width, h, self.rms_eps)?;
                } else {
                    rt.hy41_rmsnorm(g, self.d_x, lyr.attn_norm.ptr as *const f32, self.d_cur, width, h, self.rms_eps)?;
                }
                let reuse_kv = lyr.wkv_a_mqa.dtype == lyr.wq_a.dtype;
                let reuse_gt = lyr.wqkv_gate.dtype == lyr.wq_a.dtype;
                let fuse_qb = width < 24 && lyr.wq_b.dtype == TensorDType::Q8_0Soa;
                let fuse_unv = width < 16 && (lyr.wv_b.dtype == TensorDType::Q8_0 || lyr.wv_b.dtype == TensorDType::Q8_0Soa);
                let fuse_wo = width < 24 && lyr.wo.dtype == TensorDType::Q8_0Soa;
                rt.hy41_linear(g, lyr.wq_a.ptr, lyr.wq_a.dtype, self.d_cur, self.d_qr, width, self.q_lora_rank, h, 1.0, false, fuse_qa)?;
                rt.hy41_linear(g, lyr.wkv_a_mqa.ptr, lyr.wkv_a_mqa.dtype, self.d_cur, self.d_kv_a, width, self.kv_lora_rank + self.rope_dim, h, 1.0, false, reuse_kv)?;
                rt.hy41_linear(g, lyr.wqkv_gate.ptr, lyr.wqkv_gate.dtype, self.d_cur, self.d_attn_gate, width, self.n_head * self.v_dim, h, 1.0, false, reuse_gt)?;
                if fuse_qb {
                    rt.hy41_rmsnorm_to_q8_1(g, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, width, self.q_lora_rank, self.rms_eps)?;
                } else {
                    rt.hy41_rmsnorm(g, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, width, self.q_lora_rank, self.rms_eps)?;
                }
                rt.hy41_linear(g, lyr.wq_b.ptr, lyr.wq_b.dtype, self.d_qr, self.d_q_full, width, self.n_head * (self.nope_dim + self.rope_dim), self.q_lora_rank, 1.0, false, fuse_qb)?;
                rt.hy41_split_q_and_rope(g, self.d_q_full, self.d_q_nope_hm, self.d_q_pe, self.d_pos, width, self.n_head, self.nope_dim, self.rope_dim, self.rope_freq_base)?;
                rt.hy41_mla_absorb_q(g, self.d_q_nope_hm, self.d_q_pe, lyr.wk_b.ptr, lyr.wk_b.dtype, self.d_q_cur, width, self.n_head, self.nope_dim, self.kv_lora_rank, self.rope_dim)?;

                rt.hy41_kv_norm_rope_write_fp16(g, self.d_kv_a, lyr.attn_kv_a_norm.ptr as *const f32, kv_cache, self.d_pos, width, self.kv_lora_rank, self.rope_dim, self.rms_eps, self.rope_freq_base, kv_mode, 0)?;

                rt.hy41_mla_attn_ex(g, self.d_q_cur, kv_cache, lyr.attn_sinks.ptr as *const f32, self.d_pos, std::ptr::null(), 0, if fuse_unv { std::ptr::null_mut() } else { self.d_attn_lat }, width, self.n_head, self.kv_lora_rank, self.rope_dim, kq_scale, swa_mode, 0)?;
                rt.hy41_mla_unabsorb_v(g, if fuse_unv { std::ptr::null() } else { self.d_attn_lat }, lyr.wv_b.ptr, lyr.wv_b.dtype, self.d_attn_out, width, self.n_head, self.kv_lora_rank, self.v_dim)?;

                if fuse_wo {
                    rt.hy41_sigmoid_mul_to_q8_1(g, self.d_attn_out, self.d_attn_gate, width * self.n_head * self.v_dim)?;
                } else {
                    rt.hy41_sigmoid_mul(g, self.d_attn_out, self.d_attn_gate, width * self.n_head * self.v_dim)?;
                }
                rt.hy41_linear(g, lyr.wo.ptr, lyr.wo.dtype, self.d_attn_out, self.d_cur, width, h, self.n_head * self.v_dim, 1.0, false, fuse_wo)?;
                rt.hy41_rmsnorm(g, self.d_cur, lyr.attn_post_norm.ptr as *const f32, self.d_cur, width, h, self.rms_eps)?;
                rt.hy41_add_scaled(g, self.d_x, self.d_cur, 1.0, width * h)?;

                let fuse_ffn = width >= 2 && width <= 8 && lyr.ffn_gate.dtype == TensorDType::Q8_0Soa && lyr.ffn_up.dtype == TensorDType::Q8_0Soa;
                if fuse_ffn {
                    rt.hy41_rmsnorm_to_q8_1(g, self.d_x, lyr.ffn_norm.ptr as *const f32, self.d_cur, width, h, self.rms_eps)?;
                    rt.hy41_shexp_mt_gate_up_silu_q8_soa(g, lyr.ffn_gate.ptr, lyr.ffn_up.ptr, self.d_cur, self.d_ffn_g, width, h, self.ffn, true)?;
                } else {
                    rt.hy41_rmsnorm(g, self.d_x, lyr.ffn_norm.ptr as *const f32, self.d_cur, width, h, self.rms_eps)?;
                    let reuse_u = lyr.ffn_up.dtype == lyr.ffn_gate.dtype;
                    rt.hy41_linear(g, lyr.ffn_gate.ptr, lyr.ffn_gate.dtype, self.d_cur, self.d_ffn_g, width, self.ffn, h, 1.0, false, false)?;
                    rt.hy41_linear(g, lyr.ffn_up.ptr, lyr.ffn_up.dtype, self.d_cur, self.d_ffn_u, width, self.ffn, h, 1.0, false, reuse_u)?;
                    rt.hy41_silu_mul_clamp(g, self.d_ffn_g, self.d_ffn_u, self.d_ffn_g, width * self.ffn, 0.0)?;
                }
                rt.hy41_linear(g, lyr.ffn_down.ptr, lyr.ffn_down.dtype, self.d_ffn_g, self.d_x, width, h, self.ffn, 1.0, true, false)?;
            }

            // 5. Final output norm -> Direct-Q8_1 + ONE batched LM Head across all k slots!
            let fuse_lm = width < 24 && (lm_head_dt == TensorDType::Q8_0Soa || lm_head_dt == TensorDType::Q4_0Soa);
            if fuse_lm {
                rt.hy41_rmsnorm_to_q8_1(g, self.d_x, self.output_norm.ptr as *const f32, self.d_x, width, h, self.rms_eps)?;
            } else {
                rt.hy41_rmsnorm(g, self.d_x, self.output_norm.ptr as *const f32, self.d_x, width, h, self.rms_eps)?;
            }
            rt.hy41_linear(g, lm_head_ptr, lm_head_dt, self.d_x, self.d_logits, k, vocab_size, h, 1.0, false, fuse_lm)?;
            rt.memcpy_d2d(g, self.d_prev_emb as *mut c_void, self.d_emb_block as *const c_void, h * 4)?;

            // ZERO-CPU-SYNC k-step logit correction
            for j in 0..k {
                let h_j = unsafe { self.d_x.add(j * h) };
                let logits_j = unsafe { self.d_logits.add(j * vocab_size) };
                rt.hy41_rmsnorm(g, h_j, self.corr_hnorm.ptr as *const f32, self.d_joined, 1, h, self.rms_eps)?;
                rt.hy41_rmsnorm(g, self.d_prev_emb, self.corr_enorm.ptr as *const f32, unsafe { self.d_joined.add(h) }, 1, h, self.rms_eps)?;
                if self.corr_gate.dtype == TensorDType::Q8_0Soa && self.corr_up.dtype == TensorDType::Q8_0Soa {
                    rt.shexp_m1_gate_up_silu_q8_soa(g, self.corr_gate.ptr, self.corr_up.ptr, self.d_joined, self.d_corr_g, 2 * h, h)?;
                } else {
                    let reuse_cu = self.corr_up.dtype == self.corr_gate.dtype;
                    rt.hy41_linear(g, self.corr_gate.ptr, self.corr_gate.dtype, self.d_joined, self.d_corr_g, 1, h, 2 * h, 1.0, false, false)?;
                    rt.hy41_linear(g, self.corr_up.ptr, self.corr_up.dtype, self.d_joined, self.d_corr_u, 1, h, 2 * h, 1.0, false, reuse_cu)?;
                    rt.hy41_silu_mul_clamp(g, self.d_corr_g, self.d_corr_u, self.d_corr_g, h, 0.0)?;
                }
                let slot_sc = self.corr_slot_scale_host.get(j).copied().unwrap_or(1.0);
                rt.hy41_linear(g, self.corr_down.ptr, self.corr_down.dtype, self.d_corr_g, self.d_corr_delta, 1, self.correction_rank, h, slot_sc, false, false)?;
                rt.hy41_linear(g, self.corr_out.ptr, self.corr_out.dtype, self.d_corr_delta, logits_j, 1, vocab_size, self.correction_rank, 1.0, true, false)?;
                rt.hy41_dfly2_add_argmax_to_i32(
                    g, self.d_logits, std::ptr::null(),
                    self.d_single_id, self.d_draft_ids_out,
                    self.d_draft_probs_out, self.d_draft_conf_out,
                    std::ptr::null(), std::ptr::null(),
                    1, k, j, vocab_size,
                )?;
                if j + 1 < k {
                    rt.hy41_embed_lookup(g, tok_embd_ptr, tok_embd_dt, self.d_single_id, self.d_prev_emb, 1, h)?;
                }
            }
            Ok(())
        };

        if dfly2_graph_enabled() {
            let mut map = self.graph_cache.lock().unwrap();
            match map.get(&gkey) {
                Some(DFly2GraphEntry::Captured(exec)) => {
                    rt.graph_launch(g, *exec)?;
                }
                Some(DFly2GraphEntry::Warmup) => {
                    if rt.graph_begin_capture(g).is_ok() {
                        let body_res = emit_body();
                        match (body_res, rt.graph_end_capture(g)) {
                            (Ok(()), Ok(exec)) => {
                                rt.graph_launch(g, exec)?;
                                map.insert(gkey, DFly2GraphEntry::Captured(exec));
                            }
                            _ => {
                                map.insert(gkey, DFly2GraphEntry::Failed);
                                emit_body()?;
                            }
                        }
                    } else {
                        map.insert(gkey, DFly2GraphEntry::Failed);
                        emit_body()?;
                    }
                }
                Some(DFly2GraphEntry::Failed) => {
                    emit_body()?;
                }
                None => {
                    emit_body()?;
                    map.insert(gkey, DFly2GraphEntry::Warmup);
                }
            }
        } else {
            emit_body()?;
        }
        let mut h_out = [0i32; 8];
        rt.memcpy_d2h(g, h_out.as_mut_ptr() as *mut c_void, self.d_draft_ids_out as *const c_void, k * 4)?;
        Ok(h_out[..k].iter().map(|&v| v as u32).collect())
    }

    /// v17.0 Batched DFly2.1 Drafting for `C1..C4` (`B = 1..4` x `K = 1..5`, `M = B * K <= 16`) with
    /// zero-cost Online Softmax-Top1 confidence + exact 1-pass Gumbel-Max stochastic drafting (`T > 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_batch_ex(
        &self,
        rt: &CudaRuntime,
        anchor_tokens: &[u32],            // [B]
        anchor_positions: &[usize],       // [B]
        d_h_nextn_ptrs: &[*const f32],    // [B] pointers to each user's [H] hidden state on GPU 0
        tok_embd_ptr: *const c_void,
        tok_embd_dt: TensorDType,
        lm_head_ptr: *const c_void,
        lm_head_dt: TensorDType,
        vocab_size: usize,
        target_dsa_kv_ptrs: &[QdSlotPtrs8], // [5] per-layer QdSlotPtrs8 (slots 0..B-1)
        max_ctx: usize,
        n_draft: usize,
        temps: &[f32],
        seeds: &[u64],
        dsa_kv_q8: bool,
    ) -> Result<DFly2BatchDraft> {
        let b = anchor_tokens.len();
        if b == 0 || b > 4 || temps.len() != b || seeds.len() != b {
            return Err(QdError::InvalidArg(format!("DFly2.1 batch size {} out of 1..=4", b)));
        }
        let k = n_draft.clamp(1, self.max_draft_used.min(16 / b));
        let m_tot = b * k;
        for &ap in anchor_positions {
            if ap + k >= max_ctx {
                return Ok(DFly2BatchDraft {
                    tokens: vec![Vec::new(); b],
                    probs: vec![Vec::new(); b],
                    confs: vec![Vec::new(); b],
                });
            }
        }
        let g = self.gpu_slot;
        let h = self.hidden;

        // 1. Build batched token IDs & positions: [b, s] -> [anchor_b, mask, mask, ...]
        let mut h_ids = [self.mask_token_id as i32; 16];
        let mut h_pos = [0i32; 16];
        for bi in 0..b {
            h_ids[bi * k] = anchor_tokens[bi] as i32;
            for j in 0..k {
                h_pos[bi * k + j] = (anchor_positions[bi] + j) as i32;
            }
        }
        rt.memcpy_h2d(g, self.d_tok_ids as *mut c_void, h_ids.as_ptr() as *const c_void, m_tot * 4, false)?;
        rt.memcpy_h2d(g, self.d_pos as *mut c_void, h_pos.as_ptr() as *const c_void, m_tot * 4, false)?;
        let any_stochastic = temps.iter().any(|&t| t > 1e-4);
        if any_stochastic {
            rt.memcpy_h2d(g, self.d_temps as *mut c_void, temps.as_ptr() as *const c_void, b * 4, false)?;
            rt.memcpy_h2d(g, self.d_seeds as *mut c_void, seeds.as_ptr() as *const c_void, b * 8, false)?;
        }
        let temps_ptr = if any_stochastic { self.d_temps as *const f32 } else { std::ptr::null() };
        let seeds_ptr = if any_stochastic { self.d_seeds as *const u64 } else { std::ptr::null() };

        let kv_mode = if dsa_kv_q8 { 4 } else { 0 };
        let swa_mode = (if dfly2_bidir_enabled() { 2 } else { 0 }) | kv_mode;
        let mut h_ptrs_k = [0usize; 4];
        let mut kv_ptrs_k = [0usize; 4];
        for bi in 0..b {
            h_ptrs_k[bi] = d_h_nextn_ptrs[bi] as usize;
            kv_ptrs_k[bi] = target_dsa_kv_ptrs[0].p[bi] as usize;
        }
        let gkey = DFly2GraphKey {
            is_batch: true,
            b,
            k,
            swa_mode,
            h_ptrs: h_ptrs_k,
            kv_ptrs: kv_ptrs_k,
        };

        let emit_body = || -> Result<()> {
            // 2. Embed all B*K tokens in 1 call
            rt.hy41_embed_lookup(g, tok_embd_ptr, tok_embd_dt, self.d_tok_ids, self.d_emb_block, m_tot, h)?;

            // 3. Batched anchor fusion for all B users
            for bi in 0..b {
                let emb_b0 = unsafe { self.d_emb_block.add(bi * k * h) };
                let j_dst = unsafe { self.d_joined.add(bi * 2 * h) };
                rt.hy41_rmsnorm(g, emb_b0, self.fusion_enorm.ptr as *const f32, j_dst, 1, h, self.rms_eps)?;
                rt.hy41_rmsnorm(g, d_h_nextn_ptrs[bi], self.fusion_hnorm.ptr as *const f32, unsafe { j_dst.add(h) }, 1, h, self.rms_eps)?;
            }
            rt.hy41_linear(g, self.fusion_eh.ptr, self.fusion_eh.dtype, self.d_joined, self.d_fused, b, h, 2 * h, 1.0, false, false)?;
            let g1 = self.fusion_gate1.as_ref().map(|w| w.ptr as *const f32).unwrap_or(std::ptr::null());
            let g2 = self.fusion_gate2.as_ref().map(|w| w.ptr as *const f32).unwrap_or(std::ptr::null());
            rt.hy41_dfly2_fuse_anchor_batch(g, self.d_emb_block, self.d_fused, self.fusion_gate.ptr as *const f32, g1, g2, self.d_x, b, k, h)?;

            // 4. 5 Dense MLA layers with Direct-Q8_1 fusion across all M = B*K tokens simultaneously!
            let kq_scale = 1.0f32 / ((self.nope_dim + self.rope_dim) as f32).sqrt();
            for (il, lyr) in self.layers.iter().enumerate() {
                let kv_ptrs = target_dsa_kv_ptrs[il];
                let fuse_qa = m_tot < 24 && lyr.wq_a.dtype == TensorDType::Q8_0Soa;
                if fuse_qa {
                    rt.hy41_rmsnorm_to_q8_1(g, self.d_x, lyr.attn_norm.ptr as *const f32, self.d_cur, m_tot, h, self.rms_eps)?;
                } else {
                    rt.hy41_rmsnorm(g, self.d_x, lyr.attn_norm.ptr as *const f32, self.d_cur, m_tot, h, self.rms_eps)?;
                }
                let reuse_kv = lyr.wkv_a_mqa.dtype == lyr.wq_a.dtype;
                let reuse_gt = lyr.wqkv_gate.dtype == lyr.wq_a.dtype;
                let fuse_qb = m_tot < 24 && lyr.wq_b.dtype == TensorDType::Q8_0Soa;
                let fuse_unv = m_tot < 16 && (lyr.wv_b.dtype == TensorDType::Q8_0 || lyr.wv_b.dtype == TensorDType::Q8_0Soa);
                let fuse_wo = m_tot < 24 && lyr.wo.dtype == TensorDType::Q8_0Soa;
                rt.hy41_linear(g, lyr.wq_a.ptr, lyr.wq_a.dtype, self.d_cur, self.d_qr, m_tot, self.q_lora_rank, h, 1.0, false, fuse_qa)?;
                rt.hy41_linear(g, lyr.wkv_a_mqa.ptr, lyr.wkv_a_mqa.dtype, self.d_cur, self.d_kv_a, m_tot, self.kv_lora_rank + self.rope_dim, h, 1.0, false, reuse_kv)?;
                rt.hy41_linear(g, lyr.wqkv_gate.ptr, lyr.wqkv_gate.dtype, self.d_cur, self.d_attn_gate, m_tot, self.n_head * self.v_dim, h, 1.0, false, reuse_gt)?;
                if fuse_qb {
                    rt.hy41_rmsnorm_to_q8_1(g, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, m_tot, self.q_lora_rank, self.rms_eps)?;
                } else {
                    rt.hy41_rmsnorm(g, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, m_tot, self.q_lora_rank, self.rms_eps)?;
                }
                rt.hy41_linear(g, lyr.wq_b.ptr, lyr.wq_b.dtype, self.d_qr, self.d_q_full, m_tot, self.n_head * (self.nope_dim + self.rope_dim), self.q_lora_rank, 1.0, false, fuse_qb)?;
                rt.hy41_split_q_and_rope(g, self.d_q_full, self.d_q_nope_hm, self.d_q_pe, self.d_pos, m_tot, self.n_head, self.nope_dim, self.rope_dim, self.rope_freq_base)?;
                rt.hy41_mla_absorb_q(g, self.d_q_nope_hm, self.d_q_pe, lyr.wk_b.ptr, lyr.wk_b.dtype, self.d_q_cur, m_tot, self.n_head, self.nope_dim, self.kv_lora_rank, self.rope_dim)?;

                rt.hy41_kv_norm_rope_write_batch_spec_fp16(g, self.d_kv_a, lyr.attn_kv_a_norm.ptr as *const f32, kv_ptrs, self.d_pos, b, k as i32, self.kv_lora_rank, self.rope_dim, self.rms_eps, self.rope_freq_base, kv_mode, 0)?;
                rt.hy41_mla_attn_batch_spec(g, self.d_q_cur, kv_ptrs, lyr.attn_sinks.ptr as *const f32, self.d_pos, if fuse_unv { std::ptr::null_mut() } else { self.d_attn_lat }, b, k as i32, self.n_head, self.kv_lora_rank, self.rope_dim, kq_scale, swa_mode, 0)?;
                rt.hy41_mla_unabsorb_v(g, if fuse_unv { std::ptr::null() } else { self.d_attn_lat }, lyr.wv_b.ptr, lyr.wv_b.dtype, self.d_attn_out, m_tot, self.n_head, self.kv_lora_rank, self.v_dim)?;

                if fuse_wo {
                    rt.hy41_sigmoid_mul_to_q8_1(g, self.d_attn_out, self.d_attn_gate, m_tot * self.n_head * self.v_dim)?;
                } else {
                    rt.hy41_sigmoid_mul(g, self.d_attn_out, self.d_attn_gate, m_tot * self.n_head * self.v_dim)?;
                }
                rt.hy41_linear(g, lyr.wo.ptr, lyr.wo.dtype, self.d_attn_out, self.d_cur, m_tot, h, self.n_head * self.v_dim, 1.0, false, fuse_wo)?;
                rt.hy41_rmsnorm(g, self.d_cur, lyr.attn_post_norm.ptr as *const f32, self.d_cur, m_tot, h, self.rms_eps)?;
                rt.hy41_add_scaled(g, self.d_x, self.d_cur, 1.0, m_tot * h)?;

                let fuse_ffn = m_tot >= 2 && m_tot <= 8 && lyr.ffn_gate.dtype == TensorDType::Q8_0Soa && lyr.ffn_up.dtype == TensorDType::Q8_0Soa;
                if fuse_ffn {
                    rt.hy41_rmsnorm_to_q8_1(g, self.d_x, lyr.ffn_norm.ptr as *const f32, self.d_cur, m_tot, h, self.rms_eps)?;
                    rt.hy41_shexp_mt_gate_up_silu_q8_soa(g, lyr.ffn_gate.ptr, lyr.ffn_up.ptr, self.d_cur, self.d_ffn_g, m_tot, h, self.ffn, true)?;
                } else {
                    rt.hy41_rmsnorm(g, self.d_x, lyr.ffn_norm.ptr as *const f32, self.d_cur, m_tot, h, self.rms_eps)?;
                    let reuse_u = lyr.ffn_up.dtype == lyr.ffn_gate.dtype;
                    rt.hy41_linear(g, lyr.ffn_gate.ptr, lyr.ffn_gate.dtype, self.d_cur, self.d_ffn_g, m_tot, self.ffn, h, 1.0, false, false)?;
                    rt.hy41_linear(g, lyr.ffn_up.ptr, lyr.ffn_up.dtype, self.d_cur, self.d_ffn_u, m_tot, self.ffn, h, 1.0, false, reuse_u)?;
                    rt.hy41_silu_mul_clamp(g, self.d_ffn_g, self.d_ffn_u, self.d_ffn_g, m_tot * self.ffn, 0.0)?;
                }
                rt.hy41_linear(g, lyr.ffn_down.ptr, lyr.ffn_down.dtype, self.d_ffn_g, self.d_x, m_tot, h, self.ffn, 1.0, true, false)?;
            }

            // 5. Final output norm -> Direct-Q8_1 + ONE batched LM head across all B*K slots!
            let fuse_lm = m_tot < 24 && (lm_head_dt == TensorDType::Q8_0Soa || lm_head_dt == TensorDType::Q4_0Soa);
            if fuse_lm {
                rt.hy41_rmsnorm_to_q8_1(g, self.d_x, self.output_norm.ptr as *const f32, self.d_x, m_tot, h, self.rms_eps)?;
            } else {
                rt.hy41_rmsnorm(g, self.d_x, self.output_norm.ptr as *const f32, self.d_x, m_tot, h, self.rms_eps)?;
            }
            rt.hy41_linear(g, lm_head_ptr, lm_head_dt, self.d_x, self.d_logits, m_tot, vocab_size, h, 1.0, false, fuse_lm)?;

            // Initialize prev_emb[bi] = emb_block[bi * k]
            for bi in 0..b {
                rt.memcpy_d2d(
                    g,
                    unsafe { self.d_prev_emb.add(bi * h) } as *mut c_void,
                    unsafe { self.d_emb_block.add(bi * k * h) } as *const c_void,
                    h * 4,
                )?;
            }

            // 6. ZERO-CPU-SYNC K batched logit-correction steps
            for j in 0..k {
                for bi in 0..b {
                    let h_bj = unsafe { self.d_x.add((bi * k + j) * h) };
                    let j_dst = unsafe { self.d_joined.add(bi * 2 * h) };
                    rt.hy41_rmsnorm(g, h_bj, self.corr_hnorm.ptr as *const f32, j_dst, 1, h, self.rms_eps)?;
                    rt.hy41_rmsnorm(g, unsafe { self.d_prev_emb.add(bi * h) }, self.corr_enorm.ptr as *const f32, unsafe { j_dst.add(h) }, 1, h, self.rms_eps)?;
                }
                if b == 1 && self.corr_gate.dtype == TensorDType::Q8_0Soa && self.corr_up.dtype == TensorDType::Q8_0Soa {
                    rt.shexp_m1_gate_up_silu_q8_soa(g, self.corr_gate.ptr, self.corr_up.ptr, self.d_joined, self.d_corr_g, 2 * h, h)?;
                } else if b >= 2 && b <= 8 && self.corr_gate.dtype == TensorDType::Q8_0Soa && self.corr_up.dtype == TensorDType::Q8_0Soa {
                    rt.hy41_shexp_mt_gate_up_silu_q8_soa(g, self.corr_gate.ptr, self.corr_up.ptr, self.d_joined, self.d_corr_g, b, 2 * h, h, false)?;
                } else {
                    let reuse_cu = self.corr_up.dtype == self.corr_gate.dtype;
                    rt.hy41_linear(g, self.corr_gate.ptr, self.corr_gate.dtype, self.d_joined, self.d_corr_g, b, h, 2 * h, 1.0, false, false)?;
                    rt.hy41_linear(g, self.corr_up.ptr, self.corr_up.dtype, self.d_joined, self.d_corr_u, b, h, 2 * h, 1.0, false, reuse_cu)?;
                    rt.hy41_silu_mul_clamp(g, self.d_corr_g, self.d_corr_u, self.d_corr_g, b * h, 0.0)?;
                }
                let slot_sc = self.corr_slot_scale_host.get(j).copied().unwrap_or(1.0);
                rt.hy41_linear(g, self.corr_down.ptr, self.corr_down.dtype, self.d_corr_g, self.d_corr_delta, b, self.correction_rank, h, slot_sc, false, false)?;

                if b == 1 {
                    let logits_0j = unsafe { self.d_logits.add(j * vocab_size) };
                    rt.hy41_linear(g, self.corr_out.ptr, self.corr_out.dtype, self.d_corr_delta, logits_0j, 1, vocab_size, self.correction_rank, 1.0, true, false)?;
                    rt.hy41_dfly2_add_argmax_to_i32(
                        g, self.d_logits, std::ptr::null(),
                        self.d_single_id, self.d_draft_ids_out,
                        self.d_draft_probs_out, self.d_draft_conf_out,
                        temps_ptr, seeds_ptr, 1, k, j, vocab_size,
                    )?;
                } else {
                    rt.hy41_linear(g, self.corr_out.ptr, self.corr_out.dtype, self.d_corr_delta, self.d_corr_logits, b, vocab_size, self.correction_rank, 1.0, false, false)?;
                    rt.hy41_dfly2_add_argmax_to_i32(
                        g, self.d_logits, self.d_corr_logits,
                        self.d_single_id, self.d_draft_ids_out,
                        self.d_draft_probs_out, self.d_draft_conf_out,
                        temps_ptr, seeds_ptr, b, k, j, vocab_size,
                    )?;
                }
                if j + 1 < k {
                    rt.hy41_embed_lookup(g, tok_embd_ptr, tok_embd_dt, self.d_single_id, self.d_prev_emb, b, h)?;
                }
            }
            Ok(())
        };

        if dfly2_graph_enabled() && !any_stochastic {
            let mut map = self.graph_cache.lock().unwrap();
            match map.get(&gkey) {
                Some(DFly2GraphEntry::Captured(exec)) => {
                    rt.graph_launch(g, *exec)?;
                }
                Some(DFly2GraphEntry::Warmup) => {
                    if rt.graph_begin_capture(g).is_ok() {
                        let body_res = emit_body();
                        match (body_res, rt.graph_end_capture(g)) {
                            (Ok(()), Ok(exec)) => {
                                rt.graph_launch(g, exec)?;
                                map.insert(gkey, DFly2GraphEntry::Captured(exec));
                            }
                            _ => {
                                map.insert(gkey, DFly2GraphEntry::Failed);
                                emit_body()?;
                            }
                        }
                    } else {
                        map.insert(gkey, DFly2GraphEntry::Failed);
                        emit_body()?;
                    }
                }
                Some(DFly2GraphEntry::Failed) => {
                    emit_body()?;
                }
                None => {
                    emit_body()?;
                    map.insert(gkey, DFly2GraphEntry::Warmup);
                }
            }
        } else {
            emit_body()?;
        }
        // Single tiny D2H transfer (<= 64 bytes each) for drafted token IDs, exact q_T probs, and p_top1 confs!
        let mut h_out = [0i32; 16];
        let mut h_probs = [1.0f32; 16];
        let mut h_confs = [1.0f32; 16];
        rt.memcpy_d2h(g, h_out.as_mut_ptr() as *mut c_void, self.d_draft_ids_out as *const c_void, m_tot * 4)?;
        rt.memcpy_d2h(g, h_probs.as_mut_ptr() as *mut c_void, self.d_draft_probs_out as *const c_void, m_tot * 4)?;
        rt.memcpy_d2h(g, h_confs.as_mut_ptr() as *mut c_void, self.d_draft_conf_out as *const c_void, m_tot * 4)?;
        let mut tokens = Vec::with_capacity(b);
        let mut probs = Vec::with_capacity(b);
        let mut confs = Vec::with_capacity(b);
        for bi in 0..b {
            tokens.push(h_out[bi * k..(bi + 1) * k].iter().map(|&v| v as u32).collect());
            probs.push(h_probs[bi * k..(bi + 1) * k].to_vec());
            confs.push(h_confs[bi * k..(bi + 1) * k].to_vec());
        }
        Ok(DFly2BatchDraft { tokens, probs, confs })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_batch(
        &self,
        rt: &CudaRuntime,
        anchor_tokens: &[u32],
        anchor_positions: &[usize],
        d_h_nextn_ptrs: &[*const f32],
        tok_embd_ptr: *const c_void,
        tok_embd_dt: TensorDType,
        lm_head_ptr: *const c_void,
        lm_head_dt: TensorDType,
        vocab_size: usize,
        target_dsa_kv_ptrs: &[QdSlotPtrs8],
        max_ctx: usize,
        n_draft: usize,
        dsa_kv_q8: bool,
    ) -> Result<Vec<Vec<u32>>> {
        let temps = vec![0.0f32; anchor_tokens.len()];
        let seeds = vec![0u64; anchor_tokens.len()];
        Ok(self
            .draft_block_batch_ex(
                rt, anchor_tokens, anchor_positions, d_h_nextn_ptrs,
                tok_embd_ptr, tok_embd_dt, lm_head_ptr, lm_head_dt,
                vocab_size, target_dsa_kv_ptrs, max_ctx, n_draft, &temps, &seeds, dsa_kv_q8,
            )?
            .tokens)
    }
}
