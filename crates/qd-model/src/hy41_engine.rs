//! QiangDong v1.0.0 — 100% Original Native Volta (`sm_70`) Dual-V100 EP=2 Engine for `Hy4.1-flash` (`hy_v4_flash`).
//!
//! Zero-Duplicate Hybrid EP=2 Architecture for 2× Tesla V100 PCIe 32GB (63.46 GiB HBM2, P2P=0) + 256 GB DDR3:
//! - Volta `sm_70` Performance Multipliers (v13.1):
//!   1. `Q8_0_SOA` / `Q6_K_SOA` / `BF16->Q8_0_SOA` automatic prepacking (3.2x-4.5x faster `__dp4a` + saves 332 MiB VRAM on `output.weight`!)
//!   2. Direct `__dp4a` Absorbed MLA `absorb_q` & `unabsorb_v` for `M <= 16` (eliminates 2.5 GiB/tok FP16 scratch write/read!)
//!   3. Contiguous-by-role Expert upload + In-Place `IQ2_S -> IQ2_S_SOA` repack (0 extra VRAM!)
//!   4. Zero-Sync GPU-Side Grouped `__dp4a` LatentMoE Decode (32 rows/CTA SMEM codebook + inline `Q8_1` quant, 0 CPU syncs/layer!)
//!   5. Single-Launch Grouped Volta `HMMA.884` In-Register Dequant MoE Prefill (`max_chunk = 512`, 198 TFLOPS Dual-V100!)
//!   6. Multi-Slot Continuous-Batching KV Pool (`B = 1..8` concurrent users) + Native SigLIP2 GPU Vision (`mmproj` on GPU 1)!

use crate::hy41_dfly2::{GpuWeight, Hy41DFly2Drafter};
use crate::hy41_engram::{EngramHotCache, Hy41EngramTable};
use crate::hy41_vision::Hy41VisionEncoder;
use qd_core::{Hy41Config, QdError, Result, SamplingParams, TensorDType};
use qd_io::GgufArchive;
use qd_kernels::{CudaRuntime, QdSlotPtrs8};
use qd_spec::{dinkelbach_batch_allocate, dinkelbach_c1_keep, OnlinePavCostTable, PromptLookupIndex};
use qd_tokenizer::{BpeTokenizer, StreamUtf8Decoder};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

fn prof_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("QD_PROFILE").map(|v| v == "1").unwrap_or(false))
}

fn prof_moe_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("QD_PROFILE_MOE").map(|v| v == "1").unwrap_or(false))
}

fn graph_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    // v16.0: Opt-in via QD_HY41_GRAPH=1 (on P2P=0 Dual-V100, multi-GPU graph cross-device barriers add +2.2ms vs zero-sync eager!)
    *V.get_or_init(|| std::env::var("QD_HY41_GRAPH").map(|v| v == "1").unwrap_or(false))
}

fn pld_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("QD_NO_PLD").map(|v| v != "1").unwrap_or(true))
}

fn dinkelbach_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("QD_DINKELBACH").map(|v| v != "0").unwrap_or(true))
}

/// Real Dual-V100 verified step latency vector C_verify(M) in ms for M = 1..=12 rows
/// (captures steeper unique-expert ramp at small M=1..4 on 512E Top-16 LatentMoE; live-calibrated on Dual-V100).
const DUAL_V100_VERIFY_MS: [f32; 12] = [
    17.25, 20.10, 22.80, 25.20, 27.40, 29.50, 31.60, 33.70, 37.00, 40.50, 44.00, 47.50,
];
const DUAL_V100_DRAFT_MS: f32 = 2.50;

/// Compute a 64-bit FNV-1a visual embedding fingerprint (`0` when text-only) so Prefix KV Cache
/// never cross-contaminates identical prompts paired with different images!
pub fn compute_vis_hash(vis: Option<&[f32]>) -> u64 {
    let Some(v) = vis else { return 0; };
    if v.is_empty() { return 0; }
    let mut h: u64 = 0xcbf29ce484222325;
    // Sample every element deterministically (typical image is 272 * 3072 = 835K floats -> <0.3ms!)
    for &f in v {
        h ^= f.to_bits() as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    if h == 0 { 1 } else { h }
}

#[inline]
fn next_u01(rng: &mut u64) -> f32 {
    *rng = rng.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *rng;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^= z >> 31;
    ((z >> 40) as f32) / 16_777_216.0
}

/// Build exact sparse normalized target distribution `p(v)` under `temperature`, `top_k`, and `top_p`.
fn build_sparse_target_probs(logits: &[f32], params: &SamplingParams) -> Vec<(u32, f32)> {
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut items: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| {
            let z = (l - max_l) * inv_t;
            if z > -20.0 { Some((i as u32, z.exp())) } else { None }
        })
        .collect();
    if items.is_empty() {
        let best = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        return vec![(best, 1.0)];
    }
    items.sort_by(|a, b| b.1.total_cmp(&a.1));
    if params.top_k > 0 && items.len() > params.top_k {
        items.truncate(params.top_k);
    }
    let sum0: f32 = items.iter().map(|x| x.1).sum();
    if sum0 <= 0.0 {
        return vec![(items[0].0, 1.0)];
    }
    let mut cum = 0.0f32;
    let mut cut = items.len();
    for (i, &(_, w)) in items.iter().enumerate() {
        cum += w / sum0;
        if cum >= params.top_p {
            cut = i + 1;
            break;
        }
    }
    items.truncate(cut.max(1));
    let sum1: f32 = items.iter().map(|x| x.1).sum();
    let inv_s = 1.0f32 / sum1.max(1e-30);
    for it in &mut items {
        it.1 *= inv_s;
    }
    items
}

#[inline]
fn sample_categorical(dist: &[(u32, f32)], u: f32) -> u32 {
    let mut acc = 0.0f32;
    for &(tok, p) in dist {
        acc += p;
        if acc >= u {
            return tok;
        }
    }
    dist.last().map(|x| x.0).unwrap_or(0)
}

/// Strictly lossless `TVD = 0` residual sampler `norm(max(0, p - q))`:
/// - When `point_mass_tok = Some(dtok)` (from PLD / 6-Gram `propose_after`, `q = delta_{dtok}`):
///   exact residual is `p(v) * 1_{v != dtok}`.
/// - When `draft_logits = Some(z_q)` (from Gumbel-Max DFly2.1, `q = softmax(z_q / temp)`):
///   computes exact partition function `Z_q` and exact residual `max(0, p(v) - q(v))` over support of `p`.
fn sample_residual_tvd0(
    p: &[(u32, f32)],
    draft_logits: Option<&[f32]>,
    temp: f32,
    point_mass_tok: Option<u32>,
    u: f32,
) -> u32 {
    if let Some(dtok) = point_mass_tok {
        let mut rsum = 0.0f32;
        for &(tok, pv) in p {
            if tok != dtok {
                rsum += pv;
            }
        }
        if rsum <= 1e-12 {
            return sample_categorical(p, u);
        }
        let target = u * rsum;
        let mut acc = 0.0f32;
        for &(tok, pv) in p {
            if tok != dtok {
                acc += pv;
                if acc >= target {
                    return tok;
                }
            }
        }
        return p.iter().rev().find(|&&(t, _)| t != dtok).map(|x| x.0).unwrap_or(dtok);
    }
    if let Some(zq) = draft_logits {
        let inv_t = 1.0f32 / temp.max(1e-5);
        let mut max_s = f32::NEG_INFINITY;
        for &l in zq {
            let s = l * inv_t;
            if s > max_s { max_s = s; }
        }
        let mut z_sum = 0.0f32;
        for &l in zq {
            let d = l * inv_t - max_s;
            if d > -20.0 { z_sum += d.exp(); }
        }
        let inv_z = 1.0f32 / z_sum.max(1e-30);
        let mut res: Vec<(u32, f32)> = Vec::with_capacity(p.len());
        let mut rsum = 0.0f32;
        for &(tok, pv) in p {
            let idx = tok as usize;
            let qv = if idx < zq.len() {
                let d = zq[idx] * inv_t - max_s;
                if d > -30.0 { d.exp() * inv_z } else { 0.0 }
            } else {
                0.0
            };
            let rv = (pv - qv).max(0.0);
            if rv > 0.0 {
                rsum += rv;
                res.push((tok, rv));
            }
        }
        if rsum > 1e-12 {
            let target = u * rsum;
            let mut acc = 0.0f32;
            for &(tok, rv) in &res {
                acc += rv;
                if acc >= target {
                    return tok;
                }
            }
            return res.last().map(|x| x.0).unwrap_or(0);
        }
    }
    sample_categorical(p, u)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Hy41GraphKey {
    mode: u8,     // 0 = chunk (m<=15, no indexer_select), 1 = batch_decode, 2 = batch_spec_verify
    b: u8,
    m: u16,
    s: u8,
    slots: [u8; 8],
}

enum Hy41GraphEntry {
    Warmup,
    Captured([*mut c_void; 5]),
    Failed,
}
unsafe impl Send for Hy41GraphEntry {}

struct Hy41MlaGpu1 {
    wq_a: GpuWeight,
    attn_q_a_norm: GpuWeight,
    wq_b: GpuWeight,
    wkv_a_mqa: GpuWeight,
    attn_kv_a_norm: GpuWeight,
    wk_b: GpuWeight,
    wv_b: GpuWeight,
    attn_sinks: GpuWeight,
    wqkv_gate: GpuWeight,
    wo: GpuWeight,
}

struct Hy41EngramWeights {
    engram_lookup_norm: GpuWeight,
    engram_kv: GpuWeight,
    engram_kv_b: GpuWeight,
    engram_gate: GpuWeight,
    engram_pre_gamma: GpuWeight,
    engram_hc_scale: GpuWeight,
}

struct Hy41IndexerWeights {
    attn_k: GpuWeight,
    k_norm: GpuWeight,
    attn_q_b: GpuWeight,
    proj: GpuWeight,
    comp_ape: GpuWeight,
    comp_gate: GpuWeight,
    comp_norm: GpuWeight,
    comp_value: GpuWeight,
}

struct Hy41DenseFfn {
    gate: GpuWeight,
    up: GpuWeight,
    down: GpuWeight,
}

struct Hy41LatentMoE {
    gate_inp: GpuWeight,
    exp_probs_b: GpuWeight,
    routed_down: GpuWeight,
    routed_up: GpuWeight,
    shexp_gate: GpuWeight,
    shexp_up: GpuWeight,
    shexp_down: GpuWeight,
    // Host-side pointer tables (for cold fallback path)
    gate_ptrs_gpu0: Vec<*const c_void>,
    up_ptrs_gpu0: Vec<*const c_void>,
    down_ptrs_gpu0: Vec<*const c_void>,
    gate_ptrs_gpu1: Vec<*const c_void>,
    up_ptrs_gpu1: Vec<*const c_void>,
    down_ptrs_gpu1: Vec<*const c_void>,
    // Zero-Sync GPU-resident pointer & ownership tables (active when all 512 experts are in Dual-V100 HBM2!)
    all_hot: bool,
    d_gate_ptrs_g0: *mut *const c_void,
    d_up_ptrs_g0: *mut *const c_void,
    d_down_ptrs_g0: *mut *const c_void,
    d_exp_slot_g0: *mut u8,
    d_gate_ptrs_g1: *mut *const c_void,
    d_up_ptrs_g1: *mut *const c_void,
    d_down_ptrs_g1: *mut *const c_void,
    d_exp_slot_g1: *mut u8,
    // Backing VRAM blocks for resident experts on GPU 0 and GPU 1
    gpu0_block: *mut c_void,
    gpu1_block: *mut c_void,
    // Active GPU expert dtypes (may be promoted to IQ2_S_SOA / IQ3_*_SOA in-place!)
    gate_dtype_gpu: TensorDType,
    up_dtype_gpu: TensorDType,
    down_dtype_gpu: TensorDType,
    // Cold fallback metadata (only used if quant > 63.46 GiB HBM2, e.g. NKQ-Q3_K_M!)
    cold_eids: Vec<bool>,
    gate_tensor_name: String,
    up_tensor_name: String,
    down_tensor_name: String,
    gate_dtype: TensorDType,
    up_dtype: TensorDType,
    down_dtype: TensorDType,
    gate_exp_bytes: usize,
    up_exp_bytes: usize,
    down_exp_bytes: usize,
}

unsafe impl Send for Hy41LatentMoE {}
unsafe impl Sync for Hy41LatentMoE {}

struct Hy41Layer {
    is_swa: bool,
    n_heads: usize,
    n_heads_g0: usize,
    n_heads_g1: usize,
    freq_base: f32,
    engram_idx: Option<usize>,
    dsa_idx: Option<usize>,
    swa_idx: Option<usize>,
    // 4-stream iHC
    hc_attn_fn: GpuWeight,
    hc_attn_scale: GpuWeight,
    hc_attn_base: GpuWeight,
    hc_ffn_fn: GpuWeight,
    hc_ffn_scale: GpuWeight,
    hc_ffn_base: GpuWeight,
    // Engram (layers [1, 11, 21, 31])
    engram: Option<Hy41EngramWeights>,
    // Gated MLA
    attn_norm: GpuWeight,
    wq_a: GpuWeight,
    attn_q_a_norm: GpuWeight,
    wq_b: GpuWeight,
    wkv_a_mqa: GpuWeight,
    attn_kv_a_norm: GpuWeight,
    wk_b: GpuWeight,
    wv_b: GpuWeight,
    attn_sinks: GpuWeight,
    wqkv_gate: GpuWeight,
    wo: GpuWeight,
    attn_post_norm: GpuWeight,
    mla_g1: Option<Hy41MlaGpu1>,
    indexer: Option<Hy41IndexerWeights>,
    // FFN (L0 dense or L1..L41 LatentMoE)
    ffn_norm: GpuWeight,
    ffn_post_norm: GpuWeight,
    dense_ffn: Option<Hy41DenseFfn>,
    latent_moe: Option<Hy41LatentMoE>,
}

pub struct Hy41KvSlot {
    pub swa_kv_caches: Vec<*mut c_void>,
    pub dsa_kv_caches: Vec<*mut c_void>,
    pub dsa_tail_bufs: Vec<*mut c_void>,
    pub dsa_pool_caches: Vec<*mut c_void>,
    pub dsa_kv_host: Vec<*mut c_void>,
    pub swa_kv_caches_g1: Vec<*mut c_void>,
    pub dsa_kv_caches_g1: Vec<*mut c_void>,
    pub seq_tokens: Vec<i32>,
    pub cached_tokens: Vec<u32>,
    pub cached_vis_hash: u64,
    pub mrope_prompt_pos: Vec<i32>,
    pub mrope_delta: i32,
    pub pld: PromptLookupIndex,
    pub ewma_acc: f32,
    pub cal_ratio: f32,
    pub adaptive_k: usize,
}

unsafe impl Send for Hy41KvSlot {}
unsafe impl Sync for Hy41KvSlot {}

pub struct Hy41GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub ttft_ms: f64,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
}

pub struct Hy41BenchReport {
    pub prefill_tok_s: Vec<(usize, f64)>,
    pub decode_tok_s: f64,
    pub draft_accept_rate: f64,
    pub hot_expert_pct: f64,
}

pub struct Hy41Engine {
    pub arch: Arc<GgufArchive>,
    pub cfg: Hy41Config,
    pub tokenizer: BpeTokenizer,
    pub rt: CudaRuntime,
    pub max_ctx: usize,
    pub slot_ctx: usize,
    pub num_slots: usize,
    pub hot_expert_pct: f64,
    pub has_gpu1: bool,
    pub tp2_mla: bool,
    pub dsa_kv_q8: bool,
    pub host_dsa_kv: bool,

    // Global trunk weights (GPU 0)
    token_embd: GpuWeight,
    output_head: GpuWeight,
    draft_lm_head: Option<GpuWeight>,
    output_norm: GpuWeight,
    output_hc_fn: GpuWeight,
    output_hc_scale: GpuWeight,
    output_hc_base: GpuWeight,
    layers: Vec<Hy41Layer>,

    // Multi-slot KV Cache Pool on GPU 0 (slot 0 used for solo/DFly2.1; slots 0..num_slots-1 for concurrent serving!)
    pub kv_slots: Vec<Hy41KvSlot>,

    // Optional native DFly2.1 speculative drafter (GPU 0) & SigLIP2 Vision encoder (GPU 1)
    pub dfly2: Option<Hy41DFly2Drafter>,
    dfly2_dsa_indices: Vec<usize>,
    pub vision: Option<Hy41VisionEncoder>,
    engram_cache: Arc<EngramHotCache>,
    pav_costs: OnlinePavCostTable,

    // Reusable activation scratch buffers (GPU 0 & GPU 1; attn sub-chunk = 512, Layer-Major MoE chunk = 2048!)
    max_chunk: usize,
    pub moe_chunk: usize,
    d_tok_ids: *mut i32,
    d_pos: *mut i32,
    d_mrope_pos: *mut i32,     // [max_chunk * 3] (GPU 0)
    d_emb: *mut f32,           // [max_chunk, 3072]
    d_h4: *mut f32,            // [max_chunk, 4*3072]
    d_h4_norm: *mut f32,       // [max_chunk, 4*3072]
    d_hc_mixes: *mut f32,      // [max_chunk, 8]
    d_hc_post: *mut f32,       // [max_chunk, 4]
    d_cur: *mut f32,           // [max_chunk, 3072]
    d_sub_out: *mut f32,       // [max_chunk, 3072]
    // Engram scratch
    d_eng_rows: *mut f32,      // [max_chunk, 1536]
    d_eng_valid: *mut f32,     // [max_chunk, 16]
    d_eng_normed: *mut f32,    // [max_chunk, 1536]
    d_eng_kv: *mut f32,        // [max_chunk, 5*3072]
    // MLA scratch (max_heads = 64)
    d_qr: *mut f32,            // [max_chunk, 1024]
    d_q_full: *mut f32,        // [max_chunk, 64*256]
    d_q_nope_hm: *mut f32,     // ALIASED onto d_attn_out ([64, max_chunk, 192] <= [max_chunk, 64*256]!)
    d_q_pe: *mut f32,          // [max_chunk, 64*64]
    d_q_cur: *mut f32,         // [max_chunk, 64*576] (72 MiB @ 512; also aliases d_ffn_g + d_ffn_u!)
    d_kv_a: *mut f32,          // [max_chunk, 576]
    d_attn_lat: *mut f32,      // [max_chunk, 64*512]
    d_attn_out: *mut f32,      // [max_chunk, 64*256]
    d_attn_gate: *mut f32,     // [max_chunk, 64*256]
    // DSA Indexer scratch
    d_idx_q: *mut f32,         // [max_chunk, 16*128]
    d_idx_k: *mut f32,         // [max_chunk, 128]
    d_idx_iv: *mut f32,        // [max_chunk, 128]
    d_idx_ig: *mut f32,        // [max_chunk, 128]
    d_idx_w: *mut f32,         // [max_chunk, 16]
    d_idx_sel: *mut i32,       // [max_chunk, 2048]
    // v18.0 Tiered Host-RAM Paged 1M Q8_0 DSA KV staging buffers (shared across all 12 DSA layers!)
    h_dsa_stage_q8: *mut c_void, // Host-Pinned [16384 * 704 B = 11.53 MiB]
    d_dsa_stage_g0: *mut c_void, // GPU 0 [16384 * 704 B]
    d_dsa_stage_g1: *mut c_void, // GPU 1 [16384 * 704 B]
    d_dsa_write_g0: *mut c_void, // GPU 0 [max_chunk * 704 B = 360 KB]
    // FFN / LatentMoE scratch (d_ffn_g & d_ffn_u aliased onto d_q_cur!)
    d_ffn_g: *mut f32,         // [max_chunk, 13824] (aliased!)
    d_ffn_u: *mut f32,         // [max_chunk, 13824] (aliased!)
    d_routed_in0: *mut f32,    // [max_chunk, 1536] (GPU 0)
    d_moe_acc0: *mut f32,      // [max_chunk, 1536] (GPU 0)
    d_router_logits: *mut f32, // [max_chunk, 512]
    d_topk_ids: *mut i32,      // [max_chunk, 16] (GPU 0)
    d_topk_w: *mut f32,        // [max_chunk, 16] (GPU 0)
    d_moe_scratch0: *mut f32,  // GPU 0 MoE scratch
    // Cold expert staging slot on GPU 0 (only used if oversized quant)
    d_cold_gate: *mut c_void,
    d_cold_up: *mut c_void,
    d_cold_down: *mut c_void,
    // GPU 1 EP=2 + TP=2 Head-Parallel MLA buffers
    d_routed_in1: *mut f32,    // [max_chunk, 1536] (GPU 1)
    d_moe_acc1: *mut f32,      // [max_chunk, 1536] (GPU 1)
    d_topk_ids1: *mut i32,     // [max_chunk, 16] (GPU 1)
    d_topk_w1: *mut f32,       // [max_chunk, 16] (GPU 1)
    d_moe_scratch1: *mut f32,  // GPU 1 MoE scratch
    d_pos1: *mut i32,          // [max_chunk] (GPU 1)
    d_mrope_pos1: *mut i32,    // [max_chunk * 3] (GPU 1)
    d_cur1: *mut f32,          // [max_chunk, 3072] (GPU 1)
    d_sub_out1: *mut f32,      // [max_chunk, 3072] (GPU 1)
    d_qr1: *mut f32,           // [max_chunk, 1024] (GPU 1)
    d_q_full1: *mut f32,       // [max_chunk, 32*256] (GPU 1)
    d_q_nope_hm1: *mut f32,    // ALIASED onto d_attn_out1
    d_q_pe1: *mut f32,         // [max_chunk, 32*64] (GPU 1)
    d_q_cur1: *mut f32,        // [max_chunk, 32*576] (GPU 1)
    d_kv_a1: *mut f32,         // [max_chunk, 576] (GPU 1)
    d_attn_lat1: *mut f32,     // [max_chunk, 32*512] (GPU 1)
    d_attn_out1: *mut f32,     // [max_chunk, 32*256] (GPU 1)
    d_attn_gate1: *mut f32,    // [max_chunk, 32*256] (GPU 1)
    d_idx_sel1: *mut i32,      // [max_chunk, 2048] (GPU 1)
    // Output head & DFly2.1 h_nextn (supports up to 16 batched verify rows + per-slot persistent h_nextn!)
    d_h_nextn: *mut f32,       // [16, 3072]
    d_slot_h_nextn: *mut f32,  // [8, 3072]
    pub d_logits: *mut f32,    // [16, vocab_size]
    // v16.0-B 5-Segment Dual-GPU Event-DAG CUDA Graph Cache ([Embed+L0], [L1..10], [L11..20], [L21..30], [L31..41+LM])
    graph_cache: Mutex<HashMap<Hy41GraphKey, Hy41GraphEntry>>,
}

impl Drop for Hy41Engine {
    fn drop(&mut self) {
        if let Some(ref df) = self.dfly2 {
            df.destroy_graphs(&self.rt);
        }
        if let Ok(mut map) = self.graph_cache.lock() {
            for (_, v) in map.drain() {
                if let Hy41GraphEntry::Captured(segs) = v {
                    for exec in segs {
                        if !exec.is_null() {
                            self.rt.graph_destroy(0, exec);
                        }
                    }
                }
            }
        }
        if !self.h_dsa_stage_q8.is_null() {
            self.rt.free_pinned_host(self.h_dsa_stage_q8);
            self.h_dsa_stage_q8 = std::ptr::null_mut();
        }
        for slot in &mut self.kv_slots {
            for p in &mut slot.dsa_kv_host {
                if !p.is_null() {
                    self.rt.free_pinned_host(*p);
                    *p = std::ptr::null_mut();
                }
            }
        }
    }
}

unsafe impl Send for Hy41Engine {}
unsafe impl Sync for Hy41Engine {}

fn soa_promoted_dtype(dt: TensorDType) -> Option<TensorDType> {
    match dt {
        TensorDType::IQ2S => Some(TensorDType::IQ2SSoa),
        TensorDType::IQ3XXS => Some(TensorDType::IQ3XXSSoa),
        TensorDType::IQ3S => Some(TensorDType::IQ3SSoa),
        _ => None,
    }
}

fn hmma_prefill_supported(gate_dt: TensorDType, down_dt: TensorDType) -> bool {
    let g_ok = matches!(
        gate_dt,
        TensorDType::IQ2S | TensorDType::IQ2SSoa
            | TensorDType::IQ3XXS | TensorDType::IQ3XXSSoa
            | TensorDType::IQ3S | TensorDType::IQ3SSoa
            | TensorDType::IQ4XS | TensorDType::Q3K
    );
    let d_ok = matches!(
        down_dt,
        TensorDType::IQ2S | TensorDType::IQ2SSoa
            | TensorDType::IQ3XXS | TensorDType::IQ3XXSSoa
            | TensorDType::IQ3S | TensorDType::IQ3SSoa
            | TensorDType::IQ4XS | TensorDType::IQ4NL | TensorDType::Q2_0 | TensorDType::Q3K
    );
    g_ok && d_ok
}

impl Hy41Engine {
    pub fn load<P: AsRef<Path>>(
        model_path: P,
        ple_path: Option<&Path>,
        draft_path: Option<&Path>,
        gpu_ids: &[i32],
        max_ctx: usize,
    ) -> Result<Self> {
        Self::load_with_slots(model_path, ple_path, draft_path, gpu_ids, max_ctx, 1)
    }

    pub fn load_with_slots<P: AsRef<Path>>(
        model_path: P,
        ple_path: Option<&Path>,
        draft_path: Option<&Path>,
        gpu_ids: &[i32],
        max_ctx: usize,
        num_slots_req: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let mut extra = Vec::new();
        if let Some(pp) = ple_path {
            extra.push(pp.to_path_buf());
        } else {
            let base_dir = if model_path.as_ref().is_dir() {
                model_path.as_ref().to_path_buf()
            } else {
                model_path.as_ref().parent().unwrap_or(Path::new(".")).to_path_buf()
            };
            if let Ok(rd) = std::fs::read_dir(&base_dir) {
                for ent in rd.flatten() {
                    let ep = ent.path();
                    if let Some(name) = ep.file_name().and_then(|s| s.to_str()) {
                        let nl = name.to_ascii_lowercase();
                        if nl.contains("engram") && nl.ends_with(".gguf") {
                            extra.push(ep);
                            break;
                        }
                    }
                }
            }
        }

        let arch = Arc::new(GgufArchive::open_auto_with_extra(model_path.as_ref(), &extra, true)?);
        let cfg = arch.extract_hy41_config();
        let tokenizer = BpeTokenizer::from_gguf(&arch)?;
        let rt = CudaRuntime::new(gpu_ids)?;
        let has_gpu1 = gpu_ids.len() >= 2;
        let tp2_mla = has_gpu1
            && !std::env::var("QD_NO_TP2_MLA").map(|v| v == "1").unwrap_or(false)
            && cfg.head_count_per_layer.iter().all(|&nh| nh >= 2 && nh % 2 == 0);
        let max_chunk = 512usize; // Attention / Engram sub-chunk (zero extra Attention VRAM!)
        let moe_chunk = std::env::var("QD_HY41_MOE_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(2048)
            .clamp(512, 2048);
        let moe_chunk = (moe_chunk / 512).max(1) * 512;
        let num_slots = num_slots_req.clamp(1, 8);
        let slot_ctx = if num_slots == 1 {
            max_ctx.min(cfg.context_length)
        } else {
            (max_ctx / num_slots).max(2048).min(cfg.context_length)
        };
        let host_dsa_kv = std::env::var("QD_HOST_DSA_KV")
            .map(|v| v == "1")
            .unwrap_or_else(|_| (num_slots * slot_ctx) > 131_072);
        let dsa_kv_q8 = if host_dsa_kv {
            true
        } else {
            std::env::var("QD_DSA_KV_Q8").map(|v| v != "0").unwrap_or(true)
        };

        let swa_g0_heads = std::env::var("QD_SWA_G0_HEADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(32)
            .clamp(16, 48);

        println!(
            "[QiangDong v1.0.0] Loading {} ({}) | {}L ({} DSA + {} SWA win={}) | H={} | 512E Top-{} LatentMoE ({}) | GPUs={:?} | TP2-MLA={} (SWA {}/{}) | DSA-KV={} | slots={}x{} | chunk={}/{}",
            cfg.name, cfg.architecture, cfg.block_count, cfg.num_dsa_layers(), cfg.num_swa_layers(),
            cfg.sliding_window, cfg.embedding_length, cfg.expert_used_count, cfg.expert_latent_len,
            gpu_ids, if tp2_mla { "ON" } else { "OFF" }, swa_g0_heads, 64usize.saturating_sub(swa_g0_heads),
            if host_dsa_kv { "1M-HostRAM-Q8_0(704B+34B-Pool)" } else if dsa_kv_q8 { "HBM2-Q8_0(704B+34B-Pool)" } else { "HBM2-FP16(1152B+34B-Pool)" },
            num_slots, slot_ctx, max_chunk, moe_chunk
        );

        // 1. Upload global trunk weights to GPU 0 (`upload_linear` converts output.weight BF16 -> Q8_0_SOA: saves 332 MiB + 3.5x faster!)
        let token_embd = GpuWeight::upload(&rt, 0, &arch, "token_embd.weight")?;
        let output_head = GpuWeight::upload_linear(&rt, 0, &arch, "output.weight")?;
        let output_norm = GpuWeight::upload(&rt, 0, &arch, "output_norm.weight")?;
        let output_hc_fn = GpuWeight::upload_linear(&rt, 0, &arch, "output_hc_fn.weight")?;
        let output_hc_scale = GpuWeight::upload(&rt, 0, &arch, "output_hc_scale.weight")?;
        let output_hc_base = GpuWeight::upload(&rt, 0, &arch, "output_hc_base.weight")?;

        // 2. Allocate Multi-Slot KV Cache Pool BEFORE experts so VRAM budget is exact!
        // v18.0:
        //   - 2x SWA Ring Capacity (1024 rows) eliminates causal future leak + unlocks 0-replay prefix reuse!
        //   - Pre-Compressed Q8_0 Indexer Pool Cache (136 B / 4 tokens = 34 B/tok -> 53.5 MiB @ 4x32K, 427.8 MiB @ 1M!)
        //     + 32-row tail ring (8.7 KB/layer/slot): saves 374 MiB VRAM @ 4x32K & fits FULL 1M Indexer on GPU 0!
        //   - Auto Tiered Host-RAM Paged Q8_0 DSA KV (704 B/tok -> 8.45 GB in 256 GB Host RAM for FULL 1M CONTEXT!)
        let kv_dim = cfg.kv_compressed_dim(); // 576
        let swa_bytes_per_layer = (cfg.sliding_window * 2) * kv_dim * 2;
        let dsa_kv_bytes_per_layer = if dsa_kv_q8 { slot_ctx * 704 } else { slot_ctx * kv_dim * 2 };
        let dsa_pool_bytes_per_layer = ((slot_ctx + 3) / 4).max(1) * 136;
        let dsa_tail_bytes_per_layer = 32 * 272;

        let mut kv_slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            let mut swa_kv = Vec::with_capacity(cfg.num_swa_layers());
            for _ in 0..cfg.num_swa_layers() {
                let p = rt.malloc_gpu(0, swa_bytes_per_layer)?;
                rt.memset_gpu(0, p, 0, swa_bytes_per_layer)?;
                swa_kv.push(p);
            }
            let mut dsa_kv = Vec::with_capacity(cfg.num_dsa_layers());
            let mut dsa_tail = Vec::with_capacity(cfg.num_dsa_layers());
            let mut dsa_pool = Vec::with_capacity(cfg.num_dsa_layers());
            let mut dsa_host = Vec::with_capacity(cfg.num_dsa_layers());
            for _ in 0..cfg.num_dsa_layers() {
                if host_dsa_kv {
                    let ph = rt.malloc_pinned_host(dsa_kv_bytes_per_layer)?;
                    unsafe { std::ptr::write_bytes(ph as *mut u8, 0, dsa_kv_bytes_per_layer); }
                    dsa_host.push(ph);
                    dsa_kv.push(std::ptr::null_mut());
                } else {
                    let p = rt.malloc_gpu(0, dsa_kv_bytes_per_layer)?;
                    rt.memset_gpu(0, p, 0, dsa_kv_bytes_per_layer)?;
                    dsa_kv.push(p);
                    dsa_host.push(std::ptr::null_mut());
                }
                let pt = rt.malloc_gpu(0, dsa_tail_bytes_per_layer)?;
                rt.memset_gpu(0, pt, 0, dsa_tail_bytes_per_layer)?;
                dsa_tail.push(pt);
                let pp = rt.malloc_gpu(0, dsa_pool_bytes_per_layer)?;
                rt.memset_gpu(0, pp, 0, dsa_pool_bytes_per_layer)?;
                dsa_pool.push(pp);
            }
            let mut swa_kv_g1 = Vec::new();
            let mut dsa_kv_g1 = Vec::new();
            if tp2_mla {
                swa_kv_g1.reserve(cfg.num_swa_layers());
                for _ in 0..cfg.num_swa_layers() {
                    let p = rt.malloc_gpu(1, swa_bytes_per_layer)?;
                    rt.memset_gpu(1, p, 0, swa_bytes_per_layer)?;
                    swa_kv_g1.push(p);
                }
                dsa_kv_g1.reserve(cfg.num_dsa_layers());
                for _ in 0..cfg.num_dsa_layers() {
                    if host_dsa_kv {
                        dsa_kv_g1.push(std::ptr::null_mut());
                    } else {
                        let p = rt.malloc_gpu(1, dsa_kv_bytes_per_layer)?;
                        rt.memset_gpu(1, p, 0, dsa_kv_bytes_per_layer)?;
                        dsa_kv_g1.push(p);
                    }
                }
            }
            kv_slots.push(Hy41KvSlot {
                swa_kv_caches: swa_kv,
                dsa_kv_caches: dsa_kv,
                dsa_tail_bufs: dsa_tail,
                dsa_pool_caches: dsa_pool,
                dsa_kv_host: dsa_host,
                swa_kv_caches_g1: swa_kv_g1,
                dsa_kv_caches_g1: dsa_kv_g1,
                seq_tokens: Vec::with_capacity(slot_ctx.min(65536)),
                cached_tokens: Vec::with_capacity(slot_ctx.min(65536)),
                cached_vis_hash: 0,
                mrope_prompt_pos: Vec::new(),
                mrope_delta: 0,
                pld: PromptLookupIndex::new(16384),
                ewma_acc: 0.65,
                cal_ratio: 0.85,
                adaptive_k: 4,
            });
        }

        // 3. Auto-discover or load optional DFly2.1 drafter on GPU 0 (~0.85 GiB, Q8_0_SOA prepacked!)
        let auto_draft: Option<PathBuf> = if let Some(dp) = draft_path {
            Some(dp.to_path_buf())
        } else {
            let base_dir = if model_path.as_ref().is_dir() {
                model_path.as_ref().to_path_buf()
            } else {
                model_path.as_ref().parent().unwrap_or(Path::new(".")).to_path_buf()
            };
            let mut found = None;
            if let Ok(rd) = std::fs::read_dir(&base_dir) {
                for ent in rd.flatten() {
                    let ep = ent.path();
                    if let Some(name) = ep.file_name().and_then(|s| s.to_str()) {
                        let nl = name.to_ascii_lowercase();
                        if nl.contains("dfly") && nl.ends_with(".gguf") {
                            found = Some(ep);
                            break;
                        }
                    }
                }
            }
            found
        };

        let dfly2 = if let Some(ref dp) = auto_draft {
            if std::env::var("QD_NO_DFLY2").map(|v| v == "1").unwrap_or(false) {
                None
            } else {
                let k_ovr = std::env::var("QD_DFLY2_K").ok().and_then(|s| s.parse::<usize>().ok());
                Some(Hy41DFly2Drafter::load(&rt, 0, dp, k_ovr)?)
            }
        } else {
            None
        };
        let dfly2_dsa_indices: Vec<usize> = if let Some(ref df) = dfly2 {
            df.target_kv_layers
                .iter()
                .map(|&l| cfg.dsa_index(l).unwrap_or(0))
                .collect()
        } else {
            Vec::new()
        };

        // 4. Allocate reusable GPU 0 & GPU 1 activation scratch buffers with clean aliasing!
        let alloc_f = |gpu: usize, n: usize| -> Result<*mut f32> { Ok(rt.malloc_gpu(gpu, n * 4)? as *mut f32) };
        let h = cfg.embedding_length;
        let max_heads = *cfg.head_count_per_layer.iter().max().unwrap_or(&64);
        let max_heads_g0 = if tp2_mla {
            cfg.head_count_per_layer
                .iter()
                .enumerate()
                .map(|(l, &nh)| if cfg.is_swa(l) && nh == 64 { swa_g0_heads } else { nh / 2 })
                .max()
                .unwrap_or(36)
        } else {
            max_heads
        };
        let max_heads_g1 = if tp2_mla {
            cfg.head_count_per_layer
                .iter()
                .enumerate()
                .map(|(l, &nh)| if cfg.is_swa(l) && nh == 64 { nh - swa_g0_heads } else { nh - nh / 2 })
                .max()
                .unwrap_or(32)
        } else {
            0
        };
        let h_lat = cfg.expert_latent_len;
        let ffn_e = cfg.expert_ffn_len;
        let moe_scratch_floats = (max_chunk * (2 * ffn_e + h_lat + 64)).max(256 * ffn_e + 8192);

        let d_tok_ids = rt.malloc_gpu(0, moe_chunk * 4)? as *mut i32;
        let d_pos = rt.malloc_gpu(0, moe_chunk * 4)? as *mut i32;
        let d_mrope_pos = rt.malloc_gpu(0, max_chunk * 3 * 4)? as *mut i32;
        let d_emb = alloc_f(0, max_chunk * h)?;
        let d_h4 = alloc_f(0, moe_chunk * cfg.hc_total_dim())?;
        let d_h4_norm = alloc_f(0, max_chunk * cfg.hc_total_dim())?;
        let d_hc_mixes = alloc_f(0, max_chunk * 2 * cfg.hc_count)?;
        let d_hc_post = alloc_f(0, moe_chunk * cfg.hc_count)?;
        let d_cur = alloc_f(0, moe_chunk * h)?;
        let d_sub_out = alloc_f(0, moe_chunk * h)?;
        let d_eng_rows = alloc_f(0, max_chunk * cfg.ple_n_cols().max(1) * cfg.ple_head_dim.max(1))?;
        let d_eng_valid = alloc_f(0, max_chunk * cfg.ple_n_cols().max(1))?;
        let d_eng_normed = alloc_f(0, max_chunk * cfg.ple_n_cols().max(1) * cfg.ple_head_dim.max(1))?;
        let d_eng_kv = alloc_f(0, max_chunk * (cfg.hc_count + 1) * h)?;
        let d_qr = alloc_f(0, max_chunk * cfg.q_lora_rank)?;
        let d_q_full = alloc_f(0, max_chunk * max_heads_g0 * cfg.key_length_mla)?;
        let d_q_pe = alloc_f(0, max_chunk * max_heads_g0 * cfg.rope_dim)?;
        let d_q_cur = alloc_f(0, (max_chunk * max_heads_g0 * kv_dim).max(max_chunk * 2 * cfg.feed_forward_length))?;
        let d_kv_a = alloc_f(0, max_chunk * kv_dim)?;
        let d_attn_lat = alloc_f(0, max_chunk * max_heads_g0 * cfg.kv_lora_rank)?;
        let d_attn_out = alloc_f(0, max_chunk * max_heads_g0 * cfg.value_length_mla)?;
        let d_attn_gate = alloc_f(0, max_chunk * max_heads_g0 * cfg.value_length_mla)?;
        // Aliased scratch (never live simultaneously -> saves 78 MiB VRAM!)
        let d_q_nope_hm = d_attn_out;
        let d_ffn_g = d_q_cur;
        let d_ffn_u = unsafe { d_q_cur.add(max_chunk * cfg.feed_forward_length) };

        let d_idx_q = alloc_f(0, max_chunk * cfg.indexer_heads * cfg.indexer_key_len)?;
        let d_idx_k = alloc_f(0, max_chunk * cfg.indexer_key_len)?;
        let d_idx_iv = alloc_f(0, max_chunk * cfg.indexer_key_len)?;
        let d_idx_ig = alloc_f(0, max_chunk * cfg.indexer_key_len)?;
        let d_idx_w = alloc_f(0, max_chunk * cfg.indexer_heads)?;
        let d_idx_sel = rt.malloc_gpu(0, max_chunk * cfg.indexer_top_k * 4)? as *mut i32;
        let (h_dsa_stage_q8, d_dsa_stage_g0, d_dsa_stage_g1, d_dsa_write_g0) = if host_dsa_kv {
            let stg_bytes = 16384 * 704usize;
            (
                rt.malloc_pinned_host(stg_bytes)?,
                rt.malloc_gpu(0, stg_bytes)?,
                if tp2_mla { rt.malloc_gpu(1, stg_bytes)? } else { std::ptr::null_mut() },
                rt.malloc_gpu(0, max_chunk * 704)?,
            )
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
        };

        let d_routed_in0 = alloc_f(0, moe_chunk * h_lat)?;
        let d_moe_acc0 = alloc_f(0, moe_chunk * h_lat)?;
        let d_router_logits = alloc_f(0, moe_chunk * cfg.expert_count)?;
        let d_topk_ids = rt.malloc_gpu(0, moe_chunk * cfg.expert_used_count * 4)? as *mut i32;
        let d_topk_w = alloc_f(0, moe_chunk * cfg.expert_used_count)?;
        let d_moe_scratch0 = alloc_f(0, moe_scratch_floats)?;
        let d_h_nextn = alloc_f(0, 16 * h)?;
        let d_slot_h_nextn = alloc_f(0, 8 * h)?;
        let d_logits = alloc_f(0, 16 * cfg.vocab_size)?;

        let d_cold_gate = rt.malloc_gpu(0, 4 * 1024 * 1024)?;
        let d_cold_up = rt.malloc_gpu(0, 4 * 1024 * 1024)?;
        let d_cold_down = rt.malloc_gpu(0, 4 * 1024 * 1024)?;

        let (d_routed_in1, d_moe_acc1, d_topk_ids1, d_topk_w1, d_moe_scratch1) = if has_gpu1 {
            (
                alloc_f(1, moe_chunk * h_lat)?,
                alloc_f(1, moe_chunk * h_lat)?,
                rt.malloc_gpu(1, moe_chunk * cfg.expert_used_count * 4)? as *mut i32,
                alloc_f(1, moe_chunk * cfg.expert_used_count)?,
                alloc_f(1, moe_scratch_floats)?,
            )
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
        };

        let (
            d_pos1, d_mrope_pos1, d_cur1, d_sub_out1, d_qr1, d_q_full1, d_q_pe1, d_q_cur1,
            d_kv_a1, d_attn_lat1, d_attn_out1, d_attn_gate1, d_idx_sel1,
        ) = if tp2_mla {
            let d_ao1 = alloc_f(1, max_chunk * max_heads_g1 * cfg.value_length_mla)?;
            (
                rt.malloc_gpu(1, max_chunk * 4)? as *mut i32,
                rt.malloc_gpu(1, max_chunk * 3 * 4)? as *mut i32,
                alloc_f(1, max_chunk * h)?,
                alloc_f(1, max_chunk * h)?,
                alloc_f(1, max_chunk * cfg.q_lora_rank)?,
                alloc_f(1, max_chunk * max_heads_g1 * cfg.key_length_mla)?,
                alloc_f(1, max_chunk * max_heads_g1 * cfg.rope_dim)?,
                alloc_f(1, max_chunk * max_heads_g1 * kv_dim)?,
                alloc_f(1, max_chunk * kv_dim)?,
                alloc_f(1, max_chunk * max_heads_g1 * cfg.kv_lora_rank)?,
                d_ao1,
                alloc_f(1, max_chunk * max_heads_g1 * cfg.value_length_mla)?,
                rt.malloc_gpu(1, max_chunk * cfg.indexer_top_k * 4)? as *mut i32,
            )
        } else {
            (
                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        let d_q_nope_hm1 = d_attn_out1;

        // 5. Upload all 42 layers' non-expert trunk weights to GPU 0 with automatic Volta Q8_0_SOA / Q6_K_SOA prepacking!
        let mut layers_tmp: Vec<Hy41Layer> = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            let p = format!("blk.{}", l);
            let is_swa = cfg.is_swa(l);
            let n_heads = cfg.n_heads(l);
            let freq_base = cfg.rope_freq_base_for(l);
            let engram_idx = cfg.engram_index(l);
            let dsa_idx = cfg.dsa_index(l);
            let swa_idx = cfg.swa_index(l);

            let engram = if engram_idx.is_some() && arch.tensor_info(&format!("{}.engram_kv.weight", p)).is_some() {
                Some(Hy41EngramWeights {
                    engram_lookup_norm: GpuWeight::upload(&rt, 0, &arch, &format!("{}.engram_lookup_norm.weight", p))?,
                    engram_kv: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.engram_kv.weight", p))?,
                    engram_kv_b: GpuWeight::upload(&rt, 0, &arch, &format!("{}.engram_kv_b.weight", p))?,
                    engram_gate: GpuWeight::upload(&rt, 0, &arch, &format!("{}.engram_gate.weight", p))?,
                    engram_pre_gamma: GpuWeight::upload(&rt, 0, &arch, &format!("{}.engram_pre_gamma.weight", p))?,
                    engram_hc_scale: GpuWeight::upload(&rt, 0, &arch, &format!("{}.engram_hc_scale.weight", p))?,
                })
            } else {
                None
            };

            let indexer = if !is_swa && arch.tensor_info(&format!("{}.indexer.attn_k.weight", p)).is_some() {
                Some(Hy41IndexerWeights {
                    attn_k: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.indexer.attn_k.weight", p))?,
                    k_norm: GpuWeight::upload(&rt, 0, &arch, &format!("{}.indexer.k_norm.weight", p))?,
                    attn_q_b: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.indexer.attn_q_b.weight", p))?,
                    proj: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.indexer.proj.weight", p))?,
                    comp_ape: GpuWeight::upload(&rt, 0, &arch, &format!("{}.indexer_compressor_ape.weight", p))?,
                    comp_gate: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.indexer_compressor_gate.weight", p))?,
                    comp_norm: GpuWeight::upload(&rt, 0, &arch, &format!("{}.indexer_compressor_norm.weight", p))?,
                    comp_value: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.indexer_compressor_value.weight", p))?,
                })
            } else {
                None
            };

            let (dense_ffn, latent_moe) = if cfg.is_dense_layer(l) {
                let dffn = Hy41DenseFfn {
                    gate: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.ffn_gate.weight", p))?,
                    up: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.ffn_up.weight", p))?,
                    down: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.ffn_down.weight", p))?,
                };
                (Some(dffn), None)
            } else {
                let gn = format!("{}.ffn_gate_exps.weight", p);
                let un = format!("{}.ffn_up_exps.weight", p);
                let dn = format!("{}.ffn_down_exps.weight", p);
                let gi = arch.tensor_info(&gn).ok_or_else(|| QdError::Format(format!("Missing {}", gn)))?;
                let ui = arch.tensor_info(&un).ok_or_else(|| QdError::Format(format!("Missing {}", un)))?;
                let di = arch.tensor_info(&dn).ok_or_else(|| QdError::Format(format!("Missing {}", dn)))?;
                let lmoe = Hy41LatentMoE {
                    gate_inp: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.ffn_gate_inp.weight", p))?,
                    exp_probs_b: GpuWeight::upload(&rt, 0, &arch, &format!("{}.exp_probs_b.bias", p))?,
                    routed_down: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.ffn_routed_down.weight", p))?,
                    routed_up: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.ffn_routed_up.weight", p))?,
                    shexp_gate: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.ffn_gate_shexp.weight", p))?,
                    shexp_up: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.ffn_up_shexp.weight", p))?,
                    shexp_down: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.ffn_down_shexp.weight", p))?,
                    gate_ptrs_gpu0: vec![std::ptr::null(); cfg.expert_count],
                    up_ptrs_gpu0: vec![std::ptr::null(); cfg.expert_count],
                    down_ptrs_gpu0: vec![std::ptr::null(); cfg.expert_count],
                    gate_ptrs_gpu1: vec![std::ptr::null(); cfg.expert_count],
                    up_ptrs_gpu1: vec![std::ptr::null(); cfg.expert_count],
                    down_ptrs_gpu1: vec![std::ptr::null(); cfg.expert_count],
                    all_hot: false,
                    d_gate_ptrs_g0: std::ptr::null_mut(),
                    d_up_ptrs_g0: std::ptr::null_mut(),
                    d_down_ptrs_g0: std::ptr::null_mut(),
                    d_exp_slot_g0: std::ptr::null_mut(),
                    d_gate_ptrs_g1: std::ptr::null_mut(),
                    d_up_ptrs_g1: std::ptr::null_mut(),
                    d_down_ptrs_g1: std::ptr::null_mut(),
                    d_exp_slot_g1: std::ptr::null_mut(),
                    gpu0_block: std::ptr::null_mut(),
                    gpu1_block: std::ptr::null_mut(),
                    gate_dtype_gpu: gi.dtype,
                    up_dtype_gpu: ui.dtype,
                    down_dtype_gpu: di.dtype,
                    cold_eids: vec![true; cfg.expert_count],
                    gate_dtype: gi.dtype,
                    up_dtype: ui.dtype,
                    down_dtype: di.dtype,
                    gate_exp_bytes: gi.byte_size / cfg.expert_count,
                    up_exp_bytes: ui.byte_size / cfg.expert_count,
                    down_exp_bytes: di.byte_size / cfg.expert_count,
                    gate_tensor_name: gn,
                    up_tensor_name: un,
                    down_tensor_name: dn,
                };
                (None, Some(lmoe))
            };

            let (n_heads_g0, n_heads_g1) = if tp2_mla {
                if is_swa && n_heads == 64 {
                    (swa_g0_heads, n_heads - swa_g0_heads)
                } else {
                    (n_heads / 2, n_heads - n_heads / 2)
                }
            } else {
                (n_heads, 0)
            };

            let (wq_b, wk_b, wv_b, attn_sinks, wqkv_gate, wo, mla_g1) = if tp2_mla {
                let g0_wqb = GpuWeight::upload_head_slice(&rt, 0, &arch, &format!("{}.attn_q_b.weight", p), 0, n_heads_g0, n_heads, true)?;
                let g0_wkb = GpuWeight::upload_head_slice(&rt, 0, &arch, &format!("{}.attn_k_b.weight", p), 0, n_heads_g0, n_heads, true)?;
                let g0_wvb = GpuWeight::upload_head_slice(&rt, 0, &arch, &format!("{}.attn_v_b.weight", p), 0, n_heads_g0, n_heads, true)?;
                let g0_snk = GpuWeight::upload_head_slice(&rt, 0, &arch, &format!("{}.attn_sinks.weight", p), 0, n_heads_g0, n_heads, false)?;
                let g0_gt  = GpuWeight::upload_head_slice(&rt, 0, &arch, &format!("{}.attn_gate.weight", p), 0, n_heads_g0, n_heads, true)?;
                let g0_wo  = GpuWeight::upload_linear_col_slice(&rt, 0, &arch, &format!("{}.attn_output.weight", p), 0, n_heads_g0, n_heads)?;
                let g1 = Hy41MlaGpu1 {
                    wq_a: GpuWeight::upload_linear(&rt, 1, &arch, &format!("{}.attn_q_a.weight", p))?,
                    attn_q_a_norm: GpuWeight::upload(&rt, 1, &arch, &format!("{}.attn_q_a_norm.weight", p))?,
                    wq_b: GpuWeight::upload_head_slice(&rt, 1, &arch, &format!("{}.attn_q_b.weight", p), n_heads_g0, n_heads_g1, n_heads, true)?,
                    wkv_a_mqa: GpuWeight::upload_linear(&rt, 1, &arch, &format!("{}.attn_kv_a_mqa.weight", p))?,
                    attn_kv_a_norm: GpuWeight::upload(&rt, 1, &arch, &format!("{}.attn_kv_a_norm.weight", p))?,
                    wk_b: GpuWeight::upload_head_slice(&rt, 1, &arch, &format!("{}.attn_k_b.weight", p), n_heads_g0, n_heads_g1, n_heads, true)?,
                    wv_b: GpuWeight::upload_head_slice(&rt, 1, &arch, &format!("{}.attn_v_b.weight", p), n_heads_g0, n_heads_g1, n_heads, true)?,
                    attn_sinks: GpuWeight::upload_head_slice(&rt, 1, &arch, &format!("{}.attn_sinks.weight", p), n_heads_g0, n_heads_g1, n_heads, false)?,
                    wqkv_gate: GpuWeight::upload_head_slice(&rt, 1, &arch, &format!("{}.attn_gate.weight", p), n_heads_g0, n_heads_g1, n_heads, true)?,
                    wo: GpuWeight::upload_linear_col_slice(&rt, 1, &arch, &format!("{}.attn_output.weight", p), n_heads_g0, n_heads_g1, n_heads)?,
                };
                (g0_wqb, g0_wkb, g0_wvb, g0_snk, g0_gt, g0_wo, Some(g1))
            } else {
                (
                    GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.attn_q_b.weight", p))?,
                    GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.attn_k_b.weight", p))?,
                    GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.attn_v_b.weight", p))?,
                    GpuWeight::upload(&rt, 0, &arch, &format!("{}.attn_sinks.weight", p))?,
                    GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.attn_gate.weight", p))?,
                    GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.attn_output.weight", p))?,
                    None,
                )
            };

            layers_tmp.push(Hy41Layer {
                is_swa,
                n_heads,
                n_heads_g0,
                n_heads_g1,
                freq_base,
                engram_idx,
                dsa_idx,
                swa_idx,
                hc_attn_fn: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.hc_attn_fn.weight", p))?,
                hc_attn_scale: GpuWeight::upload(&rt, 0, &arch, &format!("{}.hc_attn_scale.weight", p))?,
                hc_attn_base: GpuWeight::upload(&rt, 0, &arch, &format!("{}.hc_attn_base.weight", p))?,
                hc_ffn_fn: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.hc_ffn_fn.weight", p))?,
                hc_ffn_scale: GpuWeight::upload(&rt, 0, &arch, &format!("{}.hc_ffn_scale.weight", p))?,
                hc_ffn_base: GpuWeight::upload(&rt, 0, &arch, &format!("{}.hc_ffn_base.weight", p))?,
                engram,
                attn_norm: GpuWeight::upload(&rt, 0, &arch, &format!("{}.attn_norm.weight", p))?,
                wq_a: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.attn_q_a.weight", p))?,
                attn_q_a_norm: GpuWeight::upload(&rt, 0, &arch, &format!("{}.attn_q_a_norm.weight", p))?,
                wq_b,
                wkv_a_mqa: GpuWeight::upload_linear(&rt, 0, &arch, &format!("{}.attn_kv_a_mqa.weight", p))?,
                attn_kv_a_norm: GpuWeight::upload(&rt, 0, &arch, &format!("{}.attn_kv_a_norm.weight", p))?,
                wk_b,
                wv_b,
                attn_sinks,
                wqkv_gate,
                wo,
                attn_post_norm: GpuWeight::upload(&rt, 0, &arch, &format!("{}.post_attention_norm.weight", p))?,
                mla_g1,
                indexer,
                ffn_norm: GpuWeight::upload(&rt, 0, &arch, &format!("{}.ffn_norm.weight", p))?,
                ffn_post_norm: GpuWeight::upload(&rt, 0, &arch, &format!("{}.post_ffw_norm.weight", p))?,
                dense_ffn,
                latent_moe,
            });
        }

        // 6. Balanced Dual-V100 EP=2 Expert Placement + Contiguous-by-Role In-Place SOA Repack!
        // Reserve ~1.2 GiB on GPU 1 if mmproj exists so SigLIP2 Vision fits cleanly alongside 100% of IQ2_M experts!
        let mmproj_path = if std::env::var("QD_NO_VISION").map(|v| v == "1").unwrap_or(false) {
            None
        } else {
            Hy41VisionEncoder::auto_discover(model_path.as_ref())
        };
        let (free0, tot0) = rt.mem_info(0)?;
        let (free1, tot1) = if has_gpu1 { rt.mem_info(1)? } else { (0, 0) };
        let reserve0: u64 = if dfly2.is_some() { 640 * 1024 * 1024 } else { 512 * 1024 * 1024 };
        let reserve1: u64 = if mmproj_path.is_some() { 1536 * 1024 * 1024 } else { 512 * 1024 * 1024 };
        let avail0 = free0.saturating_sub(reserve0);
        let avail1 = if has_gpu1 { free1.saturating_sub(reserve1) } else { 0 };
        // v17.0 Exact byte-proportional budget per MoE layer (so larger L1..L5 IQ3_S layers get exact share -> 100% hot SOA=41L even at 4x32K=128K!)
        let total_moe_bytes: u64 = layers_tmp
            .iter()
            .filter_map(|l| l.latent_moe.as_ref())
            .map(|m| (m.gate_exp_bytes + m.up_exp_bytes + m.down_exp_bytes) as u64 * cfg.expert_count as u64)
            .sum::<u64>()
            .max(1);

        let mut total_exps = 0usize;
        let mut hot_exps_g0 = 0usize;
        let mut hot_exps_g1 = 0usize;
        let mut soa_layers = 0usize;

        for lyr in &mut layers_tmp {
            let Some(ref mut moe) = lyr.latent_moe else { continue; };
            let one_exp = moe.gate_exp_bytes + moe.up_exp_bytes + moe.down_exp_bytes;
            let total_e = cfg.expert_count;
            let layer_bytes = one_exp as u64 * total_e as u64;
            let layer_budget0 = ((avail0 as u128 * layer_bytes as u128) / total_moe_bytes as u128) as usize;
            let layer_budget1 = ((avail1 as u128 * layer_bytes as u128) / total_moe_bytes as u128) as usize;
            let max_g0 = (layer_budget0 / one_exp).min(total_e);
            let max_g1 = if has_gpu1 { (layer_budget1 / one_exp).min(total_e) } else { 0 };

            let (n_g0, n_g1) = if max_g0 + max_g1 >= total_e {
                // v14.2: With TP=2 MLA symmetric, shift ~6 experts GPU 0 -> GPU 1 so GPU 0 (ep0+shexp) == GPU 1 (ep1)!
                let shift = std::env::var("QD_EP2_SHIFT").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(6);
                let target_g0 = if has_gpu1 {
                    (total_e / 2).saturating_sub(shift).min(max_g0).max(total_e.saturating_sub(max_g1))
                } else {
                    total_e
                };
                (target_g0, total_e - target_g0)
            } else {
                (max_g0, max_g1)
            };

            let gate_raw = arch.tensor_bytes(&moe.gate_tensor_name)?;
            let up_raw = arch.tensor_bytes(&moe.up_tensor_name)?;
            let down_raw = arch.tensor_bytes(&moe.down_tensor_name)?;
            let mut slot_map = vec![2u8; total_e]; // 0=GPU0, 1=GPU1, 2=cold

            // Upload GPU 0 experts [0..n_g0) contiguous-by-role: [all gates | all ups | all downs]
            // Enables ONE-CALL in-place GPU SOA repack with 0 extra VRAM!
            if n_g0 > 0 {
                let g_bytes = n_g0 * moe.gate_exp_bytes;
                let u_bytes = n_g0 * moe.up_exp_bytes;
                let d_bytes = n_g0 * moe.down_exp_bytes;
                let sz0 = g_bytes + u_bytes + d_bytes;
                let blk0 = rt.malloc_gpu(0, sz0)?;
                moe.gpu0_block = blk0;
                unsafe {
                    let base = blk0 as *mut u8;
                    rt.memcpy_h2d(0, base as *mut c_void, gate_raw.as_ptr() as *const c_void, g_bytes, false)?;
                    rt.memcpy_h2d(0, base.add(g_bytes) as *mut c_void, up_raw.as_ptr() as *const c_void, u_bytes, false)?;
                    rt.memcpy_h2d(0, base.add(g_bytes + u_bytes) as *mut c_void, down_raw.as_ptr() as *const c_void, d_bytes, false)?;
                    for e in 0..n_g0 {
                        moe.gate_ptrs_gpu0[e] = base.add(e * moe.gate_exp_bytes) as *const c_void;
                        moe.up_ptrs_gpu0[e] = base.add(g_bytes + e * moe.up_exp_bytes) as *const c_void;
                        moe.down_ptrs_gpu0[e] = base.add(g_bytes + u_bytes + e * moe.down_exp_bytes) as *const c_void;
                        moe.cold_eids[e] = false;
                        slot_map[e] = 0;
                    }
                }
            }

            // Upload GPU 1 experts [n_g0..n_g0 + n_g1) contiguous-by-role!
            if has_gpu1 && n_g1 > 0 {
                let g_bytes = n_g1 * moe.gate_exp_bytes;
                let u_bytes = n_g1 * moe.up_exp_bytes;
                let d_bytes = n_g1 * moe.down_exp_bytes;
                let sz1 = g_bytes + u_bytes + d_bytes;
                let blk1 = rt.malloc_gpu(1, sz1)?;
                moe.gpu1_block = blk1;
                let g_off0 = n_g0 * moe.gate_exp_bytes;
                let u_off0 = n_g0 * moe.up_exp_bytes;
                let d_off0 = n_g0 * moe.down_exp_bytes;
                unsafe {
                    let base = blk1 as *mut u8;
                    rt.memcpy_h2d(1, base as *mut c_void, gate_raw[g_off0..].as_ptr() as *const c_void, g_bytes, false)?;
                    rt.memcpy_h2d(1, base.add(g_bytes) as *mut c_void, up_raw[u_off0..].as_ptr() as *const c_void, u_bytes, false)?;
                    rt.memcpy_h2d(1, base.add(g_bytes + u_bytes) as *mut c_void, down_raw[d_off0..].as_ptr() as *const c_void, d_bytes, false)?;
                    for i in 0..n_g1 {
                        let e = n_g0 + i;
                        moe.gate_ptrs_gpu1[e] = base.add(i * moe.gate_exp_bytes) as *const c_void;
                        moe.up_ptrs_gpu1[e] = base.add(g_bytes + i * moe.up_exp_bytes) as *const c_void;
                        moe.down_ptrs_gpu1[e] = base.add(g_bytes + u_bytes + i * moe.down_exp_bytes) as *const c_void;
                        moe.cold_eids[e] = false;
                        slot_map[e] = 1;
                    }
                }
            }

            // If ALL 512 experts of this layer sit in Dual-V100 HBM2 -> enable Zero-Sync GPU-Side MoE + In-Place IQ SOA Repack!
            if n_g0 + n_g1 == total_e {
                moe.all_hot = true;
                if let (Some(g_soa), Some(u_soa), Some(d_soa)) = (
                    soa_promoted_dtype(moe.gate_dtype),
                    soa_promoted_dtype(moe.up_dtype),
                    soa_promoted_dtype(moe.down_dtype),
                ) {
                    if n_g0 > 0 {
                        let base = moe.gpu0_block as *mut u8;
                        let g_bytes = n_g0 * moe.gate_exp_bytes;
                        let u_bytes = n_g0 * moe.up_exp_bytes;
                        rt.repack_iq_experts_soa(0, moe.gate_dtype, base as *mut c_void, n_g0, ffn_e, h_lat)?;
                        rt.repack_iq_experts_soa(0, moe.up_dtype, unsafe { base.add(g_bytes) } as *mut c_void, n_g0, ffn_e, h_lat)?;
                        rt.repack_iq_experts_soa(0, moe.down_dtype, unsafe { base.add(g_bytes + u_bytes) } as *mut c_void, n_g0, h_lat, ffn_e)?;
                    }
                    if has_gpu1 && n_g1 > 0 {
                        let base = moe.gpu1_block as *mut u8;
                        let g_bytes = n_g1 * moe.gate_exp_bytes;
                        let u_bytes = n_g1 * moe.up_exp_bytes;
                        rt.repack_iq_experts_soa(1, moe.gate_dtype, base as *mut c_void, n_g1, ffn_e, h_lat)?;
                        rt.repack_iq_experts_soa(1, moe.up_dtype, unsafe { base.add(g_bytes) } as *mut c_void, n_g1, ffn_e, h_lat)?;
                        rt.repack_iq_experts_soa(1, moe.down_dtype, unsafe { base.add(g_bytes + u_bytes) } as *mut c_void, n_g1, h_lat, ffn_e)?;
                    }
                    moe.gate_dtype_gpu = g_soa;
                    moe.up_dtype_gpu = u_soa;
                    moe.down_dtype_gpu = d_soa;
                    soa_layers += 1;
                }

                // Upload tiny 4 KiB pointer & ownership tables to GPU 0 & GPU 1 for 0-sync GPU-side decode & HMMA prefill!
                let ptr_bytes = total_e * std::mem::size_of::<*const c_void>();
                moe.d_gate_ptrs_g0 = rt.malloc_gpu(0, ptr_bytes)? as *mut *const c_void;
                moe.d_up_ptrs_g0 = rt.malloc_gpu(0, ptr_bytes)? as *mut *const c_void;
                moe.d_down_ptrs_g0 = rt.malloc_gpu(0, ptr_bytes)? as *mut *const c_void;
                moe.d_exp_slot_g0 = rt.malloc_gpu(0, total_e)? as *mut u8;
                rt.memcpy_h2d(0, moe.d_gate_ptrs_g0 as *mut c_void, moe.gate_ptrs_gpu0.as_ptr() as *const c_void, ptr_bytes, false)?;
                rt.memcpy_h2d(0, moe.d_up_ptrs_g0 as *mut c_void, moe.up_ptrs_gpu0.as_ptr() as *const c_void, ptr_bytes, false)?;
                rt.memcpy_h2d(0, moe.d_down_ptrs_g0 as *mut c_void, moe.down_ptrs_gpu0.as_ptr() as *const c_void, ptr_bytes, false)?;
                rt.memcpy_h2d(0, moe.d_exp_slot_g0 as *mut c_void, slot_map.as_ptr() as *const c_void, total_e, false)?;

                if has_gpu1 {
                    moe.d_gate_ptrs_g1 = rt.malloc_gpu(1, ptr_bytes)? as *mut *const c_void;
                    moe.d_up_ptrs_g1 = rt.malloc_gpu(1, ptr_bytes)? as *mut *const c_void;
                    moe.d_down_ptrs_g1 = rt.malloc_gpu(1, ptr_bytes)? as *mut *const c_void;
                    moe.d_exp_slot_g1 = rt.malloc_gpu(1, total_e)? as *mut u8;
                    rt.memcpy_h2d(1, moe.d_gate_ptrs_g1 as *mut c_void, moe.gate_ptrs_gpu1.as_ptr() as *const c_void, ptr_bytes, false)?;
                    rt.memcpy_h2d(1, moe.d_up_ptrs_g1 as *mut c_void, moe.up_ptrs_gpu1.as_ptr() as *const c_void, ptr_bytes, false)?;
                    rt.memcpy_h2d(1, moe.d_down_ptrs_g1 as *mut c_void, moe.down_ptrs_gpu1.as_ptr() as *const c_void, ptr_bytes, false)?;
                    rt.memcpy_h2d(1, moe.d_exp_slot_g1 as *mut c_void, slot_map.as_ptr() as *const c_void, total_e, false)?;
                }
            }

            total_exps += total_e;
            hot_exps_g0 += n_g0;
            hot_exps_g1 += n_g1;
        }

        rt.sync_all()?;

        // 7. Load optional SigLIP2 Vision Encoder onto GPU 1 (or GPU 0) if free VRAM >= 1.25 GiB!
        let vision = if let Some(ref mp) = mmproj_path {
            let (f0_now, _) = rt.mem_info(0)?;
            let (f1_now, _) = if has_gpu1 { rt.mem_info(1)? } else { (0, 0) };
            let min_vis_vram = 1280 * 1024 * 1024u64;
            if has_gpu1 && f1_now >= min_vis_vram {
                Hy41VisionEncoder::load(&rt, 1, mp).ok()
            } else if f0_now >= min_vis_vram {
                Hy41VisionEncoder::load(&rt, 0, mp).ok()
            } else {
                println!("[QiangDong-Hy4.1] Skipping SigLIP2 Vision (free VRAM GPU0={:.2} GiB, GPU1={:.2} GiB)", f0_now as f64 / 1e9, f1_now as f64 / 1e9);
                None
            }
        } else {
            None
        };

        // 8. v17.0 Dedicated Q4_0_SOA Draft LM-Head on GPU 0 (207.8 MiB -> 1.9x faster DFly2.1 LM-Head, 100% TVD=0!)
        let draft_lm_head = if dfly2.is_some()
            && output_head.dtype == TensorDType::Q8_0Soa
            && h % 32 == 0
            && std::env::var("QD_DRAFT_LMHEAD_Q4").map(|v| v != "0").unwrap_or(true)
        {
            let (f0_now, _) = rt.mem_info(0)?;
            let q4_bytes = cfg.vocab_size * (h / 2) + cfg.vocab_size * (h / 32) * 2;
            if f0_now >= (q4_bytes as u64) + 384 * 1024 * 1024 {
                let q4_ptr = rt.malloc_gpu(0, q4_bytes)?;
                rt.q8_0_soa_to_q4_0_soa(0, output_head.ptr, q4_ptr, cfg.vocab_size, h)?;
                rt.sync_gpu(0)?;
                Some(GpuWeight { ptr: q4_ptr, dtype: TensorDType::Q4_0Soa, bytes: q4_bytes, gpu_slot: 0 })
            } else {
                None
            }
        } else {
            None
        };

        let engram_cache = Arc::new(EngramHotCache::new(cfg.ple_layers.len().max(4), cfg.ple_head_dim.max(96)));
        let pav_costs = OnlinePavCostTable::new(DUAL_V100_VERIFY_MS, DUAL_V100_DRAFT_MS);

        let (f0_end, _) = rt.mem_info(0)?;
        let (f1_end, _) = if has_gpu1 { rt.mem_info(1)? } else { (0, 0) };
        let hot_pct = 100.0 * ((hot_exps_g0 + hot_exps_g1) as f64) / (total_exps.max(1) as f64);
        let has_engram = arch.tensor_info("per_layer_token_embd.weight").is_some();
        if hot_pct >= 99.9 && std::env::var("QD_NO_NUMA_PIN").map(|v| v != "1").unwrap_or(true) {
            let _ = rt.pin_current_thread_to_gpu(0);
        }

        println!(
            "[QiangDong v1.0.0] Ready in {:.2}s | EP=2 Hot Experts: {:.1}% (GPU0={} + GPU1={} / {}, SOA={}L) | VRAM: GPU0 {:.2}/{:.2} GiB, GPU1 {:.2}/{:.2} GiB | TP2-MLA={} | DSA-KV={} | DraftLM={} | Engram={} | DFly2.1={} | Vision={}",
            t0.elapsed().as_secs_f64(),
            hot_pct, hot_exps_g0, hot_exps_g1, total_exps, soa_layers,
            (tot0 - f0_end) as f64 / 1073741824.0, tot0 as f64 / 1073741824.0,
            (tot1 - f1_end) as f64 / 1073741824.0, tot1 as f64 / 1073741824.0,
            if tp2_mla { "ON" } else { "OFF" },
            if host_dsa_kv { "1M-HostRAM-Q8_0+Top2048" } else if dsa_kv_q8 { "Q8_0+Top2048" } else { "FP16+Top2048" },
            if draft_lm_head.is_some() { "Q4_0_SOA" } else { "Shared-Q8" },
            if has_engram { "RAM-IQ4_NL+Cache" } else { "OFF" },
            if dfly2.is_some() { "ON" } else { "OFF" },
            if vision.is_some() { "SigLIP2-2048+3D-MRoPE" } else { "OFF" },
        );

        Ok(Self {
            arch,
            cfg,
            tokenizer,
            rt,
            max_ctx,
            slot_ctx,
            num_slots,
            hot_expert_pct: hot_pct,
            has_gpu1,
            tp2_mla,
            dsa_kv_q8,
            host_dsa_kv,
            token_embd,
            output_head,
            draft_lm_head,
            output_norm,
            output_hc_fn,
            output_hc_scale,
            output_hc_base,
            layers: layers_tmp,
            kv_slots,
            dfly2,
            dfly2_dsa_indices,
            vision,
            engram_cache,
            pav_costs,
            max_chunk,
            moe_chunk,
            d_tok_ids,
            d_pos,
            d_mrope_pos,
            d_emb,
            d_h4,
            d_h4_norm,
            d_hc_mixes,
            d_hc_post,
            d_cur,
            d_sub_out,
            d_eng_rows,
            d_eng_valid,
            d_eng_normed,
            d_eng_kv,
            d_qr,
            d_q_full,
            d_q_nope_hm,
            d_q_pe,
            d_q_cur,
            d_kv_a,
            d_attn_lat,
            d_attn_out,
            d_attn_gate,
            d_idx_q,
            d_idx_k,
            d_idx_iv,
            d_idx_ig,
            d_idx_w,
            d_idx_sel,
            h_dsa_stage_q8,
            d_dsa_stage_g0,
            d_dsa_stage_g1,
            d_dsa_write_g0,
            d_ffn_g,
            d_ffn_u,
            d_routed_in0,
            d_moe_acc0,
            d_router_logits,
            d_topk_ids,
            d_topk_w,
            d_moe_scratch0,
            d_cold_gate,
            d_cold_up,
            d_cold_down,
            d_routed_in1,
            d_moe_acc1,
            d_topk_ids1,
            d_topk_w1,
            d_moe_scratch1,
            d_pos1,
            d_mrope_pos1,
            d_cur1,
            d_sub_out1,
            d_qr1,
            d_q_full1,
            d_q_nope_hm1,
            d_q_pe1,
            d_q_cur1,
            d_kv_a1,
            d_attn_lat1,
            d_attn_out1,
            d_attn_gate1,
            d_idx_sel1,
            d_h_nextn,
            d_slot_h_nextn,
            d_logits,
            graph_cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn reset(&mut self) {
        self.reset_slot(0);
    }

    /// Upload `[m, 3]` 3D M-RoPE `(t, h, w)` coordinates for chunk `[start_pos .. start_pos + m)` on `slot`
    /// if the slot carries multimodal M-RoPE positions or a non-zero `mrope_delta`. Returns `(NULL, NULL)` for text-only!
    fn upload_mrope_chunk(&self, slot: usize, start_pos: usize, m: usize) -> Result<(*const i32, *const i32)> {
        let s = &self.kv_slots[slot];
        if !s.mrope_prompt_pos.is_empty() && (start_pos + m) * 3 <= s.mrope_prompt_pos.len() {
            let slice = &s.mrope_prompt_pos[start_pos * 3..(start_pos + m) * 3];
            self.rt.memcpy_h2d(0, self.d_mrope_pos as *mut c_void, slice.as_ptr() as *const c_void, m * 12, false)?;
            if self.tp2_mla {
                self.rt.memcpy_h2d(1, self.d_mrope_pos1 as *mut c_void, slice.as_ptr() as *const c_void, m * 12, false)?;
            }
            return Ok((self.d_mrope_pos as *const i32, if self.tp2_mla { self.d_mrope_pos1 as *const i32 } else { std::ptr::null() }));
        }
        if s.mrope_delta != 0 {
            let mut tmp = Vec::with_capacity(m * 3);
            for i in 0..m {
                let rp = (start_pos + i) as i32 + s.mrope_delta;
                tmp.push(rp); tmp.push(rp); tmp.push(rp);
            }
            self.rt.memcpy_h2d(0, self.d_mrope_pos as *mut c_void, tmp.as_ptr() as *const c_void, m * 12, false)?;
            if self.tp2_mla {
                self.rt.memcpy_h2d(1, self.d_mrope_pos1 as *mut c_void, tmp.as_ptr() as *const c_void, m * 12, false)?;
            }
            return Ok((self.d_mrope_pos as *const i32, if self.tp2_mla { self.d_mrope_pos1 as *const i32 } else { std::ptr::null() }));
        }
        Ok((std::ptr::null(), std::ptr::null()))
    }

    pub fn reset_slot(&mut self, slot: usize) {
        if let Some(s) = self.kv_slots.get_mut(slot) {
            s.seq_tokens.clear();
            s.cached_tokens.clear();
            s.cached_vis_hash = 0;
            s.mrope_prompt_pos.clear();
            s.mrope_delta = 0;
            s.pld.clear();
            s.ewma_acc = 0.65;
            s.cal_ratio = 0.85;
            s.adaptive_k = 4;
        }
    }

    fn engram_table(&self) -> Option<Hy41EngramTable<'_>> {
        let info = self.arch.tensor_info("per_layer_token_embd.weight")?;
        let raw = self.arch.tensor_bytes("per_layer_token_embd.weight").ok()?;
        let rows = info.dims.get(1).copied().unwrap_or(0);
        Some(Hy41EngramTable::new(raw, info.dtype, rows, &self.cfg))
    }

    fn run_latent_moe_layer(&self, moe: &Hy41LatentMoE, m: usize, cur_q8_ready: bool) -> Result<()> {
        let h = self.cfg.embedding_length;
        let h_lat = self.cfg.expert_latent_len;
        let ffn_e = self.cfg.expert_ffn_len;
        let k_used = self.cfg.expert_used_count;
        let n_exp = self.cfg.expert_count;
        let prof_moe = prof_moe_enabled();
        let t0 = if prof_moe { let _ = self.rt.sync_all(); Instant::now() } else { Instant::now() };

        // 1. Router (3072 -> 512) + Top-16 Sigmoid+Bias + Latent Down Projection (3072 -> 1536)
        // v16.0: Reuse Q8_1 written by fused hc_pre_reduce_rmsnorm_to_q8_1 across gate_inp + routed_down + shexp!
        let reuse_gate = cur_q8_ready && m < 24 && moe.gate_inp.dtype == TensorDType::Q8_0Soa;
        let reuse_rdn  = (cur_q8_ready || (m < 24 && moe.gate_inp.dtype == TensorDType::Q8_0Soa)) && m < 24 && moe.routed_down.dtype == TensorDType::Q8_0Soa;
        self.rt.hy41_linear(0, moe.gate_inp.ptr, moe.gate_inp.dtype, self.d_cur, self.d_router_logits, m, n_exp, h, 1.0, false, reuse_gate)?;
        self.rt.hy41_moe_router_top16(
            0, self.d_router_logits, moe.exp_probs_b.ptr as *const f32,
            self.d_topk_ids, self.d_topk_w, m, n_exp, k_used,
            self.cfg.expert_weights_scale, self.cfg.expert_weights_norm,
        )?;
        self.rt.hy41_linear(0, moe.routed_down.ptr, moe.routed_down.dtype, self.d_cur, self.d_routed_in0, m, h_lat, h, 1.0, false, reuse_rdn)?;
        let t_rtr = if prof_moe { let _ = self.rt.sync_gpu(0); t0.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

        // 2. FAST ZERO-SYNC GPU-SIDE PATH when all 512 experts sit in Dual-V100 HBM2!
        if moe.all_hot {
            let force_hmma = std::env::var("QD_HY41_MOE_MODE").map(|v| v == "hmma").unwrap_or(false);
            let ts = if prof_moe { Instant::now() } else { t0 };
            // Relay routed_in + topk_ids + topk_w GPU 0 -> GPU 1 in ONE bundled async pinned transfer!
            if self.has_gpu1 {
                self.rt.relay_hidden_and_topk_start(
                    self.d_routed_in0, m * h_lat,
                    self.d_topk_ids, self.d_topk_w, m * k_used,
                    false,
                )?;
                self.rt.relay_hidden_and_topk_finish(
                    self.d_routed_in1, m * h_lat,
                    self.d_topk_ids1, self.d_topk_w1, m * k_used,
                )?;
                self.rt.memset_gpu(1, self.d_moe_acc1 as *mut c_void, 0, m * h_lat * 4)?;
            }
            let t_rel = if prof_moe { let _ = self.rt.sync_all(); ts.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
            let ts_sh = if prof_moe { Instant::now() } else { t0 };

            // v14.3: Run Shared Expert on GPU 0 BEFORE ep0 so shexp_gate & shexp_up reuse routed_down's Q8_1
            // already sitting in d_x_fp16[0] (-41 quantize launches/step!) while GPU 1 immediately runs ep1!
            let sh_early = m <= 16 && !force_hmma;
            if sh_early {
                if self.has_gpu1 {
                    self.rt.hy41_moe_decode_from_topk(
                        1, self.d_topk_ids1, self.d_topk_w1,
                        moe.d_gate_ptrs_g1, moe.d_up_ptrs_g1, moe.d_down_ptrs_g1,
                        moe.d_exp_slot_g1, 1,
                        moe.gate_dtype_gpu, moe.up_dtype_gpu, moe.down_dtype_gpu,
                        self.d_routed_in1, self.d_moe_acc1, self.d_moe_scratch1,
                        m, n_exp, k_used, h_lat, ffn_e, self.cfg.swiglu_clamp_exp,
                    )?;
                }
                if m == 1 && moe.shexp_gate.dtype == TensorDType::Q8_0Soa && moe.shexp_up.dtype == TensorDType::Q8_0Soa {
                    self.rt.shexp_m1_gate_up_silu_q8_soa(0, moe.shexp_gate.ptr, moe.shexp_up.ptr, self.d_cur, self.d_ffn_g, h, ffn_e)?;
                } else if m >= 2 && m <= 8 && moe.shexp_gate.dtype == TensorDType::Q8_0Soa && moe.shexp_up.dtype == TensorDType::Q8_0Soa {
                    let reuse_q8 = moe.routed_down.dtype == TensorDType::Q8_0Soa;
                    self.rt.hy41_shexp_mt_gate_up_silu_q8_soa(0, moe.shexp_gate.ptr, moe.shexp_up.ptr, self.d_cur, self.d_ffn_g, m, h, ffn_e, reuse_q8)?;
                } else {
                    let reuse_g = moe.shexp_gate.dtype == moe.routed_down.dtype && moe.shexp_gate.dtype == TensorDType::Q8_0Soa;
                    let reuse_u = moe.shexp_up.dtype == moe.shexp_gate.dtype;
                    self.rt.hy41_linear(0, moe.shexp_gate.ptr, moe.shexp_gate.dtype, self.d_cur, self.d_ffn_g, m, ffn_e, h, 1.0, false, reuse_g)?;
                    self.rt.hy41_linear(0, moe.shexp_up.ptr, moe.shexp_up.dtype, self.d_cur, self.d_ffn_u, m, ffn_e, h, 1.0, false, reuse_u)?;
                    self.rt.hy41_silu_mul_clamp(0, self.d_ffn_g, self.d_ffn_u, self.d_ffn_g, m * ffn_e, 0.0)?;
                }
                self.rt.hy41_linear(0, moe.shexp_down.ptr, moe.shexp_down.dtype, self.d_ffn_g, self.d_sub_out, m, h, ffn_e, 1.0, false, false)?;
                let t_sh = if prof_moe { let _ = self.rt.sync_gpu(0); ts_sh.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
                let ts = if prof_moe { Instant::now() } else { t0 };
                self.rt.memset_gpu(0, self.d_moe_acc0 as *mut c_void, 0, m * h_lat * 4)?;
                self.rt.hy41_moe_decode_from_topk(
                    0, self.d_topk_ids, self.d_topk_w,
                    moe.d_gate_ptrs_g0, moe.d_up_ptrs_g0, moe.d_down_ptrs_g0,
                    moe.d_exp_slot_g0, 0,
                    moe.gate_dtype_gpu, moe.up_dtype_gpu, moe.down_dtype_gpu,
                    self.d_routed_in0, self.d_moe_acc0, self.d_moe_scratch0,
                    m, n_exp, k_used, h_lat, ffn_e, self.cfg.swiglu_clamp_exp,
                )?;
                let t_ep0 = if prof_moe { let _ = self.rt.sync_gpu(0); ts.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
                let t_ep1 = if prof_moe && self.has_gpu1 { let _ = self.rt.sync_gpu(1); ts_sh.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
                let ts = if prof_moe { Instant::now() } else { t0 };
                if self.has_gpu1 {
                    self.rt.reduce_gpu1_into_gpu0_f32(self.d_moe_acc0, self.d_moe_acc1, None, m * h_lat)?;
                }
                let t_red = if prof_moe { let _ = self.rt.sync_all(); ts.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
                let ts = if prof_moe { Instant::now() } else { t0 };
                self.rt.hy41_linear(0, moe.routed_up.ptr, moe.routed_up.dtype, self.d_moe_acc0, self.d_sub_out, m, h, h_lat, 1.0, true, false)?;
                if prof_moe {
                    let _ = self.rt.sync_gpu(0);
                    let t_rup = ts.elapsed().as_secs_f64() * 1000.0;
                    if moe.gate_tensor_name.starts_with("blk.10.") {
                        eprintln!(
                            "[MOE_L10 M={:3}] rtr+rdn={:.3}ms rel={:.3}ms shexp={:.3}ms ep0={:.3}ms ep1_tot={:.3}ms red={:.3}ms rup={:.3}ms | 41L_est={:.1}ms",
                            m, t_rtr, t_rel, t_sh, t_ep0, t_ep1, t_red, t_rup,
                            41.0 * (t_rtr + t_rel + (t_sh + t_ep0).max(t_ep1) + t_red + t_rup)
                        );
                    }
                }
                return Ok(());
            }
            let ts = if prof_moe { Instant::now() } else { t0 };

            if m <= 16 && !force_hmma {
                // GPU 1 Async Zero-Sync Grouped __dp4a Decode (IQ2_S_SOA 32-row/CTA + inline Q8_1!)
                if self.has_gpu1 {
                    self.rt.hy41_moe_decode_from_topk(
                        1, self.d_topk_ids1, self.d_topk_w1,
                        moe.d_gate_ptrs_g1, moe.d_up_ptrs_g1, moe.d_down_ptrs_g1,
                        moe.d_exp_slot_g1, 1,
                        moe.gate_dtype_gpu, moe.up_dtype_gpu, moe.down_dtype_gpu,
                        self.d_routed_in1, self.d_moe_acc1, self.d_moe_scratch1,
                        m, n_exp, k_used, h_lat, ffn_e, self.cfg.swiglu_clamp_exp,
                    )?;
                }
                // GPU 0 Concurrently: Local MoE + Shared Expert!
                self.rt.memset_gpu(0, self.d_moe_acc0 as *mut c_void, 0, m * h_lat * 4)?;
                self.rt.hy41_moe_decode_from_topk(
                    0, self.d_topk_ids, self.d_topk_w,
                    moe.d_gate_ptrs_g0, moe.d_up_ptrs_g0, moe.d_down_ptrs_g0,
                    moe.d_exp_slot_g0, 0,
                    moe.gate_dtype_gpu, moe.up_dtype_gpu, moe.down_dtype_gpu,
                    self.d_routed_in0, self.d_moe_acc0, self.d_moe_scratch0,
                    m, n_exp, k_used, h_lat, ffn_e, self.cfg.swiglu_clamp_exp,
                )?;
            } else if hmma_prefill_supported(moe.gate_dtype_gpu, moe.down_dtype_gpu) {
                // Single-Launch Grouped Volta HMMA.884 In-Register Dequant MoE Prefill (198 TFLOPS Dual-V100!)
                if self.has_gpu1 {
                    self.rt.moe_prefill_hmma_hy41(
                        1, self.d_topk_ids1, self.d_topk_w1,
                        moe.d_gate_ptrs_g1, moe.d_up_ptrs_g1, moe.d_down_ptrs_g1,
                        moe.d_exp_slot_g1, 1,
                        moe.gate_dtype_gpu, moe.down_dtype_gpu,
                        self.d_routed_in1, self.d_moe_acc1,
                        m, n_exp, k_used, h_lat, ffn_e, self.cfg.swiglu_clamp_exp,
                    )?;
                }
                self.rt.memset_gpu(0, self.d_moe_acc0 as *mut c_void, 0, m * h_lat * 4)?;
                self.rt.moe_prefill_hmma_hy41(
                    0, self.d_topk_ids, self.d_topk_w,
                    moe.d_gate_ptrs_g0, moe.d_up_ptrs_g0, moe.d_down_ptrs_g0,
                    moe.d_exp_slot_g0, 0,
                    moe.gate_dtype_gpu, moe.down_dtype_gpu,
                    self.d_routed_in0, self.d_moe_acc0,
                    m, n_exp, k_used, h_lat, ffn_e, self.cfg.swiglu_clamp_exp,
                )?;
            } else {
                // Fallback for non-HMMA prefill dtype
                let mut topk_ids_host = vec![0i32; m * k_used];
                let mut topk_w_host = vec![0.0f32; m * k_used];
                self.rt.memcpy_d2h(0, topk_ids_host.as_mut_ptr() as *mut c_void, self.d_topk_ids as *const c_void, m * k_used * 4)?;
                self.rt.memcpy_d2h(0, topk_w_host.as_mut_ptr() as *mut c_void, self.d_topk_w as *const c_void, m * k_used * 4)?;
                if self.has_gpu1 {
                    self.rt.hy41_moe_ep_forward(
                        1, &topk_ids_host, &topk_w_host,
                        &moe.gate_ptrs_gpu1, &moe.up_ptrs_gpu1, &moe.down_ptrs_gpu1,
                        moe.gate_dtype_gpu, moe.up_dtype_gpu, moe.down_dtype_gpu,
                        self.d_routed_in1, self.d_moe_acc1, self.d_moe_scratch1,
                        m, n_exp, k_used, h_lat, ffn_e, self.cfg.swiglu_clamp_exp,
                    )?;
                }
                self.rt.memset_gpu(0, self.d_moe_acc0 as *mut c_void, 0, m * h_lat * 4)?;
                self.rt.hy41_moe_ep_forward(
                    0, &topk_ids_host, &topk_w_host,
                    &moe.gate_ptrs_gpu0, &moe.up_ptrs_gpu0, &moe.down_ptrs_gpu0,
                    moe.gate_dtype_gpu, moe.up_dtype_gpu, moe.down_dtype_gpu,
                    self.d_routed_in0, self.d_moe_acc0, self.d_moe_scratch0,
                    m, n_exp, k_used, h_lat, ffn_e, self.cfg.swiglu_clamp_exp,
                )?;
            }
            let t_ep0 = if prof_moe { let _ = self.rt.sync_gpu(0); ts.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
            let t_ep1 = if prof_moe && self.has_gpu1 { let _ = self.rt.sync_gpu(1); ts.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
            let ts = if prof_moe { Instant::now() } else { t0 };

            // Shared Expert (3072 -> 1536 -> 3072, NOT clamped) on GPU 0 while GPU 1 finishes!
            if m == 1 && moe.shexp_gate.dtype == TensorDType::Q8_0Soa && moe.shexp_up.dtype == TensorDType::Q8_0Soa {
                self.rt.shexp_m1_gate_up_silu_q8_soa(0, moe.shexp_gate.ptr, moe.shexp_up.ptr, self.d_cur, self.d_ffn_g, h, ffn_e)?;
            } else {
                let reuse_u = moe.shexp_up.dtype == moe.shexp_gate.dtype;
                self.rt.hy41_linear(0, moe.shexp_gate.ptr, moe.shexp_gate.dtype, self.d_cur, self.d_ffn_g, m, ffn_e, h, 1.0, false, false)?;
                self.rt.hy41_linear(0, moe.shexp_up.ptr, moe.shexp_up.dtype, self.d_cur, self.d_ffn_u, m, ffn_e, h, 1.0, false, reuse_u)?;
                self.rt.hy41_silu_mul_clamp(0, self.d_ffn_g, self.d_ffn_u, self.d_ffn_g, m * ffn_e, 0.0)?;
            }
            self.rt.hy41_linear(0, moe.shexp_down.ptr, moe.shexp_down.dtype, self.d_ffn_g, self.d_sub_out, m, h, ffn_e, 1.0, false, false)?;
            let t_sh = if prof_moe { let _ = self.rt.sync_gpu(0); ts.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
            let ts = if prof_moe { Instant::now() } else { t0 };

            if self.has_gpu1 {
                self.rt.reduce_gpu1_into_gpu0_f32(self.d_moe_acc0, self.d_moe_acc1, None, m * h_lat)?;
            }
            let t_red = if prof_moe { let _ = self.rt.sync_all(); ts.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
            let ts = if prof_moe { Instant::now() } else { t0 };
            self.rt.hy41_linear(0, moe.routed_up.ptr, moe.routed_up.dtype, self.d_moe_acc0, self.d_sub_out, m, h, h_lat, 1.0, true, false)?;
            if prof_moe {
                let _ = self.rt.sync_gpu(0);
                let t_rup = ts.elapsed().as_secs_f64() * 1000.0;
                if moe.gate_tensor_name.starts_with("blk.10.") {
                    eprintln!(
                        "[MOE_L10 M={:3}] rtr+rdn={:.3}ms rel={:.3}ms ep0={:.3}ms ep1={:.3}ms shexp={:.3}ms red={:.3}ms rup={:.3}ms | 41L_est={:.1}ms",
                        m, t_rtr, t_rel, t_ep0, t_ep1, t_sh, t_red, t_rup,
                        41.0 * (t_rtr + t_rel + t_ep0.max(t_ep1) + t_sh + t_red + t_rup)
                    );
                }
            }
            return Ok(());
        }

        // 3. Cold-Expert Overflow Fallback (ONLY used when quant > 63.46 GiB HBM2, e.g. NKQ-Q3_K_M!)
        let mut topk_ids_host = vec![0i32; m * k_used];
        let mut topk_w_host = vec![0.0f32; m * k_used];
        self.rt.memcpy_d2h(0, topk_ids_host.as_mut_ptr() as *mut c_void, self.d_topk_ids as *const c_void, m * k_used * 4)?;
        self.rt.memcpy_d2h(0, topk_w_host.as_mut_ptr() as *mut c_void, self.d_topk_w as *const c_void, m * k_used * 4)?;
        if self.has_gpu1 {
            self.rt.hy41_bcast_gpu0_to_gpu1(self.d_routed_in0, self.d_routed_in1, m * h_lat)?;
            self.rt.memset_gpu(1, self.d_moe_acc1 as *mut c_void, 0, m * h_lat * 4)?;
            self.rt.hy41_moe_ep_forward(
                1, &topk_ids_host, &topk_w_host,
                &moe.gate_ptrs_gpu1, &moe.up_ptrs_gpu1, &moe.down_ptrs_gpu1,
                moe.gate_dtype, moe.up_dtype, moe.down_dtype,
                self.d_routed_in1, self.d_moe_acc1, self.d_moe_scratch1,
                m, n_exp, k_used, h_lat, ffn_e, self.cfg.swiglu_clamp_exp,
            )?;
        }
        self.rt.memset_gpu(0, self.d_moe_acc0 as *mut c_void, 0, m * h_lat * 4)?;
        self.rt.hy41_moe_ep_forward(
            0, &topk_ids_host, &topk_w_host,
            &moe.gate_ptrs_gpu0, &moe.up_ptrs_gpu0, &moe.down_ptrs_gpu0,
            moe.gate_dtype, moe.up_dtype, moe.down_dtype,
            self.d_routed_in0, self.d_moe_acc0, self.d_moe_scratch0,
            m, n_exp, k_used, h_lat, ffn_e, self.cfg.swiglu_clamp_exp,
        )?;
        let mut cold_unique: Vec<usize> = Vec::new();
        for &eid_i in &topk_ids_host {
            let e = eid_i as usize;
            if e < n_exp && moe.cold_eids[e] && !cold_unique.contains(&e) {
                cold_unique.push(e);
            }
        }
        if !cold_unique.is_empty() {
            let gate_raw = self.arch.tensor_bytes(&moe.gate_tensor_name)?;
            let up_raw = self.arch.tensor_bytes(&moe.up_tensor_name)?;
            let down_raw = self.arch.tensor_bytes(&moe.down_tensor_name)?;
            let mut tmp_g = vec![std::ptr::null(); n_exp];
            let mut tmp_u = vec![std::ptr::null(); n_exp];
            let mut tmp_d = vec![std::ptr::null(); n_exp];
            for e in cold_unique {
                let go = e * moe.gate_exp_bytes;
                let uo = e * moe.up_exp_bytes;
                let doff = e * moe.down_exp_bytes;
                self.rt.memcpy_h2d(0, self.d_cold_gate, gate_raw[go..].as_ptr() as *const c_void, moe.gate_exp_bytes, false)?;
                self.rt.memcpy_h2d(0, self.d_cold_up, up_raw[uo..].as_ptr() as *const c_void, moe.up_exp_bytes, false)?;
                self.rt.memcpy_h2d(0, self.d_cold_down, down_raw[doff..].as_ptr() as *const c_void, moe.down_exp_bytes, false)?;
                tmp_g[e] = self.d_cold_gate as *const c_void;
                tmp_u[e] = self.d_cold_up as *const c_void;
                tmp_d[e] = self.d_cold_down as *const c_void;
                self.rt.hy41_moe_ep_forward(
                    0, &topk_ids_host, &topk_w_host,
                    &tmp_g, &tmp_u, &tmp_d,
                    moe.gate_dtype, moe.up_dtype, moe.down_dtype,
                    self.d_routed_in0, self.d_moe_acc0, self.d_moe_scratch0,
                    m, n_exp, k_used, h_lat, ffn_e, self.cfg.swiglu_clamp_exp,
                )?;
                tmp_g[e] = std::ptr::null();
                tmp_u[e] = std::ptr::null();
                tmp_d[e] = std::ptr::null();
            }
        }
        let reuse_u = moe.shexp_up.dtype == moe.shexp_gate.dtype;
        self.rt.hy41_linear(0, moe.shexp_gate.ptr, moe.shexp_gate.dtype, self.d_cur, self.d_ffn_g, m, ffn_e, h, 1.0, false, false)?;
        self.rt.hy41_linear(0, moe.shexp_up.ptr, moe.shexp_up.dtype, self.d_cur, self.d_ffn_u, m, ffn_e, h, 1.0, false, reuse_u)?;
        self.rt.hy41_silu_mul_clamp(0, self.d_ffn_g, self.d_ffn_u, self.d_ffn_g, m * ffn_e, 0.0)?;
        self.rt.hy41_linear(0, moe.shexp_down.ptr, moe.shexp_down.dtype, self.d_ffn_g, self.d_sub_out, m, h, ffn_e, 1.0, false, false)?;
        if self.has_gpu1 {
            self.rt.hy41_reduce_gpu1_into_gpu0(self.d_moe_acc0, self.d_moe_acc1, m * h_lat)?;
        }
        self.rt.hy41_linear(0, moe.routed_up.ptr, moe.routed_up.dtype, self.d_moe_acc0, self.d_sub_out, m, h, h_lat, 1.0, true, false)?;
        Ok(())
    }

    /// v17.0 Sub-Chunked Layer-Major `M <= 2048` LatentMoE Execution:
    /// Runs Router + `routed_down` + Dual-V100 EP=2 `HMMA.884` MoE (`64` tok/expert -> 100% BM=64 saturation,
    /// `4x` fewer HBM2 weight reads!) + `routed_up` ONCE over all `M` tokens, while executing Shared Expert
    /// in `512`-token sub-chunks inside `d_ffn_g/u` (ZERO extra Shared-Expert VRAM!).
    fn run_latent_moe_layer_lm(&self, moe: &Hy41LatentMoE, m: usize) -> Result<()> {
        let h = self.cfg.embedding_length;
        let h_lat = self.cfg.expert_latent_len;
        let ffn_e = self.cfg.expert_ffn_len;
        let k_used = self.cfg.expert_used_count;
        let n_exp = self.cfg.expert_count;

        // 1. Router (3072 -> 512) + Top-16 + Latent Down (3072 -> 1536) across ALL `m` tokens!
        self.rt.hy41_linear(0, moe.gate_inp.ptr, moe.gate_inp.dtype, self.d_cur, self.d_router_logits, m, n_exp, h, 1.0, false, false)?;
        self.rt.hy41_moe_router_top16(
            0, self.d_router_logits, moe.exp_probs_b.ptr as *const f32,
            self.d_topk_ids, self.d_topk_w, m, n_exp, k_used,
            self.cfg.expert_weights_scale, self.cfg.expert_weights_norm,
        )?;
        self.rt.hy41_linear(0, moe.routed_down.ptr, moe.routed_down.dtype, self.d_cur, self.d_routed_in0, m, h_lat, h, 1.0, false, false)?;

        // 2. Async relay GPU 0 -> GPU 1 + Dual-V100 EP=2 HMMA.884 MoE over ALL `m <= 2048` tokens!
        if self.has_gpu1 {
            self.rt.relay_hidden_and_topk_start(
                self.d_routed_in0, m * h_lat,
                self.d_topk_ids, self.d_topk_w, m * k_used,
                false,
            )?;
            self.rt.relay_hidden_and_topk_finish(
                self.d_routed_in1, m * h_lat,
                self.d_topk_ids1, self.d_topk_w1, m * k_used,
            )?;
            self.rt.memset_gpu(1, self.d_moe_acc1 as *mut c_void, 0, m * h_lat * 4)?;
            self.rt.moe_prefill_hmma_hy41(
                1, self.d_topk_ids1, self.d_topk_w1,
                moe.d_gate_ptrs_g1, moe.d_up_ptrs_g1, moe.d_down_ptrs_g1,
                moe.d_exp_slot_g1, 1,
                moe.gate_dtype_gpu, moe.down_dtype_gpu,
                self.d_routed_in1, self.d_moe_acc1,
                m, n_exp, k_used, h_lat, ffn_e, self.cfg.swiglu_clamp_exp,
            )?;
        }
        self.rt.memset_gpu(0, self.d_moe_acc0 as *mut c_void, 0, m * h_lat * 4)?;
        self.rt.moe_prefill_hmma_hy41(
            0, self.d_topk_ids, self.d_topk_w,
            moe.d_gate_ptrs_g0, moe.d_up_ptrs_g0, moe.d_down_ptrs_g0,
            moe.d_exp_slot_g0, 0,
            moe.gate_dtype_gpu, moe.down_dtype_gpu,
            self.d_routed_in0, self.d_moe_acc0,
            m, n_exp, k_used, h_lat, ffn_e, self.cfg.swiglu_clamp_exp,
        )?;

        // 3. Shared Expert in 512-token sub-chunks on GPU 0 while GPU 1 finishes EP=1!
        let reuse_u = moe.shexp_up.dtype == moe.shexp_gate.dtype;
        let mut s = 0usize;
        while s < m {
            let cm = (m - s).min(self.max_chunk);
            let cur_s = unsafe { self.d_cur.add(s * h) };
            let out_s = unsafe { self.d_sub_out.add(s * h) };
            self.rt.hy41_linear(0, moe.shexp_gate.ptr, moe.shexp_gate.dtype, cur_s, self.d_ffn_g, cm, ffn_e, h, 1.0, false, false)?;
            self.rt.hy41_linear(0, moe.shexp_up.ptr, moe.shexp_up.dtype, cur_s, self.d_ffn_u, cm, ffn_e, h, 1.0, false, reuse_u)?;
            self.rt.hy41_silu_mul_clamp(0, self.d_ffn_g, self.d_ffn_u, self.d_ffn_g, cm * ffn_e, 0.0)?;
            self.rt.hy41_linear(0, moe.shexp_down.ptr, moe.shexp_down.dtype, self.d_ffn_g, out_s, cm, h, ffn_e, 1.0, false, false)?;
            s += cm;
        }

        // 4. Reduce GPU 1 -> GPU 0 + Fused `routed_up` across ALL `m` tokens!
        if self.has_gpu1 {
            self.rt.reduce_gpu1_into_gpu0_f32(self.d_moe_acc0, self.d_moe_acc1, None, m * h_lat)?;
        }
        self.rt.hy41_linear(0, moe.routed_up.ptr, moe.routed_up.dtype, self.d_moe_acc0, self.d_sub_out, m, h, h_lat, 1.0, true, false)?;
        Ok(())
    }

    /// v17.0 Sub-Chunked Layer-Major Prefill (`512 < M <= 2048`):
    /// - Engram & TP2-MLA Attention execute in `512`-token causal sub-chunks (0 extra Attention VRAM!);
    /// - Routed LatentMoE executes ONCE across ALL `M` tokens per layer (4x fewer 42 GiB MoE weight reads +
    ///   100% full `BM=64` Volta Tensor Core tiles!). 100% mathematically lossless vs 512-chunk prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_major_prefill_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        n_logits: usize,
        visual_embeds: Option<&[f32]>,
        img_pad_id: u32,
        vis_cursor: &mut usize,
    ) -> Result<()> {
        let m = tokens.len();
        if m == 0 {
            return Ok(());
        }
        if m <= self.max_chunk || m > self.moe_chunk {
            return self.forward_chunk_slot_with_embeds(slot, tokens, start_pos, n_logits, visual_embeds, img_pad_id, vis_cursor);
        }
        if slot >= self.kv_slots.len() {
            return Err(QdError::InvalidArg(format!("Invalid slot {}", slot)));
        }
        if start_pos + m > self.slot_ctx {
            return Err(QdError::ContextExceeded { requested: start_pos + m, limit: self.slot_ctx });
        }

        // Record tokens in slot history (masking image pads as -1 for Engram)
        {
            let seq = &mut self.kv_slots[slot].seq_tokens;
            if seq.len() < start_pos + m {
                seq.resize(start_pos + m, -1);
            }
            for (i, &t) in tokens.iter().enumerate() {
                seq[start_pos + i] = if visual_embeds.is_some() && t == img_pad_id { -1 } else { t as i32 };
            }
        }

        let h = self.cfg.embedding_length;
        let hc = self.cfg.hc_count;
        let hc_dim = self.cfg.hc_total_dim();
        let eps = self.cfg.rms_norm_eps;
        let kv_rank = self.cfg.kv_lora_rank;
        let rot = self.cfg.rope_dim;
        let nope = self.cfg.nope_dim();
        let v_dim = self.cfg.value_length_mla;
        let kq_scale = 1.0f32 / ((nope + rot) as f32).sqrt();

        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let pos_i32: Vec<i32> = (start_pos..start_pos + m).map(|p| p as i32).collect();
        self.rt.memcpy_h2d(0, self.d_tok_ids as *mut c_void, tok_i32.as_ptr() as *const c_void, m * 4, false)?;
        self.rt.memcpy_h2d(0, self.d_pos as *mut c_void, pos_i32.as_ptr() as *const c_void, m * 4, false)?;

        // Overlapped CPU Engram gather across all 4 modules for all `m` tokens!
        let engram_tbl = self.engram_table();
        let seq_slice: &[i32] = &self.kv_slots[slot].seq_tokens;
        let n_cols = self.cfg.ple_n_cols();
        let head_dim = self.cfg.ple_head_dim;
        let eng_row_dim = n_cols * head_dim;

        std::thread::scope(|scope| -> Result<()> {
            let mut eng_h0 = engram_tbl.as_ref().map(|tbl| {
                scope.spawn(move || tbl.gather_single_module(0, seq_slice, start_pos, m))
            });
            let mut eng_h13 = engram_tbl.as_ref().map(|tbl| {
                scope.spawn(move || {
                    let mut v = Vec::with_capacity(3);
                    for e in 1..tbl.n_modules {
                        v.push(tbl.gather_single_module(e, seq_slice, start_pos, m));
                    }
                    v
                })
            });
            let mut engram_data: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(4);

            // 1. Sub-chunked Embed (+ optional SigLIP2 splicing) + iHC init -> d_h4[0..m]
            let mut s = 0usize;
            while s < m {
                let cm = (m - s).min(self.max_chunk);
                let ids_s = unsafe { self.d_tok_ids.add(s) };
                let h4_s = unsafe { self.d_h4.add(s * hc_dim) };
                self.rt.hy41_embed_lookup(0, self.token_embd.ptr, self.token_embd.dtype, ids_s, self.d_emb, cm, h)?;
                if let Some(vis) = visual_embeds {
                    for (i, &t) in tokens[s..s + cm].iter().enumerate() {
                        if t == img_pad_id {
                            let off = *vis_cursor * h;
                            if off + h <= vis.len() {
                                let dst = unsafe { self.d_emb.add(i * h) } as *mut c_void;
                                self.rt.memcpy_h2d(0, dst, vis[off..off + h].as_ptr() as *const c_void, h * 4, false)?;
                            }
                            *vis_cursor += 1;
                        }
                    }
                }
                self.rt.hy41_hc_init(0, self.d_emb, h4_s, cm, hc, h)?;
                s += cm;
            }

            // 2. 42 Transformer Blocks (Sub-chunked 512 Attention + Layer-Major 2048 MoE!)
            for l in 0..self.cfg.block_count {
                let lyr = &self.layers[l];
                if l == 1 {
                    if let Some(jh) = eng_h0.take() {
                        if let Ok(d0) = jh.join() { engram_data.push(d0); }
                    }
                } else if l == 11 {
                    if let Some(jh) = eng_h13.take() {
                        if let Ok(d13) = jh.join() { engram_data.extend(d13); }
                    }
                }

                let kv_cache = if lyr.is_swa {
                    self.kv_slots[slot].swa_kv_caches[lyr.swa_idx.unwrap()]
                } else {
                    self.kv_slots[slot].dsa_kv_caches[lyr.dsa_idx.unwrap()]
                };

                // 2A+2B+2C+2D: 512-token causal sub-chunks for Engram, iHC-Attn, TP2-MLA, Post-Attn, and iHC-FFN-pre!
                let mut s = 0usize;
                while s < m {
                    let cm = (m - s).min(self.max_chunk);
                    let sub_start = start_pos + s;
                    let h4_s = unsafe { self.d_h4.add(s * hc_dim) };
                    let cur_s = unsafe { self.d_cur.add(s * h) };
                    let sub_out_s = unsafe { self.d_sub_out.add(s * h) };
                    let hc_post_s = unsafe { self.d_hc_post.add(s * hc) };
                    let pos_s = unsafe { self.d_pos.add(s) };

                    // Optional Engram slice
                    if let (Some(e_idx), Some(ref eng_w)) = (lyr.engram_idx, &lyr.engram) {
                        if let Some((ref rows_h, ref valid_h)) = engram_data.get(e_idx) {
                            let r_off = s * eng_row_dim;
                            let v_off = s * n_cols;
                            self.rt.memcpy_h2d(0, self.d_eng_rows as *mut c_void, rows_h[r_off..r_off + cm * eng_row_dim].as_ptr() as *const c_void, cm * eng_row_dim * 4, false)?;
                            self.rt.memcpy_h2d(0, self.d_eng_valid as *mut c_void, valid_h[v_off..v_off + cm * n_cols].as_ptr() as *const c_void, cm * n_cols * 4, false)?;
                            self.rt.hy41_engram_pre_norm(0, self.d_eng_rows, eng_w.engram_lookup_norm.ptr as *const f32, self.d_eng_valid, self.d_eng_normed, cm, n_cols, head_dim)?;
                            self.rt.hy41_linear(0, eng_w.engram_kv.ptr, eng_w.engram_kv.dtype, self.d_eng_normed, self.d_eng_kv, cm, (hc + 1) * h, eng_row_dim, 1.0, false, false)?;
                            self.rt.hy41_engram_fuse_delta(
                                0, h4_s, self.d_eng_kv,
                                eng_w.engram_kv_b.ptr as *const f32,
                                eng_w.engram_gate.ptr as *const f32,
                                eng_w.engram_pre_gamma.ptr as *const f32,
                                eng_w.engram_hc_scale.ptr as *const f32,
                                self.d_eng_valid, cm, hc, h, n_cols,
                            )?;
                        }
                    }

                    // iHC Attn pre-mix + RMSNorm
                    self.rt.hy41_rmsnorm(0, h4_s, std::ptr::null(), self.d_h4_norm, cm, hc_dim, eps)?;
                    self.rt.hy41_linear(0, lyr.hc_attn_fn.ptr, lyr.hc_attn_fn.dtype, self.d_h4_norm, self.d_hc_mixes, cm, 2 * hc, hc_dim, 1.0, false, false)?;
                    self.rt.hy41_hc_pre_reduce_rmsnorm(0, h4_s, self.d_hc_mixes, lyr.hc_attn_scale.ptr as *const f32, lyr.hc_attn_base.ptr as *const f32, lyr.attn_norm.ptr as *const f32, cur_s, hc_post_s, cm, hc, h, self.cfg.hc_eps, self.cfg.hc_magnitude, eps)?;

                    // TP2-MLA or single-GPU MLA on sub-chunk `cm <= 512` (v18.0: 3D M-RoPE + Q8_0 Pool Cache + 1M Host-RAM DSA KV!)
                    let (mrope0, mrope1) = self.upload_mrope_chunk(slot, sub_start, cm)?;
                    let base_kv_mode = if lyr.is_swa { 1 } else if self.dsa_kv_q8 { 4 } else { 0 };
                    let is_host_dsa = !lyr.is_swa && self.host_dsa_kv;
                    let write_kv_mode = if is_host_dsa { base_kv_mode | 8 } else { base_kv_mode };
                    let mut attn_kv_mode = base_kv_mode;
                    let mut attn_kv_g0 = kv_cache;
                    let mut attn_kv_g1 = if let Some(_) = lyr.mla_g1 {
                        if lyr.is_swa { self.kv_slots[slot].swa_kv_caches_g1[lyr.swa_idx.unwrap()] } else { self.kv_slots[slot].dsa_kv_caches_g1[lyr.dsa_idx.unwrap()] }
                    } else { std::ptr::null_mut() };

                    if let Some(ref g1) = lyr.mla_g1 {
                        let nh0 = lyr.n_heads_g0;
                        let nh1 = lyr.n_heads_g1;
                        self.rt.memcpy_h2d(1, self.d_pos1 as *mut c_void, pos_i32[s..s + cm].as_ptr() as *const c_void, cm * 4, false)?;
                        self.rt.hy41_relay_f32_g0_to_g1(cur_s, self.d_cur1, cm * h)?;

                        // GPU 1 pre-attention
                        let r1_kv = g1.wkv_a_mqa.dtype == g1.wq_a.dtype;
                        let r1_gt = g1.wqkv_gate.dtype == g1.wq_a.dtype;
                        self.rt.hy41_linear(1, g1.wq_a.ptr, g1.wq_a.dtype, self.d_cur1, self.d_qr1, cm, self.cfg.q_lora_rank, h, 1.0, false, false)?;
                        if !is_host_dsa {
                            self.rt.hy41_linear(1, g1.wkv_a_mqa.ptr, g1.wkv_a_mqa.dtype, self.d_cur1, self.d_kv_a1, cm, kv_rank + rot, h, 1.0, false, r1_kv)?;
                        }
                        self.rt.hy41_linear(1, g1.wqkv_gate.ptr, g1.wqkv_gate.dtype, self.d_cur1, self.d_attn_gate1, cm, nh1 * v_dim, h, 1.0, false, r1_gt)?;
                        self.rt.hy41_rmsnorm(1, self.d_qr1, g1.attn_q_a_norm.ptr as *const f32, self.d_qr1, cm, self.cfg.q_lora_rank, eps)?;
                        self.rt.hy41_linear(1, g1.wq_b.ptr, g1.wq_b.dtype, self.d_qr1, self.d_q_full1, cm, nh1 * self.cfg.key_length_mla, self.cfg.q_lora_rank, 1.0, false, false)?;
                        self.rt.hy41_split_q_and_mrope(1, self.d_q_full1, self.d_q_nope_hm1, self.d_q_pe1, self.d_pos1, mrope1, cm, nh1, nope, rot, lyr.freq_base)?;
                        self.rt.hy41_mla_absorb_q(1, self.d_q_nope_hm1, self.d_q_pe1, g1.wk_b.ptr, g1.wk_b.dtype, self.d_q_cur1, cm, nh1, nope, kv_rank, rot)?;
                        if !is_host_dsa {
                            self.rt.hy41_kv_norm_mrope_write_fp16(1, self.d_kv_a1, g1.attn_kv_a_norm.ptr as *const f32, attn_kv_g1, self.d_pos1, mrope1, cm, kv_rank, rot, eps, lyr.freq_base, base_kv_mode, self.cfg.sliding_window)?;
                        }

                        // GPU 0 pre-attention
                        let r0_kv = lyr.wkv_a_mqa.dtype == lyr.wq_a.dtype;
                        let r0_gt = lyr.wqkv_gate.dtype == lyr.wq_a.dtype;
                        self.rt.hy41_linear(0, lyr.wq_a.ptr, lyr.wq_a.dtype, cur_s, self.d_qr, cm, self.cfg.q_lora_rank, h, 1.0, false, false)?;
                        self.rt.hy41_linear(0, lyr.wkv_a_mqa.ptr, lyr.wkv_a_mqa.dtype, cur_s, self.d_kv_a, cm, kv_rank + rot, h, 1.0, false, r0_kv)?;
                        self.rt.hy41_linear(0, lyr.wqkv_gate.ptr, lyr.wqkv_gate.dtype, cur_s, self.d_attn_gate, cm, nh0 * v_dim, h, 1.0, false, r0_gt)?;
                        self.rt.hy41_rmsnorm(0, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, cm, self.cfg.q_lora_rank, eps)?;
                        self.rt.hy41_linear(0, lyr.wq_b.ptr, lyr.wq_b.dtype, self.d_qr, self.d_q_full, cm, nh0 * self.cfg.key_length_mla, self.cfg.q_lora_rank, 1.0, false, false)?;
                        self.rt.hy41_split_q_and_mrope(0, self.d_q_full, self.d_q_nope_hm, self.d_q_pe, pos_s, mrope0, cm, nh0, nope, rot, lyr.freq_base)?;
                        self.rt.hy41_mla_absorb_q(0, self.d_q_nope_hm, self.d_q_pe, lyr.wk_b.ptr, lyr.wk_b.dtype, self.d_q_cur, cm, nh0, nope, kv_rank, rot)?;
                        let kv_write_dst = if is_host_dsa { self.d_dsa_write_g0 } else { kv_cache };
                        self.rt.hy41_kv_norm_mrope_write_fp16(0, self.d_kv_a, lyr.attn_kv_a_norm.ptr as *const f32, kv_write_dst, pos_s, mrope0, cm, kv_rank, rot, eps, lyr.freq_base, write_kv_mode, self.cfg.sliding_window)?;
                        if is_host_dsa {
                            let d_idx = lyr.dsa_idx.unwrap();
                            let dst_host = unsafe { (self.kv_slots[slot].dsa_kv_host[d_idx] as *mut u8).add(sub_start * 704) as *mut c_void };
                            self.rt.memcpy_d2h(0, dst_host, self.d_dsa_write_g0 as *const c_void, cm * 704)?;
                        }

                        let mut sel_ptr: *const i32 = std::ptr::null();
                        let mut sel_ptr1: *const i32 = std::ptr::null();
                        if let (Some(d_idx), Some(ref idx_w)) = (lyr.dsa_idx, &lyr.indexer) {
                            let tail_buf = self.kv_slots[slot].dsa_tail_bufs[d_idx];
                            let pool_cache = self.kv_slots[slot].dsa_pool_caches[d_idx];
                            let idim = self.cfg.indexer_key_len;
                            let ih = self.cfg.indexer_heads;
                            self.rt.hy41_linear(0, idx_w.attn_k.ptr, idx_w.attn_k.dtype, cur_s, self.d_idx_k, cm, idim, h, 1.0, false, false)?;
                            self.rt.hy41_rmsnorm(0, self.d_idx_k, idx_w.k_norm.ptr as *const f32, self.d_idx_k, cm, idim, eps)?;
                            self.rt.hy41_linear(0, idx_w.comp_value.ptr, idx_w.comp_value.dtype, self.d_idx_k, self.d_idx_iv, cm, idim, idim, 1.0, false, false)?;
                            self.rt.hy41_linear(0, idx_w.comp_gate.ptr, idx_w.comp_gate.dtype, self.d_idx_k, self.d_idx_ig, cm, idim, idim, 1.0, false, false)?;
                            self.rt.hy41_indexer_pool_write(
                                0, self.d_idx_iv, self.d_idx_ig, tail_buf, pool_cache,
                                idx_w.comp_ape.ptr as *const f32, idx_w.comp_norm.ptr as *const f32,
                                pos_s, cm, idim, rot, self.cfg.indexer_kpool, eps, lyr.freq_base,
                            )?;
                            let total_kv = sub_start + cm;
                            if is_host_dsa || total_kv > self.cfg.indexer_top_k {
                                if total_kv > self.cfg.indexer_top_k {
                                    self.rt.hy41_linear(0, idx_w.attn_q_b.ptr, idx_w.attn_q_b.dtype, self.d_qr, self.d_idx_q, cm, ih * idim, self.cfg.q_lora_rank, 1.0, false, false)?;
                                    self.rt.hy41_linear(0, idx_w.proj.ptr, idx_w.proj.dtype, cur_s, self.d_idx_w, cm, ih, h, 1.0, false, false)?;
                                }
                                if is_host_dsa {
                                    let mut h_sel = vec![-1i32; cm * self.cfg.indexer_top_k];
                                    self.rt.hy41_indexer_select_pooled(
                                        0, self.d_idx_q, self.d_idx_w, pool_cache,
                                        pos_s, std::ptr::null_mut(), h_sel.as_mut_ptr(),
                                        cm, total_kv, ih, idim, rot, self.cfg.indexer_kpool, self.cfg.indexer_top_k, lyr.freq_base,
                                    )?;
                                    let _ = self.rt.hy41_host_kv_gather_pack(
                                        self.kv_slots[slot].dsa_kv_host[d_idx] as *const c_void,
                                        self.h_dsa_stage_q8, self.d_dsa_stage_g0, self.d_dsa_stage_g1,
                                        h_sel.as_ptr(), self.d_idx_sel, self.d_idx_sel1,
                                        cm, self.cfg.indexer_top_k, 16384,
                                    )?;
                                    attn_kv_g0 = self.d_dsa_stage_g0;
                                    attn_kv_g1 = self.d_dsa_stage_g1;
                                    attn_kv_mode = base_kv_mode | 16;
                                } else {
                                    self.rt.hy41_indexer_select_pooled(
                                        0, self.d_idx_q, self.d_idx_w, pool_cache,
                                        pos_s, self.d_idx_sel, std::ptr::null_mut(),
                                        cm, total_kv, ih, idim, rot, self.cfg.indexer_kpool, self.cfg.indexer_top_k, lyr.freq_base,
                                    )?;
                                    self.rt.hy41_relay_i32_g0_to_g1(self.d_idx_sel, self.d_idx_sel1, cm * self.cfg.indexer_top_k)?;
                                }
                                sel_ptr = self.d_idx_sel;
                                sel_ptr1 = self.d_idx_sel1;
                            }
                        }

                        let n_sel_arg = if sel_ptr.is_null() && cm >= 16 { -(sub_start as i32 + 1) } else { self.cfg.indexer_top_k as i32 };
                        self.rt.hy41_mla_attn_ex(1, self.d_q_cur1, attn_kv_g1, g1.attn_sinks.ptr as *const f32, self.d_pos1, sel_ptr1, n_sel_arg, self.d_attn_lat1, cm, nh1, kv_rank, rot, kq_scale, attn_kv_mode, self.cfg.sliding_window)?;
                        self.rt.hy41_mla_unabsorb_v(1, self.d_attn_lat1, g1.wv_b.ptr, g1.wv_b.dtype, self.d_attn_out1, cm, nh1, kv_rank, v_dim)?;
                        self.rt.hy41_sigmoid_mul(1, self.d_attn_out1, self.d_attn_gate1, cm * nh1 * v_dim)?;
                        self.rt.hy41_linear(1, g1.wo.ptr, g1.wo.dtype, self.d_attn_out1, self.d_sub_out1, cm, h, nh1 * v_dim, 1.0, false, false)?;

                        self.rt.hy41_mla_attn_ex(0, self.d_q_cur, attn_kv_g0, lyr.attn_sinks.ptr as *const f32, pos_s, sel_ptr, n_sel_arg, self.d_attn_lat, cm, nh0, kv_rank, rot, kq_scale, attn_kv_mode, self.cfg.sliding_window)?;
                        self.rt.hy41_mla_unabsorb_v(0, self.d_attn_lat, lyr.wv_b.ptr, lyr.wv_b.dtype, self.d_attn_out, cm, nh0, kv_rank, v_dim)?;
                        self.rt.hy41_sigmoid_mul(0, self.d_attn_out, self.d_attn_gate, cm * nh0 * v_dim)?;
                        self.rt.hy41_linear(0, lyr.wo.ptr, lyr.wo.dtype, self.d_attn_out, sub_out_s, cm, h, nh0 * v_dim, 1.0, false, false)?;

                        self.rt.hy41_reduce_f32_g1_to_g0(sub_out_s, self.d_sub_out1, cm * h)?;
                        self.rt.hy41_rmsnorm_hc_post_add(0, h4_s, sub_out_s, lyr.attn_post_norm.ptr as *const f32, hc_post_s, cm, hc, h, eps)?;
                    } else {
                        let nh = lyr.n_heads;
                        self.rt.hy41_linear(0, lyr.wq_a.ptr, lyr.wq_a.dtype, cur_s, self.d_qr, cm, self.cfg.q_lora_rank, h, 1.0, false, false)?;
                        self.rt.hy41_rmsnorm(0, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, cm, self.cfg.q_lora_rank, eps)?;
                        self.rt.hy41_linear(0, lyr.wq_b.ptr, lyr.wq_b.dtype, self.d_qr, self.d_q_full, cm, nh * self.cfg.key_length_mla, self.cfg.q_lora_rank, 1.0, false, false)?;
                        self.rt.hy41_split_q_and_mrope(0, self.d_q_full, self.d_q_nope_hm, self.d_q_pe, pos_s, mrope0, cm, nh, nope, rot, lyr.freq_base)?;
                        self.rt.hy41_mla_absorb_q(0, self.d_q_nope_hm, self.d_q_pe, lyr.wk_b.ptr, lyr.wk_b.dtype, self.d_q_cur, cm, nh, nope, kv_rank, rot)?;
                        self.rt.hy41_linear(0, lyr.wkv_a_mqa.ptr, lyr.wkv_a_mqa.dtype, cur_s, self.d_kv_a, cm, kv_rank + rot, h, 1.0, false, false)?;
                        let kv_write_dst = if is_host_dsa { self.d_dsa_write_g0 } else { kv_cache };
                        self.rt.hy41_kv_norm_mrope_write_fp16(0, self.d_kv_a, lyr.attn_kv_a_norm.ptr as *const f32, kv_write_dst, pos_s, mrope0, cm, kv_rank, rot, eps, lyr.freq_base, write_kv_mode, self.cfg.sliding_window)?;
                        if is_host_dsa {
                            let d_idx = lyr.dsa_idx.unwrap();
                            let dst_host = unsafe { (self.kv_slots[slot].dsa_kv_host[d_idx] as *mut u8).add(sub_start * 704) as *mut c_void };
                            self.rt.memcpy_d2h(0, dst_host, self.d_dsa_write_g0 as *const c_void, cm * 704)?;
                        }
                        let mut sel_ptr: *const i32 = std::ptr::null();
                        if let (Some(d_idx), Some(ref idx_w)) = (lyr.dsa_idx, &lyr.indexer) {
                            let tail_buf = self.kv_slots[slot].dsa_tail_bufs[d_idx];
                            let pool_cache = self.kv_slots[slot].dsa_pool_caches[d_idx];
                            let idim = self.cfg.indexer_key_len;
                            let ih = self.cfg.indexer_heads;
                            self.rt.hy41_linear(0, idx_w.attn_k.ptr, idx_w.attn_k.dtype, cur_s, self.d_idx_k, cm, idim, h, 1.0, false, false)?;
                            self.rt.hy41_rmsnorm(0, self.d_idx_k, idx_w.k_norm.ptr as *const f32, self.d_idx_k, cm, idim, eps)?;
                            self.rt.hy41_linear(0, idx_w.comp_value.ptr, idx_w.comp_value.dtype, self.d_idx_k, self.d_idx_iv, cm, idim, idim, 1.0, false, false)?;
                            self.rt.hy41_linear(0, idx_w.comp_gate.ptr, idx_w.comp_gate.dtype, self.d_idx_k, self.d_idx_ig, cm, idim, idim, 1.0, false, false)?;
                            self.rt.hy41_indexer_pool_write(
                                0, self.d_idx_iv, self.d_idx_ig, tail_buf, pool_cache,
                                idx_w.comp_ape.ptr as *const f32, idx_w.comp_norm.ptr as *const f32,
                                pos_s, cm, idim, rot, self.cfg.indexer_kpool, eps, lyr.freq_base,
                            )?;
                            let total_kv = sub_start + cm;
                            if is_host_dsa || total_kv > self.cfg.indexer_top_k {
                                if total_kv > self.cfg.indexer_top_k {
                                    self.rt.hy41_linear(0, idx_w.attn_q_b.ptr, idx_w.attn_q_b.dtype, self.d_qr, self.d_idx_q, cm, ih * idim, self.cfg.q_lora_rank, 1.0, false, false)?;
                                    self.rt.hy41_linear(0, idx_w.proj.ptr, idx_w.proj.dtype, cur_s, self.d_idx_w, cm, ih, h, 1.0, false, false)?;
                                }
                                if is_host_dsa {
                                    let mut h_sel = vec![-1i32; cm * self.cfg.indexer_top_k];
                                    self.rt.hy41_indexer_select_pooled(
                                        0, self.d_idx_q, self.d_idx_w, pool_cache,
                                        pos_s, std::ptr::null_mut(), h_sel.as_mut_ptr(),
                                        cm, total_kv, ih, idim, rot, self.cfg.indexer_kpool, self.cfg.indexer_top_k, lyr.freq_base,
                                    )?;
                                    let _ = self.rt.hy41_host_kv_gather_pack(
                                        self.kv_slots[slot].dsa_kv_host[d_idx] as *const c_void,
                                        self.h_dsa_stage_q8, self.d_dsa_stage_g0, std::ptr::null_mut(),
                                        h_sel.as_ptr(), self.d_idx_sel, std::ptr::null_mut(),
                                        cm, self.cfg.indexer_top_k, 16384,
                                    )?;
                                    attn_kv_g0 = self.d_dsa_stage_g0;
                                    attn_kv_mode = base_kv_mode | 16;
                                } else {
                                    self.rt.hy41_indexer_select_pooled(
                                        0, self.d_idx_q, self.d_idx_w, pool_cache,
                                        pos_s, self.d_idx_sel, std::ptr::null_mut(),
                                        cm, total_kv, ih, idim, rot, self.cfg.indexer_kpool, self.cfg.indexer_top_k, lyr.freq_base,
                                    )?;
                                }
                                sel_ptr = self.d_idx_sel;
                            }
                        }
                        let n_sel_arg = if sel_ptr.is_null() && cm >= 16 { -(sub_start as i32 + 1) } else { self.cfg.indexer_top_k as i32 };
                        self.rt.hy41_mla_attn_ex(0, self.d_q_cur, attn_kv_g0, lyr.attn_sinks.ptr as *const f32, pos_s, sel_ptr, n_sel_arg, self.d_attn_lat, cm, nh, kv_rank, rot, kq_scale, attn_kv_mode, self.cfg.sliding_window)?;
                        self.rt.hy41_mla_unabsorb_v(0, self.d_attn_lat, lyr.wv_b.ptr, lyr.wv_b.dtype, self.d_attn_out, cm, nh, kv_rank, v_dim)?;
                        self.rt.hy41_linear(0, lyr.wqkv_gate.ptr, lyr.wqkv_gate.dtype, cur_s, self.d_attn_gate, cm, nh * v_dim, h, 1.0, false, false)?;
                        self.rt.hy41_sigmoid_mul(0, self.d_attn_out, self.d_attn_gate, cm * nh * v_dim)?;
                        self.rt.hy41_linear(0, lyr.wo.ptr, lyr.wo.dtype, self.d_attn_out, sub_out_s, cm, h, nh * v_dim, 1.0, false, false)?;
                        self.rt.hy41_rmsnorm_hc_post_add(0, h4_s, sub_out_s, lyr.attn_post_norm.ptr as *const f32, hc_post_s, cm, hc, h, eps)?;
                    }

                    // iHC FFN pre-mix + RMSNorm -> writes d_cur[s..s+cm] & d_hc_post[s..s+cm] for fused Layer-Major MoE!
                    self.rt.hy41_rmsnorm(0, h4_s, std::ptr::null(), self.d_h4_norm, cm, hc_dim, eps)?;
                    self.rt.hy41_linear(0, lyr.hc_ffn_fn.ptr, lyr.hc_ffn_fn.dtype, self.d_h4_norm, self.d_hc_mixes, cm, 2 * hc, hc_dim, 1.0, false, false)?;
                    self.rt.hy41_hc_pre_reduce_rmsnorm(0, h4_s, self.d_hc_mixes, lyr.hc_ffn_scale.ptr as *const f32, lyr.hc_ffn_base.ptr as *const f32, lyr.ffn_norm.ptr as *const f32, cur_s, hc_post_s, cm, hc, h, self.cfg.hc_eps, self.cfg.hc_magnitude, eps)?;
                    s += cm;
                }

                // 2E. Layer 0 Dense FFN (512 sub-chunks) OR Layer 1..41 Fused Layer-Major 2048 LatentMoE!
                if let Some(ref dffn) = lyr.dense_ffn {
                    let ff = self.cfg.feed_forward_length;
                    let reuse_u = dffn.up.dtype == dffn.gate.dtype;
                    let mut s = 0usize;
                    while s < m {
                        let cm = (m - s).min(self.max_chunk);
                        let cur_s = unsafe { self.d_cur.add(s * h) };
                        let out_s = unsafe { self.d_sub_out.add(s * h) };
                        self.rt.hy41_linear(0, dffn.gate.ptr, dffn.gate.dtype, cur_s, self.d_ffn_g, cm, ff, h, 1.0, false, false)?;
                        self.rt.hy41_linear(0, dffn.up.ptr, dffn.up.dtype, cur_s, self.d_ffn_u, cm, ff, h, 1.0, false, reuse_u)?;
                        self.rt.hy41_silu_mul_clamp(0, self.d_ffn_g, self.d_ffn_u, self.d_ffn_g, cm * ff, 0.0)?;
                        self.rt.hy41_linear(0, dffn.down.ptr, dffn.down.dtype, self.d_ffn_g, out_s, cm, h, ff, 1.0, false, false)?;
                        s += cm;
                    }
                } else if let Some(ref moe) = lyr.latent_moe {
                    if moe.all_hot && hmma_prefill_supported(moe.gate_dtype_gpu, moe.down_dtype_gpu) {
                        self.run_latent_moe_layer_lm(moe, m)?;
                    } else {
                        // Safe fallback for cold-overflow quant
                        let mut s = 0usize;
                        while s < m {
                            let cm = (m - s).min(self.max_chunk);
                            let cur_s = unsafe { self.d_cur.add(s * h) };
                            let out_s = unsafe { self.d_sub_out.add(s * h) };
                            if s > 0 {
                                self.rt.memcpy_d2d(0, self.d_cur as *mut c_void, cur_s as *const c_void, cm * h * 4)?;
                            }
                            self.run_latent_moe_layer(moe, cm, false)?;
                            if s > 0 {
                                self.rt.memcpy_d2d(0, out_s as *mut c_void, self.d_sub_out as *const c_void, cm * h * 4)?;
                            }
                            s += cm;
                        }
                    }
                }

                // 2F. Sub-chunked Post-FFN RMSNorm + iHC post-add -> d_h4[s..s+cm]
                let mut s = 0usize;
                while s < m {
                    let cm = (m - s).min(self.max_chunk);
                    let h4_s = unsafe { self.d_h4.add(s * hc_dim) };
                    let out_s = unsafe { self.d_sub_out.add(s * h) };
                    let hc_post_s = unsafe { self.d_hc_post.add(s * hc) };
                    self.rt.hy41_rmsnorm_hc_post_add(0, h4_s, out_s, lyr.ffn_post_norm.ptr as *const f32, hc_post_s, cm, hc, h, eps)?;
                    s += cm;
                }
            }

            if let Some(jh) = eng_h0.take() { let _ = jh.join(); }
            if let Some(jh) = eng_h13.take() { let _ = jh.join(); }

            // 3. Final iHC head reduce + Output RMSNorm + LM Head for the last `n_logits` tokens
            if n_logits > 0 {
                let nl = n_logits.min(m).min(16);
                let off_tok = m - nl;
                let h4_tail = unsafe { self.d_h4.add(off_tok * hc_dim) };
                self.rt.hy41_rmsnorm(0, h4_tail, std::ptr::null(), self.d_h4_norm, nl, hc_dim, eps)?;
                self.rt.hy41_linear(0, self.output_hc_fn.ptr, self.output_hc_fn.dtype, self.d_h4_norm, self.d_hc_mixes, nl, hc, hc_dim, 1.0, false, false)?;
                self.rt.hy41_hc_head_reduce(0, h4_tail, self.d_hc_mixes, self.output_hc_scale.ptr as *const f32, self.output_hc_base.ptr as *const f32, self.d_cur, nl, hc, h, self.cfg.hc_eps)?;
                let fuse_lm = nl < 24 && self.output_head.dtype == TensorDType::Q8_0Soa;
                if fuse_lm {
                    self.rt.hy41_rmsnorm_to_q8_1(0, self.d_cur, self.output_norm.ptr as *const f32, self.d_h_nextn, nl, h, eps)?;
                } else {
                    self.rt.hy41_rmsnorm(0, self.d_cur, self.output_norm.ptr as *const f32, self.d_h_nextn, nl, h, eps)?;
                }
                self.rt.hy41_linear(0, self.output_head.ptr, self.output_head.dtype, self.d_h_nextn, self.d_logits, nl, self.cfg.vocab_size, h, 1.0, false, fuse_lm)?;
            }
            Ok(())
        })?;
        Ok(())
    }

    /// Forward `tokens` at positions `[start_pos .. start_pos + tokens.len())` on slot `slot` (default 0).
    pub fn forward_chunk(&mut self, tokens: &[u32], start_pos: usize, n_logits: usize) -> Result<()> {
        let mut vis_cur = 0usize;
        self.forward_chunk_slot_with_embeds(0, tokens, start_pos, n_logits, None, 120_120, &mut vis_cur)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_chunk_slot_with_embeds(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        n_logits: usize,
        visual_embeds: Option<&[f32]>,
        img_pad_id: u32,
        vis_cursor: &mut usize,
    ) -> Result<()> {
        let m = tokens.len();
        if m == 0 || m > self.max_chunk {
            return Err(QdError::InvalidArg(format!("Invalid chunk len {} (max {})", m, self.max_chunk)));
        }
        if slot >= self.kv_slots.len() {
            return Err(QdError::InvalidArg(format!("Invalid KV slot {}", slot)));
        }
        if start_pos + m > self.slot_ctx {
            return Err(QdError::ContextExceeded { requested: start_pos + m, limit: self.slot_ctx });
        }

        // Update sequence history for Engram n-gram hashing (masking image pads as -1 for Engram!)
        {
            let seq = &mut self.kv_slots[slot].seq_tokens;
            if seq.len() < start_pos + m {
                seq.resize(start_pos + m, -1);
            }
            for (i, &t) in tokens.iter().enumerate() {
                seq[start_pos + i] = if visual_embeds.is_some() && t == img_pad_id { -1 } else { t as i32 };
            }
        }

        let h = self.cfg.embedding_length;
        let hc = self.cfg.hc_count;
        let hc_dim = self.cfg.hc_total_dim();
        let eps = self.cfg.rms_norm_eps;
        let kv_rank = self.cfg.kv_lora_rank;
        let rot = self.cfg.rope_dim;
        let nope = self.cfg.nope_dim();
        let v_dim = self.cfg.value_length_mla;
        let kq_scale = 1.0f32 / (self.cfg.key_length_mla as f32).sqrt();

        let h_ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let h_pos: Vec<i32> = (0..m).map(|i| (start_pos + i) as i32).collect();
        let (mrope0, mrope1) = self.upload_mrope_chunk(slot, start_pos, m)?;
        let prof = prof_enabled();
        let use_graph = graph_enabled()
            && !prof
            && !prof_moe_enabled()
            && m <= 15
            && visual_embeds.is_none()
            && mrope0.is_null()
            && !self.host_dsa_kv
            && start_pos + m <= self.cfg.indexer_top_k
            && n_logits == m
            && n_logits <= 8;
        let gkey = Hy41GraphKey {
            mode: 0,
            b: 1,
            m: m as u16,
            s: n_logits as u8,
            slots: [slot as u8, 0, 0, 0, 0, 0, 0, 0],
        };
        let mut graph_mode = 0u8; // 0 = eager, 1 = capture, 2 = replay
        let mut replay_segs = [std::ptr::null_mut(); 5];
        if use_graph {
            let map = self.graph_cache.lock().unwrap();
            match map.get(&gkey) {
                Some(Hy41GraphEntry::Captured(segs)) => {
                    graph_mode = 2;
                    replay_segs = *segs;
                }
                Some(Hy41GraphEntry::Warmup) => graph_mode = 1,
                Some(Hy41GraphEntry::Failed) => graph_mode = 0,
                None => graph_mode = 0,
            }
        }

        self.rt.memcpy_h2d(0, self.d_tok_ids as *mut c_void, h_ids.as_ptr() as *const c_void, m * 4, false)?;
        self.rt.memcpy_h2d(0, self.d_pos as *mut c_void, h_pos.as_ptr() as *const c_void, m * 4, false)?;
        if self.tp2_mla && !use_graph {
            self.rt.memcpy_h2d(1, self.d_pos1 as *mut c_void, h_pos.as_ptr() as *const c_void, m * 4, false)?;
        }

        // v15.0: Overlap Engram CPU gather 100% with GPU Layer 0 (Dense FFN 13824x3072 takes ~1.5ms)!
        let mut t_engram_cpu = 0.0f64;
        let mut t_engram_gpu = 0.0f64;
        let mut t_hc_attn = 0.0f64;
        let mut t_mla_qkv = 0.0f64;
        let mut t_mla_abs = 0.0f64;
        let mut t_mla_idx = 0.0f64;
        let mut t_mla_att = 0.0f64;
        let mut t_mla_unabs = 0.0f64;
        let mut t_mla_out = 0.0f64;
        let mut t_hc_ffn = 0.0f64;
        let mut t_moe = 0.0f64;
        let mut t_lm = 0.0f64;
        let tp0 = Instant::now();

        // v15.1 Two-Stage Overlapped Engram: Thread A gathers module 0 only (~0.28ms < L0 ~0.9ms -> 0.00ms stall!),
        // Thread B gathers modules 1,2,3 (~0.85ms < L0..10 ~9ms -> 0.00ms stall!) joined right before L11!
        let eng_this: &Hy41Engine = &*self;
        std::thread::scope(|scope| -> Result<()> {
        let mut eng_h0 = Some(scope.spawn(move || -> Option<(Vec<f32>, Vec<f32>)> {
            let tbl = eng_this.engram_table()?;
            if tbl.n_modules == 0 { return None; }
            let seq = &eng_this.kv_slots[slot].seq_tokens;
            Some(tbl.gather_single_module_cached(0, seq, start_pos, m, Some(&eng_this.engram_cache)))
        }));
        let mut eng_h13 = Some(scope.spawn(move || -> Vec<(Vec<f32>, Vec<f32>)> {
            let Some(tbl) = eng_this.engram_table() else { return Vec::new(); };
            let seq = &eng_this.kv_slots[slot].seq_tokens;
            (1..tbl.n_modules).map(|e| tbl.gather_single_module_cached(e, seq, start_pos, m, Some(&eng_this.engram_cache))).collect()
        }));
        let mut engram_data: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();

        // v16.0-B Fast 5-Segment Dual-GPU Event-DAG CUDA Graph Replay (5 graph launches for all 42L + LM!)
        if graph_mode == 2 {
            eng_this.rt.graph_launch(0, replay_segs[0])?;
            if let Some(jh) = eng_h0.take() {
                if let Some(d0) = jh.join().ok().flatten() { engram_data.push(d0); }
            }
            if let Some((ref rows_h, ref valid_h)) = engram_data.get(0) {
                eng_this.rt.memcpy_h2d(0, eng_this.d_eng_rows as *mut c_void, rows_h.as_ptr() as *const c_void, rows_h.len() * 4, false)?;
                eng_this.rt.memcpy_h2d(0, eng_this.d_eng_valid as *mut c_void, valid_h.as_ptr() as *const c_void, valid_h.len() * 4, false)?;
            }
            eng_this.rt.graph_launch(0, replay_segs[1])?;
            if let Some(jh) = eng_h13.take() {
                engram_data.extend(jh.join().unwrap_or_default());
            }
            for seg_i in 2..5 {
                if let Some((ref rows_h, ref valid_h)) = engram_data.get(seg_i - 1) {
                    eng_this.rt.memcpy_h2d(0, eng_this.d_eng_rows as *mut c_void, rows_h.as_ptr() as *const c_void, rows_h.len() * 4, false)?;
                    eng_this.rt.memcpy_h2d(0, eng_this.d_eng_valid as *mut c_void, valid_h.as_ptr() as *const c_void, valid_h.len() * 4, false)?;
                }
                eng_this.rt.graph_launch(0, replay_segs[seg_i])?;
            }
            return Ok(());
        }

        let mut cap_active = graph_mode == 1;
        let mut cap_ok = cap_active;
        let mut cap_segs = [std::ptr::null_mut(); 5];
        if cap_active {
            if let Err(e) = eng_this.rt.graph_begin_capture(0) {
                eprintln!("[QiangDong v1.0.0] Graph capture begin seg0 failed: {:?}", e);
                cap_active = false;
                cap_ok = false;
            }
        }

        // 1. Token embedding (+ optional SigLIP2 visual embedding splicing!) + 4-stream iHC broadcast
        if use_graph && eng_this.tp2_mla {
            eng_this.rt.hy41_relay_i32_g0_to_g1(eng_this.d_pos, eng_this.d_pos1, m)?;
        }
        eng_this.rt.hy41_embed_lookup(0, eng_this.token_embd.ptr, eng_this.token_embd.dtype, eng_this.d_tok_ids, eng_this.d_emb, m, h)?;
        if let Some(vis) = visual_embeds {
            for (i, &t) in tokens.iter().enumerate() {
                if t == img_pad_id {
                    let off = *vis_cursor * h;
                    if off + h <= vis.len() {
                        let dst = unsafe { eng_this.d_emb.add(i * h) } as *mut c_void;
                        eng_this.rt.memcpy_h2d(0, dst, vis[off..off + h].as_ptr() as *const c_void, h * 4, false)?;
                    }
                    *vis_cursor += 1;
                }
            }
        }
        eng_this.rt.hy41_hc_init(0, eng_this.d_emb, eng_this.d_h4, m, hc, h)?;

        // 2. 42 Transformer Blocks (v15.1 Scale-Invariant Single-Pass Q8_1 Fusions!)
        let mut h4_q8_ready = false;
        for l in 0..eng_this.cfg.block_count {
            let lyr = &eng_this.layers[l];
            let seg_boundary = match l { 1 => Some(1usize), 11 => Some(2usize), 21 => Some(3usize), 31 => Some(4usize), _ => None };
            if let Some(si) = seg_boundary {
                if cap_active {
                    match eng_this.rt.graph_end_capture(0) {
                        Ok(exec) => {
                            cap_segs[si - 1] = exec;
                            eng_this.rt.graph_launch(0, exec)?;
                        }
                        Err(e) => {
                            eprintln!("[QiangDong v1.0.0] Graph capture end seg{} failed: {:?}", si - 1, e);
                            cap_active = false;
                            cap_ok = false;
                        }
                    }
                }
            }

            // 2A. Optional Engram injection (layers [1, 11, 21, 31]) — 2-stage overlapped joins!
            if l == 1 {
                let ts_j = if prof { Instant::now() } else { tp0 };
                if let Some(jh) = eng_h0.take() {
                    if let Some(d0) = jh.join().ok().flatten() {
                        engram_data.push(d0);
                    }
                }
                if prof { t_engram_cpu += ts_j.elapsed().as_secs_f64() * 1000.0; }
            } else if l == 11 {
                let ts_j = if prof { Instant::now() } else { tp0 };
                if let Some(jh) = eng_h13.take() {
                    engram_data.extend(jh.join().unwrap_or_default());
                }
                if prof { t_engram_cpu += ts_j.elapsed().as_secs_f64() * 1000.0; }
            }
            let ts = if prof { let _ = eng_this.rt.sync_all(); Instant::now() } else { tp0 };
            let mut has_eng_now = false;
            if let (Some(e_idx), Some(_)) = (lyr.engram_idx, &lyr.engram) {
                if let Some((ref rows_h, ref valid_h)) = engram_data.get(e_idx) {
                    eng_this.rt.memcpy_h2d(0, eng_this.d_eng_rows as *mut c_void, rows_h.as_ptr() as *const c_void, rows_h.len() * 4, false)?;
                    eng_this.rt.memcpy_h2d(0, eng_this.d_eng_valid as *mut c_void, valid_h.as_ptr() as *const c_void, valid_h.len() * 4, false)?;
                    has_eng_now = true;
                }
            }
            if let Some(si) = seg_boundary {
                if cap_active {
                    if let Err(e) = eng_this.rt.graph_begin_capture(0) {
                        eprintln!("[QiangDong v1.0.0] Graph capture begin seg{} failed: {:?}", si, e);
                        cap_active = false;
                        cap_ok = false;
                    }
                }
            }
            if has_eng_now {
                if let Some(ref eng_w) = lyr.engram {
                    let n_cols = eng_this.cfg.ple_n_cols();
                    let head_dim = eng_this.cfg.ple_head_dim;
                    eng_this.rt.hy41_engram_pre_norm(0, eng_this.d_eng_rows, eng_w.engram_lookup_norm.ptr as *const f32, eng_this.d_eng_valid, eng_this.d_eng_normed, m, n_cols, head_dim)?;
                    eng_this.rt.hy41_linear(0, eng_w.engram_kv.ptr, eng_w.engram_kv.dtype, eng_this.d_eng_normed, eng_this.d_eng_kv, m, (hc + 1) * h, n_cols * head_dim, 1.0, false, false)?;
                    eng_this.rt.hy41_engram_fuse_delta(
                        0, eng_this.d_h4, eng_this.d_eng_kv,
                        eng_w.engram_kv_b.ptr as *const f32,
                        eng_w.engram_gate.ptr as *const f32,
                        eng_w.engram_pre_gamma.ptr as *const f32,
                        eng_w.engram_hc_scale.ptr as *const f32,
                        eng_this.d_eng_valid, m, hc, h, n_cols,
                    )?;
                    h4_q8_ready = false;
                }
            }
            if prof { let _ = eng_this.rt.sync_gpu(0); t_engram_gpu += ts.elapsed().as_secs_f64() * 1000.0; }

            // 2B. Fused Attention iHC pre-mix + RMSNorm (reuses Q8_1 from previous layer's post-add when available!)
            let ts = if prof { Instant::now() } else { tp0 };
            let q8_relay = m >= 4 && m < 24
                && lyr.mla_g1.as_ref().map(|g1| {
                    lyr.wq_a.dtype == TensorDType::Q8_0Soa
                        && lyr.wkv_a_mqa.dtype == TensorDType::Q8_0Soa
                        && lyr.wqkv_gate.dtype == TensorDType::Q8_0Soa
                        && lyr.wq_b.dtype == TensorDType::Q8_0Soa
                        && g1.wq_a.dtype == TensorDType::Q8_0Soa
                        && g1.wkv_a_mqa.dtype == TensorDType::Q8_0Soa
                        && g1.wqkv_gate.dtype == TensorDType::Q8_0Soa
                }).unwrap_or(false);
            if !h4_q8_ready {
                eng_this.rt.hy41_rmsnorm(0, eng_this.d_h4, std::ptr::null(), eng_this.d_h4_norm, m, hc_dim, eps)?;
            }
            eng_this.rt.hy41_linear(0, lyr.hc_attn_fn.ptr, lyr.hc_attn_fn.dtype, eng_this.d_h4_norm, eng_this.d_hc_mixes, m, 2 * hc, hc_dim, 1.0, false, h4_q8_ready)?;
            if q8_relay {
                eng_this.rt.hy41_hc_pre_reduce_rmsnorm_to_q8_1(0, eng_this.d_h4, eng_this.d_hc_mixes, lyr.hc_attn_scale.ptr as *const f32, lyr.hc_attn_base.ptr as *const f32, lyr.attn_norm.ptr as *const f32, eng_this.d_cur, eng_this.d_hc_post, m, hc, h, eng_this.cfg.hc_eps, eng_this.cfg.hc_magnitude, eps)?;
            } else {
                eng_this.rt.hy41_hc_pre_reduce_rmsnorm(0, eng_this.d_h4, eng_this.d_hc_mixes, lyr.hc_attn_scale.ptr as *const f32, lyr.hc_attn_base.ptr as *const f32, lyr.attn_norm.ptr as *const f32, eng_this.d_cur, eng_this.d_hc_post, m, hc, h, eng_this.cfg.hc_eps, eng_this.cfg.hc_magnitude, eps)?;
            }
            if prof { let _ = eng_this.rt.sync_gpu(0); t_hc_attn += ts.elapsed().as_secs_f64() * 1000.0; }

            // 2C. Gated Absorbed MLA (v18.0: 3D M-RoPE + Q8_0 Pool Cache + 1M Host-RAM DSA KV + TP=2 Head-Parallel!)
            let ts = if prof { Instant::now() } else { tp0 };
            let base_kv_mode = if lyr.is_swa { 1 } else if self.dsa_kv_q8 { 4 } else { 0 };
            let is_host_dsa = !lyr.is_swa && self.host_dsa_kv;
            let write_kv_mode = if is_host_dsa { base_kv_mode | 8 } else { base_kv_mode };
            let mut attn_kv_mode = base_kv_mode;
            let kv_cache = if lyr.is_swa {
                self.kv_slots[slot].swa_kv_caches[lyr.swa_idx.unwrap()]
            } else {
                self.kv_slots[slot].dsa_kv_caches[lyr.dsa_idx.unwrap()]
            };
            let mut attn_kv_g0 = kv_cache;

            if let Some(ref g1) = lyr.mla_g1 {
                let nh0 = lyr.n_heads_g0;
                let nh1 = lyr.n_heads_g1;
                let mut attn_kv_g1 = if lyr.is_swa {
                    self.kv_slots[slot].swa_kv_caches_g1[lyr.swa_idx.unwrap()]
                } else {
                    self.kv_slots[slot].dsa_kv_caches_g1[lyr.dsa_idx.unwrap()]
                };

                // 1. Overlapped Zero-CPU-Sync relay GPU 0 -> GPU 1 (Q8_1 3.55x smaller when M < 24!)
                if q8_relay {
                    self.rt.hy41_relay_q8_1_g0_to_g1(m * h)?;
                } else {
                    self.rt.hy41_relay_f32_g0_to_g1(self.d_cur, self.d_cur1, m * h)?;
                }

                // 2. Launch GPU 1's pre-attention chain asynchronously
                let r1_kv = q8_relay || g1.wkv_a_mqa.dtype == g1.wq_a.dtype;
                let r1_gt = q8_relay || g1.wqkv_gate.dtype == g1.wq_a.dtype;
                let fuse_qb1 = m < 24 && g1.wq_b.dtype == TensorDType::Q8_0Soa;
                self.rt.hy41_linear(1, g1.wq_a.ptr, g1.wq_a.dtype, self.d_cur1, self.d_qr1, m, self.cfg.q_lora_rank, h, 1.0, false, q8_relay)?;
                if !is_host_dsa {
                    self.rt.hy41_linear(1, g1.wkv_a_mqa.ptr, g1.wkv_a_mqa.dtype, self.d_cur1, self.d_kv_a1, m, kv_rank + rot, h, 1.0, false, r1_kv)?;
                }
                self.rt.hy41_linear(1, g1.wqkv_gate.ptr, g1.wqkv_gate.dtype, self.d_cur1, self.d_attn_gate1, m, nh1 * v_dim, h, 1.0, false, r1_gt)?;
                if fuse_qb1 {
                    self.rt.hy41_rmsnorm_to_q8_1(1, self.d_qr1, g1.attn_q_a_norm.ptr as *const f32, self.d_qr1, m, self.cfg.q_lora_rank, eps)?;
                } else {
                    self.rt.hy41_rmsnorm(1, self.d_qr1, g1.attn_q_a_norm.ptr as *const f32, self.d_qr1, m, self.cfg.q_lora_rank, eps)?;
                }
                self.rt.hy41_linear(1, g1.wq_b.ptr, g1.wq_b.dtype, self.d_qr1, self.d_q_full1, m, nh1 * self.cfg.key_length_mla, self.cfg.q_lora_rank, 1.0, false, fuse_qb1)?;
                let fuse_abs1 = m <= 16 && nope <= 128 && (g1.wk_b.dtype == TensorDType::Q8_0 || g1.wk_b.dtype == TensorDType::Q8_0Soa);
                self.rt.hy41_split_q_and_mrope(1, self.d_q_full1, if fuse_abs1 { std::ptr::null_mut() } else { self.d_q_nope_hm1 }, self.d_q_pe1, self.d_pos1, mrope1, m, nh1, nope, rot, lyr.freq_base)?;
                self.rt.hy41_mla_absorb_q(1, if fuse_abs1 { std::ptr::null() } else { self.d_q_nope_hm1 }, self.d_q_pe1, g1.wk_b.ptr, g1.wk_b.dtype, self.d_q_cur1, m, nh1, nope, kv_rank, rot)?;
                if !is_host_dsa {
                    self.rt.hy41_kv_norm_mrope_write_fp16(1, self.d_kv_a1, g1.attn_kv_a_norm.ptr as *const f32, attn_kv_g1, self.d_pos1, mrope1, m, kv_rank, rot, eps, lyr.freq_base, base_kv_mode, self.cfg.sliding_window)?;
                }

                // 3. Concurrently run GPU 0's pre-attention
                let r0_kv = q8_relay || lyr.wkv_a_mqa.dtype == lyr.wq_a.dtype;
                let r0_gt = q8_relay || lyr.wqkv_gate.dtype == lyr.wq_a.dtype;
                let fuse_qb0 = m < 24 && lyr.wq_b.dtype == TensorDType::Q8_0Soa;
                let fuse_abs0 = m <= 16 && nope <= 128 && (lyr.wk_b.dtype == TensorDType::Q8_0 || lyr.wk_b.dtype == TensorDType::Q8_0Soa);
                self.rt.hy41_linear(0, lyr.wq_a.ptr, lyr.wq_a.dtype, self.d_cur, self.d_qr, m, self.cfg.q_lora_rank, h, 1.0, false, q8_relay)?;
                self.rt.hy41_linear(0, lyr.wkv_a_mqa.ptr, lyr.wkv_a_mqa.dtype, self.d_cur, self.d_kv_a, m, kv_rank + rot, h, 1.0, false, r0_kv)?;
                self.rt.hy41_linear(0, lyr.wqkv_gate.ptr, lyr.wqkv_gate.dtype, self.d_cur, self.d_attn_gate, m, nh0 * v_dim, h, 1.0, false, r0_gt)?;
                if q8_relay {
                    self.rt.hy41_wait_dma0_on_compute0()?;
                }
                if fuse_qb0 {
                    self.rt.hy41_rmsnorm_to_q8_1(0, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, m, self.cfg.q_lora_rank, eps)?;
                } else {
                    self.rt.hy41_rmsnorm(0, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, m, self.cfg.q_lora_rank, eps)?;
                }
                self.rt.hy41_linear(0, lyr.wq_b.ptr, lyr.wq_b.dtype, self.d_qr, self.d_q_full, m, nh0 * self.cfg.key_length_mla, self.cfg.q_lora_rank, 1.0, false, fuse_qb0)?;
                self.rt.hy41_split_q_and_mrope(0, self.d_q_full, if fuse_abs0 { std::ptr::null_mut() } else { self.d_q_nope_hm }, self.d_q_pe, self.d_pos, mrope0, m, nh0, nope, rot, lyr.freq_base)?;
                self.rt.hy41_mla_absorb_q(0, if fuse_abs0 { std::ptr::null() } else { self.d_q_nope_hm }, self.d_q_pe, lyr.wk_b.ptr, lyr.wk_b.dtype, self.d_q_cur, m, nh0, nope, kv_rank, rot)?;
                let kv_write_dst = if is_host_dsa { self.d_dsa_write_g0 } else { kv_cache };
                self.rt.hy41_kv_norm_mrope_write_fp16(0, self.d_kv_a, lyr.attn_kv_a_norm.ptr as *const f32, kv_write_dst, self.d_pos, mrope0, m, kv_rank, rot, eps, lyr.freq_base, write_kv_mode, self.cfg.sliding_window)?;
                if is_host_dsa {
                    let d_idx = lyr.dsa_idx.unwrap();
                    let dst_host = unsafe { (self.kv_slots[slot].dsa_kv_host[d_idx] as *mut u8).add(start_pos * 704) as *mut c_void };
                    self.rt.memcpy_d2h(0, dst_host, self.d_dsa_write_g0 as *const c_void, m * 704)?;
                }
                if prof { let _ = self.rt.sync_all(); t_mla_qkv += ts.elapsed().as_secs_f64() * 1000.0; }

                let ts = if prof { Instant::now() } else { tp0 };
                let mut sel_ptr: *const i32 = std::ptr::null();
                let mut sel_ptr1: *const i32 = std::ptr::null();
                if let (Some(d_idx), Some(ref idx_w)) = (lyr.dsa_idx, &lyr.indexer) {
                    let tail_buf = self.kv_slots[slot].dsa_tail_bufs[d_idx];
                    let pool_cache = self.kv_slots[slot].dsa_pool_caches[d_idx];
                    let idim = self.cfg.indexer_key_len;
                    let ih = self.cfg.indexer_heads;
                    self.rt.hy41_linear(0, idx_w.attn_k.ptr, idx_w.attn_k.dtype, self.d_cur, self.d_idx_k, m, idim, h, 1.0, false, false)?;
                    self.rt.hy41_rmsnorm(0, self.d_idx_k, idx_w.k_norm.ptr as *const f32, self.d_idx_k, m, idim, eps)?;
                    self.rt.hy41_linear(0, idx_w.comp_value.ptr, idx_w.comp_value.dtype, self.d_idx_k, self.d_idx_iv, m, idim, idim, 1.0, false, false)?;
                    self.rt.hy41_linear(0, idx_w.comp_gate.ptr, idx_w.comp_gate.dtype, self.d_idx_k, self.d_idx_ig, m, idim, idim, 1.0, false, false)?;
                    self.rt.hy41_indexer_pool_write(
                        0, self.d_idx_iv, self.d_idx_ig, tail_buf, pool_cache,
                        idx_w.comp_ape.ptr as *const f32, idx_w.comp_norm.ptr as *const f32,
                        self.d_pos, m, idim, rot, self.cfg.indexer_kpool, eps, lyr.freq_base,
                    )?;

                    let total_kv = start_pos + m;
                    if is_host_dsa || total_kv > self.cfg.indexer_top_k {
                        if total_kv > self.cfg.indexer_top_k {
                            self.rt.hy41_linear(0, idx_w.attn_q_b.ptr, idx_w.attn_q_b.dtype, self.d_qr, self.d_idx_q, m, ih * idim, self.cfg.q_lora_rank, 1.0, false, false)?;
                            self.rt.hy41_linear(0, idx_w.proj.ptr, idx_w.proj.dtype, self.d_cur, self.d_idx_w, m, ih, h, 1.0, false, false)?;
                        }
                        if is_host_dsa {
                            let mut h_sel = vec![-1i32; m * self.cfg.indexer_top_k];
                            self.rt.hy41_indexer_select_pooled(
                                0, self.d_idx_q, self.d_idx_w, pool_cache,
                                self.d_pos, std::ptr::null_mut(), h_sel.as_mut_ptr(),
                                m, total_kv, ih, idim, rot, self.cfg.indexer_kpool, self.cfg.indexer_top_k, lyr.freq_base,
                            )?;
                            let _ = self.rt.hy41_host_kv_gather_pack(
                                self.kv_slots[slot].dsa_kv_host[d_idx] as *const c_void,
                                self.h_dsa_stage_q8, self.d_dsa_stage_g0, self.d_dsa_stage_g1,
                                h_sel.as_ptr(), self.d_idx_sel, self.d_idx_sel1,
                                m, self.cfg.indexer_top_k, 16384,
                            )?;
                            attn_kv_g0 = self.d_dsa_stage_g0;
                            attn_kv_g1 = self.d_dsa_stage_g1;
                            attn_kv_mode = base_kv_mode | 16;
                        } else {
                            self.rt.hy41_indexer_select_pooled(
                                0, self.d_idx_q, self.d_idx_w, pool_cache,
                                self.d_pos, self.d_idx_sel, std::ptr::null_mut(),
                                m, total_kv, ih, idim, rot, self.cfg.indexer_kpool, self.cfg.indexer_top_k, lyr.freq_base,
                            )?;
                            self.rt.hy41_relay_i32_g0_to_g1(self.d_idx_sel, self.d_idx_sel1, m * self.cfg.indexer_top_k)?;
                        }
                        sel_ptr = self.d_idx_sel;
                        sel_ptr1 = self.d_idx_sel1;
                    }
                }
                if prof { let _ = self.rt.sync_gpu(0); t_mla_idx += ts.elapsed().as_secs_f64() * 1000.0; }

                // 4. Launch GPU 1's Attention + Unabsorb-V + Gate + WO asynchronously!
                let ts = if prof { Instant::now() } else { tp0 };
                let n_sel_arg = if sel_ptr.is_null() && m >= 16 {
                    -(start_pos as i32 + 1)
                } else {
                    self.cfg.indexer_top_k as i32
                };
                let fuse_wo1 = m < 24 && g1.wo.dtype == TensorDType::Q8_0Soa;
                let fuse_unv1 = m < 16 && (g1.wv_b.dtype == TensorDType::Q8_0 || g1.wv_b.dtype == TensorDType::Q8_0Soa);
                self.rt.hy41_mla_attn_ex(1, self.d_q_cur1, attn_kv_g1, g1.attn_sinks.ptr as *const f32, self.d_pos1, sel_ptr1, n_sel_arg, if fuse_unv1 { std::ptr::null_mut() } else { self.d_attn_lat1 }, m, nh1, kv_rank, rot, kq_scale, attn_kv_mode, self.cfg.sliding_window)?;
                self.rt.hy41_mla_unabsorb_v(1, if fuse_unv1 { std::ptr::null() } else { self.d_attn_lat1 }, g1.wv_b.ptr, g1.wv_b.dtype, self.d_attn_out1, m, nh1, kv_rank, v_dim)?;
                if fuse_wo1 {
                    self.rt.hy41_sigmoid_mul_to_q8_1(1, self.d_attn_out1, self.d_attn_gate1, m * nh1 * v_dim)?;
                } else {
                    self.rt.hy41_sigmoid_mul(1, self.d_attn_out1, self.d_attn_gate1, m * nh1 * v_dim)?;
                }
                self.rt.hy41_linear(1, g1.wo.ptr, g1.wo.dtype, self.d_attn_out1, self.d_sub_out1, m, h, nh1 * v_dim, 1.0, false, fuse_wo1)?;

                // 5. Concurrently run GPU 0's Attention + Unabsorb-V + Gate + WO!
                let fuse_wo0 = m < 24 && lyr.wo.dtype == TensorDType::Q8_0Soa;
                let fuse_unv0 = m < 16 && (lyr.wv_b.dtype == TensorDType::Q8_0 || lyr.wv_b.dtype == TensorDType::Q8_0Soa);
                self.rt.hy41_mla_attn_ex(0, self.d_q_cur, attn_kv_g0, lyr.attn_sinks.ptr as *const f32, self.d_pos, sel_ptr, n_sel_arg, if fuse_unv0 { std::ptr::null_mut() } else { self.d_attn_lat }, m, nh0, kv_rank, rot, kq_scale, attn_kv_mode, self.cfg.sliding_window)?;
                self.rt.hy41_mla_unabsorb_v(0, if fuse_unv0 { std::ptr::null() } else { self.d_attn_lat }, lyr.wv_b.ptr, lyr.wv_b.dtype, self.d_attn_out, m, nh0, kv_rank, v_dim)?;
                if fuse_wo0 {
                    self.rt.hy41_sigmoid_mul_to_q8_1(0, self.d_attn_out, self.d_attn_gate, m * nh0 * v_dim)?;
                } else {
                    self.rt.hy41_sigmoid_mul(0, self.d_attn_out, self.d_attn_gate, m * nh0 * v_dim)?;
                }
                self.rt.hy41_linear(0, lyr.wo.ptr, lyr.wo.dtype, self.d_attn_out, self.d_sub_out, m, h, nh0 * v_dim, 1.0, false, fuse_wo0)?;

                // 6. Zero-CPU-Sync FP16 Reduce GPU 1 -> GPU 0 + Fused Post-Attn RMSNorm + iHC add (-> Next Q8_1 for M < 24!)
                self.rt.hy41_reduce_f32_g1_to_g0(self.d_sub_out, self.d_sub_out1, m * h)?;
                if m < 24 && lyr.hc_ffn_fn.dtype == TensorDType::Q8_0Soa {
                    self.rt.hy41_rmsnorm_hc_post_add_to_q8_1(0, self.d_h4, self.d_sub_out, lyr.attn_post_norm.ptr as *const f32, self.d_hc_post, m, hc, h, eps)?;
                } else {
                    self.rt.hy41_rmsnorm_hc_post_add(0, self.d_h4, self.d_sub_out, lyr.attn_post_norm.ptr as *const f32, self.d_hc_post, m, hc, h, eps)?;
                }
                if prof { let _ = self.rt.sync_all(); t_mla_out += ts.elapsed().as_secs_f64() * 1000.0; }
            } else {
                let nh = lyr.n_heads;
                self.rt.hy41_linear(0, lyr.wq_a.ptr, lyr.wq_a.dtype, self.d_cur, self.d_qr, m, self.cfg.q_lora_rank, h, 1.0, false, false)?;
                self.rt.hy41_rmsnorm(0, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, m, self.cfg.q_lora_rank, eps)?;
                self.rt.hy41_linear(0, lyr.wq_b.ptr, lyr.wq_b.dtype, self.d_qr, self.d_q_full, m, nh * self.cfg.key_length_mla, self.cfg.q_lora_rank, 1.0, false, false)?;
                self.rt.hy41_split_q_and_mrope(0, self.d_q_full, self.d_q_nope_hm, self.d_q_pe, self.d_pos, mrope0, m, nh, nope, rot, lyr.freq_base)?;
                if prof { let _ = self.rt.sync_gpu(0); t_mla_qkv += ts.elapsed().as_secs_f64() * 1000.0; }
                let ts = if prof { Instant::now() } else { tp0 };
                self.rt.hy41_mla_absorb_q(0, self.d_q_nope_hm, self.d_q_pe, lyr.wk_b.ptr, lyr.wk_b.dtype, self.d_q_cur, m, nh, nope, kv_rank, rot)?;
                if prof { let _ = self.rt.sync_gpu(0); t_mla_abs += ts.elapsed().as_secs_f64() * 1000.0; }

                let ts = if prof { Instant::now() } else { tp0 };
                self.rt.hy41_linear(0, lyr.wkv_a_mqa.ptr, lyr.wkv_a_mqa.dtype, self.d_cur, self.d_kv_a, m, kv_rank + rot, h, 1.0, false, false)?;
                let kv_write_dst = if is_host_dsa { self.d_dsa_write_g0 } else { kv_cache };
                self.rt.hy41_kv_norm_mrope_write_fp16(0, self.d_kv_a, lyr.attn_kv_a_norm.ptr as *const f32, kv_write_dst, self.d_pos, mrope0, m, kv_rank, rot, eps, lyr.freq_base, write_kv_mode, self.cfg.sliding_window)?;
                if is_host_dsa {
                    let d_idx = lyr.dsa_idx.unwrap();
                    let dst_host = unsafe { (self.kv_slots[slot].dsa_kv_host[d_idx] as *mut u8).add(start_pos * 704) as *mut c_void };
                    self.rt.memcpy_d2h(0, dst_host, self.d_dsa_write_g0 as *const c_void, m * 704)?;
                }

                let mut sel_ptr: *const i32 = std::ptr::null();
                if let (Some(d_idx), Some(ref idx_w)) = (lyr.dsa_idx, &lyr.indexer) {
                    let tail_buf = self.kv_slots[slot].dsa_tail_bufs[d_idx];
                    let pool_cache = self.kv_slots[slot].dsa_pool_caches[d_idx];
                    let idim = self.cfg.indexer_key_len;
                    let ih = self.cfg.indexer_heads;
                    self.rt.hy41_linear(0, idx_w.attn_k.ptr, idx_w.attn_k.dtype, self.d_cur, self.d_idx_k, m, idim, h, 1.0, false, false)?;
                    self.rt.hy41_rmsnorm(0, self.d_idx_k, idx_w.k_norm.ptr as *const f32, self.d_idx_k, m, idim, eps)?;
                    self.rt.hy41_linear(0, idx_w.comp_value.ptr, idx_w.comp_value.dtype, self.d_idx_k, self.d_idx_iv, m, idim, idim, 1.0, false, false)?;
                    self.rt.hy41_linear(0, idx_w.comp_gate.ptr, idx_w.comp_gate.dtype, self.d_idx_k, self.d_idx_ig, m, idim, idim, 1.0, false, false)?;
                    self.rt.hy41_indexer_pool_write(
                        0, self.d_idx_iv, self.d_idx_ig, tail_buf, pool_cache,
                        idx_w.comp_ape.ptr as *const f32, idx_w.comp_norm.ptr as *const f32,
                        self.d_pos, m, idim, rot, self.cfg.indexer_kpool, eps, lyr.freq_base,
                    )?;

                    let total_kv = start_pos + m;
                    if is_host_dsa || total_kv > self.cfg.indexer_top_k {
                        if total_kv > self.cfg.indexer_top_k {
                            self.rt.hy41_linear(0, idx_w.attn_q_b.ptr, idx_w.attn_q_b.dtype, self.d_qr, self.d_idx_q, m, ih * idim, self.cfg.q_lora_rank, 1.0, false, false)?;
                            self.rt.hy41_linear(0, idx_w.proj.ptr, idx_w.proj.dtype, self.d_cur, self.d_idx_w, m, ih, h, 1.0, false, false)?;
                        }
                        if is_host_dsa {
                            let mut h_sel = vec![-1i32; m * self.cfg.indexer_top_k];
                            self.rt.hy41_indexer_select_pooled(
                                0, self.d_idx_q, self.d_idx_w, pool_cache,
                                self.d_pos, std::ptr::null_mut(), h_sel.as_mut_ptr(),
                                m, total_kv, ih, idim, rot, self.cfg.indexer_kpool, self.cfg.indexer_top_k, lyr.freq_base,
                            )?;
                            let _ = self.rt.hy41_host_kv_gather_pack(
                                self.kv_slots[slot].dsa_kv_host[d_idx] as *const c_void,
                                self.h_dsa_stage_q8, self.d_dsa_stage_g0, std::ptr::null_mut(),
                                h_sel.as_ptr(), self.d_idx_sel, std::ptr::null_mut(),
                                m, self.cfg.indexer_top_k, 16384,
                            )?;
                            attn_kv_g0 = self.d_dsa_stage_g0;
                            attn_kv_mode = base_kv_mode | 16;
                        } else {
                            self.rt.hy41_indexer_select_pooled(
                                0, self.d_idx_q, self.d_idx_w, pool_cache,
                                self.d_pos, self.d_idx_sel, std::ptr::null_mut(),
                                m, total_kv, ih, idim, rot, self.cfg.indexer_kpool, self.cfg.indexer_top_k, lyr.freq_base,
                            )?;
                        }
                        sel_ptr = self.d_idx_sel;
                    }
                }
                if prof { let _ = self.rt.sync_gpu(0); t_mla_idx += ts.elapsed().as_secs_f64() * 1000.0; }

                let ts = if prof { Instant::now() } else { tp0 };
                let n_sel_arg = if sel_ptr.is_null() && m >= 16 {
                    -(start_pos as i32 + 1)
                } else {
                    self.cfg.indexer_top_k as i32
                };
                self.rt.hy41_mla_attn_ex(0, self.d_q_cur, attn_kv_g0, lyr.attn_sinks.ptr as *const f32, self.d_pos, sel_ptr, n_sel_arg, self.d_attn_lat, m, nh, kv_rank, rot, kq_scale, attn_kv_mode, self.cfg.sliding_window)?;
                if prof { let _ = self.rt.sync_gpu(0); t_mla_att += ts.elapsed().as_secs_f64() * 1000.0; }
                let ts = if prof { Instant::now() } else { tp0 };
                self.rt.hy41_mla_unabsorb_v(0, self.d_attn_lat, lyr.wv_b.ptr, lyr.wv_b.dtype, self.d_attn_out, m, nh, kv_rank, v_dim)?;
                if prof { let _ = self.rt.sync_gpu(0); t_mla_unabs += ts.elapsed().as_secs_f64() * 1000.0; }
                let ts = if prof { Instant::now() } else { tp0 };
                self.rt.hy41_linear(0, lyr.wqkv_gate.ptr, lyr.wqkv_gate.dtype, self.d_cur, self.d_attn_gate, m, nh * v_dim, h, 1.0, false, false)?;
                self.rt.hy41_sigmoid_mul(0, self.d_attn_out, self.d_attn_gate, m * nh * v_dim)?;
                self.rt.hy41_linear(0, lyr.wo.ptr, lyr.wo.dtype, self.d_attn_out, self.d_sub_out, m, h, nh * v_dim, 1.0, false, false)?;
                if m < 24 && lyr.hc_ffn_fn.dtype == TensorDType::Q8_0Soa {
                    self.rt.hy41_rmsnorm_hc_post_add_to_q8_1(0, self.d_h4, self.d_sub_out, lyr.attn_post_norm.ptr as *const f32, self.d_hc_post, m, hc, h, eps)?;
                } else {
                    self.rt.hy41_rmsnorm_hc_post_add(0, self.d_h4, self.d_sub_out, lyr.attn_post_norm.ptr as *const f32, self.d_hc_post, m, hc, h, eps)?;
                }
                if prof { let _ = self.rt.sync_gpu(0); t_mla_out += ts.elapsed().as_secs_f64() * 1000.0; }
            }

            // 2D. Fused FFN iHC pre-mix + RMSNorm (reuses Q8_1 from post-attn add & emits Q8_1 for MoE/Dense when M < 24!)
            let ts = if prof { Instant::now() } else { tp0 };
            let ffn_q8_ready = m < 24 && lyr.hc_ffn_fn.dtype == TensorDType::Q8_0Soa;
            let ffn_cur_q8 = m < 24 && (
                lyr.latent_moe.as_ref().map(|moe| moe.gate_inp.dtype == TensorDType::Q8_0Soa || moe.routed_down.dtype == TensorDType::Q8_0Soa).unwrap_or(false)
                || lyr.dense_ffn.as_ref().map(|d| m >= 2 && m <= 8 && d.gate.dtype == TensorDType::Q8_0Soa && d.up.dtype == TensorDType::Q8_0Soa).unwrap_or(false)
            );
            if !ffn_q8_ready {
                self.rt.hy41_rmsnorm(0, self.d_h4, std::ptr::null(), self.d_h4_norm, m, hc_dim, eps)?;
            }
            self.rt.hy41_linear(0, lyr.hc_ffn_fn.ptr, lyr.hc_ffn_fn.dtype, self.d_h4_norm, self.d_hc_mixes, m, 2 * hc, hc_dim, 1.0, false, ffn_q8_ready)?;
            if ffn_cur_q8 {
                self.rt.hy41_hc_pre_reduce_rmsnorm_to_q8_1(0, self.d_h4, self.d_hc_mixes, lyr.hc_ffn_scale.ptr as *const f32, lyr.hc_ffn_base.ptr as *const f32, lyr.ffn_norm.ptr as *const f32, self.d_cur, self.d_hc_post, m, hc, h, self.cfg.hc_eps, self.cfg.hc_magnitude, eps)?;
            } else {
                self.rt.hy41_hc_pre_reduce_rmsnorm(0, self.d_h4, self.d_hc_mixes, lyr.hc_ffn_scale.ptr as *const f32, lyr.hc_ffn_base.ptr as *const f32, lyr.ffn_norm.ptr as *const f32, self.d_cur, self.d_hc_post, m, hc, h, self.cfg.hc_eps, self.cfg.hc_magnitude, eps)?;
            }
            if prof { let _ = self.rt.sync_gpu(0); t_hc_ffn += ts.elapsed().as_secs_f64() * 1000.0; }

            // 2E. Layer 0 Dense FFN OR Layer 1..41 Dual-V100 EP=2 LatentMoE
            let ts = if prof { Instant::now() } else { tp0 };
            if let Some(ref dffn) = lyr.dense_ffn {
                let ff = self.cfg.feed_forward_length;
                if m == 1 && dffn.gate.dtype == TensorDType::Q8_0Soa && dffn.up.dtype == TensorDType::Q8_0Soa {
                    self.rt.shexp_m1_gate_up_silu_q8_soa(0, dffn.gate.ptr, dffn.up.ptr, self.d_cur, self.d_ffn_g, h, ff)?;
                } else if m >= 2 && m <= 8 && dffn.gate.dtype == TensorDType::Q8_0Soa && dffn.up.dtype == TensorDType::Q8_0Soa {
                    self.rt.hy41_shexp_mt_gate_up_silu_q8_soa(0, dffn.gate.ptr, dffn.up.ptr, self.d_cur, self.d_ffn_g, m, h, ff, ffn_cur_q8)?;
                } else {
                    let reuse_u = dffn.up.dtype == dffn.gate.dtype;
                    self.rt.hy41_linear(0, dffn.gate.ptr, dffn.gate.dtype, self.d_cur, self.d_ffn_g, m, ff, h, 1.0, false, false)?;
                    self.rt.hy41_linear(0, dffn.up.ptr, dffn.up.dtype, self.d_cur, self.d_ffn_u, m, ff, h, 1.0, false, reuse_u)?;
                    self.rt.hy41_silu_mul_clamp(0, self.d_ffn_g, self.d_ffn_u, self.d_ffn_g, m * ff, 0.0)?;
                }
                self.rt.hy41_linear(0, dffn.down.ptr, dffn.down.dtype, self.d_ffn_g, self.d_sub_out, m, h, ff, 1.0, false, false)?;
            } else if let Some(ref moe) = lyr.latent_moe {
                self.run_latent_moe_layer(moe, m, ffn_cur_q8)?;
            }

            // Fused Post-FFN RMSNorm + iHC post-add (-> Next Q8_1 when next layer has no Engram!)
            let next_can_q8 = m < 24 && if l + 1 < self.cfg.block_count {
                self.layers[l + 1].engram.is_none() && self.layers[l + 1].hc_attn_fn.dtype == TensorDType::Q8_0Soa
            } else {
                n_logits == m && n_logits <= 8 && self.output_hc_fn.dtype == TensorDType::Q8_0Soa
            };
            if next_can_q8 {
                self.rt.hy41_rmsnorm_hc_post_add_to_q8_1(0, self.d_h4, self.d_sub_out, lyr.ffn_post_norm.ptr as *const f32, self.d_hc_post, m, hc, h, eps)?;
                h4_q8_ready = true;
            } else {
                self.rt.hy41_rmsnorm_hc_post_add(0, self.d_h4, self.d_sub_out, lyr.ffn_post_norm.ptr as *const f32, self.d_hc_post, m, hc, h, eps)?;
                h4_q8_ready = false;
            }
            if prof { let _ = self.rt.sync_all(); t_moe += ts.elapsed().as_secs_f64() * 1000.0; }
        }
        if let Some(jh) = eng_h0.take() { let _ = jh.join(); }
        if let Some(jh) = eng_h13.take() { let _ = jh.join(); }

        // 3. Final iHC head reduce + Output RMSNorm + LM Head for the last `n_logits` tokens
        let ts = if prof { Instant::now() } else { tp0 };
        if n_logits > 0 {
            let nl = n_logits.min(m).min(16);
            let off_tok = m - nl;
            let h4_tail = unsafe { self.d_h4.add(off_tok * hc_dim) };
            let out_q8 = h4_q8_ready && off_tok == 0 && nl == m;
            if !out_q8 {
                self.rt.hy41_rmsnorm(0, h4_tail, std::ptr::null(), self.d_h4_norm, nl, hc_dim, eps)?;
            }
            self.rt.hy41_linear(0, self.output_hc_fn.ptr, self.output_hc_fn.dtype, self.d_h4_norm, self.d_hc_mixes, nl, hc, hc_dim, 1.0, false, out_q8)?;
            self.rt.hy41_hc_head_reduce(0, h4_tail, self.d_hc_mixes, self.output_hc_scale.ptr as *const f32, self.output_hc_base.ptr as *const f32, self.d_cur, nl, hc, h, self.cfg.hc_eps)?;
            let fuse_lm = nl < 24 && self.output_head.dtype == TensorDType::Q8_0Soa;
            if fuse_lm {
                self.rt.hy41_rmsnorm_to_q8_1(0, self.d_cur, self.output_norm.ptr as *const f32, self.d_h_nextn, nl, h, eps)?;
            } else {
                self.rt.hy41_rmsnorm(0, self.d_cur, self.output_norm.ptr as *const f32, self.d_h_nextn, nl, h, eps)?;
            }
            self.rt.hy41_linear(0, self.output_head.ptr, self.output_head.dtype, self.d_h_nextn, self.d_logits, nl, self.cfg.vocab_size, h, 1.0, false, fuse_lm)?;
        }
        if cap_active {
            match self.rt.graph_end_capture(0) {
                Ok(exec) => {
                    cap_segs[4] = exec;
                    self.rt.graph_launch(0, exec)?;
                }
                Err(e) => {
                    eprintln!("[QiangDong v1.0.0] Graph capture end seg4 failed: {:?}", e);
                    cap_ok = false;
                }
            }
        }
        if use_graph {
            let mut map = self.graph_cache.lock().unwrap();
            if graph_mode == 1 {
                if cap_ok && cap_segs.iter().all(|p| !p.is_null()) {
                    map.insert(gkey, Hy41GraphEntry::Captured(cap_segs));
                } else {
                    for p in cap_segs {
                        if !p.is_null() { self.rt.graph_destroy(0, p); }
                    }
                    map.insert(gkey, Hy41GraphEntry::Failed);
                }
            } else if !map.contains_key(&gkey) {
                map.insert(gkey, Hy41GraphEntry::Warmup);
            }
        }
        if prof {
            let _ = self.rt.sync_all();
            t_lm += ts.elapsed().as_secs_f64() * 1000.0;
            let tot = t_engram_cpu + t_engram_gpu + t_hc_attn + t_mla_qkv + t_mla_abs + t_mla_idx + t_mla_att + t_mla_unabs + t_mla_out + t_hc_ffn + t_moe + t_lm;
            eprintln!(
                "[QD_PROFILE M={:3} pos={:4}] tot={:6.2}ms | engCPU={:5.2} engGPU={:4.2} hcA={:4.2} qkv={:5.2} absQ={:5.2} kvIdx={:5.2} att={:5.2} unV={:5.2} outO={:5.2} hcF={:4.2} moe={:6.2} lm={:4.2}",
                m, start_pos, tot, t_engram_cpu, t_engram_gpu, t_hc_attn, t_mla_qkv, t_mla_abs, t_mla_idx, t_mla_att, t_mla_unabs, t_mla_out, t_hc_ffn, t_moe, t_lm
            );
        }
        Ok(())
        })?;
        Ok(())
    }

    /// Multi-User Concurrent Batched Decode Step (`B = 1..8` simultaneous users across independent KV slots!).
    /// Produces `B` rows of logits in `self.d_logits[0..B-1]`.
    pub fn forward_batch_decode(&mut self, slot_ids: &[usize], tokens: &[u32], positions: &[usize]) -> Result<()> {
        let b = slot_ids.len();
        if b == 0 || b > 8 || tokens.len() != b || positions.len() != b {
            return Err(QdError::InvalidArg(format!("Invalid batch decode size {}", b)));
        }
        for (&s, &pos) in slot_ids.iter().zip(positions.iter()) {
            if s >= self.kv_slots.len() {
                return Err(QdError::InvalidArg(format!("Invalid slot {}", s)));
            }
            if pos >= self.slot_ctx {
                return Err(QdError::ContextExceeded { requested: pos + 1, limit: self.slot_ctx });
            }
            let seq = &mut self.kv_slots[s].seq_tokens;
            if seq.len() <= pos {
                seq.resize(pos + 1, -1);
            }
        }
        for i in 0..b {
            let sid = slot_ids[i];
            let pos = positions[i];
            self.kv_slots[sid].seq_tokens[pos] = tokens[i] as i32;
            if self.kv_slots[sid].cached_tokens.len() == pos {
                self.kv_slots[sid].cached_tokens.push(tokens[i]);
            } else if self.kv_slots[sid].cached_tokens.len() > pos {
                self.kv_slots[sid].cached_tokens.truncate(pos);
                self.kv_slots[sid].cached_tokens.push(tokens[i]);
            }
            if self.kv_slots[sid].pld.len() == pos {
                self.kv_slots[sid].pld.push(tokens[i]);
            }
        }

        let h = self.cfg.embedding_length;
        let hc = self.cfg.hc_count;
        let hc_dim = self.cfg.hc_total_dim();
        let eps = self.cfg.rms_norm_eps;
        let kv_rank = self.cfg.kv_lora_rank;
        let rot = self.cfg.rope_dim;
        let nope = self.cfg.nope_dim();
        let v_dim = self.cfg.value_length_mla;
        let kq_scale = 1.0f32 / (self.cfg.key_length_mla as f32).sqrt();

        let h_ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let h_pos: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let any_sparse_dsa = positions.iter().any(|&p| p + 1 > self.cfg.indexer_top_k);
        let any_mrope = slot_ids.iter().any(|&sid| self.kv_slots[sid].mrope_delta != 0);
        let (mrope0, mrope1): (*const i32, *const i32) = if any_mrope {
            let mut mp = Vec::with_capacity(b * 3);
            for (bi, &sid) in slot_ids.iter().enumerate() {
                let rp = positions[bi] as i32 + self.kv_slots[sid].mrope_delta;
                mp.push(rp); mp.push(rp); mp.push(rp);
            }
            self.rt.memcpy_h2d(0, self.d_mrope_pos as *mut c_void, mp.as_ptr() as *const c_void, b * 12, false)?;
            if self.tp2_mla {
                self.rt.memcpy_h2d(1, self.d_mrope_pos1 as *mut c_void, mp.as_ptr() as *const c_void, b * 12, false)?;
            }
            (self.d_mrope_pos as *const i32, if self.tp2_mla { self.d_mrope_pos1 as *const i32 } else { std::ptr::null() })
        } else {
            (std::ptr::null(), std::ptr::null())
        };
        let use_graph = graph_enabled() && !prof_enabled() && !prof_moe_enabled() && !any_sparse_dsa && !any_mrope && !self.host_dsa_kv;
        let mut slots_k = [0u8; 8];
        for (bi, &sid) in slot_ids.iter().enumerate() { slots_k[bi] = sid as u8; }
        let gkey = Hy41GraphKey { mode: 1, b: b as u8, m: b as u16, s: 1, slots: slots_k };
        let mut graph_mode = 0u8;
        let mut replay_segs = [std::ptr::null_mut(); 5];
        if use_graph {
            let map = self.graph_cache.lock().unwrap();
            match map.get(&gkey) {
                Some(Hy41GraphEntry::Captured(segs)) => { graph_mode = 2; replay_segs = *segs; }
                Some(Hy41GraphEntry::Warmup) => graph_mode = 1,
                _ => graph_mode = 0,
            }
        }
        self.rt.memcpy_h2d(0, self.d_tok_ids as *mut c_void, h_ids.as_ptr() as *const c_void, b * 4, false)?;
        self.rt.memcpy_h2d(0, self.d_pos as *mut c_void, h_pos.as_ptr() as *const c_void, b * 4, false)?;
        if self.tp2_mla && !use_graph {
            self.rt.memcpy_h2d(1, self.d_pos1 as *mut c_void, h_pos.as_ptr() as *const c_void, b * 4, false)?;
        }

        // v15.1 Two-Stage Overlapped Engram across all B users (e=0 @ L1, e=1..3 @ L11 -> 0.00ms stall!)
        let eng_this: &Hy41Engine = &*self;
        std::thread::scope(|scope| -> Result<()> {
        let mut eng_h0 = Some(scope.spawn(move || -> Option<(Vec<f32>, Vec<f32>)> {
            let tbl = eng_this.engram_table()?;
            if tbl.n_modules == 0 { return None; }
            let n_cols = tbl.n_cols;
            let row_dim = n_cols * tbl.head_dim;
            let mut rows = vec![0.0f32; b * row_dim];
            let mut valid = vec![0.0f32; b * n_cols];
            for bi in 0..b {
                let seq = &eng_this.kv_slots[slot_ids[bi]].seq_tokens;
                tbl.gather_batch_cached(
                    0, seq, positions[bi], 1,
                    &mut rows[bi * row_dim..(bi + 1) * row_dim],
                    &mut valid[bi * n_cols..(bi + 1) * n_cols],
                    Some(&eng_this.engram_cache),
                );
            }
            Some((rows, valid))
        }));
        let mut eng_h13 = Some(scope.spawn(move || -> Vec<(Vec<f32>, Vec<f32>)> {
            let Some(tbl) = eng_this.engram_table() else { return Vec::new(); };
            let n_cols = tbl.n_cols;
            let row_dim = n_cols * tbl.head_dim;
            (1..tbl.n_modules)
                .map(|e| {
                    let mut rows = vec![0.0f32; b * row_dim];
                    let mut valid = vec![0.0f32; b * n_cols];
                    for bi in 0..b {
                        let seq = &eng_this.kv_slots[slot_ids[bi]].seq_tokens;
                        tbl.gather_batch_cached(
                            e, seq, positions[bi], 1,
                            &mut rows[bi * row_dim..(bi + 1) * row_dim],
                            &mut valid[bi * n_cols..(bi + 1) * n_cols],
                            Some(&eng_this.engram_cache),
                        );
                    }
                    (rows, valid)
                })
                .collect()
        }));
        let mut engram_data: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();

        if graph_mode == 2 {
            self.rt.graph_launch(0, replay_segs[0])?;
            if let Some(jh) = eng_h0.take() {
                if let Some(d0) = jh.join().ok().flatten() { engram_data.push(d0); }
            }
            if let Some((ref rows_h, ref valid_h)) = engram_data.get(0) {
                self.rt.memcpy_h2d(0, self.d_eng_rows as *mut c_void, rows_h.as_ptr() as *const c_void, rows_h.len() * 4, false)?;
                self.rt.memcpy_h2d(0, self.d_eng_valid as *mut c_void, valid_h.as_ptr() as *const c_void, valid_h.len() * 4, false)?;
            }
            self.rt.graph_launch(0, replay_segs[1])?;
            if let Some(jh) = eng_h13.take() {
                engram_data.extend(jh.join().unwrap_or_default());
            }
            for seg_i in 2..5 {
                if let Some((ref rows_h, ref valid_h)) = engram_data.get(seg_i - 1) {
                    self.rt.memcpy_h2d(0, self.d_eng_rows as *mut c_void, rows_h.as_ptr() as *const c_void, rows_h.len() * 4, false)?;
                    self.rt.memcpy_h2d(0, self.d_eng_valid as *mut c_void, valid_h.as_ptr() as *const c_void, valid_h.len() * 4, false)?;
                }
                self.rt.graph_launch(0, replay_segs[seg_i])?;
            }
            return Ok(());
        }

        let mut cap_active = graph_mode == 1;
        let mut cap_ok = cap_active;
        let mut cap_segs = [std::ptr::null_mut(); 5];
        if cap_active {
            if let Err(e) = self.rt.graph_begin_capture(0) {
                eprintln!("[QiangDong v1.0.0] BatchDecode graph capture seg0 failed: {:?}", e);
                cap_active = false;
                cap_ok = false;
            }
        }

        if use_graph && self.tp2_mla {
            self.rt.hy41_relay_i32_g0_to_g1(self.d_pos, self.d_pos1, b)?;
        }
        self.rt.hy41_embed_lookup(0, self.token_embd.ptr, self.token_embd.dtype, self.d_tok_ids, self.d_emb, b, h)?;
        self.rt.hy41_hc_init(0, self.d_emb, self.d_h4, b, hc, h)?;

        let mut h4_q8_ready = false;
        for l in 0..self.cfg.block_count {
            let lyr = &self.layers[l];
            let seg_boundary = match l { 1 => Some(1usize), 11 => Some(2usize), 21 => Some(3usize), 31 => Some(4usize), _ => None };
            if let Some(si) = seg_boundary {
                if cap_active {
                    match self.rt.graph_end_capture(0) {
                        Ok(exec) => {
                            cap_segs[si - 1] = exec;
                            self.rt.graph_launch(0, exec)?;
                        }
                        Err(e) => {
                            eprintln!("[QiangDong v1.0.0] BatchDecode graph end seg{} failed: {:?}", si - 1, e);
                            cap_active = false;
                            cap_ok = false;
                        }
                    }
                }
            }

            if l == 1 {
                if let Some(jh) = eng_h0.take() {
                    if let Some(d0) = jh.join().ok().flatten() { engram_data.push(d0); }
                }
            } else if l == 11 {
                if let Some(jh) = eng_h13.take() {
                    engram_data.extend(jh.join().unwrap_or_default());
                }
            }
            let mut has_eng_now = false;
            if let (Some(e_idx), Some(_)) = (lyr.engram_idx, &lyr.engram) {
                if let Some((ref rows_h, ref valid_h)) = engram_data.get(e_idx) {
                    self.rt.memcpy_h2d(0, self.d_eng_rows as *mut c_void, rows_h.as_ptr() as *const c_void, rows_h.len() * 4, false)?;
                    self.rt.memcpy_h2d(0, self.d_eng_valid as *mut c_void, valid_h.as_ptr() as *const c_void, valid_h.len() * 4, false)?;
                    has_eng_now = true;
                }
            }
            if let Some(si) = seg_boundary {
                if cap_active {
                    if let Err(e) = self.rt.graph_begin_capture(0) {
                        eprintln!("[QiangDong v1.0.0] BatchDecode graph begin seg{} failed: {:?}", si, e);
                        cap_active = false;
                        cap_ok = false;
                    }
                }
            }
            if has_eng_now {
                if let Some(ref eng_w) = lyr.engram {
                    let n_cols = self.cfg.ple_n_cols();
                    let head_dim = self.cfg.ple_head_dim;
                    self.rt.hy41_engram_pre_norm(0, self.d_eng_rows, eng_w.engram_lookup_norm.ptr as *const f32, self.d_eng_valid, self.d_eng_normed, b, n_cols, head_dim)?;
                    self.rt.hy41_linear(0, eng_w.engram_kv.ptr, eng_w.engram_kv.dtype, self.d_eng_normed, self.d_eng_kv, b, (hc + 1) * h, n_cols * head_dim, 1.0, false, false)?;
                    self.rt.hy41_engram_fuse_delta(
                        0, self.d_h4, self.d_eng_kv,
                        eng_w.engram_kv_b.ptr as *const f32,
                        eng_w.engram_gate.ptr as *const f32,
                        eng_w.engram_pre_gamma.ptr as *const f32,
                        eng_w.engram_hc_scale.ptr as *const f32,
                        self.d_eng_valid, b, hc, h, n_cols,
                    )?;
                    h4_q8_ready = false;
                }
            }

            let q8_relay = b >= 4 && lyr.mla_g1.as_ref().map(|g1| {
                lyr.wq_a.dtype == TensorDType::Q8_0Soa
                    && lyr.wkv_a_mqa.dtype == TensorDType::Q8_0Soa
                    && lyr.wqkv_gate.dtype == TensorDType::Q8_0Soa
                    && lyr.wq_b.dtype == TensorDType::Q8_0Soa
                    && g1.wq_a.dtype == TensorDType::Q8_0Soa
                    && g1.wkv_a_mqa.dtype == TensorDType::Q8_0Soa
                    && g1.wqkv_gate.dtype == TensorDType::Q8_0Soa
            }).unwrap_or(false);
            if !h4_q8_ready {
                self.rt.hy41_rmsnorm(0, self.d_h4, std::ptr::null(), self.d_h4_norm, b, hc_dim, eps)?;
            }
            self.rt.hy41_linear(0, lyr.hc_attn_fn.ptr, lyr.hc_attn_fn.dtype, self.d_h4_norm, self.d_hc_mixes, b, 2 * hc, hc_dim, 1.0, false, h4_q8_ready)?;
            if q8_relay {
                self.rt.hy41_hc_pre_reduce_rmsnorm_to_q8_1(0, self.d_h4, self.d_hc_mixes, lyr.hc_attn_scale.ptr as *const f32, lyr.hc_attn_base.ptr as *const f32, lyr.attn_norm.ptr as *const f32, self.d_cur, self.d_hc_post, b, hc, h, self.cfg.hc_eps, self.cfg.hc_magnitude, eps)?;
            } else {
                self.rt.hy41_hc_pre_reduce_rmsnorm(0, self.d_h4, self.d_hc_mixes, lyr.hc_attn_scale.ptr as *const f32, lyr.hc_attn_base.ptr as *const f32, lyr.attn_norm.ptr as *const f32, self.d_cur, self.d_hc_post, b, hc, h, self.cfg.hc_eps, self.cfg.hc_magnitude, eps)?;
            }

            let base_kv_mode = if lyr.is_swa { 1 } else if self.dsa_kv_q8 { 4 } else { 0 };
            let is_host_dsa = !lyr.is_swa && self.host_dsa_kv;
            let use_sparse_now = !lyr.is_swa && (any_sparse_dsa || is_host_dsa);
            let mut kv_ptrs = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
            for (bi, &sid) in slot_ids.iter().enumerate() {
                kv_ptrs.p[bi] = if lyr.is_swa {
                    self.kv_slots[sid].swa_kv_caches[lyr.swa_idx.unwrap()]
                } else {
                    self.kv_slots[sid].dsa_kv_caches[lyr.dsa_idx.unwrap()]
                };
            }

            if let Some(ref g1) = lyr.mla_g1 {
                let nh0 = lyr.n_heads_g0;
                let nh1 = lyr.n_heads_g1;
                let mut kv_ptrs_g1 = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                for (bi, &sid) in slot_ids.iter().enumerate() {
                    kv_ptrs_g1.p[bi] = if lyr.is_swa {
                        self.kv_slots[sid].swa_kv_caches_g1[lyr.swa_idx.unwrap()]
                    } else {
                        self.kv_slots[sid].dsa_kv_caches_g1[lyr.dsa_idx.unwrap()]
                    };
                }

                // 1. Overlapped Zero-CPU-Sync Q8_1 DMA relay GPU 0 -> GPU 1 (3.55x smaller!)
                if q8_relay {
                    self.rt.hy41_relay_q8_1_g0_to_g1(b * h)?;
                } else {
                    self.rt.hy41_relay_f32_g0_to_g1(self.d_cur, self.d_cur1, b * h)?;
                }

                // 2. Launch GPU 1's pre-attention (and full pipeline when dense HBM2!)
                let r1_kv = q8_relay || g1.wkv_a_mqa.dtype == g1.wq_a.dtype;
                let r1_gt = q8_relay || g1.wqkv_gate.dtype == g1.wq_a.dtype;
                let fuse_qb1 = g1.wq_b.dtype == TensorDType::Q8_0Soa;
                let fuse_wo1 = g1.wo.dtype == TensorDType::Q8_0Soa;
                let fuse_abs1 = nope <= 128 && (g1.wk_b.dtype == TensorDType::Q8_0 || g1.wk_b.dtype == TensorDType::Q8_0Soa);
                let fuse_unv1 = g1.wv_b.dtype == TensorDType::Q8_0 || g1.wv_b.dtype == TensorDType::Q8_0Soa;
                self.rt.hy41_linear(1, g1.wq_a.ptr, g1.wq_a.dtype, self.d_cur1, self.d_qr1, b, self.cfg.q_lora_rank, h, 1.0, false, q8_relay)?;
                if !is_host_dsa {
                    self.rt.hy41_linear(1, g1.wkv_a_mqa.ptr, g1.wkv_a_mqa.dtype, self.d_cur1, self.d_kv_a1, b, kv_rank + rot, h, 1.0, false, r1_kv)?;
                }
                self.rt.hy41_linear(1, g1.wqkv_gate.ptr, g1.wqkv_gate.dtype, self.d_cur1, self.d_attn_gate1, b, nh1 * v_dim, h, 1.0, false, r1_gt)?;
                if fuse_qb1 {
                    self.rt.hy41_rmsnorm_to_q8_1(1, self.d_qr1, g1.attn_q_a_norm.ptr as *const f32, self.d_qr1, b, self.cfg.q_lora_rank, eps)?;
                } else {
                    self.rt.hy41_rmsnorm(1, self.d_qr1, g1.attn_q_a_norm.ptr as *const f32, self.d_qr1, b, self.cfg.q_lora_rank, eps)?;
                }
                self.rt.hy41_linear(1, g1.wq_b.ptr, g1.wq_b.dtype, self.d_qr1, self.d_q_full1, b, nh1 * self.cfg.key_length_mla, self.cfg.q_lora_rank, 1.0, false, fuse_qb1)?;
                self.rt.hy41_split_q_and_mrope(1, self.d_q_full1, if fuse_abs1 { std::ptr::null_mut() } else { self.d_q_nope_hm1 }, self.d_q_pe1, self.d_pos1, mrope1, b, nh1, nope, rot, lyr.freq_base)?;
                self.rt.hy41_mla_absorb_q(1, if fuse_abs1 { std::ptr::null() } else { self.d_q_nope_hm1 }, self.d_q_pe1, g1.wk_b.ptr, g1.wk_b.dtype, self.d_q_cur1, b, nh1, nope, kv_rank, rot)?;
                if !is_host_dsa {
                    self.rt.hy41_kv_norm_mrope_write_batch_fp16(1, self.d_kv_a1, g1.attn_kv_a_norm.ptr as *const f32, kv_ptrs_g1, self.d_pos1, mrope1, b, kv_rank, rot, eps, lyr.freq_base, base_kv_mode, self.cfg.sliding_window)?;
                }
                if !use_sparse_now {
                    self.rt.hy41_mla_attn_batch(1, self.d_q_cur1, kv_ptrs_g1, g1.attn_sinks.ptr as *const f32, self.d_pos1, if fuse_unv1 { std::ptr::null_mut() } else { self.d_attn_lat1 }, b, nh1, kv_rank, rot, kq_scale, base_kv_mode, self.cfg.sliding_window)?;
                    self.rt.hy41_mla_unabsorb_v(1, if fuse_unv1 { std::ptr::null() } else { self.d_attn_lat1 }, g1.wv_b.ptr, g1.wv_b.dtype, self.d_attn_out1, b, nh1, kv_rank, v_dim)?;
                    if fuse_wo1 {
                        self.rt.hy41_sigmoid_mul_to_q8_1(1, self.d_attn_out1, self.d_attn_gate1, b * nh1 * v_dim)?;
                    } else {
                        self.rt.hy41_sigmoid_mul(1, self.d_attn_out1, self.d_attn_gate1, b * nh1 * v_dim)?;
                    }
                    self.rt.hy41_linear(1, g1.wo.ptr, g1.wo.dtype, self.d_attn_out1, self.d_sub_out1, b, h, nh1 * v_dim, 1.0, false, fuse_wo1)?;
                }

                // 3. Concurrently run GPU 0's MLA pipeline + Pre-Compressed Q8_0 Pool Cache + Sparse Top-2048 Indexer!
                let r0_kv = q8_relay || lyr.wkv_a_mqa.dtype == lyr.wq_a.dtype;
                let r0_gt = q8_relay || lyr.wqkv_gate.dtype == lyr.wq_a.dtype;
                let fuse_qb0 = lyr.wq_b.dtype == TensorDType::Q8_0Soa;
                let fuse_wo0 = lyr.wo.dtype == TensorDType::Q8_0Soa;
                let fuse_abs0 = nope <= 128 && (lyr.wk_b.dtype == TensorDType::Q8_0 || lyr.wk_b.dtype == TensorDType::Q8_0Soa);
                let fuse_unv0 = lyr.wv_b.dtype == TensorDType::Q8_0 || lyr.wv_b.dtype == TensorDType::Q8_0Soa;
                self.rt.hy41_linear(0, lyr.wq_a.ptr, lyr.wq_a.dtype, self.d_cur, self.d_qr, b, self.cfg.q_lora_rank, h, 1.0, false, q8_relay)?;
                self.rt.hy41_linear(0, lyr.wkv_a_mqa.ptr, lyr.wkv_a_mqa.dtype, self.d_cur, self.d_kv_a, b, kv_rank + rot, h, 1.0, false, r0_kv)?;
                self.rt.hy41_linear(0, lyr.wqkv_gate.ptr, lyr.wqkv_gate.dtype, self.d_cur, self.d_attn_gate, b, nh0 * v_dim, h, 1.0, false, r0_gt)?;
                if q8_relay {
                    self.rt.hy41_wait_dma0_on_compute0()?;
                }
                if fuse_qb0 {
                    self.rt.hy41_rmsnorm_to_q8_1(0, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, b, self.cfg.q_lora_rank, eps)?;
                } else {
                    self.rt.hy41_rmsnorm(0, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, b, self.cfg.q_lora_rank, eps)?;
                }
                self.rt.hy41_linear(0, lyr.wq_b.ptr, lyr.wq_b.dtype, self.d_qr, self.d_q_full, b, nh0 * self.cfg.key_length_mla, self.cfg.q_lora_rank, 1.0, false, fuse_qb0)?;
                self.rt.hy41_split_q_and_mrope(0, self.d_q_full, if fuse_abs0 { std::ptr::null_mut() } else { self.d_q_nope_hm }, self.d_q_pe, self.d_pos, mrope0, b, nh0, nope, rot, lyr.freq_base)?;
                self.rt.hy41_mla_absorb_q(0, if fuse_abs0 { std::ptr::null() } else { self.d_q_nope_hm }, self.d_q_pe, lyr.wk_b.ptr, lyr.wk_b.dtype, self.d_q_cur, b, nh0, nope, kv_rank, rot)?;
                if is_host_dsa {
                    self.rt.hy41_kv_norm_mrope_write_fp16(0, self.d_kv_a, lyr.attn_kv_a_norm.ptr as *const f32, self.d_dsa_write_g0, self.d_pos, mrope0, b, kv_rank, rot, eps, lyr.freq_base, base_kv_mode | 8, self.cfg.sliding_window)?;
                    let mut tmp_rows = vec![0u8; b * 704];
                    self.rt.memcpy_d2h(0, tmp_rows.as_mut_ptr() as *mut c_void, self.d_dsa_write_g0 as *const c_void, b * 704)?;
                    let d_idx = lyr.dsa_idx.unwrap();
                    for (bi, &sid) in slot_ids.iter().enumerate() {
                        let dst = unsafe { (self.kv_slots[sid].dsa_kv_host[d_idx] as *mut u8).add(positions[bi] * 704) };
                        unsafe { std::ptr::copy_nonoverlapping(tmp_rows.as_ptr().add(bi * 704), dst, 704); }
                    }
                } else {
                    self.rt.hy41_kv_norm_mrope_write_batch_fp16(0, self.d_kv_a, lyr.attn_kv_a_norm.ptr as *const f32, kv_ptrs, self.d_pos, mrope0, b, kv_rank, rot, eps, lyr.freq_base, base_kv_mode, self.cfg.sliding_window)?;
                }

                let mut sel_ptr: *const i32 = std::ptr::null();
                let mut sel_ptr1: *const i32 = std::ptr::null();
                let mut attn_kv_mode = base_kv_mode;
                if let (Some(d_idx), Some(ref idx_w)) = (lyr.dsa_idx, &lyr.indexer) {
                    let mut tail_ptrs = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                    let mut pool_ptrs = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                    for (bi, &sid) in slot_ids.iter().enumerate() {
                        tail_ptrs.p[bi] = self.kv_slots[sid].dsa_tail_bufs[d_idx];
                        pool_ptrs.p[bi] = self.kv_slots[sid].dsa_pool_caches[d_idx];
                    }
                    let idim = self.cfg.indexer_key_len;
                    let ih = self.cfg.indexer_heads;
                    self.rt.hy41_linear(0, idx_w.attn_k.ptr, idx_w.attn_k.dtype, self.d_cur, self.d_idx_k, b, idim, h, 1.0, false, false)?;
                    self.rt.hy41_rmsnorm(0, self.d_idx_k, idx_w.k_norm.ptr as *const f32, self.d_idx_k, b, idim, eps)?;
                    self.rt.hy41_linear(0, idx_w.comp_value.ptr, idx_w.comp_value.dtype, self.d_idx_k, self.d_idx_iv, b, idim, idim, 1.0, false, false)?;
                    self.rt.hy41_linear(0, idx_w.comp_gate.ptr, idx_w.comp_gate.dtype, self.d_idx_k, self.d_idx_ig, b, idim, idim, 1.0, false, false)?;
                    self.rt.hy41_indexer_pool_write_batch(
                        0, self.d_idx_iv, self.d_idx_ig, tail_ptrs, pool_ptrs,
                        idx_w.comp_ape.ptr as *const f32, idx_w.comp_norm.ptr as *const f32,
                        self.d_pos, b, 1, idim, rot, self.cfg.indexer_kpool, eps, lyr.freq_base,
                    )?;
                    if use_sparse_now {
                        let top_k = self.cfg.indexer_top_k;
                        self.rt.hy41_linear(0, idx_w.attn_q_b.ptr, idx_w.attn_q_b.dtype, self.d_qr, self.d_idx_q, b, ih * idim, self.cfg.q_lora_rank, 1.0, false, false)?;
                        self.rt.hy41_linear(0, idx_w.proj.ptr, idx_w.proj.dtype, self.d_cur, self.d_idx_w, b, ih, h, 1.0, false, false)?;
                        for (bi, &sid) in slot_ids.iter().enumerate() {
                            let iq_b = unsafe { self.d_idx_q.add(bi * ih * idim) };
                            let iw_b = unsafe { self.d_idx_w.add(bi * ih) };
                            let pos_b = unsafe { self.d_pos.add(bi) };
                            let sel_b0 = unsafe { self.d_idx_sel.add(bi * top_k) };
                            let sel_b1 = unsafe { self.d_idx_sel1.add(bi * top_k) };
                            if is_host_dsa {
                                let mut h_sel = vec![-1i32; top_k];
                                self.rt.hy41_indexer_select_pooled(
                                    0, iq_b, iw_b, pool_ptrs.p[bi], pos_b, std::ptr::null_mut(), h_sel.as_mut_ptr(),
                                    1, positions[bi] + 1, ih, idim, rot, self.cfg.indexer_kpool, top_k, lyr.freq_base,
                                )?;
                                let off_b = bi * top_k * 704;
                                let h_stg_b = unsafe { (self.h_dsa_stage_q8 as *mut u8).add(off_b) as *mut c_void };
                                let g0_stg_b = unsafe { (self.d_dsa_stage_g0 as *mut u8).add(off_b) as *mut c_void };
                                let g1_stg_b = unsafe { (self.d_dsa_stage_g1 as *mut u8).add(off_b) as *mut c_void };
                                let _ = self.rt.hy41_host_kv_gather_pack(
                                    self.kv_slots[sid].dsa_kv_host[d_idx] as *const c_void,
                                    h_stg_b, g0_stg_b, g1_stg_b,
                                    h_sel.as_ptr(), sel_b0, sel_b1,
                                    1, top_k, top_k,
                                )?;
                                kv_ptrs.p[bi] = g0_stg_b;
                                kv_ptrs_g1.p[bi] = g1_stg_b;
                                attn_kv_mode = base_kv_mode | 16;
                            } else if positions[bi] + 1 > top_k {
                                self.rt.hy41_indexer_select_pooled(
                                    0, iq_b, iw_b, pool_ptrs.p[bi], pos_b, sel_b0, std::ptr::null_mut(),
                                    1, positions[bi] + 1, ih, idim, rot, self.cfg.indexer_kpool, top_k, lyr.freq_base,
                                )?;
                            }
                        }
                        if !is_host_dsa {
                            self.rt.hy41_relay_i32_g0_to_g1(self.d_idx_sel, self.d_idx_sel1, b * top_k)?;
                        }
                        sel_ptr = self.d_idx_sel;
                        sel_ptr1 = self.d_idx_sel1;
                    }
                }
                if use_sparse_now {
                    self.rt.hy41_mla_attn_batch_sel(1, self.d_q_cur1, kv_ptrs_g1, g1.attn_sinks.ptr as *const f32, self.d_pos1, sel_ptr1, self.cfg.indexer_top_k, if fuse_unv1 { std::ptr::null_mut() } else { self.d_attn_lat1 }, b, nh1, kv_rank, rot, kq_scale, attn_kv_mode, self.cfg.sliding_window)?;
                    self.rt.hy41_mla_unabsorb_v(1, if fuse_unv1 { std::ptr::null() } else { self.d_attn_lat1 }, g1.wv_b.ptr, g1.wv_b.dtype, self.d_attn_out1, b, nh1, kv_rank, v_dim)?;
                    if fuse_wo1 {
                        self.rt.hy41_sigmoid_mul_to_q8_1(1, self.d_attn_out1, self.d_attn_gate1, b * nh1 * v_dim)?;
                    } else {
                        self.rt.hy41_sigmoid_mul(1, self.d_attn_out1, self.d_attn_gate1, b * nh1 * v_dim)?;
                    }
                    self.rt.hy41_linear(1, g1.wo.ptr, g1.wo.dtype, self.d_attn_out1, self.d_sub_out1, b, h, nh1 * v_dim, 1.0, false, fuse_wo1)?;
                }
                self.rt.hy41_mla_attn_batch_sel(0, self.d_q_cur, kv_ptrs, lyr.attn_sinks.ptr as *const f32, self.d_pos, sel_ptr, self.cfg.indexer_top_k, if fuse_unv0 { std::ptr::null_mut() } else { self.d_attn_lat }, b, nh0, kv_rank, rot, kq_scale, attn_kv_mode, self.cfg.sliding_window)?;
                self.rt.hy41_mla_unabsorb_v(0, if fuse_unv0 { std::ptr::null() } else { self.d_attn_lat }, lyr.wv_b.ptr, lyr.wv_b.dtype, self.d_attn_out, b, nh0, kv_rank, v_dim)?;
                if fuse_wo0 {
                    self.rt.hy41_sigmoid_mul_to_q8_1(0, self.d_attn_out, self.d_attn_gate, b * nh0 * v_dim)?;
                } else {
                    self.rt.hy41_sigmoid_mul(0, self.d_attn_out, self.d_attn_gate, b * nh0 * v_dim)?;
                }
                self.rt.hy41_linear(0, lyr.wo.ptr, lyr.wo.dtype, self.d_attn_out, self.d_sub_out, b, h, nh0 * v_dim, 1.0, false, fuse_wo0)?;

                // 4. Zero-CPU-Sync Reduce GPU 1 -> GPU 0 + Fused Post-Attn RMSNorm + iHC add -> Q8_1!
                self.rt.hy41_reduce_f32_g1_to_g0(self.d_sub_out, self.d_sub_out1, b * h)?;
                if lyr.hc_ffn_fn.dtype == TensorDType::Q8_0Soa {
                    self.rt.hy41_rmsnorm_hc_post_add_to_q8_1(0, self.d_h4, self.d_sub_out, lyr.attn_post_norm.ptr as *const f32, self.d_hc_post, b, hc, h, eps)?;
                } else {
                    self.rt.hy41_rmsnorm_hc_post_add(0, self.d_h4, self.d_sub_out, lyr.attn_post_norm.ptr as *const f32, self.d_hc_post, b, hc, h, eps)?;
                }
            } else {
                let nh = lyr.n_heads;
                self.rt.hy41_linear(0, lyr.wq_a.ptr, lyr.wq_a.dtype, self.d_cur, self.d_qr, b, self.cfg.q_lora_rank, h, 1.0, false, false)?;
                self.rt.hy41_rmsnorm(0, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, b, self.cfg.q_lora_rank, eps)?;
                self.rt.hy41_linear(0, lyr.wq_b.ptr, lyr.wq_b.dtype, self.d_qr, self.d_q_full, b, nh * self.cfg.key_length_mla, self.cfg.q_lora_rank, 1.0, false, false)?;
                self.rt.hy41_split_q_and_mrope(0, self.d_q_full, self.d_q_nope_hm, self.d_q_pe, self.d_pos, mrope0, b, nh, nope, rot, lyr.freq_base)?;
                self.rt.hy41_mla_absorb_q(0, self.d_q_nope_hm, self.d_q_pe, lyr.wk_b.ptr, lyr.wk_b.dtype, self.d_q_cur, b, nh, nope, kv_rank, rot)?;
                self.rt.hy41_linear(0, lyr.wkv_a_mqa.ptr, lyr.wkv_a_mqa.dtype, self.d_cur, self.d_kv_a, b, kv_rank + rot, h, 1.0, false, false)?;
                if is_host_dsa {
                    self.rt.hy41_kv_norm_mrope_write_fp16(0, self.d_kv_a, lyr.attn_kv_a_norm.ptr as *const f32, self.d_dsa_write_g0, self.d_pos, mrope0, b, kv_rank, rot, eps, lyr.freq_base, base_kv_mode | 8, self.cfg.sliding_window)?;
                    let mut tmp_rows = vec![0u8; b * 704];
                    self.rt.memcpy_d2h(0, tmp_rows.as_mut_ptr() as *mut c_void, self.d_dsa_write_g0 as *const c_void, b * 704)?;
                    let d_idx = lyr.dsa_idx.unwrap();
                    for (bi, &sid) in slot_ids.iter().enumerate() {
                        let dst = unsafe { (self.kv_slots[sid].dsa_kv_host[d_idx] as *mut u8).add(positions[bi] * 704) };
                        unsafe { std::ptr::copy_nonoverlapping(tmp_rows.as_ptr().add(bi * 704), dst, 704); }
                    }
                } else {
                    self.rt.hy41_kv_norm_mrope_write_batch_fp16(0, self.d_kv_a, lyr.attn_kv_a_norm.ptr as *const f32, kv_ptrs, self.d_pos, mrope0, b, kv_rank, rot, eps, lyr.freq_base, base_kv_mode, self.cfg.sliding_window)?;
                }
                let mut sel_ptr: *const i32 = std::ptr::null();
                let mut attn_kv_mode = base_kv_mode;
                if let (Some(d_idx), Some(ref idx_w)) = (lyr.dsa_idx, &lyr.indexer) {
                    let mut tail_ptrs = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                    let mut pool_ptrs = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                    for (bi, &sid) in slot_ids.iter().enumerate() {
                        tail_ptrs.p[bi] = self.kv_slots[sid].dsa_tail_bufs[d_idx];
                        pool_ptrs.p[bi] = self.kv_slots[sid].dsa_pool_caches[d_idx];
                    }
                    let idim = self.cfg.indexer_key_len;
                    let ih = self.cfg.indexer_heads;
                    self.rt.hy41_linear(0, idx_w.attn_k.ptr, idx_w.attn_k.dtype, self.d_cur, self.d_idx_k, b, idim, h, 1.0, false, false)?;
                    self.rt.hy41_rmsnorm(0, self.d_idx_k, idx_w.k_norm.ptr as *const f32, self.d_idx_k, b, idim, eps)?;
                    self.rt.hy41_linear(0, idx_w.comp_value.ptr, idx_w.comp_value.dtype, self.d_idx_k, self.d_idx_iv, b, idim, idim, 1.0, false, false)?;
                    self.rt.hy41_linear(0, idx_w.comp_gate.ptr, idx_w.comp_gate.dtype, self.d_idx_k, self.d_idx_ig, b, idim, idim, 1.0, false, false)?;
                    self.rt.hy41_indexer_pool_write_batch(
                        0, self.d_idx_iv, self.d_idx_ig, tail_ptrs, pool_ptrs,
                        idx_w.comp_ape.ptr as *const f32, idx_w.comp_norm.ptr as *const f32,
                        self.d_pos, b, 1, idim, rot, self.cfg.indexer_kpool, eps, lyr.freq_base,
                    )?;
                    if use_sparse_now {
                        let top_k = self.cfg.indexer_top_k;
                        self.rt.hy41_linear(0, idx_w.attn_q_b.ptr, idx_w.attn_q_b.dtype, self.d_qr, self.d_idx_q, b, ih * idim, self.cfg.q_lora_rank, 1.0, false, false)?;
                        self.rt.hy41_linear(0, idx_w.proj.ptr, idx_w.proj.dtype, self.d_cur, self.d_idx_w, b, ih, h, 1.0, false, false)?;
                        for (bi, &sid) in slot_ids.iter().enumerate() {
                            let iq_b = unsafe { self.d_idx_q.add(bi * ih * idim) };
                            let iw_b = unsafe { self.d_idx_w.add(bi * ih) };
                            let pos_b = unsafe { self.d_pos.add(bi) };
                            let sel_b0 = unsafe { self.d_idx_sel.add(bi * top_k) };
                            if is_host_dsa {
                                let mut h_sel = vec![-1i32; top_k];
                                self.rt.hy41_indexer_select_pooled(
                                    0, iq_b, iw_b, pool_ptrs.p[bi], pos_b, std::ptr::null_mut(), h_sel.as_mut_ptr(),
                                    1, positions[bi] + 1, ih, idim, rot, self.cfg.indexer_kpool, top_k, lyr.freq_base,
                                )?;
                                let off_b = bi * top_k * 704;
                                let h_stg_b = unsafe { (self.h_dsa_stage_q8 as *mut u8).add(off_b) as *mut c_void };
                                let g0_stg_b = unsafe { (self.d_dsa_stage_g0 as *mut u8).add(off_b) as *mut c_void };
                                let _ = self.rt.hy41_host_kv_gather_pack(
                                    self.kv_slots[sid].dsa_kv_host[d_idx] as *const c_void,
                                    h_stg_b, g0_stg_b, std::ptr::null_mut(),
                                    h_sel.as_ptr(), sel_b0, std::ptr::null_mut(),
                                    1, top_k, top_k,
                                )?;
                                kv_ptrs.p[bi] = g0_stg_b;
                                attn_kv_mode = base_kv_mode | 16;
                            } else if positions[bi] + 1 > top_k {
                                self.rt.hy41_indexer_select_pooled(
                                    0, iq_b, iw_b, pool_ptrs.p[bi], pos_b, sel_b0, std::ptr::null_mut(),
                                    1, positions[bi] + 1, ih, idim, rot, self.cfg.indexer_kpool, top_k, lyr.freq_base,
                                )?;
                            }
                        }
                        sel_ptr = self.d_idx_sel;
                    }
                }
                self.rt.hy41_mla_attn_batch_sel(0, self.d_q_cur, kv_ptrs, lyr.attn_sinks.ptr as *const f32, self.d_pos, sel_ptr, self.cfg.indexer_top_k, self.d_attn_lat, b, nh, kv_rank, rot, kq_scale, attn_kv_mode, self.cfg.sliding_window)?;
                self.rt.hy41_mla_unabsorb_v(0, self.d_attn_lat, lyr.wv_b.ptr, lyr.wv_b.dtype, self.d_attn_out, b, nh, kv_rank, v_dim)?;
                self.rt.hy41_linear(0, lyr.wqkv_gate.ptr, lyr.wqkv_gate.dtype, self.d_cur, self.d_attn_gate, b, nh * v_dim, h, 1.0, false, false)?;
                self.rt.hy41_sigmoid_mul(0, self.d_attn_out, self.d_attn_gate, b * nh * v_dim)?;
                self.rt.hy41_linear(0, lyr.wo.ptr, lyr.wo.dtype, self.d_attn_out, self.d_sub_out, b, h, nh * v_dim, 1.0, false, false)?;
                if lyr.hc_ffn_fn.dtype == TensorDType::Q8_0Soa {
                    self.rt.hy41_rmsnorm_hc_post_add_to_q8_1(0, self.d_h4, self.d_sub_out, lyr.attn_post_norm.ptr as *const f32, self.d_hc_post, b, hc, h, eps)?;
                } else {
                    self.rt.hy41_rmsnorm_hc_post_add(0, self.d_h4, self.d_sub_out, lyr.attn_post_norm.ptr as *const f32, self.d_hc_post, b, hc, h, eps)?;
                }
            }

            let ffn_q8_ready = lyr.hc_ffn_fn.dtype == TensorDType::Q8_0Soa;
            let ffn_cur_q8 = lyr.latent_moe.as_ref().map(|moe| moe.gate_inp.dtype == TensorDType::Q8_0Soa || moe.routed_down.dtype == TensorDType::Q8_0Soa).unwrap_or(false)
                || lyr.dense_ffn.as_ref().map(|d| b >= 2 && b <= 8 && d.gate.dtype == TensorDType::Q8_0Soa && d.up.dtype == TensorDType::Q8_0Soa).unwrap_or(false);
            if !ffn_q8_ready {
                self.rt.hy41_rmsnorm(0, self.d_h4, std::ptr::null(), self.d_h4_norm, b, hc_dim, eps)?;
            }
            self.rt.hy41_linear(0, lyr.hc_ffn_fn.ptr, lyr.hc_ffn_fn.dtype, self.d_h4_norm, self.d_hc_mixes, b, 2 * hc, hc_dim, 1.0, false, ffn_q8_ready)?;
            if ffn_cur_q8 {
                self.rt.hy41_hc_pre_reduce_rmsnorm_to_q8_1(0, self.d_h4, self.d_hc_mixes, lyr.hc_ffn_scale.ptr as *const f32, lyr.hc_ffn_base.ptr as *const f32, lyr.ffn_norm.ptr as *const f32, self.d_cur, self.d_hc_post, b, hc, h, self.cfg.hc_eps, self.cfg.hc_magnitude, eps)?;
            } else {
                self.rt.hy41_hc_pre_reduce_rmsnorm(0, self.d_h4, self.d_hc_mixes, lyr.hc_ffn_scale.ptr as *const f32, lyr.hc_ffn_base.ptr as *const f32, lyr.ffn_norm.ptr as *const f32, self.d_cur, self.d_hc_post, b, hc, h, self.cfg.hc_eps, self.cfg.hc_magnitude, eps)?;
            }

            if let Some(ref dffn) = lyr.dense_ffn {
                let ff = self.cfg.feed_forward_length;
                if b == 1 && dffn.gate.dtype == TensorDType::Q8_0Soa && dffn.up.dtype == TensorDType::Q8_0Soa {
                    self.rt.shexp_m1_gate_up_silu_q8_soa(0, dffn.gate.ptr, dffn.up.ptr, self.d_cur, self.d_ffn_g, h, ff)?;
                } else if b >= 2 && b <= 8 && dffn.gate.dtype == TensorDType::Q8_0Soa && dffn.up.dtype == TensorDType::Q8_0Soa {
                    self.rt.hy41_shexp_mt_gate_up_silu_q8_soa(0, dffn.gate.ptr, dffn.up.ptr, self.d_cur, self.d_ffn_g, b, h, ff, ffn_cur_q8)?;
                } else {
                    let reuse_u = dffn.up.dtype == dffn.gate.dtype;
                    self.rt.hy41_linear(0, dffn.gate.ptr, dffn.gate.dtype, self.d_cur, self.d_ffn_g, b, ff, h, 1.0, false, false)?;
                    self.rt.hy41_linear(0, dffn.up.ptr, dffn.up.dtype, self.d_cur, self.d_ffn_u, b, ff, h, 1.0, false, reuse_u)?;
                    self.rt.hy41_silu_mul_clamp(0, self.d_ffn_g, self.d_ffn_u, self.d_ffn_g, b * ff, 0.0)?;
                }
                self.rt.hy41_linear(0, dffn.down.ptr, dffn.down.dtype, self.d_ffn_g, self.d_sub_out, b, h, ff, 1.0, false, false)?;
            } else if let Some(ref moe) = lyr.latent_moe {
                self.run_latent_moe_layer(moe, b, ffn_cur_q8)?;
            }

            let next_can_q8 = if l + 1 < self.cfg.block_count {
                self.layers[l + 1].engram.is_none() && self.layers[l + 1].hc_attn_fn.dtype == TensorDType::Q8_0Soa
            } else {
                self.output_hc_fn.dtype == TensorDType::Q8_0Soa
            };
            if next_can_q8 {
                self.rt.hy41_rmsnorm_hc_post_add_to_q8_1(0, self.d_h4, self.d_sub_out, lyr.ffn_post_norm.ptr as *const f32, self.d_hc_post, b, hc, h, eps)?;
                h4_q8_ready = true;
            } else {
                self.rt.hy41_rmsnorm_hc_post_add(0, self.d_h4, self.d_sub_out, lyr.ffn_post_norm.ptr as *const f32, self.d_hc_post, b, hc, h, eps)?;
                h4_q8_ready = false;
            }
        }
        if let Some(jh) = eng_h0.take() { let _ = jh.join(); }
        if let Some(jh) = eng_h13.take() { let _ = jh.join(); }

        if !h4_q8_ready {
            self.rt.hy41_rmsnorm(0, self.d_h4, std::ptr::null(), self.d_h4_norm, b, hc_dim, eps)?;
        }
        self.rt.hy41_linear(0, self.output_hc_fn.ptr, self.output_hc_fn.dtype, self.d_h4_norm, self.d_hc_mixes, b, hc, hc_dim, 1.0, false, h4_q8_ready)?;
        self.rt.hy41_hc_head_reduce(0, self.d_h4, self.d_hc_mixes, self.output_hc_scale.ptr as *const f32, self.output_hc_base.ptr as *const f32, self.d_cur, b, hc, h, self.cfg.hc_eps)?;
        let fuse_lm = self.output_head.dtype == TensorDType::Q8_0Soa;
        if fuse_lm {
            self.rt.hy41_rmsnorm_to_q8_1(0, self.d_cur, self.output_norm.ptr as *const f32, self.d_h_nextn, b, h, eps)?;
        } else {
            self.rt.hy41_rmsnorm(0, self.d_cur, self.output_norm.ptr as *const f32, self.d_h_nextn, b, h, eps)?;
        }
        self.rt.hy41_linear(0, self.output_head.ptr, self.output_head.dtype, self.d_h_nextn, self.d_logits, b, self.cfg.vocab_size, h, 1.0, false, fuse_lm)?;
        for (bi, &sid) in slot_ids.iter().enumerate() {
            let src = unsafe { self.d_h_nextn.add(bi * h) };
            let dst = unsafe { self.d_slot_h_nextn.add(sid * h) };
            self.rt.memcpy_d2d(0, dst as *mut c_void, src as *const c_void, h * 4)?;
        }
        if cap_active {
            match self.rt.graph_end_capture(0) {
                Ok(exec) => {
                    cap_segs[4] = exec;
                    self.rt.graph_launch(0, exec)?;
                }
                Err(e) => {
                    eprintln!("[QiangDong v1.0.0] BatchDecode graph end seg4 failed: {:?}", e);
                    cap_ok = false;
                }
            }
        }
        if use_graph {
            let mut map = self.graph_cache.lock().unwrap();
            if graph_mode == 1 {
                if cap_ok && cap_segs.iter().all(|p| !p.is_null()) {
                    map.insert(gkey, Hy41GraphEntry::Captured(cap_segs));
                } else {
                    for p in cap_segs {
                        if !p.is_null() { self.rt.graph_destroy(0, p); }
                    }
                    map.insert(gkey, Hy41GraphEntry::Failed);
                }
            } else if !map.contains_key(&gkey) {
                map.insert(gkey, Hy41GraphEntry::Warmup);
            }
        }
        Ok(())
        })?;
        Ok(())
    }

    /// v14.1/v16.0 Batched Speculative Verification for `C1..C4` (`B <= 4` users, uniform OR heterogeneous `s_lens`, `sum(s_lens) <= 16`)!
    pub fn forward_batch_spec_verify(
        &mut self,
        slot_ids: &[usize],
        tokens_flat: &[u32],
        positions_flat: &[usize],
        s_per_user: usize,
    ) -> Result<()> {
        let s_lens = vec![s_per_user; slot_ids.len()];
        self.forward_batch_spec_verify_het(slot_ids, tokens_flat, positions_flat, &s_lens)
    }

    pub fn forward_batch_spec_verify_het(
        &mut self,
        slot_ids: &[usize],
        tokens_flat: &[u32],
        positions_flat: &[usize],
        s_lens: &[usize],
    ) -> Result<()> {
        let b = slot_ids.len();
        if b == 0 || b > 4 || s_lens.len() != b {
            return Err(QdError::InvalidArg(format!("Invalid batch spec verify B={}", b)));
        }
        let mut user_offs = [0usize; 4];
        let mut m = 0usize;
        let mut uniform = true;
        let s0 = s_lens[0];
        let max_s_per_user = if b == 1 { 12 } else { 8 };
        for bi in 0..b {
            if s_lens[bi] == 0 || s_lens[bi] > max_s_per_user {
                return Err(QdError::InvalidArg(format!("Invalid user S={}", s_lens[bi])));
            }
            if s_lens[bi] != s0 { uniform = false; }
            user_offs[bi] = m;
            m += s_lens[bi];
        }
        if m == 0 || m > 16 || tokens_flat.len() != m || positions_flat.len() != m {
            return Err(QdError::InvalidArg(format!("Invalid batch spec verify B={} M={}", b, m)));
        }
        let s_or_packed: i32 = if uniform {
            s0 as i32
        } else {
            let mut p = 0i32;
            for bi in 0..b {
                p |= (s_lens[bi] as i32 & 15) << (bi * 4);
            }
            -p
        };
        for (bi, &sid) in slot_ids.iter().enumerate() {
            if sid >= self.kv_slots.len() {
                return Err(QdError::InvalidArg(format!("Invalid slot {}", sid)));
            }
            let off = user_offs[bi];
            let sl = s_lens[bi];
            let last_pos = positions_flat[off + sl - 1];
            if last_pos >= self.slot_ctx {
                return Err(QdError::ContextExceeded { requested: last_pos + 1, limit: self.slot_ctx });
            }
            let seq = &mut self.kv_slots[sid].seq_tokens;
            if seq.len() <= last_pos {
                seq.resize(last_pos + 1, -1);
            }
            for s in 0..sl {
                seq[positions_flat[off + s]] = tokens_flat[off + s] as i32;
            }
        }

        let h = self.cfg.embedding_length;
        let hc = self.cfg.hc_count;
        let hc_dim = self.cfg.hc_total_dim();
        let eps = self.cfg.rms_norm_eps;
        let kv_rank = self.cfg.kv_lora_rank;
        let rot = self.cfg.rope_dim;
        let nope = self.cfg.nope_dim();
        let v_dim = self.cfg.value_length_mla;
        let kq_scale = 1.0f32 / (self.cfg.key_length_mla as f32).sqrt();

        let h_ids: Vec<i32> = tokens_flat.iter().map(|&t| t as i32).collect();
        let h_pos: Vec<i32> = positions_flat.iter().map(|&p| p as i32).collect();
        let any_sparse_dsa = positions_flat.iter().any(|&p| p + 1 > self.cfg.indexer_top_k);
        let prof = prof_enabled();
        let use_graph = graph_enabled() && !prof && !prof_moe_enabled() && uniform && !any_sparse_dsa && !self.host_dsa_kv;
        let mut slots_k = [0u8; 8];
        for (bi, &sid) in slot_ids.iter().enumerate() { slots_k[bi] = sid as u8; }
        let gkey = Hy41GraphKey { mode: 2, b: b as u8, m: m as u16, s: s0 as u8, slots: slots_k };
        let mut graph_mode = 0u8;
        let mut replay_segs = [std::ptr::null_mut(); 5];
        if use_graph {
            let map = self.graph_cache.lock().unwrap();
            match map.get(&gkey) {
                Some(Hy41GraphEntry::Captured(segs)) => { graph_mode = 2; replay_segs = *segs; }
                Some(Hy41GraphEntry::Warmup) => graph_mode = 1,
                _ => graph_mode = 0,
            }
        }

        self.rt.memcpy_h2d(0, self.d_tok_ids as *mut c_void, h_ids.as_ptr() as *const c_void, m * 4, false)?;
        self.rt.memcpy_h2d(0, self.d_pos as *mut c_void, h_pos.as_ptr() as *const c_void, m * 4, false)?;
        if self.tp2_mla && !use_graph {
            self.rt.memcpy_h2d(1, self.d_pos1 as *mut c_void, h_pos.as_ptr() as *const c_void, m * 4, false)?;
        }

        // v15.0: Overlap Engram CPU gather across all M tokens with GPU Layer 0 + fused Post-Add -> Q8_1!
        let mut t_engram_cpu = 0.0f64;
        let mut t_engram_gpu = 0.0f64;
        let mut t_hc_attn = 0.0f64;
        let mut t_mla_qkv = 0.0f64;
        let mut t_mla_out = 0.0f64;
        let mut t_hc_ffn = 0.0f64;
        let mut t_moe = 0.0f64;
        let mut t_lm = 0.0f64;
        let tp0 = Instant::now();

        let eng_this: &Hy41Engine = &*self;
        std::thread::scope(|scope| -> Result<()> {
        let mut eng_h0 = Some(scope.spawn(move || -> Option<(Vec<f32>, Vec<f32>)> {
            let tbl = eng_this.engram_table()?;
            if tbl.n_modules == 0 { return None; }
            let n_cols = tbl.n_cols;
            let row_dim = n_cols * tbl.head_dim;
            let mut rows = vec![0.0f32; m * row_dim];
            let mut valid = vec![0.0f32; m * n_cols];
            for bi in 0..b {
                let seq = &eng_this.kv_slots[slot_ids[bi]].seq_tokens;
                let off = user_offs[bi];
                let sl = s_lens[bi];
                let p0 = positions_flat[off];
                let off_r = off * row_dim;
                let off_v = off * n_cols;
                tbl.gather_batch_cached(
                    0, seq, p0, sl,
                    &mut rows[off_r..off_r + sl * row_dim],
                    &mut valid[off_v..off_v + sl * n_cols],
                    Some(&eng_this.engram_cache),
                );
            }
            Some((rows, valid))
        }));
        let mut eng_h13 = Some(scope.spawn(move || -> Vec<(Vec<f32>, Vec<f32>)> {
            let Some(tbl) = eng_this.engram_table() else { return Vec::new(); };
            let n_cols = tbl.n_cols;
            let row_dim = n_cols * tbl.head_dim;
            (1..tbl.n_modules)
                .map(|e| {
                    let mut rows = vec![0.0f32; m * row_dim];
                    let mut valid = vec![0.0f32; m * n_cols];
                    for bi in 0..b {
                        let seq = &eng_this.kv_slots[slot_ids[bi]].seq_tokens;
                        let off = user_offs[bi];
                        let sl = s_lens[bi];
                        let p0 = positions_flat[off];
                        let off_r = off * row_dim;
                        let off_v = off * n_cols;
                        tbl.gather_batch_cached(
                            e, seq, p0, sl,
                            &mut rows[off_r..off_r + sl * row_dim],
                            &mut valid[off_v..off_v + sl * n_cols],
                            Some(&eng_this.engram_cache),
                        );
                    }
                    (rows, valid)
                })
                .collect()
        }));
        let mut engram_data: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();

        // v16.0-B Fast 5-Segment Dual-GPU Event-DAG CUDA Graph Replay (C1 M=5 & C4 M=8 -> 5 graph launches!)
        if graph_mode == 2 {
            self.rt.graph_launch(0, replay_segs[0])?;
            if let Some(jh) = eng_h0.take() {
                if let Some(d0) = jh.join().ok().flatten() { engram_data.push(d0); }
            }
            if let Some((ref rows_h, ref valid_h)) = engram_data.get(0) {
                self.rt.memcpy_h2d(0, self.d_eng_rows as *mut c_void, rows_h.as_ptr() as *const c_void, rows_h.len() * 4, false)?;
                self.rt.memcpy_h2d(0, self.d_eng_valid as *mut c_void, valid_h.as_ptr() as *const c_void, valid_h.len() * 4, false)?;
            }
            self.rt.graph_launch(0, replay_segs[1])?;
            if let Some(jh) = eng_h13.take() {
                engram_data.extend(jh.join().unwrap_or_default());
            }
            for seg_i in 2..5 {
                if let Some((ref rows_h, ref valid_h)) = engram_data.get(seg_i - 1) {
                    self.rt.memcpy_h2d(0, self.d_eng_rows as *mut c_void, rows_h.as_ptr() as *const c_void, rows_h.len() * 4, false)?;
                    self.rt.memcpy_h2d(0, self.d_eng_valid as *mut c_void, valid_h.as_ptr() as *const c_void, valid_h.len() * 4, false)?;
                }
                self.rt.graph_launch(0, replay_segs[seg_i])?;
            }
            return Ok(());
        }

        let mut cap_active = graph_mode == 1;
        let mut cap_ok = cap_active;
        let mut cap_segs = [std::ptr::null_mut(); 5];
        if cap_active {
            if let Err(e) = self.rt.graph_begin_capture(0) {
                eprintln!("[QiangDong v1.0.0] SpecVerify graph capture seg0 failed: {:?}", e);
                cap_active = false;
                cap_ok = false;
            }
        }

        if use_graph && self.tp2_mla {
            self.rt.hy41_relay_i32_g0_to_g1(self.d_pos, self.d_pos1, m)?;
        }
        self.rt.hy41_embed_lookup(0, self.token_embd.ptr, self.token_embd.dtype, self.d_tok_ids, self.d_emb, m, h)?;
        self.rt.hy41_hc_init(0, self.d_emb, self.d_h4, m, hc, h)?;

        let mut h4_q8_ready = false;
        for l in 0..self.cfg.block_count {
            let lyr = &self.layers[l];
            let seg_boundary = match l { 1 => Some(1usize), 11 => Some(2usize), 21 => Some(3usize), 31 => Some(4usize), _ => None };
            if let Some(si) = seg_boundary {
                if cap_active {
                    match self.rt.graph_end_capture(0) {
                        Ok(exec) => {
                            cap_segs[si - 1] = exec;
                            self.rt.graph_launch(0, exec)?;
                        }
                        Err(e) => {
                            eprintln!("[QiangDong v1.0.0] SpecVerify graph end seg{} failed: {:?}", si - 1, e);
                            cap_active = false;
                            cap_ok = false;
                        }
                    }
                }
            }

            if l == 1 {
                let ts_j = if prof { Instant::now() } else { tp0 };
                if let Some(jh) = eng_h0.take() {
                    if let Some(d0) = jh.join().ok().flatten() { engram_data.push(d0); }
                }
                if prof { t_engram_cpu += ts_j.elapsed().as_secs_f64() * 1000.0; }
            } else if l == 11 {
                let ts_j = if prof { Instant::now() } else { tp0 };
                if let Some(jh) = eng_h13.take() {
                    engram_data.extend(jh.join().unwrap_or_default());
                }
                if prof { t_engram_cpu += ts_j.elapsed().as_secs_f64() * 1000.0; }
            }
            let ts = if prof { let _ = self.rt.sync_all(); Instant::now() } else { tp0 };
            let mut has_eng_now = false;
            if let (Some(e_idx), Some(_)) = (lyr.engram_idx, &lyr.engram) {
                if let Some((ref rows_h, ref valid_h)) = engram_data.get(e_idx) {
                    self.rt.memcpy_h2d(0, self.d_eng_rows as *mut c_void, rows_h.as_ptr() as *const c_void, rows_h.len() * 4, false)?;
                    self.rt.memcpy_h2d(0, self.d_eng_valid as *mut c_void, valid_h.as_ptr() as *const c_void, valid_h.len() * 4, false)?;
                    has_eng_now = true;
                }
            }
            if let Some(si) = seg_boundary {
                if cap_active {
                    if let Err(e) = self.rt.graph_begin_capture(0) {
                        eprintln!("[QiangDong v1.0.0] SpecVerify graph begin seg{} failed: {:?}", si, e);
                        cap_active = false;
                        cap_ok = false;
                    }
                }
            }
            if has_eng_now {
                if let Some(ref eng_w) = lyr.engram {
                    let n_cols = self.cfg.ple_n_cols();
                    let head_dim = self.cfg.ple_head_dim;
                    self.rt.hy41_engram_pre_norm(0, self.d_eng_rows, eng_w.engram_lookup_norm.ptr as *const f32, self.d_eng_valid, self.d_eng_normed, m, n_cols, head_dim)?;
                    self.rt.hy41_linear(0, eng_w.engram_kv.ptr, eng_w.engram_kv.dtype, self.d_eng_normed, self.d_eng_kv, m, (hc + 1) * h, n_cols * head_dim, 1.0, false, false)?;
                    self.rt.hy41_engram_fuse_delta(
                        0, self.d_h4, self.d_eng_kv,
                        eng_w.engram_kv_b.ptr as *const f32,
                        eng_w.engram_gate.ptr as *const f32,
                        eng_w.engram_pre_gamma.ptr as *const f32,
                        eng_w.engram_hc_scale.ptr as *const f32,
                        self.d_eng_valid, m, hc, h, n_cols,
                    )?;
                    h4_q8_ready = false;
                }
            }
            if prof { let _ = self.rt.sync_gpu(0); t_engram_gpu += ts.elapsed().as_secs_f64() * 1000.0; }

            let ts = if prof { Instant::now() } else { tp0 };
            let q8_relay = m >= 4 && lyr.mla_g1.as_ref().map(|g1| {
                lyr.wq_a.dtype == TensorDType::Q8_0Soa
                    && lyr.wkv_a_mqa.dtype == TensorDType::Q8_0Soa
                    && lyr.wqkv_gate.dtype == TensorDType::Q8_0Soa
                    && lyr.wq_b.dtype == TensorDType::Q8_0Soa
                    && g1.wq_a.dtype == TensorDType::Q8_0Soa
                    && g1.wkv_a_mqa.dtype == TensorDType::Q8_0Soa
                    && g1.wqkv_gate.dtype == TensorDType::Q8_0Soa
            }).unwrap_or(false);
            if !h4_q8_ready {
                self.rt.hy41_rmsnorm(0, self.d_h4, std::ptr::null(), self.d_h4_norm, m, hc_dim, eps)?;
            }
            self.rt.hy41_linear(0, lyr.hc_attn_fn.ptr, lyr.hc_attn_fn.dtype, self.d_h4_norm, self.d_hc_mixes, m, 2 * hc, hc_dim, 1.0, false, h4_q8_ready)?;
            if q8_relay {
                self.rt.hy41_hc_pre_reduce_rmsnorm_to_q8_1(0, self.d_h4, self.d_hc_mixes, lyr.hc_attn_scale.ptr as *const f32, lyr.hc_attn_base.ptr as *const f32, lyr.attn_norm.ptr as *const f32, self.d_cur, self.d_hc_post, m, hc, h, self.cfg.hc_eps, self.cfg.hc_magnitude, eps)?;
            } else {
                self.rt.hy41_hc_pre_reduce_rmsnorm(0, self.d_h4, self.d_hc_mixes, lyr.hc_attn_scale.ptr as *const f32, lyr.hc_attn_base.ptr as *const f32, lyr.attn_norm.ptr as *const f32, self.d_cur, self.d_hc_post, m, hc, h, self.cfg.hc_eps, self.cfg.hc_magnitude, eps)?;
            }
            if prof { let _ = self.rt.sync_gpu(0); t_hc_attn += ts.elapsed().as_secs_f64() * 1000.0; }

            let ts = if prof { Instant::now() } else { tp0 };
            let mut kv_ptrs = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
            for (bi, &sid) in slot_ids.iter().enumerate() {
                kv_ptrs.p[bi] = if lyr.is_swa {
                    self.kv_slots[sid].swa_kv_caches[lyr.swa_idx.unwrap()]
                } else {
                    self.kv_slots[sid].dsa_kv_caches[lyr.dsa_idx.unwrap()]
                };
            }
            let swa_mode = if lyr.is_swa { 1 } else if self.dsa_kv_q8 { 4 } else { 0 };

            if let Some(ref g1) = lyr.mla_g1 {
                let nh0 = lyr.n_heads_g0;
                let nh1 = lyr.n_heads_g1;
                let mut kv_ptrs_g1 = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                for (bi, &sid) in slot_ids.iter().enumerate() {
                    kv_ptrs_g1.p[bi] = if lyr.is_swa {
                        self.kv_slots[sid].swa_kv_caches_g1[lyr.swa_idx.unwrap()]
                    } else {
                        self.kv_slots[sid].dsa_kv_caches_g1[lyr.dsa_idx.unwrap()]
                    };
                }

                if q8_relay {
                    self.rt.hy41_relay_q8_1_g0_to_g1(m * h)?;
                } else {
                    self.rt.hy41_relay_f32_g0_to_g1(self.d_cur, self.d_cur1, m * h)?;
                }

                // GPU 1 MLA asynchronously (wq_a + wkv_a + wqkv_gate share d_x_fp16[1] Q8_1!)
                let r1_kv = q8_relay || g1.wkv_a_mqa.dtype == g1.wq_a.dtype;
                let r1_gt = q8_relay || g1.wqkv_gate.dtype == g1.wq_a.dtype;
                let fuse_qb1 = g1.wq_b.dtype == TensorDType::Q8_0Soa;
                let fuse_wo1 = g1.wo.dtype == TensorDType::Q8_0Soa;
                self.rt.hy41_linear(1, g1.wq_a.ptr, g1.wq_a.dtype, self.d_cur1, self.d_qr1, m, self.cfg.q_lora_rank, h, 1.0, false, q8_relay)?;
                self.rt.hy41_linear(1, g1.wkv_a_mqa.ptr, g1.wkv_a_mqa.dtype, self.d_cur1, self.d_kv_a1, m, kv_rank + rot, h, 1.0, false, r1_kv)?;
                self.rt.hy41_linear(1, g1.wqkv_gate.ptr, g1.wqkv_gate.dtype, self.d_cur1, self.d_attn_gate1, m, nh1 * v_dim, h, 1.0, false, r1_gt)?;
                if fuse_qb1 {
                    self.rt.hy41_rmsnorm_to_q8_1(1, self.d_qr1, g1.attn_q_a_norm.ptr as *const f32, self.d_qr1, m, self.cfg.q_lora_rank, eps)?;
                } else {
                    self.rt.hy41_rmsnorm(1, self.d_qr1, g1.attn_q_a_norm.ptr as *const f32, self.d_qr1, m, self.cfg.q_lora_rank, eps)?;
                }
                self.rt.hy41_linear(1, g1.wq_b.ptr, g1.wq_b.dtype, self.d_qr1, self.d_q_full1, m, nh1 * self.cfg.key_length_mla, self.cfg.q_lora_rank, 1.0, false, fuse_qb1)?;
                let fuse_abs1 = nope <= 128 && (g1.wk_b.dtype == TensorDType::Q8_0 || g1.wk_b.dtype == TensorDType::Q8_0Soa);
                let fuse_unv1 = g1.wv_b.dtype == TensorDType::Q8_0 || g1.wv_b.dtype == TensorDType::Q8_0Soa;
                let use_sparse_now = !lyr.is_swa && any_sparse_dsa;
                self.rt.hy41_split_q_and_rope(1, self.d_q_full1, if fuse_abs1 { std::ptr::null_mut() } else { self.d_q_nope_hm1 }, self.d_q_pe1, self.d_pos1, m, nh1, nope, rot, lyr.freq_base)?;
                self.rt.hy41_mla_absorb_q(1, if fuse_abs1 { std::ptr::null() } else { self.d_q_nope_hm1 }, self.d_q_pe1, g1.wk_b.ptr, g1.wk_b.dtype, self.d_q_cur1, m, nh1, nope, kv_rank, rot)?;
                self.rt.hy41_kv_norm_rope_write_batch_spec_fp16(1, self.d_kv_a1, g1.attn_kv_a_norm.ptr as *const f32, kv_ptrs_g1, self.d_pos1, b, s_or_packed, kv_rank, rot, eps, lyr.freq_base, swa_mode, self.cfg.sliding_window)?;
                if !use_sparse_now {
                    self.rt.hy41_mla_attn_batch_spec(1, self.d_q_cur1, kv_ptrs_g1, g1.attn_sinks.ptr as *const f32, self.d_pos1, if fuse_unv1 { std::ptr::null_mut() } else { self.d_attn_lat1 }, b, s_or_packed, nh1, kv_rank, rot, kq_scale, swa_mode, self.cfg.sliding_window)?;
                    self.rt.hy41_mla_unabsorb_v(1, if fuse_unv1 { std::ptr::null() } else { self.d_attn_lat1 }, g1.wv_b.ptr, g1.wv_b.dtype, self.d_attn_out1, m, nh1, kv_rank, v_dim)?;
                    if fuse_wo1 {
                        self.rt.hy41_sigmoid_mul_to_q8_1(1, self.d_attn_out1, self.d_attn_gate1, m * nh1 * v_dim)?;
                    } else {
                        self.rt.hy41_sigmoid_mul(1, self.d_attn_out1, self.d_attn_gate1, m * nh1 * v_dim)?;
                    }
                    self.rt.hy41_linear(1, g1.wo.ptr, g1.wo.dtype, self.d_attn_out1, self.d_sub_out1, m, h, nh1 * v_dim, 1.0, false, fuse_wo1)?;
                }

                // GPU 0 MLA concurrently
                let r0_kv = q8_relay || lyr.wkv_a_mqa.dtype == lyr.wq_a.dtype;
                let r0_gt = q8_relay || lyr.wqkv_gate.dtype == lyr.wq_a.dtype;
                let fuse_qb0 = lyr.wq_b.dtype == TensorDType::Q8_0Soa;
                let fuse_wo0 = lyr.wo.dtype == TensorDType::Q8_0Soa;
                let fuse_abs0 = nope <= 128 && (lyr.wk_b.dtype == TensorDType::Q8_0 || lyr.wk_b.dtype == TensorDType::Q8_0Soa);
                let fuse_unv0 = lyr.wv_b.dtype == TensorDType::Q8_0 || lyr.wv_b.dtype == TensorDType::Q8_0Soa;
                self.rt.hy41_linear(0, lyr.wq_a.ptr, lyr.wq_a.dtype, self.d_cur, self.d_qr, m, self.cfg.q_lora_rank, h, 1.0, false, q8_relay)?;
                self.rt.hy41_linear(0, lyr.wkv_a_mqa.ptr, lyr.wkv_a_mqa.dtype, self.d_cur, self.d_kv_a, m, kv_rank + rot, h, 1.0, false, r0_kv)?;
                self.rt.hy41_linear(0, lyr.wqkv_gate.ptr, lyr.wqkv_gate.dtype, self.d_cur, self.d_attn_gate, m, nh0 * v_dim, h, 1.0, false, r0_gt)?;
                if q8_relay {
                    self.rt.hy41_wait_dma0_on_compute0()?;
                }
                if fuse_qb0 {
                    self.rt.hy41_rmsnorm_to_q8_1(0, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, m, self.cfg.q_lora_rank, eps)?;
                } else {
                    self.rt.hy41_rmsnorm(0, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, m, self.cfg.q_lora_rank, eps)?;
                }
                self.rt.hy41_linear(0, lyr.wq_b.ptr, lyr.wq_b.dtype, self.d_qr, self.d_q_full, m, nh0 * self.cfg.key_length_mla, self.cfg.q_lora_rank, 1.0, false, fuse_qb0)?;
                self.rt.hy41_split_q_and_rope(0, self.d_q_full, if fuse_abs0 { std::ptr::null_mut() } else { self.d_q_nope_hm }, self.d_q_pe, self.d_pos, m, nh0, nope, rot, lyr.freq_base)?;
                self.rt.hy41_mla_absorb_q(0, if fuse_abs0 { std::ptr::null() } else { self.d_q_nope_hm }, self.d_q_pe, lyr.wk_b.ptr, lyr.wk_b.dtype, self.d_q_cur, m, nh0, nope, kv_rank, rot)?;
                self.rt.hy41_kv_norm_rope_write_batch_spec_fp16(0, self.d_kv_a, lyr.attn_kv_a_norm.ptr as *const f32, kv_ptrs, self.d_pos, b, s_or_packed, kv_rank, rot, eps, lyr.freq_base, swa_mode, self.cfg.sliding_window)?;
                if prof { let _ = self.rt.sync_gpu(0); t_mla_qkv += ts.elapsed().as_secs_f64() * 1000.0; }
                let ts_o = if prof { Instant::now() } else { tp0 };
                let mut sel_ptr: *const i32 = std::ptr::null();
                let mut sel_ptr1: *const i32 = std::ptr::null();
                if let (Some(d_idx), Some(ref idx_w)) = (lyr.dsa_idx, &lyr.indexer) {
                    let mut tail_ptrs = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                    let mut pool_ptrs = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                    for (bi, &sid) in slot_ids.iter().enumerate() {
                        tail_ptrs.p[bi] = self.kv_slots[sid].dsa_tail_bufs[d_idx];
                        pool_ptrs.p[bi] = self.kv_slots[sid].dsa_pool_caches[d_idx];
                    }
                    let idim = self.cfg.indexer_key_len;
                    let ih = self.cfg.indexer_heads;
                    self.rt.hy41_linear(0, idx_w.attn_k.ptr, idx_w.attn_k.dtype, self.d_cur, self.d_idx_k, m, idim, h, 1.0, false, false)?;
                    self.rt.hy41_rmsnorm(0, self.d_idx_k, idx_w.k_norm.ptr as *const f32, self.d_idx_k, m, idim, eps)?;
                    self.rt.hy41_linear(0, idx_w.comp_value.ptr, idx_w.comp_value.dtype, self.d_idx_k, self.d_idx_iv, m, idim, idim, 1.0, false, false)?;
                    self.rt.hy41_linear(0, idx_w.comp_gate.ptr, idx_w.comp_gate.dtype, self.d_idx_k, self.d_idx_ig, m, idim, idim, 1.0, false, false)?;
                    self.rt.hy41_indexer_pool_write_batch(
                        0, self.d_idx_iv, self.d_idx_ig, tail_ptrs, pool_ptrs,
                        idx_w.comp_ape.ptr as *const f32, idx_w.comp_norm.ptr as *const f32,
                        self.d_pos, b, s_or_packed, idim, rot, self.cfg.indexer_kpool, eps, lyr.freq_base,
                    )?;
                    if use_sparse_now {
                        let top_k = self.cfg.indexer_top_k;
                        self.rt.hy41_linear(0, idx_w.attn_q_b.ptr, idx_w.attn_q_b.dtype, self.d_qr, self.d_idx_q, m, ih * idim, self.cfg.q_lora_rank, 1.0, false, false)?;
                        self.rt.hy41_linear(0, idx_w.proj.ptr, idx_w.proj.dtype, self.d_cur, self.d_idx_w, m, ih, h, 1.0, false, false)?;
                        for bi in 0..b {
                            let off = user_offs[bi];
                            let sl = s_lens[bi];
                            let last_pos = positions_flat[off + sl - 1];
                            if last_pos + 1 > top_k {
                                let iq_b = unsafe { self.d_idx_q.add(off * ih * idim) };
                                let iw_b = unsafe { self.d_idx_w.add(off * ih) };
                                let pos_b = unsafe { self.d_pos.add(off) };
                                let sel_b0 = unsafe { self.d_idx_sel.add(off * top_k) };
                                self.rt.hy41_indexer_select_pooled(
                                    0, iq_b, iw_b, pool_ptrs.p[bi], pos_b, sel_b0, std::ptr::null_mut(),
                                    sl, last_pos + 1, ih, idim, rot, self.cfg.indexer_kpool, top_k, lyr.freq_base,
                                )?;
                            }
                        }
                        self.rt.hy41_relay_i32_g0_to_g1(self.d_idx_sel, self.d_idx_sel1, m * top_k)?;
                        sel_ptr = self.d_idx_sel;
                        sel_ptr1 = self.d_idx_sel1;
                    }
                }
                if use_sparse_now {
                    self.rt.hy41_mla_attn_batch_spec_sel(1, self.d_q_cur1, kv_ptrs_g1, g1.attn_sinks.ptr as *const f32, self.d_pos1, sel_ptr1, self.cfg.indexer_top_k, if fuse_unv1 { std::ptr::null_mut() } else { self.d_attn_lat1 }, b, s_or_packed, nh1, kv_rank, rot, kq_scale, swa_mode, self.cfg.sliding_window)?;
                    self.rt.hy41_mla_unabsorb_v(1, if fuse_unv1 { std::ptr::null() } else { self.d_attn_lat1 }, g1.wv_b.ptr, g1.wv_b.dtype, self.d_attn_out1, m, nh1, kv_rank, v_dim)?;
                    if fuse_wo1 {
                        self.rt.hy41_sigmoid_mul_to_q8_1(1, self.d_attn_out1, self.d_attn_gate1, m * nh1 * v_dim)?;
                    } else {
                        self.rt.hy41_sigmoid_mul(1, self.d_attn_out1, self.d_attn_gate1, m * nh1 * v_dim)?;
                    }
                    self.rt.hy41_linear(1, g1.wo.ptr, g1.wo.dtype, self.d_attn_out1, self.d_sub_out1, m, h, nh1 * v_dim, 1.0, false, fuse_wo1)?;
                }
                self.rt.hy41_mla_attn_batch_spec_sel(0, self.d_q_cur, kv_ptrs, lyr.attn_sinks.ptr as *const f32, self.d_pos, sel_ptr, self.cfg.indexer_top_k, if fuse_unv0 { std::ptr::null_mut() } else { self.d_attn_lat }, b, s_or_packed, nh0, kv_rank, rot, kq_scale, swa_mode, self.cfg.sliding_window)?;
                self.rt.hy41_mla_unabsorb_v(0, if fuse_unv0 { std::ptr::null() } else { self.d_attn_lat }, lyr.wv_b.ptr, lyr.wv_b.dtype, self.d_attn_out, m, nh0, kv_rank, v_dim)?;
                if fuse_wo0 {
                    self.rt.hy41_sigmoid_mul_to_q8_1(0, self.d_attn_out, self.d_attn_gate, m * nh0 * v_dim)?;
                } else {
                    self.rt.hy41_sigmoid_mul(0, self.d_attn_out, self.d_attn_gate, m * nh0 * v_dim)?;
                }
                self.rt.hy41_linear(0, lyr.wo.ptr, lyr.wo.dtype, self.d_attn_out, self.d_sub_out, m, h, nh0 * v_dim, 1.0, false, fuse_wo0)?;

                self.rt.hy41_reduce_f32_g1_to_g0(self.d_sub_out, self.d_sub_out1, m * h)?;
                if lyr.hc_ffn_fn.dtype == TensorDType::Q8_0Soa {
                    self.rt.hy41_rmsnorm_hc_post_add_to_q8_1(0, self.d_h4, self.d_sub_out, lyr.attn_post_norm.ptr as *const f32, self.d_hc_post, m, hc, h, eps)?;
                } else {
                    self.rt.hy41_rmsnorm_hc_post_add(0, self.d_h4, self.d_sub_out, lyr.attn_post_norm.ptr as *const f32, self.d_hc_post, m, hc, h, eps)?;
                }
                if prof { let _ = self.rt.sync_all(); t_mla_out += ts_o.elapsed().as_secs_f64() * 1000.0; }
            } else {
                let nh = lyr.n_heads;
                let use_sparse_now = !lyr.is_swa && any_sparse_dsa;
                self.rt.hy41_linear(0, lyr.wq_a.ptr, lyr.wq_a.dtype, self.d_cur, self.d_qr, m, self.cfg.q_lora_rank, h, 1.0, false, false)?;
                self.rt.hy41_rmsnorm(0, self.d_qr, lyr.attn_q_a_norm.ptr as *const f32, self.d_qr, m, self.cfg.q_lora_rank, eps)?;
                self.rt.hy41_linear(0, lyr.wq_b.ptr, lyr.wq_b.dtype, self.d_qr, self.d_q_full, m, nh * self.cfg.key_length_mla, self.cfg.q_lora_rank, 1.0, false, false)?;
                self.rt.hy41_split_q_and_rope(0, self.d_q_full, self.d_q_nope_hm, self.d_q_pe, self.d_pos, m, nh, nope, rot, lyr.freq_base)?;
                self.rt.hy41_mla_absorb_q(0, self.d_q_nope_hm, self.d_q_pe, lyr.wk_b.ptr, lyr.wk_b.dtype, self.d_q_cur, m, nh, nope, kv_rank, rot)?;
                self.rt.hy41_linear(0, lyr.wkv_a_mqa.ptr, lyr.wkv_a_mqa.dtype, self.d_cur, self.d_kv_a, m, kv_rank + rot, h, 1.0, false, false)?;
                self.rt.hy41_kv_norm_rope_write_batch_spec_fp16(0, self.d_kv_a, lyr.attn_kv_a_norm.ptr as *const f32, kv_ptrs, self.d_pos, b, s_or_packed, kv_rank, rot, eps, lyr.freq_base, swa_mode, self.cfg.sliding_window)?;
                let mut sel_ptr: *const i32 = std::ptr::null();
                if let (Some(d_idx), Some(ref idx_w)) = (lyr.dsa_idx, &lyr.indexer) {
                    let mut tail_ptrs = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                    let mut pool_ptrs = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                    for (bi, &sid) in slot_ids.iter().enumerate() {
                        tail_ptrs.p[bi] = self.kv_slots[sid].dsa_tail_bufs[d_idx];
                        pool_ptrs.p[bi] = self.kv_slots[sid].dsa_pool_caches[d_idx];
                    }
                    let idim = self.cfg.indexer_key_len;
                    let ih = self.cfg.indexer_heads;
                    self.rt.hy41_linear(0, idx_w.attn_k.ptr, idx_w.attn_k.dtype, self.d_cur, self.d_idx_k, m, idim, h, 1.0, false, false)?;
                    self.rt.hy41_rmsnorm(0, self.d_idx_k, idx_w.k_norm.ptr as *const f32, self.d_idx_k, m, idim, eps)?;
                    self.rt.hy41_linear(0, idx_w.comp_value.ptr, idx_w.comp_value.dtype, self.d_idx_k, self.d_idx_iv, m, idim, idim, 1.0, false, false)?;
                    self.rt.hy41_linear(0, idx_w.comp_gate.ptr, idx_w.comp_gate.dtype, self.d_idx_k, self.d_idx_ig, m, idim, idim, 1.0, false, false)?;
                    self.rt.hy41_indexer_pool_write_batch(
                        0, self.d_idx_iv, self.d_idx_ig, tail_ptrs, pool_ptrs,
                        idx_w.comp_ape.ptr as *const f32, idx_w.comp_norm.ptr as *const f32,
                        self.d_pos, b, s_or_packed, idim, rot, self.cfg.indexer_kpool, eps, lyr.freq_base,
                    )?;
                    if use_sparse_now {
                        let top_k = self.cfg.indexer_top_k;
                        self.rt.hy41_linear(0, idx_w.attn_q_b.ptr, idx_w.attn_q_b.dtype, self.d_qr, self.d_idx_q, m, ih * idim, self.cfg.q_lora_rank, 1.0, false, false)?;
                        self.rt.hy41_linear(0, idx_w.proj.ptr, idx_w.proj.dtype, self.d_cur, self.d_idx_w, m, ih, h, 1.0, false, false)?;
                        for bi in 0..b {
                            let off = user_offs[bi];
                            let sl = s_lens[bi];
                            let last_pos = positions_flat[off + sl - 1];
                            if last_pos + 1 > top_k {
                                let iq_b = unsafe { self.d_idx_q.add(off * ih * idim) };
                                let iw_b = unsafe { self.d_idx_w.add(off * ih) };
                                let pos_b = unsafe { self.d_pos.add(off) };
                                let sel_b0 = unsafe { self.d_idx_sel.add(off * top_k) };
                                self.rt.hy41_indexer_select_pooled(
                                    0, iq_b, iw_b, pool_ptrs.p[bi], pos_b, sel_b0, std::ptr::null_mut(),
                                    sl, last_pos + 1, ih, idim, rot, self.cfg.indexer_kpool, top_k, lyr.freq_base,
                                )?;
                            }
                        }
                        sel_ptr = self.d_idx_sel;
                    }
                }
                self.rt.hy41_mla_attn_batch_spec_sel(0, self.d_q_cur, kv_ptrs, lyr.attn_sinks.ptr as *const f32, self.d_pos, sel_ptr, self.cfg.indexer_top_k, self.d_attn_lat, b, s_or_packed, nh, kv_rank, rot, kq_scale, swa_mode, self.cfg.sliding_window)?;
                self.rt.hy41_mla_unabsorb_v(0, self.d_attn_lat, lyr.wv_b.ptr, lyr.wv_b.dtype, self.d_attn_out, m, nh, kv_rank, v_dim)?;
                self.rt.hy41_linear(0, lyr.wqkv_gate.ptr, lyr.wqkv_gate.dtype, self.d_cur, self.d_attn_gate, m, nh * v_dim, h, 1.0, false, false)?;
                self.rt.hy41_sigmoid_mul(0, self.d_attn_out, self.d_attn_gate, m * nh * v_dim)?;
                self.rt.hy41_linear(0, lyr.wo.ptr, lyr.wo.dtype, self.d_attn_out, self.d_sub_out, m, h, nh * v_dim, 1.0, false, false)?;
                if lyr.hc_ffn_fn.dtype == TensorDType::Q8_0Soa {
                    self.rt.hy41_rmsnorm_hc_post_add_to_q8_1(0, self.d_h4, self.d_sub_out, lyr.attn_post_norm.ptr as *const f32, self.d_hc_post, m, hc, h, eps)?;
                } else {
                    self.rt.hy41_rmsnorm_hc_post_add(0, self.d_h4, self.d_sub_out, lyr.attn_post_norm.ptr as *const f32, self.d_hc_post, m, hc, h, eps)?;
                }
                if prof { let _ = self.rt.sync_gpu(0); t_mla_out += ts.elapsed().as_secs_f64() * 1000.0; }
            }

            let ts = if prof { Instant::now() } else { tp0 };
            let ffn_q8_ready = lyr.hc_ffn_fn.dtype == TensorDType::Q8_0Soa;
            let ffn_cur_q8 = lyr.latent_moe.as_ref().map(|moe| moe.gate_inp.dtype == TensorDType::Q8_0Soa || moe.routed_down.dtype == TensorDType::Q8_0Soa).unwrap_or(false)
                || lyr.dense_ffn.as_ref().map(|d| m >= 2 && m <= 8 && d.gate.dtype == TensorDType::Q8_0Soa && d.up.dtype == TensorDType::Q8_0Soa).unwrap_or(false);
            if !ffn_q8_ready {
                self.rt.hy41_rmsnorm(0, self.d_h4, std::ptr::null(), self.d_h4_norm, m, hc_dim, eps)?;
            }
            self.rt.hy41_linear(0, lyr.hc_ffn_fn.ptr, lyr.hc_ffn_fn.dtype, self.d_h4_norm, self.d_hc_mixes, m, 2 * hc, hc_dim, 1.0, false, ffn_q8_ready)?;
            if ffn_cur_q8 {
                self.rt.hy41_hc_pre_reduce_rmsnorm_to_q8_1(0, self.d_h4, self.d_hc_mixes, lyr.hc_ffn_scale.ptr as *const f32, lyr.hc_ffn_base.ptr as *const f32, lyr.ffn_norm.ptr as *const f32, self.d_cur, self.d_hc_post, m, hc, h, self.cfg.hc_eps, self.cfg.hc_magnitude, eps)?;
            } else {
                self.rt.hy41_hc_pre_reduce_rmsnorm(0, self.d_h4, self.d_hc_mixes, lyr.hc_ffn_scale.ptr as *const f32, lyr.hc_ffn_base.ptr as *const f32, lyr.ffn_norm.ptr as *const f32, self.d_cur, self.d_hc_post, m, hc, h, self.cfg.hc_eps, self.cfg.hc_magnitude, eps)?;
            }
            if prof { let _ = self.rt.sync_gpu(0); t_hc_ffn += ts.elapsed().as_secs_f64() * 1000.0; }

            let ts = if prof { Instant::now() } else { tp0 };
            if let Some(ref dffn) = lyr.dense_ffn {
                let ff = self.cfg.feed_forward_length;
                if m == 1 && dffn.gate.dtype == TensorDType::Q8_0Soa && dffn.up.dtype == TensorDType::Q8_0Soa {
                    self.rt.shexp_m1_gate_up_silu_q8_soa(0, dffn.gate.ptr, dffn.up.ptr, self.d_cur, self.d_ffn_g, h, ff)?;
                } else if m >= 2 && m <= 8 && dffn.gate.dtype == TensorDType::Q8_0Soa && dffn.up.dtype == TensorDType::Q8_0Soa {
                    self.rt.hy41_shexp_mt_gate_up_silu_q8_soa(0, dffn.gate.ptr, dffn.up.ptr, self.d_cur, self.d_ffn_g, m, h, ff, ffn_cur_q8)?;
                } else {
                    let reuse_u = dffn.up.dtype == dffn.gate.dtype;
                    self.rt.hy41_linear(0, dffn.gate.ptr, dffn.gate.dtype, self.d_cur, self.d_ffn_g, m, ff, h, 1.0, false, false)?;
                    self.rt.hy41_linear(0, dffn.up.ptr, dffn.up.dtype, self.d_cur, self.d_ffn_u, m, ff, h, 1.0, false, reuse_u)?;
                    self.rt.hy41_silu_mul_clamp(0, self.d_ffn_g, self.d_ffn_u, self.d_ffn_g, m * ff, 0.0)?;
                }
                self.rt.hy41_linear(0, dffn.down.ptr, dffn.down.dtype, self.d_ffn_g, self.d_sub_out, m, h, ff, 1.0, false, false)?;
            } else if let Some(ref moe) = lyr.latent_moe {
                self.run_latent_moe_layer(moe, m, ffn_cur_q8)?;
            }

            let next_can_q8 = if l + 1 < self.cfg.block_count {
                self.layers[l + 1].engram.is_none() && self.layers[l + 1].hc_attn_fn.dtype == TensorDType::Q8_0Soa
            } else {
                self.output_hc_fn.dtype == TensorDType::Q8_0Soa
            };
            if next_can_q8 {
                self.rt.hy41_rmsnorm_hc_post_add_to_q8_1(0, self.d_h4, self.d_sub_out, lyr.ffn_post_norm.ptr as *const f32, self.d_hc_post, m, hc, h, eps)?;
                h4_q8_ready = true;
            } else {
                self.rt.hy41_rmsnorm_hc_post_add(0, self.d_h4, self.d_sub_out, lyr.ffn_post_norm.ptr as *const f32, self.d_hc_post, m, hc, h, eps)?;
                h4_q8_ready = false;
            }
            if prof { let _ = self.rt.sync_all(); t_moe += ts.elapsed().as_secs_f64() * 1000.0; }
        }
        if let Some(jh) = eng_h0.take() { let _ = jh.join(); }
        if let Some(jh) = eng_h13.take() { let _ = jh.join(); }

        let ts = if prof { Instant::now() } else { tp0 };
        if !h4_q8_ready {
            self.rt.hy41_rmsnorm(0, self.d_h4, std::ptr::null(), self.d_h4_norm, m, hc_dim, eps)?;
        }
        self.rt.hy41_linear(0, self.output_hc_fn.ptr, self.output_hc_fn.dtype, self.d_h4_norm, self.d_hc_mixes, m, hc, hc_dim, 1.0, false, h4_q8_ready)?;
        self.rt.hy41_hc_head_reduce(0, self.d_h4, self.d_hc_mixes, self.output_hc_scale.ptr as *const f32, self.output_hc_base.ptr as *const f32, self.d_cur, m, hc, h, self.cfg.hc_eps)?;
        let fuse_lm = self.output_head.dtype == TensorDType::Q8_0Soa;
        if fuse_lm {
            self.rt.hy41_rmsnorm_to_q8_1(0, self.d_cur, self.output_norm.ptr as *const f32, self.d_h_nextn, m, h, eps)?;
        } else {
            self.rt.hy41_rmsnorm(0, self.d_cur, self.output_norm.ptr as *const f32, self.d_h_nextn, m, h, eps)?;
        }
        self.rt.hy41_linear(0, self.output_head.ptr, self.output_head.dtype, self.d_h_nextn, self.d_logits, m, self.cfg.vocab_size, h, 1.0, false, fuse_lm)?;
        if cap_active {
            match self.rt.graph_end_capture(0) {
                Ok(exec) => {
                    cap_segs[4] = exec;
                    self.rt.graph_launch(0, exec)?;
                }
                Err(e) => {
                    eprintln!("[QiangDong v1.0.0] SpecVerify graph end seg4 failed: {:?}", e);
                    cap_ok = false;
                }
            }
        }
        if use_graph {
            let mut map = self.graph_cache.lock().unwrap();
            if graph_mode == 1 {
                if cap_ok && cap_segs.iter().all(|p| !p.is_null()) {
                    map.insert(gkey, Hy41GraphEntry::Captured(cap_segs));
                } else {
                    for p in cap_segs {
                        if !p.is_null() { self.rt.graph_destroy(0, p); }
                    }
                    map.insert(gkey, Hy41GraphEntry::Failed);
                }
            } else if !map.contains_key(&gkey) {
                map.insert(gkey, Hy41GraphEntry::Warmup);
            }
        }
        if prof {
            let _ = self.rt.sync_all();
            t_lm += ts.elapsed().as_secs_f64() * 1000.0;
            let tot = t_engram_cpu + t_engram_gpu + t_hc_attn + t_mla_qkv + t_mla_out + t_hc_ffn + t_moe + t_lm;
            eprintln!(
                "[QD_PROFILE_SPEC B={} S={:?} M={:2}] tot={:6.2}ms | engCPU={:5.2} engGPU={:4.2} hcA={:4.2} qkv={:5.2} outO={:5.2} hcF={:4.2} moe={:6.2} lm={:4.2}",
                b, s_lens, m, tot, t_engram_cpu, t_engram_gpu, t_hc_attn, t_mla_qkv, t_mla_out, t_hc_ffn, t_moe, t_lm
            );
        }
        Ok(())
        })?;
        Ok(())
    }

    /// v17.0 Batched Speculative Step for `C1..C4` (`B = 1..4` simultaneous users, ALL temperatures `T >= 0`!):
    /// - Zero-cost Online Softmax-Top1 confidence from `DFly2.1` + **Closed-Form Dinkelbach Truncation**:
    ///   - `B = 1`: exact renewal-rate optimal `k* in 0..=11` (fixes high-entropy prose `M=5 -> M=2/1` AND enables decoupled 6-Gram `propose_after` superblock up to `K=11` / `M=12`!).
    ///   - `B = 2..4`: **Provably Globally Optimal Top-K Dinkelbach Allocator** across all users inside Volta's `M <= 8` window!
    /// - **Strictly Lossless `TVD = 0` `T > 0` Speculative Rejection Sampling**: supports pure greedy, pure stochastic (`T=0.6/0.7`), AND mixed-temperature `C4` batches simultaneously!
    pub fn step_batch_dfly2_ex(
        &mut self,
        slot_ids: &[usize],
        anchor_toks: &[u32],
        anchor_positions: &[usize],
        k_draft: usize,
        params: &[&SamplingParams],
        rngs: &mut [u64],
    ) -> Result<Option<(Vec<(Vec<u32>, u32)>, usize, usize)>> {
        let Some(ref df) = self.dfly2 else { return Ok(None); };
        let b = slot_ids.len();
        if b == 0 || b > 4 || params.len() != b || rngs.len() != b {
            return Ok(None);
        }
        let auto_mode = k_draft == 0;
        let max_df_k = df.max_draft_used;
        let img_pad_id = self.tokenizer.token_to_id.get("<｜hy_image▁pad:opensource｜>").copied().unwrap_or(120_120);
        let vocab_u32 = self.cfg.vocab_size as u32;

        // Sync anchor tokens into per-slot sentinel-safe 4/6-Gram PLD before probing
        for bi in 0..b {
            let sid = slot_ids[bi];
            if self.kv_slots[sid].pld.len() == anchor_positions[bi] {
                let tok = anchor_toks[bi];
                if tok == img_pad_id || tok >= vocab_u32 {
                    self.kv_slots[sid].pld.push_sentinel();
                } else {
                    self.kv_slots[sid].pld.push(tok);
                }
            }
        }

        // Choose DFly2.1 neural draft width (kept in sweet spot so M_df = B * df_k_req <= 8 for C2..C4!)
        let df_k_req = if auto_mode {
            match b {
                1 => self.kv_slots[slot_ids[0]].adaptive_k.clamp(4, max_df_k.min(5)),
                2 => max_df_k.min(3),
                3 => max_df_k.min(2),
                _ => max_df_k.min(2), // B=4 x K=2 = 8 -> fits fused Q8_0_SOA FFN + gives Global Top-4 2-step lookahead!
            }
        } else {
            let max_k_for_b = (16 / b).saturating_sub(1).max(1);
            let k = max_df_k.min(k_draft).min(max_k_for_b);
            if k == 0 { return Ok(None); }
            k
        };

        if self.host_dsa_kv || slot_ids.iter().any(|&sid| self.kv_slots[sid].mrope_delta != 0) {
            return Ok(None);
        }
        for &pos in anchor_positions {
            if pos + df_k_req + 2 >= self.slot_ctx {
                return Ok(None);
            }
        }

        let prof_df = std::env::var("QD_DFLY2_PROF").map(|v| v == "1").unwrap_or(false);
        let t_df0 = Instant::now();
        let all_greedy = params.iter().all(|p| p.temperature <= 1e-4);

        // Prepare per-user draft temperatures & Gumbel-Max seeds
        let mut temps = [0.0f32; 4];
        let mut seeds = [0u64; 4];
        for bi in 0..b {
            temps[bi] = params[bi].temperature;
            if temps[bi] > 1e-4 {
                rngs[bi] = rngs[bi].wrapping_add(0x9e3779b97f4a7c15);
                seeds[bi] = rngs[bi];
            }
        }

        // Fast-path: pure greedy C1 strong 4/6-Gram anchor match bypasses DFly2.1 completely!
        let mut used_pure_pld = false;
        let mut cand_tokens: Vec<Vec<u32>> = Vec::with_capacity(b);
        let mut cand_probs: Vec<Vec<f32>> = Vec::with_capacity(b);
        let mut cand_confs: Vec<Vec<f32>> = Vec::with_capacity(b);
        let mut cand_point_mass: Vec<Vec<bool>> = Vec::with_capacity(b);
        let mut neural_k_run = 0usize;

        if b == 1 && all_greedy && auto_mode && pld_enabled() {
            let sid = slot_ids[0];
            let k_cap = 11usize.min(self.slot_ctx.saturating_sub(anchor_positions[0] + 2));
            if let Some((merged, p_kept, mlen)) = self.kv_slots[sid].pld.propose_after(&[], &[], k_cap) {
                if p_kept == 0 && mlen >= 8 && merged.len() >= 4 {
                    used_pure_pld = true;
                    let len = merged.len();
                    cand_tokens.push(merged);
                    cand_probs.push(vec![1.0; len]);
                    cand_confs.push(vec![0.93; len]);
                    cand_point_mass.push(vec![true; len]);
                }
            }
        }

        if !used_pure_pld {
            let h = self.cfg.embedding_length;
            let d_h_ptrs: Vec<*const f32> = slot_ids
                .iter()
                .map(|&sid| unsafe { self.d_slot_h_nextn.add(sid * h) as *const f32 })
                .collect();
            let dsa_kv_ptrs: Vec<QdSlotPtrs8> = self
                .dfly2_dsa_indices
                .iter()
                .map(|&dsa_idx| {
                    let mut p = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                    for (bi, &sid) in slot_ids.iter().enumerate() {
                        p.p[bi] = self.kv_slots[sid].dsa_kv_caches[dsa_idx];
                    }
                    p
                })
                .collect();
            let (draft_lm_ptr, draft_lm_dt) = match self.draft_lm_head {
                Some(ref w) => (w.ptr as *const c_void, w.dtype),
                None => (self.output_head.ptr as *const c_void, self.output_head.dtype),
            };
            let batch_df = df.draft_block_batch_ex(
                &self.rt, anchor_toks, anchor_positions, &d_h_ptrs,
                self.token_embd.ptr, self.token_embd.dtype,
                draft_lm_ptr, draft_lm_dt,
                self.cfg.vocab_size, &dsa_kv_ptrs, self.slot_ctx, df_k_req,
                &temps[..b], &seeds[..b], self.dsa_kv_q8,
            )?;
            neural_k_run = df_k_req;
            for bi in 0..b {
                let mut toks = batch_df.tokens[bi].clone();
                let mut probs = batch_df.probs[bi].clone();
                let mut confs = batch_df.confs[bi].clone();
                let mut pm = vec![false; toks.len()];

                // v17.0 6-Gram `propose_after` tail-chaining (with 0.90 confidence shield & superblock K<=11 for C1!)
                if auto_mode && pld_enabled() {
                    let sid = slot_ids[bi];
                    let ctx_rem = self.slot_ctx.saturating_sub(anchor_positions[bi] + 2);
                    let max_chain = if b == 1 { 11usize.min(ctx_rem) } else { (8 - b).min(ctx_rem) };
                    if let Some((merged, p_kept, mlen)) = self.kv_slots[sid].pld.propose_after(&toks, &confs, max_chain) {
                        let tail_conf = if mlen >= 12 { 0.94 } else if mlen >= 8 { 0.90 } else { 0.84 };
                        let nlen = merged.len();
                        toks = merged;
                        probs.resize(nlen, 1.0);
                        confs.resize(nlen, tail_conf);
                        pm.resize(nlen, false);
                        for j in p_kept..nlen {
                            probs[j] = 1.0;
                            confs[j] = tail_conf;
                            pm[j] = true; // Point-mass proposal -> exact TVD=0 rejection on T>0!
                        }
                    }
                }
                cand_tokens.push(toks);
                cand_probs.push(probs);
                cand_confs.push(confs);
                cand_point_mass.push(pm);
            }
        }
        let df_ms = t_df0.elapsed().as_secs_f64() * 1000.0;
        if !used_pure_pld {
            self.pav_costs.observe_draft(df_ms as f32);
        }
        if cand_tokens.is_empty() {
            return Ok(None);
        }

        // Determine per-user verify lengths `user_ks` via Closed-Form Dinkelbach + Online PAV Cost Table!
        // Empirically proven: use raw unscaled online softmax confidence + min_keep=1 after DFly2.1 ran!
        let mut user_ks = [0usize; 4];
        if auto_mode && dinkelbach_enabled() {
            let draft_cost = if used_pure_pld { 0.05 } else { self.pav_costs.draft_ms() };
            let verify_costs = self.pav_costs.costs();
            if b == 1 {
                let k_opt = dinkelbach_c1_keep(&cand_confs[0], draft_cost, verify_costs);
                user_ks[0] = if used_pure_pld { k_opt } else { k_opt.max(1).min(cand_tokens[0].len()) };
            } else {
                let conf_slices: Vec<&[f32]> = cand_confs.iter().map(|v| v.as_slice()).collect();
                let alloc = dinkelbach_batch_allocate(&conf_slices, 8, 8 - b, draft_cost, verify_costs);
                for bi in 0..b {
                    user_ks[bi] = alloc[bi].min(cand_tokens[bi].len());
                }
            }
        } else if auto_mode {
            // Fallback static policy when QD_DINKELBACH=0 (clean A/B baseline!)
            match b {
                1 => { user_ks[0] = cand_tokens[0].len().min(if used_pure_pld { 7 } else { df_k_req }); }
                2 => { user_ks[0] = cand_tokens[0].len().min(3); user_ks[1] = cand_tokens[1].len().min(3); }
                3 => {
                    for bi in 0..3 { user_ks[bi] = cand_tokens[bi].len().min(if bi < 2 { 2 } else { 1 }); }
                }
                _ => {
                    for bi in 0..b { user_ks[bi] = cand_tokens[bi].len().min(1); }
                }
            }
        } else {
            for bi in 0..b {
                user_ks[bi] = df_k_req.min(cand_tokens[bi].len());
            }
        }

        let mut s_lens = Vec::with_capacity(b);
        let mut user_offs = [0usize; 4];
        let mut m = 0usize;
        for bi in 0..b {
            let ku = user_ks[bi].min(cand_tokens[bi].len());
            user_ks[bi] = ku;
            user_offs[bi] = m;
            s_lens.push(1 + ku);
            m += 1 + ku;
        }

        let mut verify_toks = Vec::with_capacity(m);
        let mut verify_pos = Vec::with_capacity(m);
        for bi in 0..b {
            verify_toks.push(anchor_toks[bi]);
            verify_pos.push(anchor_positions[bi]);
            for j in 0..user_ks[bi] {
                verify_toks.push(cand_tokens[bi][j]);
                verify_pos.push(anchor_positions[bi] + 1 + j);
            }
        }
        let t_vf0 = Instant::now();
        self.forward_batch_spec_verify_het(slot_ids, &verify_toks, &verify_pos, &s_lens)?;

        // Mask Hy4.1 tool special tokens on GPU 0 for any no-tools user BEFORE argmax / D2H (< 0.5 us!)
        for bi in 0..b {
            if params[bi].ban_tool_tokens {
                let row_ptr = unsafe { self.d_logits.add(user_offs[bi] * self.cfg.vocab_size) };
                self.rt.hy41_mask_tool_logits(0, row_ptr, s_lens[bi], self.cfg.vocab_size)?;
            }
        }

        // Fast GPU argmax for greedy users (zero logit D2H!)
        let any_greedy = params.iter().any(|p| p.temperature <= 1e-4);
        let mut tgt_ids = vec![0u32; m];
        let mut pav_vf_recorded = false;
        if any_greedy {
            self.rt.argmax_batch_f32(0, self.d_logits, m, self.cfg.vocab_size, &mut tgt_ids)?;
            let vf_ms = t_vf0.elapsed().as_secs_f64() * 1000.0;
            self.pav_costs.observe_verify(m, vf_ms as f32);
            pav_vf_recorded = true;
            if prof_df {
                eprintln!("[DFLY2_PROF B={} S={:?} M={} {} T0={:.2}] draft={:.2}ms verify={:.2}ms tot={:.2}ms",
                    b, s_lens, m, if used_pure_pld { "PLD" } else { "DF2" }, temps[0], df_ms, vf_ms, df_ms + vf_ms);
            }
        }

        let h = self.cfg.embedding_length;
        let v = self.cfg.vocab_size;
        let mut out = Vec::with_capacity(b);
        let mut total_prop = 0usize;
        let mut total_acc = 0usize;
        let mut row_buf: Vec<f32> = Vec::new();
        let mut draft_row_buf: Vec<f32> = Vec::new();
        let df_logits_ptr = self.dfly2.as_ref().map(|d| d.draft_logits_ptr()).unwrap_or(std::ptr::null());

        for bi in 0..b {
            let sid = slot_ids[bi];
            let base = user_offs[bi];
            let ku = user_ks[bi];
            let up = params[bi];
            let mut accepted = 0usize;
            let bonus_tok: u32;

            if up.temperature <= 1e-4 {
                // Exact greedy verification (zero D2H)
                for j in 0..ku {
                    if tgt_ids[base + j] == cand_tokens[bi][j] {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
                bonus_tok = tgt_ids[base + accepted];
            } else {
                // Strictly lossless TVD = 0 stochastic speculative rejection sampling!
                if row_buf.len() != v {
                    row_buf.resize(v, 0.0);
                }
                let mut rejected_tok: Option<u32> = None;
                for j in 0..ku {
                    let row_ptr = unsafe { self.d_logits.add((base + j) * v) };
                    self.rt.memcpy_d2h(0, row_buf.as_mut_ptr() as *mut c_void, row_ptr as *const c_void, v * 4)?;
                    if !pav_vf_recorded {
                        let vf_ms = t_vf0.elapsed().as_secs_f64() * 1000.0;
                        self.pav_costs.observe_verify(m, vf_ms as f32);
                        pav_vf_recorded = true;
                    }
                    let p_dist = build_sparse_target_probs(&row_buf, up);
                    let dtok = cand_tokens[bi][j];
                    let p_val = p_dist.iter().find(|&&(t, _)| t == dtok).map(|x| x.1).unwrap_or(0.0);
                    let is_pm = cand_point_mass[bi][j];
                    let accept_prob = if is_pm {
                        p_val
                    } else {
                        let q_val = cand_probs[bi][j].max(1e-30);
                        (p_val / q_val).min(1.0)
                    };
                    let u_acc = next_u01(&mut rngs[bi]);
                    if u_acc < accept_prob {
                        accepted += 1;
                    } else {
                        let u_res = next_u01(&mut rngs[bi]);
                        let corr = if is_pm || df_logits_ptr.is_null() || j >= neural_k_run {
                            sample_residual_tvd0(&p_dist, None, up.temperature, Some(dtok), u_res)
                        } else {
                            if draft_row_buf.len() != v {
                                draft_row_buf.resize(v, 0.0);
                            }
                            let q_ptr = unsafe { df_logits_ptr.add((bi * neural_k_run + j) * v) };
                            self.rt.memcpy_d2h(0, draft_row_buf.as_mut_ptr() as *mut c_void, q_ptr as *const c_void, v * 4)?;
                            sample_residual_tvd0(&p_dist, Some(&draft_row_buf), up.temperature, None, u_res)
                        };
                        rejected_tok = Some(corr);
                        break;
                    }
                }
                bonus_tok = if let Some(rtok) = rejected_tok {
                    rtok
                } else {
                    let row_ptr = unsafe { self.d_logits.add((base + ku) * v) };
                    self.rt.memcpy_d2h(0, row_buf.as_mut_ptr() as *mut c_void, row_ptr as *const c_void, v * 4)?;
                    let p_dist = build_sparse_target_probs(&row_buf, up);
                    let u_b = next_u01(&mut rngs[bi]);
                    sample_categorical(&p_dist, u_b)
                };
            }

            let src_h = unsafe { self.d_h_nextn.add((base + accepted) * h) };
            let dst_h = unsafe { self.d_slot_h_nextn.add(sid * h) };
            self.rt.memcpy_d2d(0, dst_h as *mut c_void, src_h as *const c_void, h * 4)?;
            self.kv_slots[sid].seq_tokens.truncate(anchor_positions[bi] + 1 + accepted);
            {
                let ct = &mut self.kv_slots[sid].cached_tokens;
                if ct.len() >= anchor_positions[bi] {
                    ct.truncate(anchor_positions[bi]);
                    ct.push(anchor_toks[bi]);
                    if accepted > 0 {
                        ct.extend_from_slice(&cand_tokens[bi][..accepted]);
                    }
                }
            }
            if accepted > 0 {
                self.kv_slots[sid].pld.extend_sanitized(&cand_tokens[bi][..accepted], img_pad_id, vocab_u32);
            }
            if ku > 0 {
                let step_rate = accepted as f32 / ku as f32;
                let slot_st = &mut self.kv_slots[sid];
                slot_st.ewma_acc = 0.65 * slot_st.ewma_acc + 0.35 * step_rate;
                if !used_pure_pld {
                    let mean_pred: f32 = cand_confs[bi][..ku].iter().copied().sum::<f32>() / (ku as f32);
                    if mean_pred > 0.08 {
                        let obs_ratio = (step_rate / mean_pred).clamp(0.35, 1.05);
                        slot_st.cal_ratio = 0.78 * slot_st.cal_ratio + 0.22 * obs_ratio;
                    }
                    if accepted >= ku && slot_st.ewma_acc >= 0.85 {
                        slot_st.adaptive_k = 5.min(max_df_k);
                    } else {
                        slot_st.adaptive_k = 4.min(max_df_k);
                    }
                }
            }
            total_prop += ku;
            total_acc += accepted;
            out.push((cand_tokens[bi][..accepted].to_vec(), bonus_tok));
        }
        Ok(Some((out, total_prop, total_acc)))
    }

    /// Greedy convenience wrapper around `step_batch_dfly2_ex`.
    pub fn step_batch_dfly2(
        &mut self,
        slot_ids: &[usize],
        anchor_toks: &[u32],
        anchor_positions: &[usize],
        k_draft: usize,
    ) -> Result<Option<(Vec<(Vec<u32>, u32)>, usize, usize)>> {
        let greedy = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            ..SamplingParams::default()
        };
        let params = vec![&greedy; slot_ids.len()];
        let mut rngs = vec![1u64; slot_ids.len()];
        self.step_batch_dfly2_ex(slot_ids, anchor_toks, anchor_positions, k_draft, &params, &mut rngs)
    }

    /// v17.0 4-Slot Multi-Turn Prefix KV Cache Matcher (with SWA-512 Safety Window + Multimodal Visual Fingerprint!).
    /// Returns `(best_slot_id, safe_resume_pos)` among `free_slots`.
    pub fn find_best_prefix_slot(&self, free_slots: &[usize], prompt_ids: &[u32], vis_hash: u64) -> (usize, usize) {
        let mut best_sid = free_slots[free_slots.len() - 1];
        let mut best_resume = 0usize;
        let swa_win = self.cfg.sliding_window;
        let max_reuse = prompt_ids.len().saturating_sub(1);
        for &sid in free_slots {
            let slot = &self.kv_slots[sid];
            if (vis_hash != 0 || slot.cached_vis_hash != 0) && slot.cached_vis_hash != vis_hash {
                continue;
            }
            let old_len = slot.cached_tokens.len();
            if old_len == 0 {
                continue;
            }
            let mut lcp = 0usize;
            let lim = old_len.min(max_reuse);
            while lcp < lim && slot.cached_tokens[lcp] == prompt_ids[lcp] {
                lcp += 1;
            }
            if lcp == 0 {
                continue;
            }
            // 2x SWA-512 ring capacity (1024 slots) + 4-token aligned DSA Pool Cache boundary (`& !3`):
            // any divergence `old_len + 16 <= lcp + swa_win` is 100% disjoint from `[lcp - 511 .. lcp - 1] mod 1024`
            // -> ZERO SWA overwrite, ZERO stale pool tail!
            let safe_pos = if old_len + 16 <= swa_win * 2 || old_len + 16 <= lcp + swa_win {
                lcp & !3
            } else {
                0
            };
            if safe_pos > best_resume {
                best_resume = safe_pos;
                best_sid = sid;
            }
        }
        (best_sid, best_resume)
    }

    /// Prepare slot `slot` for incremental chunked prefill starting at `resume_pos` (preserving cached prefix KV!).
    /// Returns the initial visual embedding cursor `vis_cur` (skipping cached image pads).
    pub fn prepare_slot_for_prefill(&mut self, slot: usize, prompt_ids: &[u32], vis_hash: u64, resume_pos: usize) -> usize {
        self.prepare_slot_for_prefill_mrope(slot, prompt_ids, vis_hash, resume_pos, None, 0)
    }

    /// Prepare slot `slot` for incremental chunked prefill with optional 3D M-RoPE `(t, h, w)` coordinates
    /// (`hy_v4_flash.rope.dimension_sections = [12, 10, 10, 0]`) and post-prompt `rope_delta`.
    pub fn prepare_slot_for_prefill_mrope(
        &mut self,
        slot: usize,
        prompt_ids: &[u32],
        vis_hash: u64,
        resume_pos: usize,
        mrope_pos: Option<&[i32]>,
        rope_delta: i32,
    ) -> usize {
        let img_pad_id = self.tokenizer.token_to_id.get("<｜hy_image▁pad:opensource｜>").copied().unwrap_or(120_120);
        let vocab_u32 = self.cfg.vocab_size as u32;
        if resume_pos == 0 {
            self.reset_slot(slot);
            let s = &mut self.kv_slots[slot];
            s.cached_vis_hash = vis_hash;
            if let Some(mp) = mrope_pos {
                s.mrope_prompt_pos = mp.to_vec();
            }
            s.mrope_delta = rope_delta;
            s.pld.extend_sanitized(prompt_ids, img_pad_id, vocab_u32);
            return 0;
        }
        let s = &mut self.kv_slots[slot];
        s.seq_tokens.truncate(resume_pos);
        s.cached_tokens.truncate(resume_pos);
        s.cached_vis_hash = vis_hash;
        s.mrope_prompt_pos = mrope_pos.map(|mp| mp.to_vec()).unwrap_or_default();
        s.mrope_delta = rope_delta;
        s.pld.clear();
        s.pld.extend_sanitized(prompt_ids, img_pad_id, vocab_u32);
        s.ewma_acc = 0.65;
        s.cal_ratio = 0.85;
        s.adaptive_k = 4;
        prompt_ids[..resume_pos].iter().filter(|&&t| t == img_pad_id).count()
    }

    /// Execute ONE incremental prefill chunk of size `<= chunk_budget` starting at `pos` on `slot`.
    /// Uses Layer-Major `2048` MoE when `ch > 512` and standard `512` chunk when `ch <= 512`.
    /// Returns `Ok((new_pos, finished))`; when `finished == true`, `d_slot_h_nextn[slot]` and `d_logits[0]` are ready!
    pub fn prefill_slot_step(
        &mut self,
        slot: usize,
        prompt_tokens: &[u32],
        pos: usize,
        chunk_budget: usize,
        visual_embeds: Option<&[f32]>,
        vis_cursor: &mut usize,
    ) -> Result<(usize, bool)> {
        let n = prompt_tokens.len();
        if pos >= n {
            return Ok((pos, true));
        }
        let img_pad_id = self.tokenizer.token_to_id.get("<｜hy_image▁pad:opensource｜>").copied().unwrap_or(120_120);
        let ch = (n - pos).min(chunk_budget.clamp(1, self.moe_chunk));
        let is_last = pos + ch == n;
        let n_logits = if is_last { 1 } else { 0 };
        if ch > self.max_chunk {
            self.forward_layer_major_prefill_slot(slot, &prompt_tokens[pos..pos + ch], pos, n_logits, visual_embeds, img_pad_id, vis_cursor)?;
        } else {
            self.forward_chunk_slot_with_embeds(slot, &prompt_tokens[pos..pos + ch], pos, n_logits, visual_embeds, img_pad_id, vis_cursor)?;
        }
        self.kv_slots[slot].cached_tokens.extend_from_slice(&prompt_tokens[pos..pos + ch]);
        let new_pos = pos + ch;
        if is_last {
            let h = self.cfg.embedding_length;
            let dst_h = unsafe { self.d_slot_h_nextn.add(slot * h) };
            self.rt.memcpy_d2d(0, dst_h as *mut c_void, self.d_h_nextn as *const c_void, h * 4)?;
        }
        Ok((new_pos, is_last))
    }

    /// Inject a short control token sequence (e.g. graceful `</think:opensource>` wrap-up) at `pos` on `slot`,
    /// keeping KV cache, `seq_tokens`, `cached_tokens`, `pld`, `d_slot_h_nextn[slot]`, and `d_logits[0]` synchronized.
    pub fn inject_tokens_slot(&mut self, slot: usize, pos: usize, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let img_pad_id = self.tokenizer.token_to_id.get("<｜hy_image▁pad:opensource｜>").copied().unwrap_or(120_120);
        let vocab_u32 = self.cfg.vocab_size as u32;
        self.kv_slots[slot].seq_tokens.truncate(pos);
        self.kv_slots[slot].cached_tokens.truncate(pos);
        let mut vis_cur = 0usize;
        self.forward_chunk_slot_with_embeds(slot, tokens, pos, 1, None, img_pad_id, &mut vis_cur)?;
        self.kv_slots[slot].cached_tokens.extend_from_slice(tokens);
        self.kv_slots[slot].pld.extend_sanitized(tokens, img_pad_id, vocab_u32);
        let h = self.cfg.embedding_length;
        let dst_h = unsafe { self.d_slot_h_nextn.add(slot * h) };
        self.rt.memcpy_d2d(0, dst_h as *mut c_void, self.d_h_nextn as *const c_void, h * 4)?;
        Ok(())
    }

    pub fn prefill_slot_with_embeds(&mut self, slot: usize, prompt_tokens: &[u32], visual_embeds: Option<&[f32]>) -> Result<u32> {
        let n = prompt_tokens.len();
        if n == 0 {
            return Err(QdError::InvalidArg("Empty prompt".into()));
        }
        let vis_hash = compute_vis_hash(visual_embeds);
        let mut vis_cur = self.prepare_slot_for_prefill(slot, prompt_tokens, vis_hash, 0);
        let mut pos = 0usize;
        while pos < n {
            let (np, done) = self.prefill_slot_step(slot, prompt_tokens, pos, self.moe_chunk, visual_embeds, &mut vis_cur)?;
            pos = np;
            if done { break; }
        }
        self.rt.argmax_f32(0, self.d_logits, self.cfg.vocab_size)
    }

    pub fn prefill(&mut self, prompt_tokens: &[u32]) -> Result<u32> {
        self.prefill_slot_with_embeds(0, prompt_tokens, None)
    }

    pub fn sample_from_logits_slot(&self, slot: usize, params: &SamplingParams, rng: &mut u64) -> Result<u32> {
        let v = self.cfg.vocab_size;
        let row = unsafe { self.d_logits.add(slot * v) };
        if params.ban_tool_tokens {
            self.rt.hy41_mask_tool_logits(0, row, 1, v)?;
        }
        if params.temperature <= 1e-4 {
            return self.rt.argmax_f32(0, row, v);
        }
        let mut logits = vec![0.0f32; v];
        self.rt.memcpy_d2h(0, logits.as_mut_ptr() as *mut c_void, row as *const c_void, v * 4)?;
        let inv_t = 1.0f32 / params.temperature;
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut items: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &l)| {
                let z = (l - max_l) * inv_t;
                if z > -20.0 { Some((i as u32, z.exp())) } else { None }
            })
            .collect();
        items.sort_by(|a, b| b.1.total_cmp(&a.1));
        if params.top_k > 0 && items.len() > params.top_k {
            items.truncate(params.top_k);
        }
        let sum: f32 = items.iter().map(|x| x.1).sum();
        let mut cum = 0.0f32;
        let mut cut = items.len();
        for (i, &(_, p)) in items.iter().enumerate() {
            cum += p / sum;
            if cum >= params.top_p {
                cut = i + 1;
                break;
            }
        }
        items.truncate(cut.max(1));
        let norm: f32 = items.iter().map(|x| x.1).sum();
        *rng ^= *rng >> 12;
        *rng ^= *rng << 25;
        *rng ^= *rng >> 27;
        let u = ((*rng).wrapping_mul(0x2545F4914F6CDD1Du64) >> 11) as f64 / ((1u64 << 53) as f64);
        let mut r = (u as f32) * norm;
        for &(id, p) in &items {
            r -= p;
            if r <= 0.0 {
                return Ok(id);
            }
        }
        Ok(items[0].0)
    }

    /// Single-user DFly2.1 speculative step on slot 0: drafts up to `max_draft` tokens, verifies them in one
    /// parallel forward pass, advances `kv_slots[0].seq_tokens`, updates `d_h_nextn`, and returns `(accepted_drafts, bonus_tok)`.
    pub fn step_solo_dfly2(&mut self, anchor_tok: u32, pos: usize, max_draft: usize) -> Result<Option<(Vec<u32>, u32)>> {
        let Some(ref df) = self.dfly2 else { return Ok(None); };
        let k = df.max_draft_used.min(max_draft);
        if k == 0 || pos + 8 >= self.slot_ctx {
            return Ok(None);
        }
        let (draft_lm_ptr, draft_lm_dt) = match self.draft_lm_head {
            Some(ref w) => (w.ptr as *const c_void, w.dtype),
            None => (self.output_head.ptr as *const c_void, self.output_head.dtype),
        };
        let drafts = df.draft_block(
            &self.rt,
            anchor_tok,
            pos,
            self.d_h_nextn,
            self.token_embd.ptr,
            self.token_embd.dtype,
            draft_lm_ptr,
            draft_lm_dt,
            self.cfg.vocab_size,
            &self.kv_slots[0].dsa_kv_caches,
            &self.dfly2_dsa_indices,
            self.slot_ctx,
            k,
            self.dsa_kv_q8,
        )?;
        if drafts.is_empty() {
            return Ok(None);
        }
        let mut verify_in = Vec::with_capacity(1 + drafts.len());
        verify_in.push(anchor_tok);
        verify_in.extend_from_slice(&drafts);
        let vlen = verify_in.len();
        self.forward_chunk(&verify_in, pos, vlen)?;

        let mut tgt_ids = vec![0u32; vlen];
        self.rt.argmax_batch_f32(0, self.d_logits, vlen, self.cfg.vocab_size, &mut tgt_ids)?;

        let mut accepted = 0usize;
        for s in 0..drafts.len() {
            if tgt_ids[s] == drafts[s] {
                accepted += 1;
            } else {
                break;
            }
        }
        let bonus_tok = tgt_ids[accepted];
        if accepted > 0 {
            let h = self.cfg.embedding_length;
            let src = unsafe { self.d_h_nextn.add(accepted * h) };
            self.rt.memcpy_d2d(0, self.d_h_nextn as *mut c_void, src as *const c_void, h * 4)?;
        }
        self.kv_slots[0].seq_tokens.truncate(pos + 1 + accepted);
        Ok(Some((drafts[..accepted].to_vec(), bonus_tok)))
    }

    pub fn generate_stream<F>(
        &mut self,
        prompt_tokens: &[u32],
        params: &SamplingParams,
        on_token: F,
    ) -> Result<Hy41GenerateStats>
    where
        F: FnMut(u32, &str) -> bool,
    {
        self.generate_stream_with_embeds(prompt_tokens, None, params, on_token)
    }

    pub fn generate_stream_with_embeds<F>(
        &mut self,
        prompt_tokens: &[u32],
        visual_embeds: Option<&[f32]>,
        params: &SamplingParams,
        mut on_token: F,
    ) -> Result<Hy41GenerateStats>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let t_start = Instant::now();
        let mut rng = params.seed.max(1);
        let mut utf8 = StreamUtf8Decoder::default();

        // 1. Prefill on slot 0
        self.reset_slot(0);
        let n = prompt_tokens.len();
        let vis_hash = compute_vis_hash(visual_embeds);
        let mut vis_cur = self.prepare_slot_for_prefill(0, prompt_tokens, vis_hash, 0);
        let mut pos = 0usize;
        while pos < n {
            let (np, done) = self.prefill_slot_step(0, prompt_tokens, pos, self.moe_chunk, visual_embeds, &mut vis_cur)?;
            pos = np;
            if done { break; }
        }
        let mut next_tok = self.sample_from_logits_slot(0, params, &mut rng)?;
        let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let prefill_ms = ttft_ms;
        let t_dec = Instant::now();

        let mut generated = 0usize;
        let mut draft_proposed = 0usize;
        let mut draft_accepted = 0usize;
        let eos_id = self.cfg.eos_token_id;
        let eot_id = 120_008u32;

        if next_tok == eos_id || next_tok == eot_id {
            return Ok(Hy41GenerateStats {
                prompt_tokens: n, generated_tokens: 0, prefill_ms, decode_ms: 0.0, ttft_ms,
                draft_proposed: 0, draft_accepted: 0,
            });
        }
        generated += 1;
        let piece = utf8.push_bytes(&self.tokenizer.decode_token_bytes(next_tok));
        if !on_token(next_tok, &piece) || generated >= params.max_tokens {
            return Ok(Hy41GenerateStats {
                prompt_tokens: n, generated_tokens: generated, prefill_ms,
                decode_ms: t_dec.elapsed().as_secs_f64() * 1000.0, ttft_ms,
                draft_proposed, draft_accepted,
            });
        }

        // v18.0: DFly2.1 + Dinkelbach + 6-Gram propose_after runs for ALL temperatures (T >= 0, strict TVD = 0) in HBM2 mode!
        let use_dfly = self.dfly2.is_some() && !self.host_dsa_kv;

        while generated < params.max_tokens && pos + 12 < self.slot_ctx {
            if use_dfly {
                let mut rng_arr = [rng];
                let step_res = self.step_batch_dfly2_ex(&[0], &[next_tok], &[pos], 0, &[params], &mut rng_arr)?;
                rng = rng_arr[0];
                let Some((per_user, prop, acc)) = step_res else { break; };
                draft_proposed += prop;
                draft_accepted += acc;
                let (acc_drafts, bonus_tok) = &per_user[0];
                pos += 1 + acc_drafts.len();

                let mut stop = false;
                for &t in acc_drafts {
                    if t == eos_id || t == eot_id { stop = true; break; }
                    generated += 1;
                    let p = utf8.push_bytes(&self.tokenizer.decode_token_bytes(t));
                    if !on_token(t, &p) || generated >= params.max_tokens { stop = true; break; }
                }
                if stop { break; }
                if *bonus_tok == eos_id || *bonus_tok == eot_id { break; }
                generated += 1;
                let p = utf8.push_bytes(&self.tokenizer.decode_token_bytes(*bonus_tok));
                if !on_token(*bonus_tok, &p) || generated >= params.max_tokens { break; }
                next_tok = *bonus_tok;
            } else {
                self.forward_chunk(&[next_tok], pos, 1)?;
                pos += 1;
                next_tok = self.sample_from_logits_slot(0, params, &mut rng)?;
                if next_tok == eos_id || next_tok == eot_id {
                    break;
                }
                generated += 1;
                let p = utf8.push_bytes(&self.tokenizer.decode_token_bytes(next_tok));
                if !on_token(next_tok, &p) {
                    break;
                }
            }
        }

        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        Ok(Hy41GenerateStats {
            prompt_tokens: n,
            generated_tokens: generated,
            prefill_ms,
            decode_ms,
            ttft_ms,
            draft_proposed,
            draft_accepted,
        })
    }

    pub fn bench(&mut self, pp_lens: &[usize], tg_len: usize) -> Result<Hy41BenchReport> {
        let mut prefill_res = Vec::new();
        for &pp in pp_lens {
            if pp >= self.slot_ctx { continue; }
            let prompt: Vec<u32> = (0..pp).map(|i| 1000 + (i as u32 % 4096)).collect();
            let t0 = Instant::now();
            let _ = self.prefill(&prompt)?;
            let dt = t0.elapsed().as_secs_f64();
            let tps = pp as f64 / dt.max(1e-6);
            println!("  [Hy4.1 Bench] pp{:4} : {:7.1} tok/s ({:.1} ms)", pp, tps, dt * 1000.0);
            prefill_res.push((pp, tps));
        }

        let prompt = self.tokenizer.encode_hy41_chat(
            &[("user".to_string(), "Explain how TCP BBR congestion control works in detail with equations.".to_string())],
            true,
            false,
        );
        let mut sp = SamplingParams::default();
        sp.temperature = 0.0;
        sp.max_tokens = tg_len;
        let st = self.generate_stream(&prompt, &sp, |_, _| true)?;
        let dec_tps = if st.decode_ms > 0.0 {
            st.generated_tokens as f64 / (st.decode_ms / 1000.0)
        } else {
            0.0
        };
        let acc = if st.draft_proposed > 0 {
            100.0 * st.draft_accepted as f64 / st.draft_proposed as f64
        } else {
            0.0
        };
        println!(
            "  [Hy4.1 Bench] tg{:4} : {:7.2} tok/s ({} tok in {:.1} ms | DFly2.1 accept={:.1}% ({}/{}))",
            tg_len, dec_tps, st.generated_tokens, st.decode_ms, acc, st.draft_accepted, st.draft_proposed
        );

        Ok(Hy41BenchReport {
            prefill_tok_s: prefill_res,
            decode_tok_s: dec_tps,
            draft_accept_rate: acc,
            hot_expert_pct: self.hot_expert_pct,
        })
    }
}
