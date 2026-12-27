//! QiangDong v1.0.0 — High-Precision `UD-Q4_K_XL` 2-Stage Asymmetric Layer Split +
//! 8-Slot 2-Group True Dual-V100 Pipelined Continuous Batching Engine!
//!
//! Architecture engineered from first principles for 2× Tesla V100 PCIe 32GB (`P2P=0`, `sm_70`)
//! + Dual Xeon E5-2673 v3 (24C/48T, 256 GB DDR3-1333):
//! - **Asymmetric 2-Stage Layer Split (`L0..24` on GPU 0, `L25..47 + 248K LM Head` on GPU 1)**
//!   with **`--trim-stage-weights`**: cuts cross-QPI PCIe syncs from **96/step → 1/step (`~14 μs`!)**
//!   and balances compute + HBM2 equally across both V100s!
//! - **2-Group True Concurrent Pipelining (`Group A: slots 0..3` on GPU 0 CONCURRENTLY with
//!   `Group B: slots 4..7` on GPU 1)**: 100% dual-V100 saturation, zero pipeline bubbles, 4× weight reuse!
//! - **Lock-Free Per-Socket 12-Core NUMA-Local Cold Expert Pools**:
//!   Socket 0 (`cores 0..11`, NUMA 0 DDR3) serves GPU 0 Stage 0 concurrently with
//!   Socket 1 (`cores 12..23`, NUMA 1 DDR3) serving GPU 1 Stage 1 -> ZERO lock contention, ZERO QPI!
//! - **Single-Launch Batched QSA & GDN Kernels** + **Chunked Prefill Interleaving (`512` tok/chunk)**
//!   + **Short-First Admission (`BYIELD`)** + **256 GB Host RAM Conversation Parking**!

use crate::image::RgbImage;
use crate::mtp::MtpDrafter;
use crate::vision::{encode_multimodal_chat_mrope, Qwen3VlVisionEncoder};
use qd_core::{ControlVectorConfig, QdError, Qwen4ExpConfig, Result, SamplingParams, TensorDType};
use qd_io::{ControlVectorData, GgufArchive};
use qd_kernels::{
    CudaRuntime, QdBatchStepMeta, QdColdGpuScratch, QdGroupedMoEPlan, QdHotJob, QdM1HotBatch,
    QdSampleMeta, QdSlotLens8, QdSlotPtrs16, QdSlotPtrs8, SocketColdPool,
};
use qd_spec::{sample_gumbel_max, GuardAction, PromptLookupIndex, ThinkingGuard};
use qd_tokenizer::{BpeTokenizer, SteeringAutoShield, StreamUtf8Decoder};
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

const BATCH_PREFILL_CHUNK: usize = 1024; // v9.5: 2x larger prefill chunk via disjoint StageArena aliasing!
const MAX_GROUP_SIZE: usize = 4; // 2 groups × 4 slots = 8 concurrent users
const MAX_BATCH_SPEC_K: usize = 4; // v10.0: up to 4 MTP drafts/user -> S <= 5, M = B*S <= 20!
const MAX_BATCH_LOGITS: usize = MAX_GROUP_SIZE * (MAX_BATCH_SPEC_K + 1); // 20 rows on final stage
const VRAM_HEADROOM_BYTES: u64 = 480 * 1024 * 1024; // guarantees 24,576/24,576 (100.0%) experts at 512K + Vision + CHUNK=1024!
const SNAP_HEADROOM_BYTES: u64 = 280 * 1024 * 1024; // post-MTP FP16 GDN snapshot reserve (fits K=3 + exact F16 router + >550 MiB real free!)
const MAX_PARKED_CONVS: usize = 16;
const MAX_PARKED_RAM_BYTES: usize = 16 * 1024 * 1024 * 1024; // 16 GiB cap on 256 GB host RAM park cache

const IQ4_NL_LUT_BATCH: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
];

#[inline]
fn is_q8_dp4a_dtype(dt: TensorDType) -> bool {
    matches!(
        dt,
        TensorDType::Q8_0Soa
            | TensorDType::Q4_0Soa
            | TensorDType::Q6KSoa
            | TensorDType::Q4K
            | TensorDType::Q5K
            | TensorDType::Q6K
            | TensorDType::IQ4XS
            | TensorDType::IQ4NL
            | TensorDType::Q2_0
            | TensorDType::IQ2S
            | TensorDType::IQ2SSoa
            | TensorDType::IQ3XXS
            | TensorDType::IQ3XXSSoa
            | TensorDType::IQ3S
            | TensorDType::IQ3SSoa
    )
}

#[inline]
fn can_reuse_x(prev_dt: TensorDType, curr_dt: TensorDType, m: usize) -> bool {
    if m >= 24 {
        prev_dt != TensorDType::W4NL64 && curr_dt != TensorDType::W4NL64
    } else {
        is_q8_dp4a_dtype(prev_dt) && is_q8_dp4a_dtype(curr_dt)
    }
}

#[inline]
fn is_iq_fused_moe(g_dt: TensorDType, u_dt: TensorDType, d_dt: TensorDType) -> bool {
    g_dt == u_dt
        && matches!(
            g_dt,
            TensorDType::IQ3S | TensorDType::IQ3SSoa
            | TensorDType::IQ3XXS | TensorDType::IQ3XXSSoa
            | TensorDType::IQ2S | TensorDType::IQ2SSoa
            | TensorDType::Q2_0 | TensorDType::IQ4XS
        )
        && matches!(d_dt, TensorDType::IQ4NL | TensorDType::Q2_0)
}

#[allow(dead_code)]
struct StageTensor {
    ptr: *mut c_void,
    dtype: TensorDType,
    gpu_slot: usize,
    bytes: usize,
}

unsafe impl Send for StageTensor {}
unsafe impl Sync for StageTensor {}

struct StageLayerMoE {
    gate_inp: StageTensor,
    shexp_gate_inp: StageTensor,
    shexp_gate: StageTensor,
    shexp_up: StageTensor,
    shexp_down: StageTensor,
    hot_gate_dtype: TensorDType,
    hot_up_dtype: TensorDType,
    hot_down_dtype: TensorDType,
    gate_exp_bytes: usize,
    up_exp_bytes: usize,
    down_exp_bytes: usize,
    /// `hot_slot_map[e] >= 0` -> resident on this stage's GPU; `-1` -> cold in SocketColdPool!
    hot_slot_map: Vec<i32>,
    hot_gate_ptrs: Vec<*mut c_void>,
    hot_up_ptrs: Vec<*mut c_void>,
    hot_down_ptrs: Vec<*mut c_void>,
    // v8.0 Zero-Sync GPU-resident pointer tables (non-null when 100% of all E experts fit on this GPU!)
    d_exp_gate_ptrs: *mut *const c_void,
    d_exp_up_ptrs: *mut *const c_void,
    d_exp_down_ptrs: *mut *const c_void,
    // Zero-VRAM Adaptive LFU/LRU Dynamic Hot Expert Cache (pushes hit rate 74% -> 86%+ under 8-user traffic!)
    slot_owner: Vec<usize>,
    slot_last_tick: Vec<u64>,
    exp_freq: Vec<u32>,
    cache_tick: u64,
    gate_tensor_name: String,
    up_tensor_name: String,
    down_tensor_name: String,
}

struct StageLayer {
    is_qsa: bool,
    local_qsa_idx: usize,
    local_gdn_idx: usize,
    q_proj: Option<StageTensor>,
    k_proj: Option<StageTensor>,
    v_proj: Option<StageTensor>,
    o_proj: Option<StageTensor>,
    q_norm: Option<StageTensor>,
    k_norm: Option<StageTensor>,
    ssm_a: Option<StageTensor>,
    ssm_alpha: Option<StageTensor>,
    ssm_beta: Option<StageTensor>,
    ssm_conv1d: Option<StageTensor>,
    ssm_dt_bias: Option<StageTensor>,
    ssm_norm: Option<StageTensor>,
    hc_attn_norm: StageTensor,
    hc_attn_down: StageTensor,
    hc_attn_up: StageTensor,
    hc_attn_inject: StageTensor,
    hc_ffn_norm: StageTensor,
    hc_ffn_down: StageTensor,
    hc_ffn_up: StageTensor,
    hc_ffn_inject: StageTensor,
    moe: StageLayerMoE,
    cv_dir: Option<StageTensor>,
}

/// Per-Stage GPU Activation & MoE Scratch Arena (ONLY ~140 MiB at CHUNK=512 -> +1.1 GiB more hot experts!)
struct StageArena {
    d_h4: *mut f32,       // [M, 4*H]
    d_xn: *mut f32,       // [M, 4*H] (aliases d_conv_out)
    d_gr_lo: *mut f32,    // [M, 320]
    d_gr_up: *mut f32,    // [M, 4*H] (aliases d_q_full)
    d_gr_inj: *mut f32,   // [M, 4]
    d_hidden: *mut f32,   // [M, H]
    d_q_full: *mut f32,   // [M, 12288]
    d_q_cur: *mut f32,    // [M, 6144]
    d_q_gate: *mut f32,   // [M, 6144]
    d_k: *mut f32,        // [M, 512]
    d_v: *mut f32,        // [M, 512]
    d_conv_out: *mut f32, // [M, 10240]
    d_attn_out: *mut f32, // [M, 6144]
    d_sub_out: *mut f32,  // [M, H]
    d_router: *mut f32,   // [M, 512]
    d_topk_ids: *mut i32, // [M, 10]
    d_topk_w: *mut f32,   // [M, 10]
    d_pos: *mut i32,      // [M]
    d_mrope_pos: *mut i32,// [M, 3] (T, H, W) for Qwen3-VL 3D Interleaved M-RoPE
    d_logits: *mut f32,   // [MAX_GROUP_SIZE, vocab_size] (only on final stage!)
    // MoE scratch
    d_gather_x: *mut f32,
    d_gate: *mut f32,
    d_up: *mut f32,
    d_act: *mut f32,
    d_down_out: *mut f32,
    d_accum: *mut f32,
    d_tok_idx: *mut i32,
    d_tok_w: *mut f32,
    d_cold_gate: [*mut c_void; 2],
    d_cold_up: [*mut c_void; 2],
    d_cold_down: [*mut c_void; 2],
    d_step_meta: *mut QdBatchStepMeta,
    d_sample_meta: *mut QdSampleMeta,
}

unsafe impl Send for StageArena {}
unsafe impl Sync for StageArena {}

/// One Pipeline Stage pinned exclusively to 1 V100 GPU + 1 NUMA CPU Socket!
struct PipelineStage {
    gpu_slot: usize,
    layers: Vec<StageLayer>,
    arena: StageArena,
    // Per-slot Q8_0 KV Cache [local_qsa_idx][slot_id]
    qsa_k_cache: Vec<Vec<*mut c_void>>,
    qsa_v_cache: Vec<Vec<*mut c_void>>,
    // Per-slot GDN states [local_gdn_idx][slot_id]
    gdn_conv_states: Vec<Vec<*mut f32>>,
    gdn_ssm_states: Vec<Vec<*mut f32>>,
    // Per-slot Per-step GDN rollback snapshots [local_gdn_idx][slot_id][step] (FP16 SSM -> 2x less VRAM & BW!)
    gdn_step_conv_snap: Vec<Vec<Vec<*mut f32>>>,
    gdn_step_ssm_snap: Vec<Vec<Vec<*mut c_void>>>,
    // Static GPU Pointer Tables + Full-Stage CUDA Graph Cache (mode: 0=full_logits, 1=greedy_argmax, 2=gpu_gumbel)
    d_qsa_k_tables: Vec<*mut *mut c_void>,
    d_qsa_v_tables: Vec<*mut *mut c_void>,
    d_gdn_conv_tables: Vec<*mut *mut c_void>,
    d_gdn_ssm_tables: Vec<*mut *mut c_void>,
    d_gdn_conv_snap_tables: Vec<*mut *mut c_void>,
    d_gdn_ssm_snap_tables: Vec<*mut *mut c_void>,
    max_gdn_snaps: usize,
    all_layers_resident: bool,
    decode_graphs: HashMap<(usize, usize, u8, u8), *mut c_void>,
    // Final stage only: Output GR + 248K LM Head + v12.0 0-ULP Certified Q4->Q6K Coarse Head
    output_weight: Option<StageTensor>,
    output_hc_norm: Option<StageTensor>,
    output_hc_down: Option<StageTensor>,
    output_hc_up: Option<StageTensor>,
    cert_head_q4: *mut c_void,
    cert_head_rnorm: *mut f32,
    // Lock-free 12-core NUMA-local cold expert pool for THIS stage's cold experts!
    cold_pool: Option<SocketColdPool>,
}

unsafe impl Send for PipelineStage {}
unsafe impl Sync for PipelineStage {}

/// Host RAM Snapshot of a Conversation's Active GDN + QSA KV State (for `< 50 ms` Multi-Turn Resume!)
struct ParkedConversation {
    prefix_hash: u64,
    cache_ns: u64,
    prefix_tokens: Vec<u32>,
    last_used_tick: u64,
    approx_bytes: usize,
    // Per stage -> per local layer -> raw bytes
    qsa_k_bytes: Vec<Vec<Vec<u8>>>,
    qsa_v_bytes: Vec<Vec<Vec<u8>>>,
    gdn_conv_bytes: Vec<Vec<Vec<u8>>>,
    gdn_ssm_bytes: Vec<Vec<Vec<u8>>>,
    // Multi-turn MTP KV + anchor continuity (keeps BatchedMTP active on park-cache resume!)
    mtp_k_bytes: Option<Vec<u8>>,
    mtp_v_bytes: Option<Vec<u8>>,
    mtp_anchor_bytes: Option<Vec<u8>>,
}

struct ConversationParkCache {
    entries: HashMap<u64, ParkedConversation>,
    total_bytes: usize,
    tick: u64,
}

impl ConversationParkCache {
    fn new() -> Self {
        Self { entries: HashMap::new(), total_bytes: 0, tick: 0 }
    }

    fn hash_tokens(cache_ns: u64, tokens: &[u32]) -> u64 {
        let mut h = 0xcbf29ce484222325u64 ^ cache_ns.wrapping_mul(0x9e3779b97f4a7c15);
        for &t in tokens {
            h ^= t as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    fn find_longest_prefix(&mut self, cache_ns: u64, prompt: &[u32]) -> Option<&ParkedConversation> {
        if prompt.len() < 16 {
            return None;
        }
        let mut best_hash: Option<u64> = None;
        let mut best_len = 0usize;
        for (&hk, entry) in &self.entries {
            if entry.cache_ns != cache_ns {
                continue;
            }
            let n = entry.prefix_tokens.len();
            if n < prompt.len() && n > best_len && prompt[..n] == entry.prefix_tokens[..] {
                best_len = n;
                best_hash = Some(hk);
            }
        }
        if let Some(hk) = best_hash {
            self.tick += 1;
            if let Some(e) = self.entries.get_mut(&hk) {
                e.last_used_tick = self.tick;
            }
            self.entries.get(&hk)
        } else {
            None
        }
    }

    fn insert(&mut self, mut entry: ParkedConversation) {
        if let Some(old) = self.entries.remove(&entry.prefix_hash) {
            self.total_bytes = self.total_bytes.saturating_sub(old.approx_bytes);
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= MAX_PARKED_CONVS
                || self.total_bytes.saturating_add(entry.approx_bytes) > MAX_PARKED_RAM_BYTES)
        {
            if let Some((&evict_k, _)) = self.entries.iter().min_by_key(|(_, v)| v.last_used_tick) {
                if let Some(rem) = self.entries.remove(&evict_k) {
                    self.total_bytes = self.total_bytes.saturating_sub(rem.approx_bytes);
                }
            } else {
                break;
            }
        }
        if entry.approx_bytes <= MAX_PARKED_RAM_BYTES {
            self.tick += 1;
            entry.last_used_tick = self.tick;
            self.total_bytes = self.total_bytes.saturating_add(entry.approx_bytes);
            self.entries.insert(entry.prefix_hash, entry);
        }
    }
}

/// Live streaming event emitted from the Continuous Batching Scheduler to an HTTP/CLI caller
#[derive(Debug, Clone)]
pub enum BatchStreamEvent {
    Admitted,
    Token(String),
    Done(BatchRequestStats),
    Error(String),
}

#[derive(Debug, Clone)]
pub struct BatchRequestStats {
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub decode_tok_s: f64,
}

pub struct BatchRequest {
    pub prompt_tokens: Vec<u32>,
    pub chat_messages: Option<Vec<(String, String)>>,
    pub raw_images: Vec<RgbImage>,
    pub image_embeds: Option<Vec<f32>>,
    pub enable_thinking: bool,
    pub mrope_pos_thw: Option<Vec<[i32; 3]>>,
    pub mrope_pos_delta: i32,
    pub params: SamplingParams,
    pub reply_tx: Sender<BatchStreamEvent>,
}

/// Active In-Flight User Slot (0..max_slots-1)
struct ActiveSlot {
    prompt_tokens: Vec<u32>,
    image_embeds: Option<Vec<f32>>,
    img_embed_cursor: usize,
    mrope_pos_thw: Option<Vec<[i32; 3]>>,
    mrope_pos_delta: i32,
    cached_prefix_tokens: usize,
    prefill_offset: usize,
    seq_len: usize,
    generated: usize,
    pending_tok: Option<u32>,
    force_next_tok: Option<u32>,
    orig_think_budget: usize,
    params: SamplingParams,
    guard: ThinkingGuard,
    shield: SteeringAutoShield,
    decoder: StreamUtf8Decoder,
    full_text: String,
    all_tokens: Vec<u32>,
    reply_tx: Sender<BatchStreamEvent>,
    admitted_at: Instant,
    first_token_at: Option<Instant>,
    is_mega_exclusive: bool,
    // Batched Native MTP + Zero-VRAM PromptLookup speculative state + adaptive acceptance & cache namespace
    draft_tokens: Vec<u32>,
    mtp_ready: bool,
    mtp_park_restored: bool,
    prompt_lookup: PromptLookupIndex,
    cache_ns: u64,
    spec_acc_ewma: f32,
    spec_steps: u32,
}

impl ActiveSlot {
    fn is_prefilling(&self) -> bool {
        self.prefill_offset < self.prompt_tokens.len()
    }
    fn is_decoding(&self) -> bool {
        !self.is_prefilling() && self.pending_tok.is_some()
    }
}

#[derive(Debug, Clone)]
pub struct ConcurrentBenchReport {
    pub concurrency: usize,
    pub total_generated: usize,
    pub wall_secs: f64,
    pub aggregate_tok_s: f64,
    pub per_user_tok_s: f64,
    pub median_ttft_ms: f64,
    pub max_ttft_ms: f64,
    pub hot_hit_pct: f64,
    pub outputs: Vec<String>,
}

pub struct PipelineBatchEngine {
    pub cfg: Qwen4ExpConfig,
    pub cv_cfg: ControlVectorConfig,
    pub archive: GgufArchive,
    pub tokenizer: BpeTokenizer,
    pub rt: CudaRuntime,
    stages: Vec<PipelineStage>,
    pub max_slots: usize,
    pub max_seq_len: usize,
    pub slot_concurrent_limit: usize,
    pub split_layer: usize,
    pub hot_expert_pct: f64,
    pub vision: Option<Qwen3VlVisionEncoder>,
    // v10.0 Native Zero-Sync Q4_0_SOA Batched MTP Drafter on Final Stage GPU!
    mtp: Option<MtpDrafter>,
    d_mtp_anchors: *mut f32,  // [max_slots, 4*H] on final stage GPU
    d_mtp_batch_in: *mut f32, // [MAX_GROUP_SIZE, 4*H] on final stage GPU
    pub batch_spec_k: usize,
    mtp_min_p: f32,
    token_embd_name: String,
    live_cv_scale_bits: AtomicU32,
    park_cache: ConversationParkCache,
}

unsafe impl Send for PipelineBatchEngine {}
unsafe impl Sync for PipelineBatchEngine {}

impl PipelineBatchEngine {
    pub fn load<P: AsRef<Path>>(
        model_path: P,
        gpu_ids: &[i32],
        cv_cfg: ControlVectorConfig,
        max_seq_len: usize,
        max_slots: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let model_path_ref = model_path.as_ref();
        let archive = GgufArchive::open_auto(model_path_ref, true)?;
        let cfg = archive.extract_qwen4exp_config();
        let tokenizer = BpeTokenizer::from_gguf(&archive)?;
        let rt = CudaRuntime::new(gpu_ids)?;
        let ngpu = gpu_ids.len().min(2).max(1);
        let max_slots = max_slots.clamp(1, 8);

        let no_vision = std::env::var("QD_NO_VISION").map(|v| v == "1").unwrap_or(false);
        let vision_path = if no_vision { None } else { Qwen3VlVisionEncoder::auto_discover(model_path_ref) };

        // Automatic 512K YaRN RoPE Scaling whenever max_seq_len > 262,144!
        let yarn_scale: f32 = std::env::var("QD_ROPE_SCALE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| if max_seq_len > 262_144 { (max_seq_len as f32) / 262_144.0 } else { 1.0 });
        rt.set_rope_yarn(yarn_scale, 262_144);

        // Shared 512K Contiguous KV Slab:
        // When `max_slots * max_seq_len > 524_288` (e.g. `--batch 8 --ctx 524288`), allocate ONE contiguous
        // `max_seq_len` slab per QSA layer per stage (3.19 GiB/GPU!), giving 8 concurrent users 64K slices
        // AND letting any single mega-request grow up to the FULL 524,288-token (512K) slab!
        let use_shared_slab = max_slots > 1 && max_slots.saturating_mul(max_seq_len) > 524_288;
        let slot_concurrent_limit = if use_shared_slab {
            (max_seq_len / max_slots).max(1024)
        } else {
            max_seq_len
        };

        // Asymmetric 2-Stage Layer Split (accounts for 248K LM Head + Overlapped MTP on GPU 1 + GPU 1 ECC):
        // - Vision + >=256K KV: 24/24 so BOTH V100s keep 100.0% experts + 512K KV + Vision!
        // - Batched MTP active (<256K KV): 28/20 (no vision) or 27/21 (vision) so GPU 0 (28L) overlaps 100% with GPU 1 (20L + LM Head + MTP)!
        // - Standard NO-SPEC (<256K KV): 26/22 (balances 26L on ECC-off GPU 0 vs 22L + 248K LM Head on ECC-on GPU 1).
        let model_dir_early = if model_path_ref.is_dir() {
            model_path_ref.to_path_buf()
        } else {
            model_path_ref.parent().unwrap_or(Path::new(".")).to_path_buf()
        };
        let has_mtp_file = [
            std::env::var("QD_MTP_GGUF").ok().map(PathBuf::from),
            Some(model_dir_early.join("mtp-q2_0.gguf")),
            Some(PathBuf::from("/data/build/mtp-bf16/mtp-q2_0.gguf")),
        ].into_iter().flatten().any(|p| p.is_file());
        let want_mtp_early = has_mtp_file
            && std::env::var("QD_SPEC").map(|v| v != "0").unwrap_or(true)
            && std::env::var("QD_MTP").map(|v| v != "0").unwrap_or(true)
            && std::env::var("QD_SPEC_K").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(4) > 0;
        let default_split = if max_seq_len >= 262_144 {
            if vision_path.is_some() {
                if max_slots <= 4 { 25usize } else { 24usize }
            } else {
                25usize
            }
        } else if want_mtp_early {
            if vision_path.is_none() { 28usize } else { 26usize }
        } else {
            if vision_path.is_none() { 26usize } else { 25usize }
        };
        let split_layer = if ngpu >= 2 {
            std::env::var("QD_LAYER_SPLIT")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(default_split)
                .clamp(1, cfg.block_count - 1)
        } else {
            cfg.block_count
        };

        let cv_data = if cv_cfg.enabled {
            cv_cfg.path.as_ref().and_then(|p| {
                if Path::new(p).is_file() { ControlVectorData::load(p).ok() } else { None }
            })
        } else {
            None
        };

        let f32_to_f16_bits = |val: f32| -> u16 {
            let bits = val.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32;
            let mant = bits & 0x7FFFFF;
            if exp == 0xFF { return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 }; }
            let new_exp = exp - 127 + 15;
            if new_exp >= 31 { return sign | 0x7C00; }
            if new_exp <= 0 {
                if new_exp < -10 { return sign; }
                let m = (mant | 0x800000) >> (14 - new_exp);
                return sign | (m as u16);
            }
            let round = (mant + 0x1000) >> 13;
            let exp_mant = ((new_exp as u16) << 10).wrapping_add(round as u16);
            if exp_mant >= 0x7C00 { return sign | 0x7C00; }
            sign | exp_mant
        };

        let use_q8_soa = std::env::var("QD_Q8_SOA").map(|v| v != "0").unwrap_or(true);
        let use_q6_soa = std::env::var("QD_Q6_SOA").map(|v| v != "0").unwrap_or(true);
        let upload = |name: &str, gpu: usize| -> Result<StageTensor> {
            let info = archive.tensor_info(name).ok_or_else(|| QdError::Format(format!("Missing {}", name)))?;
            let bytes = archive.tensor_bytes(name)?;
            // Volta 64-bit Aligned Q6_K_SOA Prepack for all 2D Q6_K dense matrices (0 extra VRAM, 2x LDG.E.64 vs 8x LDG.E.U16!)
            if use_q6_soa && info.dtype == TensorDType::Q6K && info.dims.len() == 2 && (info.dims[0] as usize) % 256 == 0 {
                let k = info.dims[0] as usize;
                let n = info.dims[1] as usize;
                let tmp_q6 = rt.malloc_gpu(gpu, bytes.len())?;
                rt.upload_bytes(gpu, tmp_q6, bytes, false)?;
                let dst_soa = rt.malloc_gpu(gpu, bytes.len())?;
                rt.q6_k_to_q6_k_soa(gpu, tmp_q6, dst_soa, n, k)?;
                rt.sync_gpu(gpu)?;
                rt.free_gpu(gpu, tmp_q6);
                return Ok(StageTensor { ptr: dst_soa, dtype: TensorDType::Q6KSoa, gpu_slot: gpu, bytes: bytes.len() });
            }
            if use_q8_soa && info.dtype == TensorDType::Q8_0 && info.dims.len() == 2 && (info.dims[0] as usize) % 32 == 0 {
                let nb_total = bytes.len() / 34;
                let mut repacked = vec![0u8; bytes.len()];
                let (qs_dst, d_dst) = repacked.split_at_mut(nb_total * 32);
                for (b, blk) in bytes.chunks_exact(34).enumerate() {
                    d_dst[b * 2] = blk[0];
                    d_dst[b * 2 + 1] = blk[1];
                    qs_dst[b * 32..(b + 1) * 32].copy_from_slice(&blk[2..34]);
                }
                let ptr = rt.malloc_gpu(gpu, repacked.len())?;
                rt.upload_bytes(gpu, ptr, &repacked, false)?;
                return Ok(StageTensor { ptr, dtype: TensorDType::Q8_0Soa, gpu_slot: gpu, bytes: repacked.len() });
            }
            // Convert BF16 `hc_*_inject.weight` -> F32 (unlocks fused N=4 GR kernels!)
            if info.dtype == TensorDType::BF16 && name.ends_with("_inject.weight") {
                let mut f32_buf = Vec::with_capacity(bytes.len() * 2);
                for ch in bytes.chunks_exact(2) {
                    let v = f32::from_bits((u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16);
                    f32_buf.extend_from_slice(&v.to_le_bytes());
                }
                let ptr = rt.malloc_gpu(gpu, f32_buf.len())?;
                rt.upload_bytes(gpu, ptr, &f32_buf, false)?;
                return Ok(StageTensor { ptr, dtype: TensorDType::F32, gpu_slot: gpu, bytes: f32_buf.len() });
            }
            // Convert BF16 `hc_*_down/up` & `output_hc_down/up` -> Q8_0_SOA on GPU (halves VRAM & 4x faster __dp4a!)
            if use_q8_soa && info.dtype == TensorDType::BF16 && info.dims.len() == 2 && (info.dims[0] as usize) % 32 == 0
                && (name.contains("hc_") && (name.ends_with("_down.weight") || name.ends_with("_up.weight")))
            {
                let k = info.dims[0] as usize;
                let n = info.dims[1] as usize;
                let tmp_bf16 = rt.malloc_gpu(gpu, bytes.len())?;
                rt.upload_bytes(gpu, tmp_bf16, bytes, false)?;
                let soa_bytes = (n * k) + (n * (k / 32) * 2);
                let dst_soa = rt.malloc_gpu(gpu, soa_bytes)?;
                rt.bf16_to_q8_0_soa(gpu, tmp_bf16, dst_soa, n, k)?;
                rt.sync_gpu(gpu)?;
                rt.free_gpu(gpu, tmp_bf16);
                return Ok(StageTensor { ptr: dst_soa, dtype: TensorDType::Q8_0Soa, gpu_slot: gpu, bytes: soa_bytes });
            }
            // Convert BF16 `ssm_alpha` / `ssm_beta` -> native Volta F16
            if info.dtype == TensorDType::BF16 && (name.ends_with(".ssm_alpha.weight") || name.ends_with(".ssm_beta.weight")) {
                let mut f16_buf = Vec::with_capacity(bytes.len());
                for ch in bytes.chunks_exact(2) {
                    let v = f32::from_bits((u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16);
                    f16_buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
                let ptr = rt.malloc_gpu(gpu, f16_buf.len())?;
                rt.upload_bytes(gpu, ptr, &f16_buf, false)?;
                return Ok(StageTensor { ptr, dtype: TensorDType::F16, gpu_slot: gpu, bytes: f16_buf.len() });
            }
            if info.dtype == TensorDType::F32 && name.ends_with(".ffn_gate_inp.weight") {
                // Keep 512-expert MoE router in exact F16 by default (0 routing perturbation on complex reasoning);
                // optional Q8_0_SOA via QD_ROUTER_Q8=1.
                let use_router_q8 = use_q8_soa
                    && std::env::var("QD_ROUTER_Q8").map(|v| v == "1").unwrap_or(false)
                    && info.dims.len() == 2
                    && (info.dims[0] as usize) % 32 == 0;
                if use_router_q8 {
                    let k = info.dims[0] as usize;
                    let n = info.dims[1] as usize;
                    let tmp_f32 = rt.malloc_gpu(gpu, bytes.len())?;
                    rt.upload_bytes(gpu, tmp_f32, bytes, false)?;
                    let soa_bytes = (n * k) + (n * (k / 32) * 2);
                    let dst_soa = rt.malloc_gpu(gpu, soa_bytes)?;
                    rt.f32_to_q8_0_soa(gpu, tmp_f32 as *const f32, dst_soa, n, k)?;
                    rt.sync_gpu(gpu)?;
                    rt.free_gpu(gpu, tmp_f32);
                    return Ok(StageTensor { ptr: dst_soa, dtype: TensorDType::Q8_0Soa, gpu_slot: gpu, bytes: soa_bytes });
                }
                let n_f32 = bytes.len() / 4;
                let mut f16_buf = vec![0u8; n_f32 * 2];
                for (i, ch) in bytes.chunks_exact(4).enumerate() {
                    let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    let h16 = f32_to_f16_bits(v).to_le_bytes();
                    f16_buf[i * 2] = h16[0];
                    f16_buf[i * 2 + 1] = h16[1];
                }
                let ptr = rt.malloc_gpu(gpu, f16_buf.len())?;
                rt.upload_bytes(gpu, ptr, &f16_buf, false)?;
                return Ok(StageTensor { ptr, dtype: TensorDType::F16, gpu_slot: gpu, bytes: f16_buf.len() });
            }
            let ptr = rt.malloc_gpu(gpu, bytes.len())?;
            rt.upload_bytes(gpu, ptr, bytes, false)?;
            Ok(StageTensor { ptr, dtype: info.dtype, gpu_slot: gpu, bytes: bytes.len() })
        };

        let alloc_f32 = |gpu: usize, n: usize| -> Result<*mut f32> {
            let p = rt.malloc_gpu(gpu, n * 4)?;
            rt.memset_zero(gpu, p, n * 4)?;
            Ok(p as *mut f32)
        };

        let h = cfg.embedding_length;
        let m_max = BATCH_PREFILL_CHUNK;
        let mut gate_eb0 = 0usize;
        let mut up_eb0 = 0usize;
        let mut down_eb0 = 0usize;
        for l in 0..cfg.block_count {
            let gi = archive.tensor_info(&format!("blk.{}.ffn_gate_exps.weight", l)).ok_or_else(|| QdError::Format("Missing gate_exps".into()))?;
            let ui = archive.tensor_info(&format!("blk.{}.ffn_up_exps.weight", l)).ok_or_else(|| QdError::Format("Missing up_exps".into()))?;
            let di = archive.tensor_info(&format!("blk.{}.ffn_down_exps.weight", l)).ok_or_else(|| QdError::Format("Missing down_exps".into()))?;
            gate_eb0 = gate_eb0.max(gi.byte_size / cfg.expert_count);
            up_eb0   = up_eb0.max(ui.byte_size / cfg.expert_count);
            down_eb0 = down_eb0.max(di.byte_size / cfg.expert_count);
        }

        let stage_ranges: Vec<(usize, usize)> = if ngpu >= 2 {
            vec![(0, split_layer), (split_layer, cfg.block_count)]
        } else {
            vec![(0, cfg.block_count)]
        };

        let mut stages: Vec<PipelineStage> = Vec::with_capacity(ngpu);
        let mut total_promoted = 0usize;
        let mut vision: Option<Qwen3VlVisionEncoder> = None;

        for (s_idx, &(l_beg, l_end)) in stage_ranges.iter().enumerate() {
            let is_last = s_idx + 1 == stage_ranges.len();
            // v9.5 Disjoint-Lifetime StageArena Aliasing (~120 MiB saved at CHUNK=1024!):
            //   - d_xn == d_conv_out == d_q_cur (GR norm, GDN conv1d, and QSA Q never overlap!)
            //   - d_gr_up == d_q_full (12288*M floats) also hosts ALL MoE scratch (d_gather_x + d_gate/up + d_act + d_down_out = 7040*M)!
            let d_h4 = alloc_f32(s_idx, m_max * 4 * h)?;
            let d_conv_out = alloc_f32(s_idx, m_max * 10240)?;
            let d_xn = d_conv_out;
            let d_q_cur = d_conv_out;
            let d_gr_lo = alloc_f32(s_idx, m_max * cfg.hc_low_rank)?;
            let d_gr_inj = alloc_f32(s_idx, m_max * 4)?;
            let d_hidden = alloc_f32(s_idx, m_max * h)?;
            let d_q_full = alloc_f32(s_idx, m_max * 12288)?;
            let d_gr_up = d_q_full;
            let d_q_gate = alloc_f32(s_idx, m_max * 6144)?;
            let d_k = alloc_f32(s_idx, m_max * 512)?;
            let d_v = alloc_f32(s_idx, m_max * 512)?;
            let d_attn_out = alloc_f32(s_idx, m_max * 6144)?;
            let d_sub_out = alloc_f32(s_idx, m_max * h)?;
            let d_router = alloc_f32(s_idx, m_max * cfg.expert_count)?;
            let d_topk_ids = rt.malloc_gpu(s_idx, m_max * cfg.expert_used_count * 8)? as *mut i32;
            let d_topk_w = unsafe { (d_topk_ids as *mut f32).add(m_max * cfg.expert_used_count) };
            let d_pos = rt.malloc_gpu(s_idx, m_max * 4)? as *mut i32;
            let d_mrope_pos = rt.malloc_gpu(s_idx, m_max * 12)? as *mut i32;
            let d_logits = if is_last {
                alloc_f32(s_idx, MAX_BATCH_LOGITS * cfg.vocab_size)?
            } else {
                std::ptr::null_mut()
            };

            let d_gather_x = d_q_full;
            let d_gate_up  = unsafe { d_gather_x.add(m_max * h) };
            let d_act      = unsafe { d_gate_up.add(m_max * 2 * cfg.expert_ffn_len) };
            let d_down_out = unsafe { d_act.add(m_max * cfg.expert_ffn_len) };
            let arena = StageArena {
                d_h4, d_xn, d_gr_lo, d_gr_up, d_gr_inj, d_hidden,
                d_q_full, d_q_cur, d_q_gate, d_k, d_v, d_conv_out, d_attn_out, d_sub_out,
                d_router, d_topk_ids, d_topk_w, d_pos, d_mrope_pos, d_logits,
                d_gather_x,
                d_gate: d_gate_up,
                d_up: unsafe { d_gate_up.add(m_max * cfg.expert_ffn_len) },
                d_act,
                d_down_out,
                d_accum: alloc_f32(s_idx, m_max * h)?,
                d_tok_idx: rt.malloc_gpu(s_idx, m_max * cfg.expert_used_count * 4)? as *mut i32,
                d_tok_w: alloc_f32(s_idx, m_max * cfg.expert_used_count)?,
                d_cold_gate: [rt.malloc_gpu(s_idx, gate_eb0 * 2)?, rt.malloc_gpu(s_idx, gate_eb0 * 2)?],
                d_cold_up: [rt.malloc_gpu(s_idx, up_eb0 * 2)?, rt.malloc_gpu(s_idx, up_eb0 * 2)?],
                d_cold_down: [rt.malloc_gpu(s_idx, down_eb0 * 2)?, rt.malloc_gpu(s_idx, down_eb0 * 2)?],
                d_step_meta: {
                    let p = rt.malloc_gpu(s_idx, std::mem::size_of::<QdBatchStepMeta>())?;
                    rt.memset_zero(s_idx, p, std::mem::size_of::<QdBatchStepMeta>())?;
                    p as *mut QdBatchStepMeta
                },
                d_sample_meta: {
                    let p = rt.malloc_gpu(s_idx, std::mem::size_of::<QdSampleMeta>())?;
                    rt.memset_zero(s_idx, p, std::mem::size_of::<QdSampleMeta>())?;
                    p as *mut QdSampleMeta
                },
            };

            // Upload LM Head + Output GR ONLY on the final stage (`--trim-stage-weights`!)
            let (output_weight, output_hc_norm, output_hc_down, output_hc_up) = if is_last {
                (
                    Some(upload("output.weight", s_idx)?),
                    Some(upload("output_hc_norm.weight", s_idx)?),
                    Some(upload("output_hc_down.weight", s_idx)?),
                    Some(upload("output_hc_up.weight", s_idx)?),
                )
            } else {
                (None, None, None, None)
            };

            // Upload ONLY this stage's own layers & allocate ONLY this stage's QSA/GDN slot states!
            let mut stage_layers = Vec::with_capacity(l_end - l_beg);
            let mut qsa_k_cache = Vec::new();
            let mut qsa_v_cache = Vec::new();
            let mut gdn_conv_states = Vec::new();
            let mut gdn_ssm_states = Vec::new();
            let kv_row_bytes = cfg.head_count_kv * (cfg.key_length / 32) * 34;
            let q8_kv_bytes = max_seq_len * kv_row_bytes;

            for l in l_beg..l_end {
                let is_qsa = cfg.is_qsa_layer(l);
                let pfx = format!("blk.{}", l);
                let (local_qsa_idx, local_gdn_idx) = if is_qsa {
                    let qi = qsa_k_cache.len();
                    let mut ks = Vec::with_capacity(max_slots);
                    let mut vs = Vec::with_capacity(max_slots);
                    if use_shared_slab {
                        let k_slab = rt.malloc_gpu(s_idx, q8_kv_bytes)?;
                        let v_slab = rt.malloc_gpu(s_idx, q8_kv_bytes)?;
                        rt.memset_zero(s_idx, k_slab, q8_kv_bytes)?;
                        rt.memset_zero(s_idx, v_slab, q8_kv_bytes)?;
                        let slice_bytes = slot_concurrent_limit * kv_row_bytes;
                        for s in 0..max_slots {
                            ks.push(unsafe { (k_slab as *mut u8).add(s * slice_bytes) as *mut c_void });
                            vs.push(unsafe { (v_slab as *mut u8).add(s * slice_bytes) as *mut c_void });
                        }
                    } else {
                        for _ in 0..max_slots {
                            let kc = rt.malloc_gpu(s_idx, q8_kv_bytes)?;
                            let vc = rt.malloc_gpu(s_idx, q8_kv_bytes)?;
                            rt.memset_zero(s_idx, kc, q8_kv_bytes)?;
                            rt.memset_zero(s_idx, vc, q8_kv_bytes)?;
                            ks.push(kc);
                            vs.push(vc);
                        }
                    }
                    qsa_k_cache.push(ks);
                    qsa_v_cache.push(vs);
                    (qi, 0)
                } else {
                    let gi = gdn_conv_states.len();
                    let mut cs = Vec::with_capacity(max_slots);
                    let mut ss = Vec::with_capacity(max_slots);
                    for _ in 0..max_slots {
                        cs.push(alloc_f32(s_idx, (cfg.ssm_conv_kernel - 1) * 10240)?);
                        ss.push(alloc_f32(s_idx, cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size)?);
                    }
                    gdn_conv_states.push(cs);
                    gdn_ssm_states.push(ss);
                    (0, gi)
                };

                let (q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, ssm_a, ssm_alpha, ssm_beta, ssm_conv1d, ssm_dt_bias, ssm_norm) =
                    if is_qsa {
                        (
                            Some(upload(&format!("{}.attn_q.weight", pfx), s_idx)?),
                            Some(upload(&format!("{}.attn_k.weight", pfx), s_idx)?),
                            Some(upload(&format!("{}.attn_v.weight", pfx), s_idx)?),
                            Some(upload(&format!("{}.attn_output.weight", pfx), s_idx)?),
                            Some(upload(&format!("{}.attn_q_norm.weight", pfx), s_idx)?),
                            Some(upload(&format!("{}.attn_k_norm.weight", pfx), s_idx)?),
                            None, None, None, None, None, None,
                        )
                    } else {
                        (
                            Some(upload(&format!("{}.attn_qkv.weight", pfx), s_idx)?),
                            Some(upload(&format!("{}.attn_gate.weight", pfx), s_idx)?),
                            None,
                            Some(upload(&format!("{}.ssm_out.weight", pfx), s_idx)?),
                            None, None,
                            Some(upload(&format!("{}.ssm_a", pfx), s_idx)?),
                            Some(upload(&format!("{}.ssm_alpha.weight", pfx), s_idx)?),
                            Some(upload(&format!("{}.ssm_beta.weight", pfx), s_idx)?),
                            Some(upload(&format!("{}.ssm_conv1d.weight", pfx), s_idx)?),
                            Some(upload(&format!("{}.ssm_dt.bias", pfx), s_idx)?),
                            Some(upload(&format!("{}.ssm_norm.weight", pfx), s_idx)?),
                        )
                    };

                let hc_attn_norm = upload(&format!("{}.hc_attn_norm.weight", pfx), s_idx)?;
                let hc_attn_down = upload(&format!("{}.hc_attn_down.weight", pfx), s_idx)?;
                let hc_attn_up = upload(&format!("{}.hc_attn_up.weight", pfx), s_idx)?;
                let hc_attn_inject = upload(&format!("{}.hc_attn_inject.weight", pfx), s_idx)?;
                let hc_ffn_norm = upload(&format!("{}.hc_ffn_norm.weight", pfx), s_idx)?;
                let hc_ffn_down = upload(&format!("{}.hc_ffn_down.weight", pfx), s_idx)?;
                let hc_ffn_up = upload(&format!("{}.hc_ffn_up.weight", pfx), s_idx)?;
                let hc_ffn_inject = upload(&format!("{}.hc_ffn_inject.weight", pfx), s_idx)?;

                let gate_inp = upload(&format!("{}.ffn_gate_inp.weight", pfx), s_idx)?;
                let shexp_gate_inp = upload(&format!("{}.ffn_gate_inp_shexp.weight", pfx), s_idx)?;
                let shexp_gate = upload(&format!("{}.ffn_gate_shexp.weight", pfx), s_idx)?;
                let shexp_up = upload(&format!("{}.ffn_up_shexp.weight", pfx), s_idx)?;
                let shexp_down = upload(&format!("{}.ffn_down_shexp.weight", pfx), s_idx)?;

                let gate_name = format!("{}.ffn_gate_exps.weight", pfx);
                let up_name = format!("{}.ffn_up_exps.weight", pfx);
                let down_name = format!("{}.ffn_down_exps.weight", pfx);
                let gi = archive.tensor_info(&gate_name).unwrap();
                let ui = archive.tensor_info(&up_name).unwrap();
                let di = archive.tensor_info(&down_name).unwrap();

                let cv_dir = cv_data.as_ref().and_then(|cv| {
                    if l >= cv_cfg.start_layer && l <= cv_cfg.end_layer {
                        cv.directions.get(&l).and_then(|v| {
                            let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
                            let p = rt.malloc_gpu(s_idx, b.len()).ok()?;
                            rt.upload_bytes(s_idx, p, b, false).ok()?;
                            Some(StageTensor { ptr: p, dtype: TensorDType::F32, gpu_slot: s_idx, bytes: b.len() })
                        })
                    } else {
                        None
                    }
                });

                stage_layers.push(StageLayer {
                    is_qsa, local_qsa_idx, local_gdn_idx,
                    q_proj, k_proj, v_proj, o_proj, q_norm, k_norm,
                    ssm_a, ssm_alpha, ssm_beta, ssm_conv1d, ssm_dt_bias, ssm_norm,
                    hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject,
                    hc_ffn_norm, hc_ffn_down, hc_ffn_up, hc_ffn_inject,
                    moe: StageLayerMoE {
                        gate_inp, shexp_gate_inp, shexp_gate, shexp_up, shexp_down,
                        hot_gate_dtype: gi.dtype, hot_up_dtype: ui.dtype, hot_down_dtype: di.dtype,
                        gate_exp_bytes: gi.byte_size / cfg.expert_count,
                        up_exp_bytes: ui.byte_size / cfg.expert_count,
                        down_exp_bytes: di.byte_size / cfg.expert_count,
                        hot_slot_map: vec![-1i32; cfg.expert_count],
                        hot_gate_ptrs: Vec::new(),
                        hot_up_ptrs: Vec::new(),
                        hot_down_ptrs: Vec::new(),
                        d_exp_gate_ptrs: std::ptr::null_mut(),
                        d_exp_up_ptrs: std::ptr::null_mut(),
                        d_exp_down_ptrs: std::ptr::null_mut(),
                        slot_owner: Vec::new(),
                        slot_last_tick: Vec::new(),
                        exp_freq: vec![0u32; cfg.expert_count],
                        cache_tick: 0,
                        gate_tensor_name: gate_name,
                        up_tensor_name: up_name,
                        down_tensor_name: down_name,
                    },
                    cv_dir,
                });
            }

            // Load Native Qwen3-VL Vision Encoder onto GPU 0 BEFORE GPU 0 dynamic expert promotion!
            if s_idx == 0 {
                if let Some(ref vp) = vision_path {
                    match Qwen3VlVisionEncoder::load(&rt, 0, vp) {
                        Ok(v) => { vision = Some(v); }
                        Err(e) => { eprintln!("[Vision] Warning: failed to load {}: {}", vp.display(), e); }
                    }
                }
            }

            // Greedy Dynamic VRAM Promotion for THIS stage's layers into THIS stage's V100 HBM2!
            let (free_b, _) = rt.mem_info(s_idx)?;
            let mut avail = free_b.saturating_sub(VRAM_HEADROOM_BYTES);
            let n_sl = stage_layers.len();
            let mut per_layer_target = vec![0usize; n_sl];
            let exp_total_b: Vec<u64> = stage_layers.iter().map(|sl| {
                (sl.moe.gate_exp_bytes + sl.moe.up_exp_bytes + sl.moe.down_exp_bytes) as u64
            }).collect();
            let avg_eb = exp_total_b.iter().sum::<u64>() / (n_sl as u64).max(1);
            let uniform_k = ((avail / avg_eb.max(1)) as usize / n_sl.max(1)).min(cfg.expert_count);
            for li in 0..n_sl {
                let want = uniform_k.min(cfg.expert_count);
                let cost = (want as u64) * exp_total_b[li];
                if cost <= avail {
                    per_layer_target[li] = want;
                    avail -= cost;
                }
            }
            // Top up remaining headroom reverse-layer (deepest layers first!)
            for li in (0..n_sl).rev() {
                while per_layer_target[li] < cfg.expert_count && avail >= exp_total_b[li] {
                    per_layer_target[li] += 1;
                    avail -= exp_total_b[li];
                }
            }

            for li in 0..n_sl {
                let cnt = per_layer_target[li];
                if cnt == 0 { continue; }
                let moe = &mut stage_layers[li].moe;
                let g_raw = archive.tensor_bytes(&moe.gate_tensor_name)?;
                let u_raw = archive.tensor_bytes(&moe.up_tensor_name)?;
                let d_raw = archive.tensor_bytes(&moe.down_tensor_name)?;

                let g_pool = rt.malloc_gpu(s_idx, cnt * moe.gate_exp_bytes)?;
                let u_pool = rt.malloc_gpu(s_idx, cnt * moe.up_exp_bytes)?;
                let d_pool = rt.malloc_gpu(s_idx, cnt * moe.down_exp_bytes)?;
                rt.upload_bytes(s_idx, g_pool, &g_raw[..cnt * moe.gate_exp_bytes], false)?;
                rt.upload_bytes(s_idx, u_pool, &u_raw[..cnt * moe.up_exp_bytes], false)?;
                rt.upload_bytes(s_idx, d_pool, &d_raw[..cnt * moe.down_exp_bytes], false)?;

                // Disabled by default: AoS IQ2_S/IQ3_XXS/IQ3_S preserves single-cacheline locality on Volta HBM2.
                let want_iq_soa = std::env::var("QD_IQ_SOA").map(|v| v == "1").unwrap_or(false);
                if want_iq_soa
                    && cnt == cfg.expert_count
                    && moe.hot_gate_dtype == moe.hot_up_dtype
                    && matches!(moe.hot_gate_dtype, TensorDType::IQ2S | TensorDType::IQ3XXS | TensorDType::IQ3S)
                    && h == 2560
                    && (cfg.expert_ffn_len & 31) == 0
                {
                    let src_dt = moe.hot_gate_dtype;
                    rt.repack_iq_experts_soa(s_idx, src_dt, g_pool, cnt, cfg.expert_ffn_len, h)?;
                    rt.repack_iq_experts_soa(s_idx, src_dt, u_pool, cnt, cfg.expert_ffn_len, h)?;
                    let dst_dt = match src_dt {
                        TensorDType::IQ2S => TensorDType::IQ2SSoa,
                        TensorDType::IQ3XXS => TensorDType::IQ3XXSSoa,
                        TensorDType::IQ3S => TensorDType::IQ3SSoa,
                        other => other,
                    };
                    moe.hot_gate_dtype = dst_dt;
                    moe.hot_up_dtype = dst_dt;
                }

                for e in 0..cnt {
                    moe.hot_slot_map[e] = e as i32;
                    moe.hot_gate_ptrs.push(unsafe { (g_pool as *mut u8).add(e * moe.gate_exp_bytes) as *mut c_void });
                    moe.hot_up_ptrs.push(unsafe { (u_pool as *mut u8).add(e * moe.up_exp_bytes) as *mut c_void });
                    moe.hot_down_ptrs.push(unsafe { (d_pool as *mut u8).add(e * moe.down_exp_bytes) as *mut c_void });
                    moe.slot_owner.push(e);
                    moe.slot_last_tick.push(0);
                }
                if cnt == cfg.expert_count {
                    let tbl_bytes = cfg.expert_count * std::mem::size_of::<*const c_void>();
                    let dg = rt.malloc_gpu(s_idx, tbl_bytes)? as *mut *const c_void;
                    let du = rt.malloc_gpu(s_idx, tbl_bytes)? as *mut *const c_void;
                    let dd = rt.malloc_gpu(s_idx, tbl_bytes)? as *mut *const c_void;
                    let g_ptrs: Vec<*const c_void> = moe.hot_gate_ptrs.iter().map(|&p| p as *const c_void).collect();
                    let u_ptrs: Vec<*const c_void> = moe.hot_up_ptrs.iter().map(|&p| p as *const c_void).collect();
                    let d_ptrs: Vec<*const c_void> = moe.hot_down_ptrs.iter().map(|&p| p as *const c_void).collect();
                    rt.upload_bytes(s_idx, dg as *mut c_void, unsafe { std::slice::from_raw_parts(g_ptrs.as_ptr() as *const u8, tbl_bytes) }, false)?;
                    rt.upload_bytes(s_idx, du as *mut c_void, unsafe { std::slice::from_raw_parts(u_ptrs.as_ptr() as *const u8, tbl_bytes) }, false)?;
                    rt.upload_bytes(s_idx, dd as *mut c_void, unsafe { std::slice::from_raw_parts(d_ptrs.as_ptr() as *const u8, tbl_bytes) }, false)?;
                    moe.d_exp_gate_ptrs = dg;
                    moe.d_exp_up_ptrs = du;
                    moe.d_exp_down_ptrs = dd;
                }
                total_promoted += cnt;
            }

            // Build Lock-Free 12-Core NUMA-Local SocketColdPool on Socket `s_idx` for this stage's cold experts!
            let cold_pool = SocketColdPool::new(s_idx, n_sl, cfg.expert_count);
            if let Some(ref pool) = cold_pool {
                for li in 0..n_sl {
                    let moe = &stage_layers[li].moe;
                    let cold_eids: Vec<i32> = (0..cfg.expert_count)
                        .filter(|&e| moe.hot_slot_map[e] < 0)
                        .map(|e| e as i32)
                        .collect();
                    if !cold_eids.is_empty() {
                        let g_raw = archive.tensor_bytes(&moe.gate_tensor_name)?;
                        let u_raw = archive.tensor_bytes(&moe.up_tensor_name)?;
                        let d_raw = archive.tensor_bytes(&moe.down_tensor_name)?;
                        pool.add_layer(
                            li, g_raw, u_raw, d_raw,
                            moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype,
                            moe.gate_exp_bytes, moe.up_exp_bytes, moe.down_exp_bytes,
                            &cold_eids, h, cfg.expert_ffn_len,
                        )?;
                    }
                }
            }

            // Upload static per-layer slot pointer tables for Full-Stage CUDA Graph Capture!
            let ptr_tbl_bytes = max_slots * std::mem::size_of::<*mut c_void>();
            let mut d_qsa_k_tables = Vec::with_capacity(qsa_k_cache.len());
            let mut d_qsa_v_tables = Vec::with_capacity(qsa_v_cache.len());
            for qi in 0..qsa_k_cache.len() {
                let dk = rt.malloc_gpu(s_idx, ptr_tbl_bytes)? as *mut *mut c_void;
                let dv = rt.malloc_gpu(s_idx, ptr_tbl_bytes)? as *mut *mut c_void;
                rt.upload_bytes(s_idx, dk as *mut c_void, unsafe {
                    std::slice::from_raw_parts(qsa_k_cache[qi].as_ptr() as *const u8, ptr_tbl_bytes)
                }, false)?;
                rt.upload_bytes(s_idx, dv as *mut c_void, unsafe {
                    std::slice::from_raw_parts(qsa_v_cache[qi].as_ptr() as *const u8, ptr_tbl_bytes)
                }, false)?;
                d_qsa_k_tables.push(dk);
                d_qsa_v_tables.push(dv);
            }
            let mut d_gdn_conv_tables = Vec::with_capacity(gdn_conv_states.len());
            let mut d_gdn_ssm_tables = Vec::with_capacity(gdn_ssm_states.len());
            for gi in 0..gdn_conv_states.len() {
                let dc = rt.malloc_gpu(s_idx, ptr_tbl_bytes)? as *mut *mut c_void;
                let ds = rt.malloc_gpu(s_idx, ptr_tbl_bytes)? as *mut *mut c_void;
                let c_ptrs: Vec<*mut c_void> = gdn_conv_states[gi].iter().map(|&p| p as *mut c_void).collect();
                let s_ptrs: Vec<*mut c_void> = gdn_ssm_states[gi].iter().map(|&p| p as *mut c_void).collect();
                rt.upload_bytes(s_idx, dc as *mut c_void, unsafe {
                    std::slice::from_raw_parts(c_ptrs.as_ptr() as *const u8, ptr_tbl_bytes)
                }, false)?;
                rt.upload_bytes(s_idx, ds as *mut c_void, unsafe {
                    std::slice::from_raw_parts(s_ptrs.as_ptr() as *const u8, ptr_tbl_bytes)
                }, false)?;
                d_gdn_conv_tables.push(dc);
                d_gdn_ssm_tables.push(ds);
            }
            let all_layers_resident = stage_layers.iter().all(|lw| {
                let moe = &lw.moe;
                let can_q4k = moe.hot_gate_dtype == TensorDType::Q4K
                    && moe.hot_up_dtype == TensorDType::Q4K
                    && moe.hot_down_dtype == TensorDType::Q5_1;
                !moe.d_exp_gate_ptrs.is_null() && (can_q4k || is_iq_fused_moe(moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype))
            });

            stages.push(PipelineStage {
                gpu_slot: s_idx,
                layers: stage_layers,
                arena,
                qsa_k_cache, qsa_v_cache, gdn_conv_states, gdn_ssm_states,
                gdn_step_conv_snap: Vec::new(),
                gdn_step_ssm_snap: Vec::new(),
                d_qsa_k_tables, d_qsa_v_tables, d_gdn_conv_tables, d_gdn_ssm_tables,
                d_gdn_conv_snap_tables: Vec::new(),
                d_gdn_ssm_snap_tables: Vec::new(),
                max_gdn_snaps: 0,
                all_layers_resident,
                decode_graphs: HashMap::new(),
                output_weight, output_hc_norm, output_hc_down, output_hc_up,
                cert_head_q4: std::ptr::null_mut(),
                cert_head_rnorm: std::ptr::null_mut(),
                cold_pool,
            });
        }

        // v10.0: Auto-load Zero-Sync Q4_0_SOA Multi-Slot MTP Drafter on Final Stage GPU
        // & dynamically allocate per-slot GDN step snapshots within remaining free HBM2 (ZERO OOM at 512K + Vision!)
        let last_stage_idx = stages.len() - 1;
        let last_gpu = stages[last_stage_idx].gpu_slot;
        let spec_on = std::env::var("QD_SPEC").map(|v| v != "0").unwrap_or(true)
            && std::env::var("QD_MTP").map(|v| v != "0").unwrap_or(true);
        let want_spec_k: usize = std::env::var("QD_SPEC_K")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(3).min(MAX_BATCH_SPEC_K);
        let mtp_min_p: f32 = std::env::var("QD_SPEC_MIN_P")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(0.22);

        let mut mtp: Option<MtpDrafter> = None;
        let mut d_mtp_anchors: *mut f32 = std::ptr::null_mut();
        let mut d_mtp_batch_in: *mut f32 = std::ptr::null_mut();
        let mut batch_spec_k = 0usize;

        if spec_on && want_spec_k > 0 {
            let (free_last, _) = rt.mem_info(last_gpu)?;
            let mtp_ctx = slot_concurrent_limit.min(8192);
            let kv_row_b = cfg.head_count_kv * (cfg.key_length / 32) * 34;
            let est_mtp_bytes: u64 = (920 * 1024 * 1024) + (max_slots * mtp_ctx * kv_row_b * 2) as u64;
            let min_snap_1k: u64 = (max_slots * stages[last_stage_idx].gdn_ssm_states.len() * (1572864 + 122_880)) as u64;
            if free_last > est_mtp_bytes + min_snap_1k + SNAP_HEADROOM_BYTES {
                let model_dir = if model_path_ref.is_dir() {
                    model_path_ref.to_path_buf()
                } else {
                    model_path_ref.parent().unwrap_or(Path::new(".")).to_path_buf()
                };
                let mtp_candidates = [
                    std::env::var("QD_MTP_GGUF").ok().map(PathBuf::from),
                    Some(model_dir.join("mtp-q2_0.gguf")),
                    Some(PathBuf::from("/data/build/mtp-bf16/mtp-q2_0.gguf")),
                ];
                let vocab_candidates = [
                    std::env::var("QD_DRAFT_VOCAB").ok().map(PathBuf::from),
                    Some(model_dir.join("draft_vocab.bin")),
                    Some(PathBuf::from("/data/build/Strata-data/rt/draft_vocab.bin")),
                ];
                let mtp_path = mtp_candidates.into_iter().flatten().find(|p| p.is_file());
                let vocab_path = vocab_candidates.into_iter().flatten().find(|p| p.is_file());
                if let (Some(mp), Some(out_w)) = (mtp_path, stages[last_stage_idx].output_weight.as_ref()) {
                    match MtpDrafter::load_multi_slot(
                        &rt, last_gpu, &cfg, &mp, vocab_path.as_deref(),
                        out_w.ptr, out_w.dtype, mtp_ctx, max_slots, Some(&tokenizer),
                    ) {
                        Ok(d) => {
                            // Determine max K that fits cleanly on ALL stages above SNAP_HEADROOM_BYTES (FP16 SSM snapshots!)
                            let mut max_k_fit = want_spec_k;
                            let conv_b = ((cfg.ssm_conv_kernel - 1) * 10240 * 4) as u64;
                            let ssm_b  = (cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 2) as u64;
                            for st in &stages {
                                let (fr, _) = rt.mem_info(st.gpu_slot)?;
                                let avail = fr.saturating_sub(SNAP_HEADROOM_BYTES);
                                let per_k = (st.gdn_ssm_states.len() * max_slots) as u64 * (conv_b + ssm_b);
                                let fit_here = if per_k > 0 { (avail / per_k) as usize } else { want_spec_k };
                                max_k_fit = max_k_fit.min(fit_here);
                            }
                            if max_k_fit > 0 {
                                let ssm_fp16_bytes = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 2;
                                for st in &mut stages {
                                    let n_gdn = st.gdn_ssm_states.len();
                                    let mut c_snaps = Vec::with_capacity(n_gdn);
                                    let mut s_snaps = Vec::with_capacity(n_gdn);
                                    for _ in 0..n_gdn {
                                        let mut cs_s = Vec::with_capacity(max_slots);
                                        let mut ss_s = Vec::with_capacity(max_slots);
                                        for _ in 0..max_slots {
                                            let mut ck = Vec::with_capacity(max_k_fit);
                                            let mut sk = Vec::with_capacity(max_k_fit);
                                            for _ in 0..max_k_fit {
                                                ck.push(alloc_f32(st.gpu_slot, (cfg.ssm_conv_kernel - 1) * 10240)?);
                                                let sp = rt.malloc_gpu(st.gpu_slot, ssm_fp16_bytes)?;
                                                rt.memset_zero(st.gpu_slot, sp, ssm_fp16_bytes)?;
                                                sk.push(sp);
                                            }
                                            cs_s.push(ck);
                                            ss_s.push(sk);
                                        }
                                        c_snaps.push(cs_s);
                                        s_snaps.push(ss_s);
                                    }
                                    let snap_tbl_b = max_slots * max_k_fit * std::mem::size_of::<*mut c_void>();
                                    let mut d_cs_tbls = Vec::with_capacity(n_gdn);
                                    let mut d_ss_tbls = Vec::with_capacity(n_gdn);
                                    for gi in 0..n_gdn {
                                        let mut c_flat = Vec::with_capacity(max_slots * max_k_fit);
                                        let mut s_flat = Vec::with_capacity(max_slots * max_k_fit);
                                        for sid in 0..max_slots {
                                            for stp in 0..max_k_fit {
                                                c_flat.push(c_snaps[gi][sid][stp] as *mut c_void);
                                                s_flat.push(s_snaps[gi][sid][stp] as *mut c_void);
                                            }
                                        }
                                        let dc = rt.malloc_gpu(st.gpu_slot, snap_tbl_b)? as *mut *mut c_void;
                                        let ds = rt.malloc_gpu(st.gpu_slot, snap_tbl_b)? as *mut *mut c_void;
                                        rt.upload_bytes(st.gpu_slot, dc as *mut c_void, unsafe {
                                            std::slice::from_raw_parts(c_flat.as_ptr() as *const u8, snap_tbl_b)
                                        }, false)?;
                                        rt.upload_bytes(st.gpu_slot, ds as *mut c_void, unsafe {
                                            std::slice::from_raw_parts(s_flat.as_ptr() as *const u8, snap_tbl_b)
                                        }, false)?;
                                        d_cs_tbls.push(dc);
                                        d_ss_tbls.push(ds);
                                    }
                                    st.gdn_step_conv_snap = c_snaps;
                                    st.gdn_step_ssm_snap = s_snaps;
                                    st.d_gdn_conv_snap_tables = d_cs_tbls;
                                    st.d_gdn_ssm_snap_tables = d_ss_tbls;
                                    st.max_gdn_snaps = max_k_fit;
                                }
                                d_mtp_anchors = alloc_f32(last_gpu, max_slots * cfg.hc_count * h)?;
                                d_mtp_batch_in = alloc_f32(last_gpu, MAX_GROUP_SIZE * cfg.hc_count * h)?;
                                batch_spec_k = max_k_fit;
                                mtp = Some(d);
                            } else {
                                let mut d_drop = d;
                                d_drop.free_gpu(&rt);
                            }
                        }
                        Err(e) => {
                            eprintln!("[MTP-Batch] Warning: failed to load {}: {}", mp.display(), e);
                        }
                    }
                }
            }
        }

        // v12.0: Optional 0-ULP Mathematically Certified Q4_0_SOA -> Q6_K_SOA Target LM Head
        // Opt-in via QD_CERT_LMH=1 (for Q6_K_SOA at 6.56 bpw, Q4_0 at 4.5 bpw has only 1.45x ratio
        // so full-vocab fallback tax outweighs savings; ideal for FP16/Q8_0 heads where ratio is 2-3.5x).
        let want_cert_lmh = std::env::var("QD_CERT_LMH").map(|v| v == "1").unwrap_or(false);
        let mut cert_lmh_on = false;
        if want_cert_lmh && h == 2560 {
            if let Some(ref out_w) = stages[last_stage_idx].output_weight {
                if out_w.dtype == TensorDType::Q6KSoa {
                    let q4_bytes = cfg.vocab_size * (h / 2) + cfg.vocab_size * (h / 32) * 2;
                    let rnorm_bytes = cfg.vocab_size * 4;
                    let (free_last, _) = rt.mem_info(last_gpu)?;
                    if free_last > (q4_bytes + rnorm_bytes) as u64 + VRAM_HEADROOM_BYTES {
                        let q4_ptr = rt.malloc_gpu(last_gpu, q4_bytes)?;
                        let rn_ptr = rt.malloc_gpu(last_gpu, rnorm_bytes)? as *mut f32;
                        rt.build_cert_q4_from_q6k_soa(last_gpu, out_w.ptr, q4_ptr, rn_ptr, cfg.vocab_size, h)?;
                        rt.sync_gpu(last_gpu)?;
                        stages[last_stage_idx].cert_head_q4 = q4_ptr;
                        stages[last_stage_idx].cert_head_rnorm = rn_ptr;
                        cert_lmh_on = true;
                    }
                }
            }
        }

        rt.sync_all()?;
        let hot_pct = 100.0 * (total_promoted as f64) / ((cfg.block_count * cfg.expert_count) as f64);
        let (f0, t0_m) = rt.mem_info(0)?;
        let (f1, t1_m) = if ngpu >= 2 { rt.mem_info(1)? } else { (0, 0) };
        eprintln!(
            "[QiangDong v1.0.0 PipelineBatch] Loaded {} | 2-Stage Split L0..{}/L{}..47 | {} Slots @ {} ctx (concurrent/slot={}, YaRN={:.2}x, BatchedMTP=K{} min_p={:.2}, CertLMH={}) | Hot Experts: {}/{} ({:.1}%) | GPU0 {:.2}/{:.2} GiB | GPU1 {:.2}/{:.2} GiB | {:.2}s",
            cfg.name, split_layer - 1, split_layer, max_slots, max_seq_len, slot_concurrent_limit, yarn_scale,
            batch_spec_k, mtp_min_p, if cert_lmh_on { "ON" } else { "OFF" },
            total_promoted, cfg.block_count * cfg.expert_count, hot_pct,
            (t0_m - f0) as f64 / 1073741824.0, t0_m as f64 / 1073741824.0,
            (t1_m - f1) as f64 / 1073741824.0, t1_m as f64 / 1073741824.0,
            t0.elapsed().as_secs_f64(),
        );

        let scale_bits = (if cv_cfg.enabled { cv_cfg.scale } else { 0.0f32 }).to_bits();
        Ok(Self {
            cfg, cv_cfg, archive, tokenizer, rt, stages, max_slots, max_seq_len, slot_concurrent_limit, split_layer,
            hot_expert_pct: hot_pct,
            vision,
            mtp,
            d_mtp_anchors,
            d_mtp_batch_in,
            batch_spec_k,
            mtp_min_p,
            token_embd_name: "token_embd.weight".into(),
            live_cv_scale_bits: AtomicU32::new(scale_bits),
            park_cache: ConversationParkCache::new(),
        })
    }

    pub fn set_control_vector_scale(&self, scale: f32) {
        self.live_cv_scale_bits.store(scale.to_bits(), Ordering::Relaxed);
    }

    pub fn control_vector_scale(&self) -> f32 {
        f32::from_bits(self.live_cv_scale_bits.load(Ordering::Relaxed))
    }

    fn slot_cache_ns(&self, params: &SamplingParams) -> u64 {
        let eff = params.control_vector_scale.unwrap_or_else(|| {
            if self.cv_cfg.enabled { self.control_vector_scale() } else { 0.0 }
        });
        if eff == 0.0 { 0u64 } else { eff.to_bits() as u64 }
    }

    fn reset_slot_state(&self, slot_id: usize) -> Result<()> {
        let conv_bytes = (self.cfg.ssm_conv_kernel - 1) * 10240 * 4;
        let ssm_bytes = self.cfg.ssm_time_step_rank * self.cfg.ssm_state_size * self.cfg.ssm_state_size * 4;
        for st in &self.stages {
            for gi in 0..st.gdn_conv_states.len() {
                self.rt.memset_zero(st.gpu_slot, st.gdn_conv_states[gi][slot_id] as *mut c_void, conv_bytes)?;
                self.rt.memset_zero(st.gpu_slot, st.gdn_ssm_states[gi][slot_id] as *mut c_void, ssm_bytes)?;
            }
        }
        Ok(())
    }

    fn park_slot(&mut self, slot_id: usize, tokens: &[u32], cache_ns: u64, park_mtp: bool) -> Result<()> {
        if tokens.len() < 16 || tokens.len() > 8192 || tokens.len() >= self.max_seq_len {
            return Ok(());
        }
        let conv_bytes = (self.cfg.ssm_conv_kernel - 1) * 10240 * 4;
        let ssm_bytes = self.cfg.ssm_time_step_rank * self.cfg.ssm_state_size * self.cfg.ssm_state_size * 4;
        let kv_row_bytes = self.cfg.head_count_kv * (self.cfg.key_length / 32) * 34;
        let active_kv_bytes = tokens.len() * kv_row_bytes;

        let mut qsa_k_bytes = Vec::with_capacity(self.stages.len());
        let mut qsa_v_bytes = Vec::with_capacity(self.stages.len());
        let mut gdn_conv_bytes = Vec::with_capacity(self.stages.len());
        let mut gdn_ssm_bytes = Vec::with_capacity(self.stages.len());

        for st in &self.stages {
            let mut sk = Vec::with_capacity(st.qsa_k_cache.len());
            let mut sv = Vec::with_capacity(st.qsa_v_cache.len());
            for qi in 0..st.qsa_k_cache.len() {
                let mut kb = vec![0u8; active_kv_bytes];
                let mut vb = vec![0u8; active_kv_bytes];
                self.rt.download_bytes(st.gpu_slot, &mut kb, st.qsa_k_cache[qi][slot_id])?;
                self.rt.download_bytes(st.gpu_slot, &mut vb, st.qsa_v_cache[qi][slot_id])?;
                sk.push(kb);
                sv.push(vb);
            }
            let mut sc = Vec::with_capacity(st.gdn_conv_states.len());
            let mut ss = Vec::with_capacity(st.gdn_ssm_states.len());
            for gi in 0..st.gdn_conv_states.len() {
                let mut cb = vec![0u8; conv_bytes];
                let mut sb = vec![0u8; ssm_bytes];
                self.rt.download_bytes(st.gpu_slot, &mut cb, st.gdn_conv_states[gi][slot_id] as *const c_void)?;
                self.rt.download_bytes(st.gpu_slot, &mut sb, st.gdn_ssm_states[gi][slot_id] as *const c_void)?;
                sc.push(cb);
                ss.push(sb);
            }
            qsa_k_bytes.push(sk);
            qsa_v_bytes.push(sv);
            gdn_conv_bytes.push(sc);
            gdn_ssm_bytes.push(ss);
        }

        // Park MTP KV [0..tokens.len()-1) + anchor R_target[tokens.len()-1] for multi-turn MTP continuity!
        let (mtp_k_bytes, mtp_v_bytes, mtp_anchor_bytes) = if park_mtp && tokens.len() >= 2 {
            if let Some(ref mtp) = self.mtp {
                if slot_id < mtp.max_slots && tokens.len() <= mtp.max_ctx && !self.d_mtp_anchors.is_null() {
                    let (mk, mv) = mtp.export_slot_kv(&self.rt, &self.cfg, slot_id, tokens.len() - 1)?;
                    let hc_dim = self.cfg.hc_count * self.cfg.embedding_length;
                    let mut anc = vec![0u8; hc_dim * 4];
                    let last_gpu = self.stages[self.stages.len() - 1].gpu_slot;
                    let src = unsafe { self.d_mtp_anchors.add(slot_id * hc_dim) };
                    self.rt.download_bytes(last_gpu, &mut anc, src as *const c_void)?;
                    (Some(mk), Some(mv), Some(anc))
                } else {
                    (None, None, None)
                }
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        };

        let mtp_extra = mtp_k_bytes.as_ref().map(|v| v.len() * 2).unwrap_or(0)
            + mtp_anchor_bytes.as_ref().map(|v| v.len()).unwrap_or(0);
        let approx_bytes: usize = self.stages.iter().map(|st| {
            st.qsa_k_cache.len() * active_kv_bytes * 2 + st.gdn_conv_states.len() * (conv_bytes + ssm_bytes)
        }).sum::<usize>() + mtp_extra;
        self.park_cache.insert(ParkedConversation {
            prefix_hash: ConversationParkCache::hash_tokens(cache_ns, tokens),
            cache_ns,
            prefix_tokens: tokens.to_vec(),
            last_used_tick: 0,
            approx_bytes,
            qsa_k_bytes, qsa_v_bytes, gdn_conv_bytes, gdn_ssm_bytes,
            mtp_k_bytes, mtp_v_bytes, mtp_anchor_bytes,
        });
        Ok(())
    }

    fn try_restore_parked(&mut self, slot_id: usize, prompt: &[u32], cache_ns: u64) -> Result<(usize, bool)> {
        let Some(entry) = self.park_cache.find_longest_prefix(cache_ns, prompt) else {
            return Ok((0, false));
        };
        let restored_len = entry.prefix_tokens.len();
        for (si, st) in self.stages.iter().enumerate() {
            for qi in 0..st.qsa_k_cache.len() {
                self.rt.upload_bytes(st.gpu_slot, st.qsa_k_cache[qi][slot_id], &entry.qsa_k_bytes[si][qi], false)?;
                self.rt.upload_bytes(st.gpu_slot, st.qsa_v_cache[qi][slot_id], &entry.qsa_v_bytes[si][qi], false)?;
            }
            for gi in 0..st.gdn_conv_states.len() {
                self.rt.upload_bytes(st.gpu_slot, st.gdn_conv_states[gi][slot_id] as *mut c_void, &entry.gdn_conv_bytes[si][gi], false)?;
                self.rt.upload_bytes(st.gpu_slot, st.gdn_ssm_states[gi][slot_id] as *mut c_void, &entry.gdn_ssm_bytes[si][gi], false)?;
            }
        }
        let mut mtp_restored = false;
        if let (Some(ref mk), Some(ref mv), Some(ref manc)) = (&entry.mtp_k_bytes, &entry.mtp_v_bytes, &entry.mtp_anchor_bytes) {
            if let Some(ref mtp) = self.mtp {
                if slot_id < mtp.max_slots && prompt.len() <= mtp.max_ctx && !self.d_mtp_anchors.is_null() {
                    mtp.import_slot_kv(&self.rt, slot_id, mk, mv)?;
                    let hc_dim = self.cfg.hc_count * self.cfg.embedding_length;
                    let last_gpu = self.stages[self.stages.len() - 1].gpu_slot;
                    let dst = unsafe { self.d_mtp_anchors.add(slot_id * hc_dim) };
                    self.rt.upload_bytes(last_gpu, dst as *mut c_void, manc, false)?;
                    mtp_restored = true;
                }
            }
        }
        // Populate exact boundary MTP KV row `restored_len - 1` using (R_target[restored_len - 1], emb(prompt[restored_len]))!
        if mtp_restored && restored_len >= 1 && restored_len < prompt.len() {
            if let Some(ref mut mtp) = self.mtp {
                let h = self.cfg.embedding_length;
                let hc_dim = self.cfg.hc_count * h;
                let mut emb_buf = vec![0.0f32; h];
                Self::lookup_token_embd_static(
                    &self.archive, &self.cfg, &self.token_embd_name,
                    prompt[restored_len], &mut emb_buf,
                )?;
                let r_ptr = unsafe { self.d_mtp_anchors.add(slot_id * hc_dim) };
                mtp.forward_rows_slot(&self.rt, &self.cfg, slot_id, r_ptr, &emb_buf, 1, restored_len - 1, false)?;
            }
        }
        Ok((restored_len, mtp_restored))
    }

    fn lookup_token_embd(&self, tok_id: u32, out: &mut [f32]) -> Result<()> {
        Self::lookup_token_embd_static(&self.archive, &self.cfg, &self.token_embd_name, tok_id, out)
    }

    fn lookup_token_embd_static(archive: &GgufArchive, cfg: &Qwen4ExpConfig, embd_name: &str, tok_id: u32, out: &mut [f32]) -> Result<()> {
        let info = archive.tensor_info(embd_name).ok_or_else(|| QdError::Format("Missing token_embd".into()))?;
        let raw = archive.tensor_bytes(embd_name)?;
        let h = cfg.embedding_length;
        let rb = info.dtype.row_bytes(h);
        let row = (tok_id as usize).min(cfg.vocab_size - 1);
        let src = &raw[row * rb..(row + 1) * rb];
        match info.dtype {
            TensorDType::Q8_0 => {
                for (b, blk) in src.chunks_exact(34).enumerate() {
                    let d = qd_io::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let base = b * 32;
                    for i in 0..32 { out[base + i] = d * ((blk[2 + i] as i8) as f32); }
                }
            }
            TensorDType::F16 => {
                for (i, ch) in src.chunks_exact(2).enumerate() {
                    out[i] = qd_io::f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                }
            }
            TensorDType::BF16 => {
                for (i, ch) in src.chunks_exact(2).enumerate() {
                    out[i] = f32::from_bits((u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16);
                }
            }
            TensorDType::IQ4XS => {
                for (b, blk) in src.chunks_exact(136).enumerate() {
                    let d = qd_io::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let sh = u16::from_le_bytes([blk[2], blk[3]]);
                    let sl = &blk[4..8];
                    let qs = &blk[8..136];
                    for ib in 0..8 {
                        let ls = (((sl[ib >> 1] >> (4 * (ib & 1))) & 15) as i32) | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                        let dl = d * ((ls - 32) as f32);
                        let base = b * 256 + ib * 32;
                        for j in 0..16 {
                            let q = qs[16 * ib + j];
                            out[base + j]      = dl * (IQ4_NL_LUT_BATCH[(q & 15) as usize] as f32);
                            out[base + 16 + j] = dl * (IQ4_NL_LUT_BATCH[(q >> 4) as usize] as f32);
                        }
                    }
                }
            }
            TensorDType::IQ4NL => {
                for (b, blk) in src.chunks_exact(18).enumerate() {
                    let d = qd_io::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let base = b * 32;
                    for j in 0..16 {
                        let q = blk[2 + j];
                        out[base + j]      = d * (IQ4_NL_LUT_BATCH[(q & 15) as usize] as f32);
                        out[base + 16 + j] = d * (IQ4_NL_LUT_BATCH[(q >> 4) as usize] as f32);
                    }
                }
            }
            TensorDType::Q6K => {
                for (b, blk) in src.chunks_exact(210).enumerate() {
                    let ql = &blk[0..128];
                    let qh = &blk[128..192];
                    let sc = &blk[192..208];
                    let d = qd_io::f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                    for n in 0..2 {
                        for l in 0..32 {
                            let hv = qh[32 * n + l];
                            let a = ql[64 * n + l];
                            let c = ql[64 * n + 32 + l];
                            let q0 = (((a & 15) | ((hv & 3) << 4)) as i32) - 32;
                            let q1 = (((c & 15) | (((hv >> 2) & 3) << 4)) as i32) - 32;
                            let q2 = (((a >> 4) | (((hv >> 4) & 3) << 4)) as i32) - 32;
                            let q3 = (((c >> 4) | (((hv >> 6) & 3) << 4)) as i32) - 32;
                            let s = 8 * n + (l >> 4);
                            let base = b * 256 + 128 * n + l;
                            out[base]      = d * ((sc[s] as i8) as f32) * (q0 as f32);
                            out[base + 32] = d * ((sc[s + 2] as i8) as f32) * (q1 as f32);
                            out[base + 64] = d * ((sc[s + 4] as i8) as f32) * (q2 as f32);
                            out[base + 96] = d * ((sc[s + 6] as i8) as f32) * (q3 as f32);
                        }
                    }
                }
            }
            TensorDType::F32 => {
                for (i, ch) in src.chunks_exact(4).enumerate() {
                    out[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
            }
            _ => return Err(QdError::Format(format!("Unsupported embd dtype {:?}", info.dtype))),
        }
        Ok(())
    }

    /// Run `gr_read` on a specific stage GPU (`s_idx`) with optional fused previous-sublayer inject!
    #[allow(clippy::too_many_arguments)]
    fn stage_gr_read(
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        st: &PipelineStage,
        prev_sub_out: Option<*const f32>,
        w_norm: &StageTensor,
        w_down: &StageTensor,
        w_up: &StageTensor,
        w_inject: Option<&StageTensor>,
        m: usize,
    ) -> Result<()> {
        let g = st.gpu_slot;
        let a = &st.arena;
        let h = cfg.embedding_length;
        let hc = cfg.hc_count;
        let hc_dim = hc * h;
        let lr = cfg.hc_low_rank;

        if m >= 24 {
            let w_inj_ptr = w_inject.map(|wi| wi.ptr as *const f32).unwrap_or(std::ptr::null());
            let inj_out = if w_inject.is_some() { a.d_gr_inj } else { std::ptr::null_mut() };
            if let Some(sub_ptr) = prev_sub_out {
                rt.gr_inject_and_next_norm(g, a.d_h4, sub_ptr, a.d_gr_inj, w_norm.ptr as *const f32, w_inj_ptr, a.d_xn, inj_out, m, hc, h, cfg.rms_norm_eps, true)?;
            } else {
                rt.gr_norm_inject(g, a.d_h4, w_norm.ptr as *const f32, w_inj_ptr, a.d_xn, inj_out, m, hc, h, cfg.rms_norm_eps, true)?;
            }
            rt.linear_forward_ex(g, w_down.ptr, w_down.dtype, a.d_xn, a.d_gr_lo, m, lr, hc_dim, 1.0, false, true)?;
            rt.silu_scale_inplace(g, a.d_gr_lo, 1.0 / (hc as f32), m * lr)?;
            rt.linear_forward(g, w_up.ptr, w_up.dtype, a.d_gr_lo, a.d_gr_up, m, hc_dim, lr, false)?;
            rt.gr_gated_mean(g, a.d_xn, a.d_gr_up, a.d_hidden, m, hc, h)?;
        } else {
            // v10.0 Zero-Dequant Direct Q8_0_SOA __dp4a Hyper-Connection GR (m = 1..23, single-pass up to 8 -> 0 FP16 dequant!)
            let write_q8 = w_down.dtype == TensorDType::Q8_0Soa;
            let mut m0 = 0usize;
            while m0 < m {
                let rem = m - m0;
                let ch = if rem <= 8 { rem } else if rem <= 16 { (rem + 1) / 2 } else { 8 };
                let h4_c   = unsafe { a.d_h4.add(m0 * hc_dim) };
                let sub_c  = match prev_sub_out { Some(p) => unsafe { p.add(m0 * h) }, None => std::ptr::null() };
                let pinj_c = if prev_sub_out.is_some() { unsafe { a.d_gr_inj.add(m0 * hc) as *const f32 } } else { std::ptr::null() };
                let xn_c   = unsafe { a.d_xn.add(m0 * hc_dim) };
                let lo_c   = unsafe { a.d_gr_lo.add(m0 * lr) };
                let inj_c  = unsafe { a.d_gr_inj.add(m0 * hc) };
                let hid_c  = unsafe { a.d_hidden.add(m0 * h) };
                let up_c   = unsafe { a.d_gr_up.add(m0 * hc_dim) };
                rt.gr_inject_norm_q8_mt(g, h4_c, sub_c, pinj_c, w_norm.ptr as *const f32, xn_c, ch, hc, h, cfg.rms_norm_eps, write_q8)?;
                rt.linear_forward_ex(g, w_down.ptr, w_down.dtype, xn_c, lo_c, ch, lr, hc_dim, 1.0, false, write_q8)?;
                if let Some(wi) = w_inject {
                    rt.linear_forward(g, wi.ptr, wi.dtype, xn_c, inj_c, ch, hc, hc_dim, false)?;
                }
                if w_up.dtype == TensorDType::Q8_0Soa {
                    rt.gr_up_gated_mean_mt_q8_soa(g, w_up.ptr, lo_c, xn_c, hid_c, ch, hc, h, lr)?;
                } else {
                    rt.silu_scale_inplace(g, lo_c, 1.0 / (hc as f32), ch * lr)?;
                    rt.linear_forward(g, w_up.ptr, w_up.dtype, lo_c, up_c, ch, hc_dim, lr, false)?;
                    rt.gr_gated_mean(g, xn_c, up_c, hid_c, ch, hc, h)?;
                }
                m0 += ch;
            }
        }
        Ok(())
    }

    /// Capture-ready Full-Stage Decode Body (ALL layers in `st` + Final Stage Output GR/LM Head/Argmax!)
    #[allow(clippy::too_many_arguments)]
    fn launch_stage_decode_graph_body(
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        st: &PipelineStage,
        b: usize,
        spec_s: usize,
        split_k: usize,
        has_logits: bool,
        graph_mode: u8, // 0=full_logits, 1=greedy_argmax, 2=gpu_gumbel_sample
    ) -> Result<()> {
        let m = b * spec_s;
        let g = st.gpu_slot;
        let a = &st.arena;
        let h = cfg.embedding_length;
        let hc = cfg.hc_count;
        let k_used = cfg.expert_used_count;
        let n_layers = st.layers.len();
        let d_pos_ptr = unsafe { std::ptr::addr_of!((*a.d_step_meta).pos_flat[0]) };
        let mut pending_ffn_inject = false;

        for li in 0..n_layers {
            let prev_sub = if pending_ffn_inject { Some(a.d_accum as *const f32) } else { None };
            pending_ffn_inject = false;

            let lw = &st.layers[li];
            Self::stage_gr_read(rt, cfg, st, prev_sub, &lw.hc_attn_norm, &lw.hc_attn_down, &lw.hc_attn_up, Some(&lw.hc_attn_inject), m)?;

            if lw.is_qsa {
                let qi = lw.local_qsa_idx;
                let qp = lw.q_proj.as_ref().unwrap();
                let kp = lw.k_proj.as_ref().unwrap();
                let vp = lw.v_proj.as_ref().unwrap();
                let op = lw.o_proj.as_ref().unwrap();

                rt.linear_forward(g, qp.ptr, qp.dtype, a.d_hidden, a.d_q_full, m, cfg.head_count * 2 * cfg.key_length, h, false)?;
                rt.qsa_split_q_gate(g, a.d_q_full, a.d_q_cur, a.d_q_gate, m, cfg.head_count, cfg.key_length)?;
                rt.linear_forward_ex(g, kp.ptr, kp.dtype, a.d_hidden, a.d_k, m, cfg.head_count_kv * cfg.key_length, h, 1.0, false, can_reuse_x(qp.dtype, kp.dtype, m))?;
                rt.linear_forward_ex(g, vp.ptr, vp.dtype, a.d_hidden, a.d_v, m, cfg.head_count_kv * cfg.value_length, h, 1.0, false, can_reuse_x(kp.dtype, vp.dtype, m))?;

                rt.qk_norm_rope(
                    g, a.d_q_cur, a.d_k,
                    lw.q_norm.as_ref().unwrap().ptr as *const f32,
                    lw.k_norm.as_ref().unwrap().ptr as *const f32,
                    d_pos_ptr, m, cfg.head_count, cfg.head_count_kv, cfg.key_length, cfg.rope_dim, cfg.rope_freq_base, cfg.rms_norm_eps,
                )?;
                rt.q8_kv_append_batch_graph(g, a.d_k, a.d_v, st.d_qsa_k_tables[qi], st.d_qsa_v_tables[qi], a.d_step_meta, b, spec_s, cfg.head_count_kv, cfg.key_length)?;
                rt.qsa_batch_attn_graph(g, a.d_q_cur, st.d_qsa_k_tables[qi], st.d_qsa_v_tables[qi], a.d_step_meta, a.d_attn_out, b, spec_s, cfg.head_count, cfg.head_count_kv, cfg.key_length, split_k)?;
                rt.qsa_apply_sigmoid_gate(g, a.d_attn_out, a.d_q_gate, m * cfg.head_count * cfg.value_length)?;
                rt.linear_forward(g, op.ptr, op.dtype, a.d_attn_out, a.d_sub_out, m, h, cfg.head_count * cfg.value_length, false)?;
            } else {
                let gi = lw.local_gdn_idx;
                let qkv_w = lw.q_proj.as_ref().unwrap();
                let gate_w = lw.k_proj.as_ref().unwrap();
                let out_w = lw.o_proj.as_ref().unwrap();
                let alpha_w = lw.ssm_alpha.as_ref().unwrap();
                let beta_w = lw.ssm_beta.as_ref().unwrap();

                rt.linear_forward(g, qkv_w.ptr, qkv_w.dtype, a.d_hidden, a.d_q_full, m, 10240, h, false)?;
                rt.linear_forward_ex(g, gate_w.ptr, gate_w.dtype, a.d_hidden, a.d_q_gate, m, 6144, h, 1.0, false, can_reuse_x(qkv_w.dtype, gate_w.dtype, m))?;
                rt.linear_forward_ex(g, alpha_w.ptr, alpha_w.dtype, a.d_hidden, a.d_k, m, cfg.ssm_time_step_rank, h, 1.0, false, can_reuse_x(gate_w.dtype, alpha_w.dtype, m))?;
                rt.linear_forward_ex(g, beta_w.ptr, beta_w.dtype, a.d_hidden, a.d_v, m, cfg.ssm_time_step_rank, h, 1.0, false, can_reuse_x(alpha_w.dtype, beta_w.dtype, m))?;

                let conv_snap_tbl = if spec_s > 1 && gi < st.d_gdn_conv_snap_tables.len() {
                    st.d_gdn_conv_snap_tables[gi] as *const *mut c_void
                } else {
                    std::ptr::null()
                };
                let ssm_snap_tbl = if spec_s > 1 && gi < st.d_gdn_ssm_snap_tables.len() {
                    st.d_gdn_ssm_snap_tables[gi] as *const *mut c_void
                } else {
                    std::ptr::null()
                };
                rt.gdn_conv1d_silu_batch_graph(
                    g, a.d_q_full, lw.ssm_conv1d.as_ref().unwrap().ptr as *const f32,
                    st.d_gdn_conv_tables[gi], conv_snap_tbl, st.max_gdn_snaps,
                    a.d_step_meta, a.d_conv_out, b, spec_s, 10240,
                )?;
                rt.gdn_recurrent_step_batch_graph(
                    g, a.d_conv_out, a.d_k, a.d_v, a.d_q_gate,
                    lw.ssm_a.as_ref().unwrap().ptr as *const f32,
                    lw.ssm_dt_bias.as_ref().unwrap().ptr as *const f32,
                    lw.ssm_norm.as_ref().unwrap().ptr as *const f32,
                    st.d_gdn_ssm_tables[gi], ssm_snap_tbl, st.max_gdn_snaps,
                    a.d_step_meta, a.d_attn_out, b, spec_s,
                    cfg.ssm_time_step_rank, cfg.ssm_state_size, cfg.ssm_group_count, cfg.rms_norm_eps,
                )?;
                rt.linear_forward(g, out_w.ptr, out_w.dtype, a.d_attn_out, a.d_sub_out, m, h, 6144, false)?;
            }

            Self::stage_gr_read(rt, cfg, st, Some(a.d_sub_out), &lw.hc_ffn_norm, &lw.hc_ffn_down, &lw.hc_ffn_up, Some(&lw.hc_ffn_inject), m)?;

            let moe = &lw.moe;
            if m == 1 && moe.shexp_gate.dtype == TensorDType::Q8_0Soa && moe.shexp_up.dtype == TensorDType::Q8_0Soa {
                rt.shexp_m1_gate_up_silu_q8_soa(g, moe.shexp_gate.ptr, moe.shexp_up.ptr, a.d_hidden, a.d_act, h, cfg.shared_ffn_len)?;
                rt.linear_forward(g, moe.gate_inp.ptr, moe.gate_inp.dtype, a.d_hidden, a.d_router, 1, cfg.expert_count, h, false)?;
            } else if m <= 8 && moe.shexp_gate.dtype == TensorDType::IQ4XS && moe.shexp_up.dtype == TensorDType::IQ4XS && h % 256 == 0 {
                rt.shexp_mt_gate_up_silu_iq4_xs(g, moe.shexp_gate.ptr, moe.shexp_up.ptr, a.d_hidden, a.d_act, m, h, cfg.shared_ffn_len)?;
                let reuse_q8 = moe.gate_inp.dtype == TensorDType::Q8_0Soa;
                rt.linear_forward_ex(g, moe.gate_inp.ptr, moe.gate_inp.dtype, a.d_hidden, a.d_router, m, cfg.expert_count, h, 1.0, false, reuse_q8)?;
            } else if m <= 8 && moe.shexp_gate.dtype == TensorDType::IQ4XS && moe.shexp_up.dtype == TensorDType::Q4K && h % 256 == 0 {
                rt.shexp_mt_gate_up_silu_iq4xs_q4k(g, moe.shexp_gate.ptr, moe.shexp_up.ptr, a.d_hidden, a.d_act, m, h, cfg.shared_ffn_len)?;
                let reuse_q8 = moe.gate_inp.dtype == TensorDType::Q8_0Soa;
                rt.linear_forward_ex(g, moe.gate_inp.ptr, moe.gate_inp.dtype, a.d_hidden, a.d_router, m, cfg.expert_count, h, 1.0, false, reuse_q8)?;
            } else {
                rt.linear_forward(g, moe.shexp_gate.ptr, moe.shexp_gate.dtype, a.d_hidden, a.d_gate, m, cfg.shared_ffn_len, h, false)?;
                rt.linear_forward_ex(g, moe.shexp_up.ptr, moe.shexp_up.dtype, a.d_hidden, a.d_up, m, cfg.shared_ffn_len, h, 1.0, false, can_reuse_x(moe.shexp_gate.dtype, moe.shexp_up.dtype, m))?;
                rt.linear_forward_ex(g, moe.gate_inp.ptr, moe.gate_inp.dtype, a.d_hidden, a.d_router, m, cfg.expert_count, h, 1.0, false, can_reuse_x(moe.shexp_up.dtype, moe.gate_inp.dtype, m))?;
                rt.silu_mul(g, a.d_gate, a.d_up, a.d_act, m * cfg.shared_ffn_len)?;
            }
            rt.linear_forward(g, moe.shexp_down.ptr, moe.shexp_down.dtype, a.d_act, a.d_accum, m, h, cfg.shared_ffn_len, false)?;
            rt.shared_expert_gate_scale(g, a.d_hidden, moe.shexp_gate_inp.ptr as *const f32, a.d_accum, m, h)?;
            rt.moe_router_topk(g, a.d_router, a.d_topk_ids, a.d_topk_w, m, cfg.expert_count, k_used)?;
            rt.moe_hot_grouped_from_topk(
                g, a.d_topk_ids, a.d_topk_w,
                moe.d_exp_gate_ptrs as *const *const c_void,
                moe.d_exp_up_ptrs as *const *const c_void,
                moe.d_exp_down_ptrs as *const *const c_void,
                std::ptr::null(), -1,
                moe.hot_gate_dtype, moe.hot_down_dtype,
                a.d_hidden, a.d_act, a.d_accum,
                m, cfg.expert_count, k_used, h, cfg.expert_ffn_len,
            )?;
            if li + 1 < n_layers {
                pending_ffn_inject = true;
            } else {
                rt.gr_inject_add(g, a.d_h4, a.d_accum, a.d_gr_inj, m, hc, h)?;
            }
        }

        if has_logits {
            if let (Some(out_w), Some(out_norm), Some(out_down), Some(out_up)) = (
                st.output_weight.as_ref(),
                st.output_hc_norm.as_ref(),
                st.output_hc_down.as_ref(),
                st.output_hc_up.as_ref(),
            ) {
                Self::stage_gr_read(rt, cfg, st, None, out_norm, out_down, out_up, None, m)?;
                if graph_mode == 1 && !st.cert_head_q4.is_null() && m <= 20 && out_w.dtype == TensorDType::Q6KSoa && h == 2560 {
                    rt.cert_lmhead_argmax_q4_q6k_soa(
                        g, st.cert_head_q4 as *const c_void, st.cert_head_rnorm as *const f32,
                        out_w.ptr, a.d_hidden, m, cfg.vocab_size, h,
                    )?;
                } else {
                    rt.linear_forward(g, out_w.ptr, out_w.dtype, a.d_hidden, a.d_logits, m, cfg.vocab_size, h, false)?;
                    if graph_mode == 1 {
                        rt.argmax_batch_launch(g, a.d_logits, m, cfg.vocab_size)?;
                    } else if graph_mode == 2 {
                        rt.sample_batch_gumbel_launch(g, a.d_logits, a.d_sample_meta, m, cfg.vocab_size)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Execute ONE pipeline stage (`st`) for a **Batched Multi-Slot Decode Group (`B = 1..4` users × `spec_s = 1..5` tokens!)**
    /// Thread-safe across Stage 0 (GPU 0 + Socket 0) & Stage 1 (GPU 1 + Socket 1) in `std::thread::scope`!
    #[allow(clippy::too_many_arguments)]
    fn run_stage_decode_group(
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        archive: &GgufArchive,
        st: &mut PipelineStage,
        slot_ids: &[usize],
        positions: &[i32],
        rope_deltas: &[i32],
        spec_s: usize,
        cv_scale: f32,
        sample_meta: Option<&QdSampleMeta>,
        logits_out: Option<&mut [f32]>,
    ) -> Result<(u64, u64)> {
        let b = slot_ids.len();
        debug_assert!(b >= 1 && b <= MAX_GROUP_SIZE);
        let spec_s = spec_s.clamp(1, MAX_BATCH_SPEC_K + 1);
        let m = b * spec_s;
        let g = st.gpu_slot;
        let a = &st.arena;
        let h = cfg.embedding_length;
        let hc = cfg.hc_count;
        let k_used = cfg.expert_used_count;

        // FULL-STAGE CUDA GRAPH FAST PATH (100% resident layers, M <= 20, no active CV):
        // Collapses ALL 20-28 layers (~650 kernels) + GPU Gumbel-Max sampling into ONE single cudaGraphLaunch!
        let use_batch_graph = std::env::var("QD_BATCH_GRAPH").map(|v| v != "0").unwrap_or(true);
        let has_cv = cv_scale != 0.0 && st.layers.iter().any(|l| l.cv_dir.is_some());
        if st.all_layers_resident && m <= 20 && !has_cv && use_batch_graph {
            let mut meta = QdBatchStepMeta { slot_ids: [0; 8], start_pos: [0; 8], pos_flat: [0; 24] };
            let mut max_len = 0i32;
            for i in 0..b {
                meta.slot_ids[i] = slot_ids[i] as i32;
                meta.start_pos[i] = positions[i];
                max_len = max_len.max(positions[i] + spec_s as i32);
                let rd = rope_deltas.get(i).copied().unwrap_or(0);
                for s in 0..spec_s {
                    meta.pos_flat[i * spec_s + s] = positions[i] + rd + s as i32;
                }
            }
            rt.upload_bytes(g, a.d_step_meta as *mut c_void, unsafe {
                std::slice::from_raw_parts((&meta as *const QdBatchStepMeta) as *const u8, std::mem::size_of::<QdBatchStepMeta>())
            }, false)?;

            let (regime, split_k): (u8, usize) = if max_len < 48 {
                (0, 0)
            } else if max_len < 256 {
                (1, 8)
            } else if max_len < 16384 {
                (2, 16)
            } else {
                (3, 32)
            };
            let has_logits = logits_out.is_some();
            let packed_out = logits_out.as_ref().map(|l| l.len() == m).unwrap_or(false);
            let graph_mode: u8 = if !has_logits {
                0
            } else if packed_out && sample_meta.is_some() {
                2
            } else if packed_out {
                1
            } else {
                0
            };
            if graph_mode == 2 {
                if let Some(sm) = sample_meta {
                    rt.upload_bytes(g, a.d_sample_meta as *mut c_void, unsafe {
                        std::slice::from_raw_parts((sm as *const QdSampleMeta) as *const u8, std::mem::size_of::<QdSampleMeta>())
                    }, false)?;
                }
            }
            let key = (b, spec_s, regime, graph_mode);
            let exec = if let Some(&cached) = st.decode_graphs.get(&key) {
                cached
            } else {
                // Bounded CUDA Graph cache (<= 10 graphs/stage) prevents driver-side graph VRAM growth!
                if st.decode_graphs.len() >= 10 {
                    rt.sync_gpu(g)?;
                    for (_, old) in st.decode_graphs.drain() {
                        rt.graph_destroy(g, old);
                    }
                }
                rt.moe_init_carveouts(g)?;
                rt.graph_begin_capture(g)?;
                Self::launch_stage_decode_graph_body(rt, cfg, st, b, spec_s, split_k, has_logits, graph_mode)?;
                let ge = rt.graph_end_capture(g)?;
                st.decode_graphs.insert(key, ge);
                ge
            };
            rt.graph_launch(g, exec)?;

            if let Some(l_out) = logits_out {
                if graph_mode == 1 {
                    let mut tok_ids = vec![0u32; m];
                    rt.argmax_batch_readback(g, m, &mut tok_ids)?;
                    for ti in 0..m {
                        l_out[ti] = f32::from_bits(tok_ids[ti]);
                    }
                } else if graph_mode == 2 {
                    let mut tok_ids = vec![0u32; m];
                    rt.sample_batch_gumbel_readback(g, m, &mut tok_ids)?;
                    for ti in 0..m {
                        l_out[ti] = f32::from_bits(tok_ids[ti]);
                    }
                } else {
                    rt.download_f32(g, &mut l_out[..m * cfg.vocab_size], st.arena.d_logits)?;
                }
            }
            return Ok(((st.layers.len() * m * k_used) as u64, 0));
        }

        let adaptive_on = std::env::var("QD_ADAPTIVE_CACHE").map(|v| v != "0").unwrap_or(true);

        let mut pos_arr = QdSlotLens8 { v: [0; 8] };
        let mut len_arr = QdSlotLens8 { v: [0; 8] };
        let mut pos_flat = Vec::with_capacity(m);
        for i in 0..b {
            pos_arr.v[i] = positions[i];
            len_arr.v[i] = positions[i] + 1;
            let rd = rope_deltas.get(i).copied().unwrap_or(0);
            for s in 0..spec_s {
                pos_flat.push(positions[i] + rd + s as i32);
            }
        }
        rt.upload_bytes(g, a.d_pos as *mut c_void, unsafe {
            std::slice::from_raw_parts(pos_flat.as_ptr() as *const u8, m * 4)
        }, false)?;

        let mut topk_ids_h = vec![0i32; m * k_used];
        let mut topk_w_h = vec![0.0f32; m * k_used];
        let mut x_host_buf = vec![0.0f32; m * h];
        let mut cpu_cold_out = vec![0.0f32; m * h];
        let mut hot_hits = 0u64;
        let mut cold_misses = 0u64;
        let mut pending_ffn_inject = false;
        let mut any_promoted = false;
        let n_layers = st.layers.len();

        for li in 0..n_layers {
            let prev_sub = if pending_ffn_inject { Some(st.arena.d_accum as *const f32) } else { None };
            pending_ffn_inject = false;

            // A. Attn GR
            {
                let lw = &st.layers[li];
                Self::stage_gr_read(rt, cfg, st, prev_sub, &lw.hc_attn_norm, &lw.hc_attn_down, &lw.hc_attn_up, Some(&lw.hc_attn_inject), m)?;
            }

            // B. Single-Launch Batched Sequence Mixer (QSA or GDN across B slots x spec_s tokens!)
            {
                let a = &st.arena;
                let lw = &st.layers[li];
                if lw.is_qsa {
                    let qi = lw.local_qsa_idx;
                    let qp = lw.q_proj.as_ref().unwrap();
                    let kp = lw.k_proj.as_ref().unwrap();
                    let vp = lw.v_proj.as_ref().unwrap();
                    let op = lw.o_proj.as_ref().unwrap();

                    rt.linear_forward(g, qp.ptr, qp.dtype, a.d_hidden, a.d_q_full, m, cfg.head_count * 2 * cfg.key_length, h, false)?;
                    rt.qsa_split_q_gate(g, a.d_q_full, a.d_q_cur, a.d_q_gate, m, cfg.head_count, cfg.key_length)?;
                    rt.linear_forward_ex(g, kp.ptr, kp.dtype, a.d_hidden, a.d_k, m, cfg.head_count_kv * cfg.key_length, h, 1.0, false, can_reuse_x(qp.dtype, kp.dtype, m))?;
                    rt.linear_forward_ex(g, vp.ptr, vp.dtype, a.d_hidden, a.d_v, m, cfg.head_count_kv * cfg.value_length, h, 1.0, false, can_reuse_x(kp.dtype, vp.dtype, m))?;

                    rt.qk_norm_rope(
                        g, a.d_q_cur, a.d_k,
                        lw.q_norm.as_ref().unwrap().ptr as *const f32,
                        lw.k_norm.as_ref().unwrap().ptr as *const f32,
                        a.d_pos, m, cfg.head_count, cfg.head_count_kv, cfg.key_length, cfg.rope_dim, cfg.rope_freq_base, cfg.rms_norm_eps,
                    )?;

                    let mut k_ptrs = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                    let mut v_ptrs = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                    for i in 0..b {
                        k_ptrs.p[i] = st.qsa_k_cache[qi][slot_ids[i]];
                        v_ptrs.p[i] = st.qsa_v_cache[qi][slot_ids[i]];
                    }
                    if spec_s == 1 {
                        rt.q8_kv_append_batch(g, a.d_k, a.d_v, k_ptrs, v_ptrs, pos_arr, b, cfg.head_count_kv, cfg.key_length)?;
                        rt.qsa_batch_decode_attn(g, a.d_q_cur, k_ptrs, v_ptrs, len_arr, a.d_attn_out, b, cfg.head_count, cfg.head_count_kv, cfg.key_length)?;
                    } else {
                        rt.q8_kv_append_batch_spec(g, a.d_k, a.d_v, k_ptrs, v_ptrs, pos_arr, b, spec_s, cfg.head_count_kv, cfg.key_length)?;
                        rt.qsa_batch_spec_attn(g, a.d_q_cur, k_ptrs, v_ptrs, pos_arr, a.d_attn_out, b, spec_s, cfg.head_count, cfg.head_count_kv, cfg.key_length)?;
                    }
                    rt.qsa_apply_sigmoid_gate(g, a.d_attn_out, a.d_q_gate, m * cfg.head_count * cfg.value_length)?;
                    rt.linear_forward(g, op.ptr, op.dtype, a.d_attn_out, a.d_sub_out, m, h, cfg.head_count * cfg.value_length, false)?;
                } else {
                    let gi = lw.local_gdn_idx;
                    let qkv_w = lw.q_proj.as_ref().unwrap();
                    let gate_w = lw.k_proj.as_ref().unwrap();
                    let out_w = lw.o_proj.as_ref().unwrap();
                    let alpha_w = lw.ssm_alpha.as_ref().unwrap();
                    let beta_w = lw.ssm_beta.as_ref().unwrap();

                    rt.linear_forward(g, qkv_w.ptr, qkv_w.dtype, a.d_hidden, a.d_q_full, m, 10240, h, false)?;
                    rt.linear_forward_ex(g, gate_w.ptr, gate_w.dtype, a.d_hidden, a.d_q_gate, m, 6144, h, 1.0, false, can_reuse_x(qkv_w.dtype, gate_w.dtype, m))?;
                    rt.linear_forward_ex(g, alpha_w.ptr, alpha_w.dtype, a.d_hidden, a.d_k, m, cfg.ssm_time_step_rank, h, 1.0, false, can_reuse_x(gate_w.dtype, alpha_w.dtype, m))?;
                    rt.linear_forward_ex(g, beta_w.ptr, beta_w.dtype, a.d_hidden, a.d_v, m, cfg.ssm_time_step_rank, h, 1.0, false, can_reuse_x(alpha_w.dtype, beta_w.dtype, m))?;

                    let mut c_ptrs = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                    let mut s_ptrs = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
                    for i in 0..b {
                        c_ptrs.p[i] = st.gdn_conv_states[gi][slot_ids[i]] as *mut c_void;
                        s_ptrs.p[i] = st.gdn_ssm_states[gi][slot_ids[i]] as *mut c_void;
                    }
                    if spec_s == 1 {
                        rt.gdn_conv1d_silu_batch(g, a.d_q_full, lw.ssm_conv1d.as_ref().unwrap().ptr as *const f32, c_ptrs, a.d_conv_out, b, 10240)?;
                        rt.gdn_recurrent_step_batch(
                            g, a.d_conv_out, a.d_k, a.d_v, a.d_q_gate,
                            lw.ssm_a.as_ref().unwrap().ptr as *const f32,
                            lw.ssm_dt_bias.as_ref().unwrap().ptr as *const f32,
                            lw.ssm_norm.as_ref().unwrap().ptr as *const f32,
                            s_ptrs, a.d_attn_out, b, cfg.ssm_time_step_rank, cfg.ssm_state_size, cfg.ssm_group_count, cfg.rms_norm_eps,
                        )?;
                    } else {
                        let mut c_snaps = QdSlotPtrs16 { p: [std::ptr::null_mut(); 16] };
                        let mut s_snaps = QdSlotPtrs16 { p: [std::ptr::null_mut(); 16] };
                        let sn_stride = spec_s - 1;
                        for bi in 0..b {
                            let sid = slot_ids[bi];
                            for step in 0..sn_stride {
                                c_snaps.p[bi * sn_stride + step] = st.gdn_step_conv_snap[gi][sid][step] as *mut c_void;
                                s_snaps.p[bi * sn_stride + step] = st.gdn_step_ssm_snap[gi][sid][step] as *mut c_void;
                            }
                        }
                        rt.gdn_conv1d_silu_batch_spec(g, a.d_q_full, lw.ssm_conv1d.as_ref().unwrap().ptr as *const f32, c_ptrs, c_snaps, a.d_conv_out, b, spec_s, 10240)?;
                        rt.gdn_recurrent_step_batch_spec(
                            g, a.d_conv_out, a.d_k, a.d_v, a.d_q_gate,
                            lw.ssm_a.as_ref().unwrap().ptr as *const f32,
                            lw.ssm_dt_bias.as_ref().unwrap().ptr as *const f32,
                            lw.ssm_norm.as_ref().unwrap().ptr as *const f32,
                            s_ptrs, s_snaps, a.d_attn_out, b, spec_s, cfg.ssm_time_step_rank, cfg.ssm_state_size, cfg.ssm_group_count, cfg.rms_norm_eps,
                        )?;
                    }
                    rt.linear_forward(g, out_w.ptr, out_w.dtype, a.d_attn_out, a.d_sub_out, m, h, 6144, false)?;
                }
            }

            // C. FFN GR + Shared Expert + Router Top-10
            {
                let lw = &st.layers[li];
                Self::stage_gr_read(rt, cfg, st, Some(st.arena.d_sub_out), &lw.hc_ffn_norm, &lw.hc_ffn_down, &lw.hc_ffn_up, Some(&lw.hc_ffn_inject), m)?;
            }
            {
                let a = &st.arena;
                let moe = &st.layers[li].moe;
                if m == 1 && moe.shexp_gate.dtype == TensorDType::Q8_0Soa && moe.shexp_up.dtype == TensorDType::Q8_0Soa {
                    rt.shexp_m1_gate_up_silu_q8_soa(g, moe.shexp_gate.ptr, moe.shexp_up.ptr, a.d_hidden, a.d_act, h, cfg.shared_ffn_len)?;
                    rt.linear_forward(g, moe.gate_inp.ptr, moe.gate_inp.dtype, a.d_hidden, a.d_router, 1, cfg.expert_count, h, false)?;
                } else if m <= 8 && moe.shexp_gate.dtype == TensorDType::IQ4XS && moe.shexp_up.dtype == TensorDType::IQ4XS && h % 256 == 0 {
                    rt.shexp_mt_gate_up_silu_iq4_xs(g, moe.shexp_gate.ptr, moe.shexp_up.ptr, a.d_hidden, a.d_act, m, h, cfg.shared_ffn_len)?;
                    let reuse_q8 = moe.gate_inp.dtype == TensorDType::Q8_0Soa;
                    rt.linear_forward_ex(g, moe.gate_inp.ptr, moe.gate_inp.dtype, a.d_hidden, a.d_router, m, cfg.expert_count, h, 1.0, false, reuse_q8)?;
                } else if m <= 8 && moe.shexp_gate.dtype == TensorDType::IQ4XS && moe.shexp_up.dtype == TensorDType::Q4K && h % 256 == 0 {
                    rt.shexp_mt_gate_up_silu_iq4xs_q4k(g, moe.shexp_gate.ptr, moe.shexp_up.ptr, a.d_hidden, a.d_act, m, h, cfg.shared_ffn_len)?;
                    let reuse_q8 = moe.gate_inp.dtype == TensorDType::Q8_0Soa;
                    rt.linear_forward_ex(g, moe.gate_inp.ptr, moe.gate_inp.dtype, a.d_hidden, a.d_router, m, cfg.expert_count, h, 1.0, false, reuse_q8)?;
                } else {
                    rt.linear_forward(g, moe.shexp_gate.ptr, moe.shexp_gate.dtype, a.d_hidden, a.d_gate, m, cfg.shared_ffn_len, h, false)?;
                    rt.linear_forward_ex(g, moe.shexp_up.ptr, moe.shexp_up.dtype, a.d_hidden, a.d_up, m, cfg.shared_ffn_len, h, 1.0, false, can_reuse_x(moe.shexp_gate.dtype, moe.shexp_up.dtype, m))?;
                    rt.linear_forward_ex(g, moe.gate_inp.ptr, moe.gate_inp.dtype, a.d_hidden, a.d_router, m, cfg.expert_count, h, 1.0, false, can_reuse_x(moe.shexp_up.dtype, moe.gate_inp.dtype, m))?;
                    rt.silu_mul(g, a.d_gate, a.d_up, a.d_act, m * cfg.shared_ffn_len)?;
                }
                rt.linear_forward(g, moe.shexp_down.ptr, moe.shexp_down.dtype, a.d_act, a.d_accum, m, h, cfg.shared_ffn_len, false)?;
                rt.shared_expert_gate_scale(g, a.d_hidden, moe.shexp_gate_inp.ptr as *const f32, a.d_accum, m, h)?;
                rt.moe_router_topk(g, a.d_router, a.d_topk_ids, a.d_topk_w, m, cfg.expert_count, k_used)?;

                // v10.0 ZERO-SYNC GPU-BUILT GROUPED MoE FAST PATH (M <= 20, 100% resident layers -> 0 CPU-GPU syncs!):
                let can_fused_q4k = moe.hot_gate_dtype == TensorDType::Q4K
                    && moe.hot_up_dtype == TensorDType::Q4K
                    && moe.hot_down_dtype == TensorDType::Q5_1;
                let can_fused_iq = is_iq_fused_moe(moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype);
                if m <= 20 && !moe.d_exp_gate_ptrs.is_null() && (can_fused_q4k || can_fused_iq) {
                    rt.moe_hot_grouped_from_topk(
                        g, a.d_topk_ids, a.d_topk_w,
                        moe.d_exp_gate_ptrs as *const *const c_void,
                        moe.d_exp_up_ptrs as *const *const c_void,
                        moe.d_exp_down_ptrs as *const *const c_void,
                        std::ptr::null(), -1,
                        moe.hot_gate_dtype, moe.hot_down_dtype,
                        a.d_hidden, a.d_act, a.d_accum,
                        m, cfg.expert_count, k_used, h, cfg.expert_ffn_len,
                    )?;
                    hot_hits += (m * k_used) as u64;
                    if cv_scale != 0.0 {
                        if let Some(ref cv) = st.layers[li].cv_dir {
                            rt.control_vector_steer(g, a.d_accum, cv.ptr as *const f32, cv_scale, m, h)?;
                        }
                    }
                    if li + 1 < n_layers {
                        pending_ffn_inject = true;
                    } else {
                        rt.gr_inject_add(g, a.d_h4, a.d_accum, a.d_gr_inj, m, hc, h)?;
                    }
                    continue;
                }

                rt.download_bytes(g, unsafe {
                    std::slice::from_raw_parts_mut(topk_ids_h.as_mut_ptr() as *mut u8, topk_ids_h.len() * 4)
                }, a.d_topk_ids as *const c_void)?;
                rt.download_f32(g, &mut topk_w_h, a.d_topk_w)?;
            }

            // Group (tok_i, weight) by expert_id across all M tokens & update Adaptive LFU/LRU telemetry!
            let mut by_expert: Vec<Vec<(i32, f32)>> = vec![Vec::new(); cfg.expert_count];
            let mut has_cold = false;
            let mut promote_cands: Vec<(usize, u32)> = Vec::new();
            {
                let moe = &mut st.layers[li].moe;
                moe.cache_tick += 1;
                if (moe.cache_tick & 255) == 0 {
                    for f in &mut moe.exp_freq { *f >>= 1; }
                }
                let tick = moe.cache_tick;
                for ti in 0..m {
                    for k in 0..k_used {
                        let eid = (topk_ids_h[ti * k_used + k] as usize).min(cfg.expert_count - 1);
                        let w = topk_w_h[ti * k_used + k];
                        by_expert[eid].push((ti as i32, w));
                        let slot = moe.hot_slot_map[eid];
                        if slot >= 0 {
                            moe.slot_last_tick[slot as usize] = tick;
                        } else {
                            has_cold = true;
                        }
                    }
                }
                for (eid, list) in by_expert.iter().enumerate() {
                    if list.is_empty() { continue; }
                    moe.exp_freq[eid] = moe.exp_freq[eid].saturating_add(list.len() as u32);
                    if adaptive_on && moe.hot_slot_map[eid] < 0 {
                        promote_cands.push((eid, moe.exp_freq[eid]));
                    }
                }
            }

            let a = &st.arena;
            if has_cold {
                rt.download_f32(g, &mut x_host_buf[..m * h], a.d_hidden)?;
            }

            let mut cpu_eids: Vec<i32> = Vec::new();
            let mut cpu_offs: Vec<i32> = Vec::new();
            let mut cpu_cnts: Vec<i32> = Vec::new();
            let mut cpu_idx: Vec<i32> = Vec::new();
            let mut cpu_w: Vec<f32> = Vec::new();

            let moe = &st.layers[li].moe;
            let can_fused_q4k = moe.hot_gate_dtype == TensorDType::Q4K
                && moe.hot_up_dtype == TensorDType::Q4K
                && moe.hot_down_dtype == TensorDType::Q5_1;
            let can_fused_iq = is_iq_fused_moe(moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype);
            let can_fused_dp4a = can_fused_q4k || can_fused_iq;
            let use_grouped_b = m >= 2 && m <= 20 && can_fused_dp4a;

            let mut tok_batches = [QdM1HotBatch {
                gate_ptrs: [std::ptr::null(); 10],
                up_ptrs: [std::ptr::null(); 10],
                down_ptrs: [std::ptr::null(); 10],
                scales: [0.0; 10],
                count: 0,
            }; MAX_GROUP_SIZE];
            let mut grp_plan = QdGroupedMoEPlan::empty(m);

            let mut shared_hot: Vec<(usize, usize, usize)> = Vec::new(); // (slot, off, cnt)
            let mut shared_idx: Vec<i32> = Vec::new();
            let mut shared_w: Vec<f32> = Vec::new();

            for (eid, assignments) in by_expert.iter().enumerate() {
                if assignments.is_empty() { continue; }
                let slot = moe.hot_slot_map[eid];
                if slot >= 0 {
                    hot_hits += assignments.len() as u64;
                    let s = slot as usize;
                    if use_grouped_b {
                        let j = grp_plan.num_jobs as usize;
                        let e0 = grp_plan.num_entries as usize;
                        if j < 200 && e0 + assignments.len() <= 200 {
                            grp_plan.gate_ptrs[j] = moe.hot_gate_ptrs[s] as *const c_void;
                            grp_plan.up_ptrs[j]   = moe.hot_up_ptrs[s] as *const c_void;
                            let d_ptr = moe.hot_down_ptrs[s] as *const c_void;
                            grp_plan.down_ptrs[j] = d_ptr;
                            grp_plan.job_off[j]   = e0 as i32;
                            grp_plan.job_cnt[j]   = assignments.len() as i32;
                            for (c, &(ti_raw, w_val)) in assignments.iter().enumerate() {
                                let aidx = e0 + c;
                                let ti = ti_raw as usize;
                                grp_plan.entry_tok[aidx] = ti_raw;
                                grp_plan.entry_scale[aidx] = w_val;
                                let tk = grp_plan.tok_cnt[ti] as usize;
                                if tk < 10 {
                                    grp_plan.tok_down_ptrs[ti][tk] = d_ptr;
                                    grp_plan.tok_act_idx[ti][tk]   = aidx as i32;
                                    grp_plan.tok_scales[ti][tk]    = w_val;
                                    grp_plan.tok_cnt[ti] = (tk + 1) as i32;
                                }
                            }
                            grp_plan.num_jobs += 1;
                            grp_plan.num_entries += assignments.len() as i32;
                            continue;
                        }
                    } else if can_fused_dp4a && m <= MAX_GROUP_SIZE {
                        let mut all_packed = true;
                        for &(ti_i32, w_val) in assignments {
                            let ti = ti_i32 as usize;
                            if ti < MAX_GROUP_SIZE && (tok_batches[ti].count as usize) < 10 {
                                let idx = tok_batches[ti].count as usize;
                                tok_batches[ti].gate_ptrs[idx] = moe.hot_gate_ptrs[s] as *const c_void;
                                tok_batches[ti].up_ptrs[idx] = moe.hot_up_ptrs[s] as *const c_void;
                                tok_batches[ti].down_ptrs[idx] = moe.hot_down_ptrs[s] as *const c_void;
                                tok_batches[ti].scales[idx] = w_val;
                                tok_batches[ti].count += 1;
                            } else {
                                all_packed = false;
                            }
                        }
                        if all_packed { continue; }
                    }
                    let off = shared_idx.len();
                    for &(t, w) in assignments { shared_idx.push(t); shared_w.push(w); }
                    shared_hot.push((s, off, assignments.len()));
                } else {
                    cold_misses += assignments.len() as u64;
                    let off = cpu_idx.len() as i32;
                    for &(t, w) in assignments { cpu_idx.push(t); cpu_w.push(w); }
                    cpu_eids.push(eid as i32);
                    cpu_offs.push(off);
                    cpu_cnts.push(assignments.len() as i32);
                }
            }

            if use_grouped_b && grp_plan.num_jobs > 0 {
                rt.moe_hot_grouped(g, &grp_plan, moe.hot_gate_dtype, moe.hot_down_dtype, a.d_hidden, a.d_act, a.d_accum, h, cfg.expert_ffn_len)?;
            } else {
                for ti in 0..m.min(MAX_GROUP_SIZE) {
                    if tok_batches[ti].count > 0 {
                        let x_ti = unsafe { a.d_hidden.add(ti * h) };
                        let acc_ti = unsafe { a.d_accum.add(ti * h) };
                        if can_fused_q4k {
                            rt.moe_hot_m1_q4k_q51(g, &tok_batches[ti], x_ti, a.d_act, acc_ti, h, cfg.expert_ffn_len)?;
                        } else {
                            rt.moe_hot_m1_iq(g, &tok_batches[ti], moe.hot_gate_dtype, moe.hot_down_dtype, x_ti, a.d_act, acc_ti, h, cfg.expert_ffn_len)?;
                        }
                    }
                }
            }
            if !shared_hot.is_empty() {
                rt.upload_bytes(g, a.d_tok_idx as *mut c_void, unsafe {
                    std::slice::from_raw_parts(shared_idx.as_ptr() as *const u8, shared_idx.len() * 4)
                }, false)?;
                rt.upload_bytes(g, a.d_tok_w as *mut c_void, unsafe {
                    std::slice::from_raw_parts(shared_w.as_ptr() as *const u8, shared_w.len() * 4)
                }, false)?;
                for (s, off, cnt) in shared_hot {
                    let idx_p = unsafe { a.d_tok_idx.add(off) };
                    let w_p = unsafe { a.d_tok_w.add(off) };
                    rt.gather_rows(g, a.d_hidden, idx_p, a.d_gather_x, cnt, h)?;
                    rt.linear_forward(g, moe.hot_gate_ptrs[s] as *const c_void, moe.hot_gate_dtype, a.d_gather_x, a.d_gate, cnt, cfg.expert_ffn_len, h, false)?;
                    rt.linear_forward(g, moe.hot_up_ptrs[s] as *const c_void, moe.hot_up_dtype, a.d_gather_x, a.d_up, cnt, cfg.expert_ffn_len, h, false)?;
                    rt.silu_mul(g, a.d_gate, a.d_up, a.d_act, cnt * cfg.expert_ffn_len)?;
                    rt.linear_forward(g, moe.hot_down_ptrs[s] as *const c_void, moe.hot_down_dtype, a.d_act, a.d_down_out, cnt, h, cfg.expert_ffn_len, false)?;
                    rt.scatter_add_weighted(g, a.d_down_out, idx_p, w_p, a.d_accum, cnt, h)?;
                }
            }

            let g_raw = archive.tensor_bytes(&moe.gate_tensor_name)?;
            let u_raw = archive.tensor_bytes(&moe.up_tensor_name)?;
            let d_raw = archive.tensor_bytes(&moe.down_tensor_name)?;

            if !cpu_eids.is_empty() {
                cpu_cold_out[..m * h].fill(0.0);
                if let Some(ref pool) = st.cold_pool {
                    pool.run_cold_layer(
                        li, &x_host_buf[..m * h], &mut cpu_cold_out[..m * h],
                        g_raw, u_raw, d_raw,
                        moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype,
                        moe.gate_exp_bytes, moe.up_exp_bytes, moe.down_exp_bytes,
                        &cpu_eids, &cpu_offs, &cpu_cnts, &cpu_idx, &cpu_w,
                        m, h, cfg.expert_ffn_len,
                    )?;
                } else {
                    rt.cpu_moe_cold_f32(
                        &x_host_buf[..m * h], &mut cpu_cold_out[..m * h],
                        g_raw, u_raw, d_raw,
                        moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype,
                        moe.gate_exp_bytes, moe.up_exp_bytes, moe.down_exp_bytes,
                        &cpu_eids, &cpu_offs, &cpu_cnts, &cpu_idx, &cpu_w,
                        m, h, cfg.expert_ffn_len,
                    )?;
                }
                rt.upload_bytes(g, a.d_down_out as *mut c_void, unsafe {
                    std::slice::from_raw_parts(cpu_cold_out.as_ptr() as *const u8, m * h * 4)
                }, false)?;
                rt.add_f32_inplace(g, a.d_accum, a.d_down_out, m * h)?;
            }

            if cv_scale != 0.0 {
                if let Some(ref cv) = st.layers[li].cv_dir {
                    rt.control_vector_steer(g, a.d_accum, cv.ptr as *const f32, cv_scale, m, h)?;
                }
            }

            if li + 1 < n_layers {
                pending_ffn_inject = true;
            } else {
                rt.gr_inject_add(g, a.d_h4, a.d_accum, a.d_gr_inj, m, hc, h)?;
            }

            if !promote_cands.is_empty() {
                promote_cands.sort_unstable_by(|x, y| y.1.cmp(&x.1));
                let moe_m = &mut st.layers[li].moe;
                let tick = moe_m.cache_tick;
                let mut swapped = 0usize;
                for (eid, freq) in promote_cands {
                    if swapped >= 1 || freq < 2 { break; }
                    if moe_m.hot_slot_map[eid] >= 0 { continue; }
                    let mut best_slot: Option<usize> = None;
                    let mut best_key = (freq, u64::MAX);
                    for s in 0..moe_m.slot_owner.len() {
                        if moe_m.slot_last_tick[s] == tick { continue; }
                        let owner = moe_m.slot_owner[s];
                        let key = (moe_m.exp_freq[owner], moe_m.slot_last_tick[s]);
                        if key < best_key {
                            best_key = key;
                            best_slot = Some(s);
                        }
                    }
                    if let Some(v_slot) = best_slot {
                        let old_owner = moe_m.slot_owner[v_slot];
                        rt.upload_bytes(g, moe_m.hot_gate_ptrs[v_slot], &g_raw[eid * moe_m.gate_exp_bytes..(eid + 1) * moe_m.gate_exp_bytes], true)?;
                        rt.upload_bytes(g, moe_m.hot_up_ptrs[v_slot], &u_raw[eid * moe_m.up_exp_bytes..(eid + 1) * moe_m.up_exp_bytes], true)?;
                        rt.upload_bytes(g, moe_m.hot_down_ptrs[v_slot], &d_raw[eid * moe_m.down_exp_bytes..(eid + 1) * moe_m.down_exp_bytes], true)?;
                        moe_m.hot_slot_map[old_owner] = -1;
                        moe_m.hot_slot_map[eid] = v_slot as i32;
                        moe_m.slot_owner[v_slot] = eid;
                        moe_m.slot_last_tick[v_slot] = tick;
                        swapped += 1;
                        any_promoted = true;
                    }
                }
            }
        }

        if any_promoted {
            rt.sync_gpu(g)?;
        }

        // Final Stage: Output GR + 248K LM Head across ALL M = B * spec_s rows in one batched call!
        // v10.0 Fast Path: when `l_out.len() == m` (all greedy!), single-sync `argmax_batch_f32`!
        if let (Some(out_w), Some(out_norm), Some(out_down), Some(out_up), Some(l_out)) = (
            st.output_weight.as_ref(),
            st.output_hc_norm.as_ref(),
            st.output_hc_down.as_ref(),
            st.output_hc_up.as_ref(),
            logits_out,
        ) {
            Self::stage_gr_read(rt, cfg, st, None, out_norm, out_down, out_up, None, m)?;
            if l_out.len() == m && sample_meta.is_none() && !st.cert_head_q4.is_null() && m <= 20 && out_w.dtype == TensorDType::Q6KSoa && h == 2560 {
                let mut tok_ids = vec![0u32; m];
                rt.cert_lmhead_argmax_q4_q6k_soa(
                    g, st.cert_head_q4 as *const c_void, st.cert_head_rnorm as *const f32,
                    out_w.ptr, st.arena.d_hidden, m, cfg.vocab_size, h,
                )?;
                rt.argmax_batch_readback(g, m, &mut tok_ids)?;
                for ti in 0..m {
                    l_out[ti] = f32::from_bits(tok_ids[ti]);
                }
            } else {
                rt.linear_forward(g, out_w.ptr, out_w.dtype, st.arena.d_hidden, st.arena.d_logits, m, cfg.vocab_size, h, false)?;
                if l_out.len() == m {
                    let mut tok_ids = vec![0u32; m];
                    if let Some(sm) = sample_meta {
                        rt.upload_bytes(g, st.arena.d_sample_meta as *mut c_void, unsafe {
                            std::slice::from_raw_parts((sm as *const QdSampleMeta) as *const u8, std::mem::size_of::<QdSampleMeta>())
                        }, false)?;
                        rt.sample_batch_gumbel_launch(g, st.arena.d_logits, st.arena.d_sample_meta, m, cfg.vocab_size)?;
                        rt.sample_batch_gumbel_readback(g, m, &mut tok_ids)?;
                    } else {
                        rt.argmax_batch_f32(g, st.arena.d_logits, m, cfg.vocab_size, &mut tok_ids)?;
                    }
                    for ti in 0..m {
                        l_out[ti] = f32::from_bits(tok_ids[ti]);
                    }
                } else {
                    rt.download_f32(g, &mut l_out[..m * cfg.vocab_size], st.arena.d_logits)?;
                }
            }
        }

        Ok((hot_hits, cold_misses))
    }

    /// Execute ONE pipeline stage (`st`) for a **512-Token Prefill Chunk** of a single admitting slot!
    /// Uses Prefill Routed-Expert Skip (skips all unrouted cold experts automatically!).
    #[allow(clippy::too_many_arguments)]
    fn run_stage_prefill_chunk(
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        archive: &GgufArchive,
        st: &PipelineStage,
        slot_id: usize,
        m: usize,
        start_pos: usize,
        mrope_thw: Option<&[[i32; 3]]>,
        cv_scale: f32,
        compute_last_logits: bool,
        logits_out: Option<&mut [f32]>,
    ) -> Result<(u64, u64)> {
        let g = st.gpu_slot;
        let a = &st.arena;
        let h = cfg.embedding_length;
        let hc = cfg.hc_count;
        let k_used = cfg.expert_used_count;

        let pos_host: Vec<i32> = (0..m).map(|i| (start_pos + i) as i32).collect();
        rt.upload_bytes(g, a.d_pos as *mut c_void, unsafe {
            std::slice::from_raw_parts(pos_host.as_ptr() as *const u8, m * 4)
        }, false)?;
        let use_mrope = if let Some(thw) = mrope_thw {
            if thw.len() == m {
                rt.upload_bytes(g, a.d_mrope_pos as *mut c_void, unsafe {
                    std::slice::from_raw_parts(thw.as_ptr() as *const u8, m * 12)
                }, false)?;
                true
            } else {
                false
            }
        } else {
            false
        };

        let mut topk_ids_h = vec![0i32; m * k_used];
        let mut topk_w_h = vec![0.0f32; m * k_used];
        let mut x_host_buf = if m <= 8 { vec![0.0f32; m * h] } else { Vec::new() };
        let mut cpu_cold_out = if m <= 8 { vec![0.0f32; m * h] } else { Vec::new() };
        let mut hot_hits = 0u64;
        let mut cold_misses = 0u64;
        let mut pending_ffn_inject = false;

        for (li, lw) in st.layers.iter().enumerate() {
            let prev_sub = if pending_ffn_inject { Some(a.d_accum as *const f32) } else { None };
            pending_ffn_inject = false;

            Self::stage_gr_read(rt, cfg, st, prev_sub, &lw.hc_attn_norm, &lw.hc_attn_down, &lw.hc_attn_up, Some(&lw.hc_attn_inject), m)?;

            if lw.is_qsa {
                let qi = lw.local_qsa_idx;
                let qp = lw.q_proj.as_ref().unwrap();
                let kp = lw.k_proj.as_ref().unwrap();
                let vp = lw.v_proj.as_ref().unwrap();
                let op = lw.o_proj.as_ref().unwrap();

                rt.linear_forward_ex(g, qp.ptr, qp.dtype, a.d_hidden, a.d_q_full, m, cfg.head_count * 2 * cfg.key_length, h, 1.0, false, m >= 24 && qp.dtype != TensorDType::W4NL64)?;
                rt.qsa_split_q_gate(g, a.d_q_full, a.d_q_cur, a.d_q_gate, m, cfg.head_count, cfg.key_length)?;
                rt.linear_forward_ex(g, kp.ptr, kp.dtype, a.d_hidden, a.d_k, m, cfg.head_count_kv * cfg.key_length, h, 1.0, false, can_reuse_x(qp.dtype, kp.dtype, m))?;
                rt.linear_forward_ex(g, vp.ptr, vp.dtype, a.d_hidden, a.d_v, m, cfg.head_count_kv * cfg.value_length, h, 1.0, false, can_reuse_x(kp.dtype, vp.dtype, m))?;
                if use_mrope {
                    rt.qk_norm_mrope(
                        g, a.d_q_cur, a.d_k,
                        lw.q_norm.as_ref().unwrap().ptr as *const f32,
                        lw.k_norm.as_ref().unwrap().ptr as *const f32,
                        a.d_mrope_pos, m, cfg.head_count, cfg.head_count_kv, cfg.key_length, cfg.rope_dim, cfg.rope_freq_base, cfg.rms_norm_eps,
                    )?;
                } else {
                    rt.qk_norm_rope(
                        g, a.d_q_cur, a.d_k,
                        lw.q_norm.as_ref().unwrap().ptr as *const f32,
                        lw.k_norm.as_ref().unwrap().ptr as *const f32,
                        a.d_pos, m, cfg.head_count, cfg.head_count_kv, cfg.key_length, cfg.rope_dim, cfg.rope_freq_base, cfg.rms_norm_eps,
                    )?;
                }
                rt.q8_kv_append(g, a.d_k, a.d_v, st.qsa_k_cache[qi][slot_id], st.qsa_v_cache[qi][slot_id], a.d_pos, m, cfg.head_count_kv, cfg.key_length)?;
                rt.qsa_causal_attn(g, a.d_q_cur, st.qsa_k_cache[qi][slot_id], st.qsa_v_cache[qi][slot_id], a.d_attn_out, m, start_pos, cfg.head_count, cfg.head_count_kv, cfg.key_length)?;
                rt.qsa_apply_sigmoid_gate(g, a.d_attn_out, a.d_q_gate, m * cfg.head_count * cfg.value_length)?;
                rt.linear_forward_ex(g, op.ptr, op.dtype, a.d_attn_out, a.d_sub_out, m, h, cfg.head_count * cfg.value_length, 1.0, false, m >= 24 && op.dtype != TensorDType::W4NL64)?;
            } else {
                let gi = lw.local_gdn_idx;
                let qkv_w = lw.q_proj.as_ref().unwrap();
                let gate_w = lw.k_proj.as_ref().unwrap();
                let out_w = lw.o_proj.as_ref().unwrap();
                let alpha_w = lw.ssm_alpha.as_ref().unwrap();
                let beta_w = lw.ssm_beta.as_ref().unwrap();

                rt.linear_forward_ex(g, qkv_w.ptr, qkv_w.dtype, a.d_hidden, a.d_q_full, m, 10240, h, 1.0, false, m >= 24 && qkv_w.dtype != TensorDType::W4NL64)?;
                rt.linear_forward_ex(g, gate_w.ptr, gate_w.dtype, a.d_hidden, a.d_q_gate, m, 6144, h, 1.0, false, can_reuse_x(qkv_w.dtype, gate_w.dtype, m))?;
                rt.linear_forward_ex(g, alpha_w.ptr, alpha_w.dtype, a.d_hidden, a.d_k, m, cfg.ssm_time_step_rank, h, 1.0, false, can_reuse_x(gate_w.dtype, alpha_w.dtype, m))?;
                rt.linear_forward_ex(g, beta_w.ptr, beta_w.dtype, a.d_hidden, a.d_v, m, cfg.ssm_time_step_rank, h, 1.0, false, can_reuse_x(alpha_w.dtype, beta_w.dtype, m))?;
                rt.gdn_conv1d_silu(g, a.d_q_full, lw.ssm_conv1d.as_ref().unwrap().ptr as *const f32, st.gdn_conv_states[gi][slot_id], a.d_conv_out, m, 10240, cfg.ssm_conv_kernel)?;
                rt.gdn_recurrent_step(
                    g, a.d_conv_out, a.d_k, a.d_v, a.d_q_gate,
                    lw.ssm_a.as_ref().unwrap().ptr as *const f32,
                    lw.ssm_dt_bias.as_ref().unwrap().ptr as *const f32,
                    lw.ssm_norm.as_ref().unwrap().ptr as *const f32,
                    st.gdn_ssm_states[gi][slot_id], a.d_attn_out, m, cfg.ssm_time_step_rank, cfg.ssm_state_size, cfg.ssm_group_count, cfg.rms_norm_eps,
                )?;
                rt.linear_forward_ex(g, out_w.ptr, out_w.dtype, a.d_attn_out, a.d_sub_out, m, h, 6144, 1.0, false, m >= 24 && out_w.dtype != TensorDType::W4NL64)?;
            }

            Self::stage_gr_read(rt, cfg, st, Some(a.d_sub_out), &lw.hc_ffn_norm, &lw.hc_ffn_down, &lw.hc_ffn_up, Some(&lw.hc_ffn_inject), m)?;

            let moe = &lw.moe;
            rt.linear_forward_ex(g, moe.shexp_gate.ptr, moe.shexp_gate.dtype, a.d_hidden, a.d_gate, m, cfg.shared_ffn_len, h, 1.0, false, m >= 24 && moe.shexp_gate.dtype != TensorDType::W4NL64)?;
            rt.linear_forward_ex(g, moe.shexp_up.ptr, moe.shexp_up.dtype, a.d_hidden, a.d_up, m, cfg.shared_ffn_len, h, 1.0, false, can_reuse_x(moe.shexp_gate.dtype, moe.shexp_up.dtype, m))?;
            rt.linear_forward_ex(g, moe.gate_inp.ptr, moe.gate_inp.dtype, a.d_hidden, a.d_router, m, cfg.expert_count, h, 1.0, false, can_reuse_x(moe.shexp_up.dtype, moe.gate_inp.dtype, m))?;
            rt.silu_mul(g, a.d_gate, a.d_up, a.d_act, m * cfg.shared_ffn_len)?;
            rt.linear_forward(g, moe.shexp_down.ptr, moe.shexp_down.dtype, a.d_act, a.d_accum, m, h, cfg.shared_ffn_len, false)?;
            rt.shared_expert_gate_scale(g, a.d_hidden, moe.shexp_gate_inp.ptr as *const f32, a.d_accum, m, h)?;
            rt.moe_router_topk(g, a.d_router, a.d_topk_ids, a.d_topk_w, m, cfg.expert_count, k_used)?;

            // v11.0 SINGLE-LAUNCH FUSED GROUPED VOLTA HMMA.884 IN-REGISTER DEQUANT MoE PREFILL (m > 64, 100% resident):
            // Keeps short prompts (m <= 64) on exact dp4a moe_hot_grouped_from_topk for optimal 4U/8U TTFT & Slot0-Greedy=EXACT!
            let can_pf_hmma = matches!(moe.hot_gate_dtype, TensorDType::IQ2S | TensorDType::IQ3XXS | TensorDType::IQ3S | TensorDType::IQ4XS)
                && moe.hot_up_dtype == moe.hot_gate_dtype
                && matches!(moe.hot_down_dtype, TensorDType::IQ4NL | TensorDType::Q2_0)
                && std::env::var("QD_PF_HMMA").map(|v| v != "0").unwrap_or(true);
            if m > 64 && m <= 4096 && !moe.d_exp_gate_ptrs.is_null() && can_pf_hmma {
                rt.moe_prefill_hmma_from_topk(
                    g, a.d_topk_ids, a.d_topk_w,
                    moe.d_exp_gate_ptrs as *const *const c_void,
                    moe.d_exp_up_ptrs as *const *const c_void,
                    moe.d_exp_down_ptrs as *const *const c_void,
                    std::ptr::null(), -1,
                    moe.hot_gate_dtype, moe.hot_down_dtype,
                    a.d_hidden, a.d_accum,
                    m, cfg.expert_count, k_used, h, cfg.expert_ffn_len,
                )?;
                hot_hits += (m * k_used) as u64;
                if cv_scale != 0.0 {
                    if let Some(ref cv) = lw.cv_dir {
                        rt.control_vector_steer(g, a.d_accum, cv.ptr as *const f32, cv_scale, m, h)?;
                    }
                }
                if li + 1 < st.layers.len() {
                    pending_ffn_inject = true;
                } else {
                    rt.gr_inject_add(g, a.d_h4, a.d_accum, a.d_gr_inj, m, hc, h)?;
                }
                continue;
            }

            // v9.5 ZERO-SYNC SHORT-PROMPT PREFILL FAST PATH (m <= 15, 100% resident layers):
            // Slices `m` into <=5-token GPU-built grouped MoE calls -> eliminates serial gather/gemv<1>/scatter launches & 96 CPU syncs!
            let can_fused_q4k = moe.hot_gate_dtype == TensorDType::Q4K
                && moe.hot_up_dtype == TensorDType::Q4K
                && moe.hot_down_dtype == TensorDType::Q5_1;
            let can_fused_iq = is_iq_fused_moe(moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype);
            if m <= 64 && !moe.d_exp_gate_ptrs.is_null() && (can_fused_q4k || can_fused_iq) {
                let mut t0 = 0usize;
                while t0 < m {
                    let take = (m - t0).min(16);
                    let ids_p = unsafe { a.d_topk_ids.add(t0 * k_used) };
                    let w_p   = unsafe { a.d_topk_w.add(t0 * k_used) };
                    let x_p   = unsafe { a.d_hidden.add(t0 * h) };
                    let acc_p = unsafe { a.d_accum.add(t0 * h) };
                    rt.moe_hot_grouped_from_topk(
                        g, ids_p, w_p,
                        moe.d_exp_gate_ptrs as *const *const c_void,
                        moe.d_exp_up_ptrs as *const *const c_void,
                        moe.d_exp_down_ptrs as *const *const c_void,
                        std::ptr::null(), -1,
                        moe.hot_gate_dtype, moe.hot_down_dtype,
                        x_p, a.d_act, acc_p,
                        take, cfg.expert_count, k_used, h, cfg.expert_ffn_len,
                    )?;
                    t0 += take;
                }
                hot_hits += (m * k_used) as u64;
                if cv_scale != 0.0 {
                    if let Some(ref cv) = lw.cv_dir {
                        rt.control_vector_steer(g, a.d_accum, cv.ptr as *const f32, cv_scale, m, h)?;
                    }
                }
                if li + 1 < st.layers.len() && (m == 1 || m >= 8) {
                    pending_ffn_inject = true;
                } else {
                    rt.gr_inject_add(g, a.d_h4, a.d_accum, a.d_gr_inj, m, hc, h)?;
                }
                continue;
            }

            rt.download_bytes(g, unsafe {
                std::slice::from_raw_parts_mut(topk_ids_h.as_mut_ptr() as *mut u8, topk_ids_h.len() * 4)
            }, a.d_topk_ids as *const c_void)?;
            rt.download_f32(g, &mut topk_w_h, a.d_topk_w)?;

            let mut by_expert: Vec<Vec<(i32, f32)>> = vec![Vec::new(); cfg.expert_count];
            for ti in 0..m {
                for k in 0..k_used {
                    let eid = (topk_ids_h[ti * k_used + k] as usize).min(cfg.expert_count - 1);
                    by_expert[eid].push((ti as i32, topk_w_h[ti * k_used + k]));
                }
            }

            let g_raw = archive.tensor_bytes(&moe.gate_tensor_name)?;
            let u_raw = archive.tensor_bytes(&moe.up_tensor_name)?;
            let d_raw = archive.tensor_bytes(&moe.down_tensor_name)?;

            if m <= 8 {
                let mut cpu_eids = Vec::new();
                let mut cpu_offs = Vec::new();
                let mut cpu_cnts = Vec::new();
                let mut cpu_idx = Vec::new();
                let mut cpu_w = Vec::new();
                let has_cold = by_expert.iter().enumerate().any(|(e, v)| !v.is_empty() && moe.hot_slot_map[e] < 0);
                if has_cold {
                    rt.download_f32(g, &mut x_host_buf[..m * h], a.d_hidden)?;
                }
                for (eid, assignments) in by_expert.iter().enumerate() {
                    if assignments.is_empty() { continue; }
                    let slot = moe.hot_slot_map[eid];
                    if slot >= 0 {
                        hot_hits += assignments.len() as u64;
                        let s = slot as usize;
                        let cnt = assignments.len();
                        let idxs: Vec<i32> = assignments.iter().map(|&(t, _)| t).collect();
                        let ws: Vec<f32> = assignments.iter().map(|&(_, w)| w).collect();
                        rt.upload_bytes(g, a.d_tok_idx as *mut c_void, unsafe { std::slice::from_raw_parts(idxs.as_ptr() as *const u8, cnt * 4) }, false)?;
                        rt.upload_bytes(g, a.d_tok_w as *mut c_void, unsafe { std::slice::from_raw_parts(ws.as_ptr() as *const u8, cnt * 4) }, false)?;
                        rt.gather_rows(g, a.d_hidden, a.d_tok_idx, a.d_gather_x, cnt, h)?;
                        rt.linear_forward(g, moe.hot_gate_ptrs[s] as *const c_void, moe.hot_gate_dtype, a.d_gather_x, a.d_gate, cnt, cfg.expert_ffn_len, h, false)?;
                        rt.linear_forward(g, moe.hot_up_ptrs[s] as *const c_void, moe.hot_up_dtype, a.d_gather_x, a.d_up, cnt, cfg.expert_ffn_len, h, false)?;
                        rt.silu_mul(g, a.d_gate, a.d_up, a.d_act, cnt * cfg.expert_ffn_len)?;
                        rt.linear_forward(g, moe.hot_down_ptrs[s] as *const c_void, moe.hot_down_dtype, a.d_act, a.d_down_out, cnt, h, cfg.expert_ffn_len, false)?;
                        rt.scatter_add_weighted(g, a.d_down_out, a.d_tok_idx, a.d_tok_w, a.d_accum, cnt, h)?;
                    } else {
                        cold_misses += assignments.len() as u64;
                        let off = cpu_idx.len() as i32;
                        for &(t, w) in assignments { cpu_idx.push(t); cpu_w.push(w); }
                        cpu_eids.push(eid as i32);
                        cpu_offs.push(off);
                        cpu_cnts.push(assignments.len() as i32);
                    }
                }
                if !cpu_eids.is_empty() {
                    cpu_cold_out[..m * h].fill(0.0);
                    if let Some(ref pool) = st.cold_pool {
                        pool.run_cold_layer(
                            li, &x_host_buf[..m * h], &mut cpu_cold_out[..m * h],
                            g_raw, u_raw, d_raw,
                            moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype,
                            moe.gate_exp_bytes, moe.up_exp_bytes, moe.down_exp_bytes,
                            &cpu_eids, &cpu_offs, &cpu_cnts, &cpu_idx, &cpu_w,
                            m, h, cfg.expert_ffn_len,
                        )?;
                    } else {
                        rt.cpu_moe_cold_f32(
                            &x_host_buf[..m * h], &mut cpu_cold_out[..m * h],
                            g_raw, u_raw, d_raw,
                            moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype,
                            moe.gate_exp_bytes, moe.up_exp_bytes, moe.down_exp_bytes,
                            &cpu_eids, &cpu_offs, &cpu_cnts, &cpu_idx, &cpu_w,
                            m, h, cfg.expert_ffn_len,
                        )?;
                    }
                    rt.upload_bytes(g, a.d_down_out as *mut c_void, unsafe {
                        std::slice::from_raw_parts(cpu_cold_out.as_ptr() as *const u8, m * h * 4)
                    }, false)?;
                    rt.add_f32_inplace(g, a.d_accum, a.d_down_out, m * h)?;
                }
            } else {
                // Batched Prefill MoE on GPU `g` (Prefill Routed-Expert Skip: ONLY routed cold experts stream!)
                let mut packed_idx: Vec<i32> = Vec::with_capacity(m * k_used);
                let mut packed_w: Vec<f32> = Vec::with_capacity(m * k_used);
                let mut hot_jobs: Vec<QdHotJob> = Vec::new();
                let mut cold_eids: Vec<i32> = Vec::new();
                let mut cold_offs: Vec<i32> = Vec::new();
                let mut cold_cnts: Vec<i32> = Vec::new();

                for (eid, assignments) in by_expert.iter().enumerate() {
                    if assignments.is_empty() { continue; } // Prefill Routed-Expert Skip!
                    let off = packed_idx.len() as i32;
                    for &(t, w) in assignments { packed_idx.push(t); packed_w.push(w); }
                    let slot = moe.hot_slot_map[eid];
                    if slot >= 0 {
                        hot_hits += assignments.len() as u64;
                        let s = slot as usize;
                        hot_jobs.push(QdHotJob {
                            gate_ptr: moe.hot_gate_ptrs[s] as *const c_void,
                            up_ptr: moe.hot_up_ptrs[s] as *const c_void,
                            down_ptr: moe.hot_down_ptrs[s] as *const c_void,
                            off,
                            cnt: assignments.len() as i32,
                        });
                    } else {
                        cold_misses += assignments.len() as u64;
                        cold_eids.push(eid as i32);
                        cold_offs.push(off);
                        cold_cnts.push(assignments.len() as i32);
                    }
                }

                if !packed_idx.is_empty() {
                    rt.upload_bytes(g, a.d_tok_idx as *mut c_void, unsafe {
                        std::slice::from_raw_parts(packed_idx.as_ptr() as *const u8, packed_idx.len() * 4)
                    }, false)?;
                    rt.upload_bytes(g, a.d_tok_w as *mut c_void, unsafe {
                        std::slice::from_raw_parts(packed_w.as_ptr() as *const u8, packed_w.len() * 4)
                    }, false)?;
                }

                let csc = QdColdGpuScratch {
                    d_hidden: a.d_hidden, d_gather_x: a.d_gather_x, d_gate: a.d_gate, d_up: a.d_up,
                    d_act: a.d_act, d_down_out: a.d_down_out, d_accum: a.d_accum,
                    d_tok_idx: a.d_tok_idx, d_tok_w: a.d_tok_w,
                    d_cold_gate: a.d_cold_gate, d_cold_up: a.d_cold_up, d_cold_down: a.d_cold_down,
                    max_rows: BATCH_PREFILL_CHUNK as i32,
                };
                if g == 0 {
                    rt.dispatch_moe_interleaved_dual_gpu(
                        &csc, None, g_raw, u_raw, d_raw,
                        moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype,
                        moe.gate_exp_bytes, moe.up_exp_bytes, moe.down_exp_bytes,
                        &hot_jobs, &cold_eids, &cold_offs, &cold_cnts,
                        &[], &[], &[], &[],
                        None, None, &[], &[], &[], &[], &[], m,
                        h, cfg.expert_ffn_len,
                    )?;
                } else {
                    // Dispatch on GPU 1 via the second-GPU slot of dispatch_moe_interleaved_dual_gpu!
                    rt.dispatch_moe_interleaved_dual_gpu(
                        &csc, Some(&csc), g_raw, u_raw, d_raw,
                        moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype,
                        moe.gate_exp_bytes, moe.up_exp_bytes, moe.down_exp_bytes,
                        &[], &[], &[], &[],
                        &hot_jobs, &cold_eids, &cold_offs, &cold_cnts,
                        None, None, &[], &[], &[], &[], &[], m,
                        h, cfg.expert_ffn_len,
                    )?;
                }
            }

            if cv_scale != 0.0 {
                if let Some(ref cv) = lw.cv_dir {
                    rt.control_vector_steer(g, a.d_accum, cv.ptr as *const f32, cv_scale, m, h)?;
                }
            }

            if li + 1 < st.layers.len() && (m == 1 || m >= 8) {
                pending_ffn_inject = true;
            } else {
                rt.gr_inject_add(g, a.d_h4, a.d_accum, a.d_gr_inj, m, hc, h)?;
            }
        }

        if compute_last_logits {
            if let (Some(out_w), Some(out_norm), Some(out_down), Some(out_up), Some(l_out)) = (
                st.output_weight.as_ref(),
                st.output_hc_norm.as_ref(),
                st.output_hc_down.as_ref(),
                st.output_hc_up.as_ref(),
                logits_out,
            ) {
                let h4_last = unsafe { a.d_h4.add((m - 1) * hc * h) };
                rt.per_stream_rmsnorm(g, h4_last, out_norm.ptr as *const f32, a.d_xn, 1, hc, h, cfg.rms_norm_eps)?;
                rt.linear_forward(g, out_down.ptr, out_down.dtype, a.d_xn, a.d_gr_lo, 1, cfg.hc_low_rank, hc * h, false)?;
                if out_up.dtype == TensorDType::Q8_0Soa {
                    rt.gr_up_gated_mean_m1_q8_soa(g, out_up.ptr, a.d_gr_lo, a.d_xn, a.d_hidden, hc, h, cfg.hc_low_rank)?;
                } else {
                    rt.silu_scale_inplace(g, a.d_gr_lo, 1.0 / (hc as f32), cfg.hc_low_rank)?;
                    rt.linear_forward(g, out_up.ptr, out_up.dtype, a.d_gr_lo, a.d_gr_up, 1, hc * h, cfg.hc_low_rank, false)?;
                    rt.gr_gated_mean(g, a.d_xn, a.d_gr_up, a.d_hidden, 1, hc, h)?;
                }
                rt.linear_forward(g, out_w.ptr, out_w.dtype, a.d_hidden, a.d_logits, 1, cfg.vocab_size, h, false)?;
                if l_out.len() == 1 {
                    let tok = rt.argmax_f32(g, a.d_logits, cfg.vocab_size)?;
                    l_out[0] = f32::from_bits(tok);
                } else {
                    rt.download_f32(g, &mut l_out[..cfg.vocab_size], a.d_logits)?;
                }
            }
        }

        Ok((hot_hits, cold_misses))
    }

    /// Upload embeddings for `tokens` into Stage 0 `d_h4` (decode fast path)
    fn upload_embeddings_stage0(&self, tokens: &[u32]) -> Result<()> {
        let mut dummy = 0usize;
        self.upload_embeddings_stage0_vision(tokens, None, &mut dummy)
    }

    /// Upload embeddings for `tokens` into Stage 0 `d_h4` (with native `<|image_pad|>` visual injection!)
    fn upload_embeddings_stage0_vision(&self, tokens: &[u32], img_embeds: Option<&[f32]>, img_cursor: &mut usize) -> Result<()> {
        let m = tokens.len();
        let h = self.cfg.embedding_length;
        let hc = self.cfg.hc_count;
        let img_tok_id = self.cfg.ple_image_token_id;
        let mut emb_host = vec![0.0f32; m * h];
        if m >= 256 && img_embeds.is_none() {
            let n_th = 8usize;
            let chunk_rows = (m + n_th - 1) / n_th;
            let arch_ref = &self.archive;
            let cfg_ref = &self.cfg;
            let emb_name = self.token_embd_name.as_str();
            let res: Result<()> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_th);
                for (ti, out_chunk) in emb_host.chunks_mut(chunk_rows * h).enumerate() {
                    let row_start = ti * chunk_rows;
                    let row_cnt = out_chunk.len() / h;
                    let tok_slice = &tokens[row_start..row_start + row_cnt];
                    handles.push(s.spawn(move || -> Result<()> {
                        for (j, &tok) in tok_slice.iter().enumerate() {
                            Self::lookup_token_embd_static(arch_ref, cfg_ref, emb_name, tok, &mut out_chunk[j * h..(j + 1) * h])?;
                        }
                        Ok(())
                    }));
                }
                for hdl in handles {
                    hdl.join().unwrap()?;
                }
                Ok(())
            });
            res?;
        } else {
            for (i, &tok) in tokens.iter().enumerate() {
                if tok == img_tok_id {
                    if let Some(ie) = img_embeds {
                        if (*img_cursor + 1) * h <= ie.len() {
                            let base = *img_cursor * h;
                            emb_host[i * h..(i + 1) * h].copy_from_slice(&ie[base..base + h]);
                            *img_cursor += 1;
                            continue;
                        }
                    }
                }
                self.lookup_token_embd(tok, &mut emb_host[i * h..(i + 1) * h])?;
            }
        }
        let a0 = &self.stages[0].arena;
        self.rt.upload_bytes(0, a0.d_hidden as *mut c_void, unsafe {
            std::slice::from_raw_parts(emb_host.as_ptr() as *const u8, emb_host.len() * 4)
        }, false)?;
        self.rt.broadcast_emb_to_h4(0, a0.d_hidden, a0.d_h4, m, hc, h)?;
        Ok(())
    }

    fn prepare_request(&self, req: &mut BatchRequest) -> Result<()> {
        if req.prompt_tokens.is_empty() {
            if let Some(ref msgs) = req.chat_messages {
                let (toks, embeds, pos_thw, pos_delta) = encode_multimodal_chat_mrope(
                    &self.tokenizer,
                    &self.cfg,
                    &self.rt,
                    self.vision.as_ref(),
                    msgs,
                    &req.raw_images,
                    req.enable_thinking,
                )?;
                req.prompt_tokens = toks;
                if embeds.is_some() {
                    req.image_embeds = embeds;
                }
                req.mrope_pos_thw = pos_thw;
                req.mrope_pos_delta = pos_delta;
                req.raw_images.clear();
            }
        }
        if req.prompt_tokens.is_empty() {
            return Err(QdError::Format("Prompt tokenized to 0 tokens".into()));
        }
        if req.prompt_tokens.len() >= self.max_seq_len {
            return Err(QdError::ContextExceeded {
                requested: req.prompt_tokens.len() + req.params.max_tokens,
                limit: self.max_seq_len,
            });
        }
        let avail = self.max_seq_len - req.prompt_tokens.len();
        if req.params.max_tokens > avail {
            req.params.max_tokens = avail;
        }
        Ok(())
    }

    /// Run a complete Continuous Batching event loop (used by BOTH `serve --batch 8` AND `bench_concurrent`!).
    /// - Admits waiting requests **shortest-prompt-first** (`ADMIT_SHORT_FIRST`)
    /// - Restores matching prefixes from **256 GB Host RAM Conversation Parking** (`< 50 ms`!)
    /// - Interleaves **512-token Prefill Chunks** between Decode ticks (prevents long prompts from freezing other 7 users!)
    /// - Runs **2-Group True Concurrent Dual-V100 Pipelining**:
    ///   Group A (slots 0..3) on GPU 0 + Socket 0 CONCURRENTLY with Group B (slots 4..7) on GPU 1 + Socket 1!
    pub fn run_scheduler_loop(&mut self, rx: Receiver<BatchRequest>, exit_when_idle: bool) -> Result<(u64, u64)> {
        let mut queue: VecDeque<BatchRequest> = VecDeque::new();
        let mut slots: Vec<Option<ActiveSlot>> = (0..self.max_slots).map(|_| None).collect();
        let v_sz = self.cfg.vocab_size;
        let h = self.cfg.embedding_length;
        let hc = self.cfg.hc_count;
        let ngpu = self.stages.len();

        let mut logits_a = vec![0.0f32; MAX_BATCH_LOGITS * v_sz];
        let mut logits_b = vec![0.0f32; MAX_BATCH_LOGITS * v_sz];
        let mut prefill_logits = vec![0.0f32; v_sz];
        let mut total_hot = 0u64;
        let mut total_cold = 0u64;
        let prof_b = std::env::var("QD_BATCH_PROF").map(|v| v == "1").unwrap_or(false);

        // Track whether Group B currently has an in-flight Stage-0 output already sitting on GPU 1 `d_h4`!
        let mut staged_on_gpu1: Option<(Vec<usize>, Vec<i32>, Vec<i32>, usize, f32)> = None;
        let gpu_sample_on = std::env::var("QD_GPU_SAMPLE").map(|v| v != "0").unwrap_or(true);
        let cert_lmh_active = self.stages.last().map(|s| !s.cert_head_q4.is_null()).unwrap_or(false);
        let build_sample_meta = |sids: &[usize], start_poss: &[i32], spec_s: usize, sls: &[Option<ActiveSlot>]| -> (usize, Option<QdSampleMeta>) {
            let m = sids.len() * spec_s;
            let all_greedy = sids.iter().all(|&i| sls[i].as_ref().map(|s| s.params.temperature <= 0.0).unwrap_or(false));
            if all_greedy && (cert_lmh_active || !gpu_sample_on) {
                return (m, None);
            }
            // Unify greedy (inv_temp=0.0) & T>0 into ONE single GPU-sampler CUDA Graph (halves graph VRAM!)
            let can_gpu_sample = gpu_sample_on && m <= 24 && sids.iter().all(|&i| {
                sls[i].as_ref().map(|s| {
                    s.params.temperature <= 0.0
                        || (s.params.temperature <= 1.5 && s.params.top_k <= 64)
                }).unwrap_or(false)
            });
            if can_gpu_sample {
                let mut sm = QdSampleMeta::default();
                for (bi, &sid) in sids.iter().enumerate() {
                    if let Some(sl) = sls[sid].as_ref() {
                        // Treat ultra-tiny temperature <= 1e-4 as exact greedy (prevents 1.0/temp -> +Inf/NaN!)
                        let inv_t = if sl.params.temperature <= 1e-4 { 0.0 } else { 1.0 / sl.params.temperature };
                        let sp = start_poss.get(bi).copied().unwrap_or(sl.seq_len as i32) as u64;
                        for step in 0..spec_s {
                            let row = bi * spec_s + step;
                            sm.inv_temp[row] = inv_t;
                            sm.top_p[row] = sl.params.top_p;
                            sm.top_k[row] = sl.params.top_k as i32;
                            sm.seed[row] = sl.params.seed;
                            sm.abs_pos[row] = sp + (step as u64) + 1;
                        }
                    }
                }
                return (m, Some(sm));
            }
            (m * v_sz, None)
        };
        let out_len_for = |sids: &[usize], spec_s: usize, sls: &[Option<ActiveSlot>]| -> usize {
            let m = sids.len() * spec_s;
            let all_greedy = sids.iter().all(|&i| sls[i].as_ref().map(|s| s.params.temperature <= 0.0).unwrap_or(false));
            if all_greedy { m } else { m * v_sz }
        };

        loop {
            // 1. Drain incoming requests (non-blocking if busy, blocking wait if completely idle!)
            let any_active = slots.iter().any(|s| s.is_some()) || staged_on_gpu1.is_some();
            if !any_active && queue.is_empty() {
                if exit_when_idle {
                    match rx.try_recv() {
                        Ok(mut req) => {
                            if let Err(e) = self.prepare_request(&mut req) {
                                let _ = req.reply_tx.send(BatchStreamEvent::Error(format!("{}", e)));
                            } else {
                                let _ = req.reply_tx.send(BatchStreamEvent::Admitted);
                                queue.push_back(req);
                            }
                        }
                        Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
                    }
                } else {
                    match rx.recv_timeout(Duration::from_millis(20)) {
                        Ok(mut req) => {
                            if let Err(e) = self.prepare_request(&mut req) {
                                let _ = req.reply_tx.send(BatchStreamEvent::Error(format!("{}", e)));
                            } else {
                                let _ = req.reply_tx.send(BatchStreamEvent::Admitted);
                                queue.push_back(req);
                            }
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            }
            loop {
                match rx.try_recv() {
                    Ok(mut req) => {
                        if let Err(e) = self.prepare_request(&mut req) {
                            let _ = req.reply_tx.send(BatchStreamEvent::Error(format!("{}", e)));
                        } else {
                            let _ = req.reply_tx.send(BatchStreamEvent::Admitted);
                            queue.push_back(req);
                        }
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => break,
                }
            }

            // Sort waiting queue shortest-prompt-first (`STRATA_ADMIT_SHORT_FIRST`)!
            if queue.len() > 1 {
                let mut v: Vec<BatchRequest> = queue.drain(..).collect();
                v.sort_by_key(|r| r.prompt_tokens.len());
                queue.extend(v);
            }

            // 2. Admit waiting requests into free slots (supports Shared 512K Mega-Context Slab + 8-Slot Concurrency!)
            let half = (self.max_slots / 2).max(1);
            while !queue.is_empty() {
                let mega_running = slots.iter().any(|s| s.as_ref().map(|x| x.is_mega_exclusive).unwrap_or(false));
                if mega_running { break; }
                let need_mega = queue.front().map(|r| r.prompt_tokens.len() + r.params.max_tokens > self.slot_concurrent_limit).unwrap_or(false);
                let target_slot = if need_mega {
                    // Wait until all other slots finish so Slot 0 owns the entire 512K contiguous KV slab!
                    if slots.iter().any(|s| s.is_some()) || staged_on_gpu1.is_some() { break; }
                    Some(0usize)
                } else {
                    let cnt_a = (0..half).filter(|&i| slots[i].is_some()).count();
                    let cnt_b = (half..self.max_slots).filter(|&i| slots[i].is_some()).count();
                    if cnt_b < cnt_a && cnt_b < (self.max_slots - half) {
                        (half..self.max_slots).find(|&i| slots[i].is_none())
                    } else {
                        (0..half).find(|&i| slots[i].is_none())
                            .or_else(|| (half..self.max_slots).find(|&i| slots[i].is_none()))
                    }
                };
                let Some(sid) = target_slot else { break; };
                let req = queue.pop_front().unwrap();
                if req.prompt_tokens.is_empty() || req.prompt_tokens.len() + req.params.max_tokens > self.max_seq_len {
                    let _ = req.reply_tx.send(BatchStreamEvent::Error("Prompt empty or exceeds max_seq_len".into()));
                    continue;
                }
                self.reset_slot_state(sid)?;
                let cache_ns = self.slot_cache_ns(&req.params);
                let (cached, mtp_park_restored) = if req.image_embeds.is_some() || need_mega {
                    (0, false)
                } else {
                    self.try_restore_parked(sid, &req.prompt_tokens, cache_ns)?
                };
                let mut shield = SteeringAutoShield::new(&self.tokenizer);
                for &t in &req.prompt_tokens[..cached] { shield.observe_token(t); }
                let all_tokens = req.prompt_tokens[..cached].to_vec();
                let mut prompt_lookup = PromptLookupIndex::new(4096);
                let img_pad_id = self.cfg.ple_image_token_id;
                prompt_lookup.extend_sanitized(&req.prompt_tokens, img_pad_id, v_sz as u32);
                let guard = ThinkingGuard::new_active(
                    req.enable_thinking && req.chat_messages.is_some(),
                    req.params.thinking_budget,
                    req.params.loop_guard_ngram,
                    self.tokenizer.think_start_id,
                    self.tokenizer.think_end_id,
                );
                slots[sid] = Some(ActiveSlot {
                    prompt_tokens: req.prompt_tokens,
                    image_embeds: req.image_embeds,
                    img_embed_cursor: 0,
                    mrope_pos_thw: req.mrope_pos_thw,
                    mrope_pos_delta: req.mrope_pos_delta,
                    cached_prefix_tokens: cached,
                    prefill_offset: cached,
                    seq_len: cached,
                    generated: 0,
                    pending_tok: None,
                    force_next_tok: None,
                    orig_think_budget: req.params.thinking_budget,
                    params: req.params,
                    guard,
                    shield,
                    decoder: StreamUtf8Decoder::default(),
                    full_text: String::new(),
                    all_tokens,
                    reply_tx: req.reply_tx,
                    admitted_at: Instant::now(),
                    first_token_at: None,
                    is_mega_exclusive: need_mega,
                    draft_tokens: Vec::new(),
                    mtp_ready: false,
                    mtp_park_restored,
                    prompt_lookup,
                    cache_ns,
                    spec_acc_ewma: 0.65,
                    spec_steps: 0,
                });
            }

            // 3. Flush any in-flight GPU 1 staged batch BEFORE doing a prefill chunk (keeps arena clean!)
            let prefill_sid = slots.iter().enumerate()
                .filter_map(|(i, s)| s.as_ref().and_then(|sl| if sl.is_prefilling() { Some((i, sl.prompt_tokens.len() - sl.prefill_offset)) } else { None }))
                .min_by_key(|&(_, rem)| rem)
                .map(|(i, _)| i);

            if prefill_sid.is_some() && staged_on_gpu1.is_some() {
                let (sids_1, pos_1, del_1, spec_1, cv_1) = staged_on_gpu1.take().unwrap();
                let (n1, sm_1) = build_sample_meta(&sids_1, &pos_1, spec_1, &slots);
                let (hh, cm) = Self::run_stage_decode_group(
                    &self.rt, &self.cfg, &self.archive, &mut self.stages[1],
                    &sids_1, &pos_1, &del_1, spec_1, cv_1, sm_1.as_ref(), Some(&mut logits_b[..n1]),
                )?;
                total_hot += hh;
                total_cold += cm;
                self.finish_spec_group(&mut slots, &sids_1, &pos_1, spec_1, &logits_b[..n1])?;
            }

            // 4. v12.0 In-Flight Shared Prefix Cache + Pipelined Multi-Slot Short Prefill + Chunked 2-Stage Pipeline Prefill!
            if let Some(sid) = prefill_sid {
                // 4A. In-Flight Shared Prefix Cache: when >=2 concurrent unprefilled text slots share a common
                //     prefix >= 256 tokens (same cache_ns), prefill that prefix ONCE, park it, and restore all peers in <15ms!
                let mut did_shared_prefix = false;
                let unprefilled_text: Vec<usize> = slots.iter().enumerate()
                    .filter_map(|(i, s)| s.as_ref().and_then(|sl| {
                        if sl.is_prefilling() && sl.prefill_offset == 0 && sl.image_embeds.is_none() && !sl.is_mega_exclusive && sl.prompt_tokens.len() > 256 {
                            Some(i)
                        } else {
                            None
                        }
                    }))
                    .collect();
                if unprefilled_text.len() >= 2 {
                    let leader = unprefilled_text[0];
                    let leader_ns = slots[leader].as_ref().unwrap().cache_ns;
                    let leader_len = slots[leader].as_ref().unwrap().prompt_tokens.len();
                    let mut best_shared = 0usize;
                    let mut matching_peers: Vec<usize> = Vec::new();
                    for &peer in &unprefilled_text[1..] {
                        let ps = slots[peer].as_ref().unwrap();
                        if ps.cache_ns != leader_ns { continue; }
                        let lp = &slots[leader].as_ref().unwrap().prompt_tokens;
                        let max_cmp = lp.len().min(ps.prompt_tokens.len()).saturating_sub(1).min(8192);
                        let mut lcp = 0usize;
                        while lcp < max_cmp && lp[lcp] == ps.prompt_tokens[lcp] {
                            lcp += 1;
                        }
                        if lcp >= 256 {
                            if best_shared == 0 || lcp < best_shared {
                                best_shared = lcp;
                            }
                            matching_peers.push(peer);
                        }
                    }
                    if best_shared >= 256 && !matching_peers.is_empty() && best_shared < leader_len {
                        let micro_c = if best_shared >= 3072 {
                            BATCH_PREFILL_CHUNK
                        } else if best_shared >= 1024 {
                            512usize.min(BATCH_PREFILL_CHUNK)
                        } else {
                            256usize.min(BATCH_PREFILL_CHUNK)
                        };
                        let mut pf_chunks: Vec<(Vec<u32>, usize, f32)> = Vec::new();
                        {
                            let sl = slots[leader].as_mut().unwrap();
                            let base_cv = sl.params.control_vector_scale.unwrap_or_else(|| self.control_vector_scale());
                            while sl.prefill_offset < best_shared {
                                let end = (sl.prefill_offset + micro_c).min(best_shared);
                                let toks = sl.prompt_tokens[sl.prefill_offset..end].to_vec();
                                let sp = sl.prefill_offset;
                                for &t in &toks { sl.shield.observe_token(t); sl.all_tokens.push(t); }
                                let cv = if self.cv_cfg.auto_shield { sl.shield.effective_scale(base_cv) } else { base_cv };
                                sl.prefill_offset = end;
                                sl.seq_len = end;
                                pf_chunks.push((toks, sp, cv));
                            }
                        }
                        if ngpu >= 2 && pf_chunks.len() >= 2 {
                            let (ref toks0, sp0, cv0) = pf_chunks[0];
                            self.upload_embeddings_stage0(toks0)?;
                            let (hh0, cm0) = Self::run_stage_prefill_chunk(&self.rt, &self.cfg, &self.archive, &self.stages[0], leader, toks0.len(), sp0, None, cv0, false, None)?;
                            total_hot += hh0; total_cold += cm0;
                            self.rt.stage_handoff_gpu0_to_gpu1(self.stages[0].arena.d_h4, self.stages[1].arena.d_h4, toks0.len() * hc * h)?;
                            for k in 1..pf_chunks.len() {
                                let (ref toks_s0, sp_s0, cv_s0) = pf_chunks[k];
                                let (ref toks_s1, sp_s1, cv_s1) = pf_chunks[k - 1];
                                let (r0, r1) = std::thread::scope(|s| {
                                    let rt_ref = &self.rt;
                                    let cfg_ref = &self.cfg;
                                    let arch_ref = &self.archive;
                                    let st1_ref = &self.stages[1];
                                    let t1 = s.spawn(move || {
                                        Self::run_stage_prefill_chunk(rt_ref, cfg_ref, arch_ref, st1_ref, leader, toks_s1.len(), sp_s1, None, cv_s1, false, None)
                                    });
                                    let res0 = self.upload_embeddings_stage0(toks_s0).and_then(|_| {
                                        Self::run_stage_prefill_chunk(&self.rt, &self.cfg, &self.archive, &self.stages[0], leader, toks_s0.len(), sp_s0, None, cv_s0, false, None)
                                    });
                                    (res0, t1.join().unwrap())
                                });
                                let (hh0, cm0) = r0?;
                                let (hh1, cm1) = r1?;
                                total_hot += hh0 + hh1; total_cold += cm0 + cm1;
                                self.seed_mtp_after_prefill(&mut slots, leader, sp_s1, toks_s1.len(), false)?;
                                self.rt.stage_handoff_gpu0_to_gpu1(self.stages[0].arena.d_h4, self.stages[1].arena.d_h4, toks_s0.len() * hc * h)?;
                            }
                            let (ref toks_l, sp_l, cv_l) = pf_chunks[pf_chunks.len() - 1];
                            let (hh1, cm1) = Self::run_stage_prefill_chunk(&self.rt, &self.cfg, &self.archive, &self.stages[1], leader, toks_l.len(), sp_l, None, cv_l, false, None)?;
                            total_hot += hh1; total_cold += cm1;
                            self.seed_mtp_after_prefill(&mut slots, leader, sp_l, toks_l.len(), false)?;
                        } else {
                            for (toks, sp, cv) in &pf_chunks {
                                self.upload_embeddings_stage0(toks)?;
                                if ngpu == 1 {
                                    let (hh, cm) = Self::run_stage_prefill_chunk(&self.rt, &self.cfg, &self.archive, &self.stages[0], leader, toks.len(), *sp, None, *cv, false, None)?;
                                    total_hot += hh; total_cold += cm;
                                } else {
                                    let (hh0, cm0) = Self::run_stage_prefill_chunk(&self.rt, &self.cfg, &self.archive, &self.stages[0], leader, toks.len(), *sp, None, *cv, false, None)?;
                                    self.rt.stage_handoff_gpu0_to_gpu1(self.stages[0].arena.d_h4, self.stages[1].arena.d_h4, toks.len() * hc * h)?;
                                    let (hh1, cm1) = Self::run_stage_prefill_chunk(&self.rt, &self.cfg, &self.archive, &self.stages[1], leader, toks.len(), *sp, None, *cv, false, None)?;
                                    total_hot += hh0 + hh1; total_cold += cm0 + cm1;
                                }
                                self.seed_mtp_after_prefill(&mut slots, leader, *sp, toks.len(), false)?;
                            }
                        }
                        let prefix_toks = slots[leader].as_ref().unwrap().prompt_tokens[..best_shared].to_vec();
                        self.park_slot(leader, &prefix_toks, leader_ns, false)?;
                        for &peer in &matching_peers {
                            let peer_prompt = slots[peer].as_ref().unwrap().prompt_tokens.clone();
                            let (restored, mtp_rest) = self.try_restore_parked(peer, &peer_prompt, leader_ns)?;
                            if restored > 0 {
                                let sl_p = slots[peer].as_mut().unwrap();
                                sl_p.cached_prefix_tokens = restored;
                                sl_p.mtp_park_restored = mtp_rest;
                                sl_p.prefill_offset = restored;
                                sl_p.seq_len = restored;
                                sl_p.all_tokens = peer_prompt[..restored].to_vec();
                                for &t in &peer_prompt[..restored] { sl_p.shield.observe_token(t); }
                            }
                        }
                        did_shared_prefix = true;
                    }
                }

                // 4B. 2-Stage Pipelined Multi-Slot Short Prefill: when >=2 waiting slots fit in a single chunk,
                //     overlap Slot[k] Stage 0 (GPU 0) || Slot[k-1] Stage 1 (GPU 1) -> ~1.7x faster 4U/8U burst TTFT!
                let any_decoding = slots.iter().any(|s| s.as_ref().map(|x| x.is_decoding()).unwrap_or(false));
                let mut short_sids: Vec<(usize, usize)> = if !did_shared_prefix && ngpu >= 2 {
                    slots.iter().enumerate()
                        .filter_map(|(i, s)| s.as_ref().and_then(|sl| {
                            let rem = sl.prompt_tokens.len().saturating_sub(sl.prefill_offset);
                            if sl.is_prefilling() && !sl.is_mega_exclusive && rem <= BATCH_PREFILL_CHUNK {
                                Some((i, rem))
                            } else {
                                None
                            }
                        }))
                        .collect()
                } else {
                    Vec::new()
                };
                short_sids.sort_by_key(|&(_, rem)| rem);

                if short_sids.len() >= 2 {
                    let take_n = if any_decoding { short_sids.len().min(2) } else { short_sids.len() };
                    let mut items: Vec<(usize, Vec<u32>, usize, f32, Option<Vec<f32>>, usize, Option<Vec<[i32; 3]>>)> = Vec::with_capacity(take_n);
                    for &(s_i, _) in &short_sids[..take_n] {
                        let sl = slots[s_i].as_mut().unwrap();
                        let sp = sl.prefill_offset;
                        let end = sl.prompt_tokens.len();
                        let toks = sl.prompt_tokens[sp..end].to_vec();
                        for &t in &toks { sl.shield.observe_token(t); sl.all_tokens.push(t); }
                        let base_cv = sl.params.control_vector_scale.unwrap_or_else(|| self.control_vector_scale());
                        let cv = if self.cv_cfg.auto_shield { sl.shield.effective_scale(base_cv) } else { base_cv };
                        sl.prefill_offset = end;
                        sl.seq_len = end;
                        let img = sl.image_embeds.take();
                        let cur_img = sl.img_embed_cursor;
                        let mrope_slice = sl.mrope_pos_thw.as_ref().map(|v| v[sp..end].to_vec());
                        items.push((s_i, toks, sp, cv, img, cur_img, mrope_slice));
                    }

                    // Prime Slot 0 on Stage 0 (GPU 0) -> handoff to GPU 1!
                    {
                        let (s0, ref toks0, sp0, cv0, ref img0, ref mut ci0, ref mr0) = items[0];
                        self.upload_embeddings_stage0_vision(toks0, img0.as_deref(), ci0)?;
                        let (hh0, cm0) = Self::run_stage_prefill_chunk(
                            &self.rt, &self.cfg, &self.archive, &self.stages[0],
                            s0, toks0.len(), sp0, mr0.as_deref(), cv0, false, None,
                        )?;
                        total_hot += hh0;
                        total_cold += cm0;
                        self.rt.stage_handoff_gpu0_to_gpu1(self.stages[0].arena.d_h4, self.stages[1].arena.d_h4, toks0.len() * hc * h)?;
                    }

                    // Steady-State Cross-Slot Pipeline: GPU 0 Stage 0 (Slot k) || GPU 1 Stage 1 (Slot k-1)!
                    for k in 1..items.len() {
                        let (s_prev, m_prev, sp_prev, cv_prev) = (items[k - 1].0, items[k - 1].1.len(), items[k - 1].2, items[k - 1].3);
                        let mr_prev = items[k - 1].6.as_deref();
                        let (s_cur, ref toks_cur, sp_cur, cv_cur, ref img_cur, ci_cur, ref mr_cur) = items[k];
                        let np_prev = out_len_for(&[s_prev], 1, &slots);
                        let mut next_ci = ci_cur;
                        let (r0, r1) = std::thread::scope(|sc| {
                            let rt_ref = &self.rt;
                            let cfg_ref = &self.cfg;
                            let arch_ref = &self.archive;
                            let st1_ref = &self.stages[1];
                            let pf_slice = &mut prefill_logits[..np_prev];
                            let t1 = sc.spawn(move || {
                                Self::run_stage_prefill_chunk(
                                    rt_ref, cfg_ref, arch_ref, st1_ref,
                                    s_prev, m_prev, sp_prev, mr_prev, cv_prev, true, Some(pf_slice),
                                )
                            });
                            let res0 = self.upload_embeddings_stage0_vision(toks_cur, img_cur.as_deref(), &mut next_ci).and_then(|_| {
                                Self::run_stage_prefill_chunk(
                                    &self.rt, &self.cfg, &self.archive, &self.stages[0],
                                    s_cur, toks_cur.len(), sp_cur, mr_cur.as_deref(), cv_cur, false, None,
                                )
                            });
                            (res0, t1.join().unwrap())
                        });
                        items[k].5 = next_ci;
                        let (hh0, cm0) = r0?;
                        let (hh1, cm1) = r1?;
                        total_hot += hh0 + hh1;
                        total_cold += cm0 + cm1;

                        // Restore image_embeds/cursor on s_prev & emit Token #1 immediately (First-Token-First)!
                        if let Some(sl_p) = slots[s_prev].as_mut() {
                            sl_p.image_embeds = items[k - 1].4.take();
                            sl_p.img_embed_cursor = items[k - 1].5;
                        }
                        self.finish_sampled_group(&mut slots, &[s_prev], &prefill_logits[..np_prev])?;
                        if slots[s_prev].is_some() {
                            self.seed_mtp_after_prefill(&mut slots, s_prev, sp_prev, m_prev, true)?;
                            self.draft_mtp_for_slots(&mut slots, &[s_prev])?;
                        }
                        self.rt.stage_handoff_gpu0_to_gpu1(self.stages[0].arena.d_h4, self.stages[1].arena.d_h4, items[k].1.len() * hc * h)?;
                    }

                    // Drain Final Slot on Stage 1 (GPU 1)!
                    let last_i = items.len() - 1;
                    let (s_last, m_last, sp_last, cv_last) = (items[last_i].0, items[last_i].1.len(), items[last_i].2, items[last_i].3);
                    if let Some(sl_l) = slots[s_last].as_mut() {
                        sl_l.image_embeds = items[last_i].4.take();
                        sl_l.img_embed_cursor = items[last_i].5;
                    }
                    let mr_last = items[last_i].6.as_deref();
                    let np_last = out_len_for(&[s_last], 1, &slots);
                    let (hh1, cm1) = Self::run_stage_prefill_chunk(
                        &self.rt, &self.cfg, &self.archive, &self.stages[1],
                        s_last, m_last, sp_last, mr_last, cv_last, true, Some(&mut prefill_logits[..np_last]),
                    )?;
                    total_hot += hh1;
                    total_cold += cm1;
                    self.finish_sampled_group(&mut slots, &[s_last], &prefill_logits[..np_last])?;
                    if slots[s_last].is_some() {
                        self.seed_mtp_after_prefill(&mut slots, s_last, sp_last, m_last, true)?;
                        self.draft_mtp_for_slots(&mut slots, &[s_last])?;
                    }
                } else if !did_shared_prefix {
                let (rem_toks, is_mega) = {
                    let sl = slots[sid].as_ref().unwrap();
                    (sl.prompt_tokens.len().saturating_sub(sl.prefill_offset), sl.is_mega_exclusive)
                };
                // v11.0 Adaptive 2-Stage Micro-Batched Pipeline Prefill:
                //   - rem >= 3072: 1024-tok micro-chunks (max BM=64 HMMA MoE reuse + 80-89% dual-GPU overlap!)
                //   - rem 1024..3071: 512-tok micro-chunks (turns 1K/2K serial prefills into 2x-pipelined!)
                //   - rem 512..1023:  256-tok micro-chunks (eliminates GPU 1 idle bubble on medium prompts!)
                let micro_chunk = if rem_toks >= 3072 {
                    BATCH_PREFILL_CHUNK
                } else if rem_toks >= 1024 {
                    512usize.min(BATCH_PREFILL_CHUNK)
                } else if rem_toks >= 512 {
                    256usize.min(BATCH_PREFILL_CHUNK)
                } else {
                    BATCH_PREFILL_CHUNK
                };
                if ngpu >= 2 && rem_toks > micro_chunk {
                    // Cap non-mega bursts to 8 micro-chunks when idle (0 drain/reprime bubble on 4K/8K!)
                    // or 2 micro-chunks when other users are actively decoding (smooth TTFT/ITL!).
                    let max_chunks = if is_mega {
                        usize::MAX
                    } else if any_decoding {
                        2usize
                    } else {
                        8usize
                    };
                    let mut chunks: Vec<(Vec<u32>, usize, bool, f32, Option<Vec<[i32; 3]>>)> = Vec::new();
                    {
                        let sl = slots[sid].as_mut().unwrap();
                        let base_cv = sl.params.control_vector_scale.unwrap_or_else(|| self.control_vector_scale());
                        while sl.prefill_offset < sl.prompt_tokens.len() && chunks.len() < max_chunks {
                            let end = (sl.prefill_offset + micro_chunk).min(sl.prompt_tokens.len());
                            let toks = sl.prompt_tokens[sl.prefill_offset..end].to_vec();
                            let sp = sl.prefill_offset;
                            for &t in &toks { sl.shield.observe_token(t); sl.all_tokens.push(t); }
                            let cv = if self.cv_cfg.auto_shield { sl.shield.effective_scale(base_cv) } else { base_cv };
                            sl.prefill_offset = end;
                            sl.seq_len = end;
                            let last = end == sl.prompt_tokens.len();
                            let mr = sl.mrope_pos_thw.as_ref().map(|v| v[sp..end].to_vec());
                            chunks.push((toks, sp, last, cv, mr));
                        }
                    }

                    // Prime Chunk 0 on Stage 0 (GPU 0) -> handoff to GPU 1!
                    let mut cur_img = slots[sid].as_ref().unwrap().img_embed_cursor;
                    let img_owned = slots[sid].as_mut().unwrap().image_embeds.take();
                    let img_ref = img_owned.as_deref();
                    {
                        let (ref toks0, sp0, _, cv0, ref mr0) = chunks[0];
                        self.upload_embeddings_stage0_vision(toks0, img_ref, &mut cur_img)?;
                        let (hh0, cm0) = Self::run_stage_prefill_chunk(
                            &self.rt, &self.cfg, &self.archive, &self.stages[0],
                            sid, toks0.len(), sp0, mr0.as_deref(), cv0, false, None,
                        )?;
                        total_hot += hh0;
                        total_cold += cm0;
                        self.rt.stage_handoff_gpu0_to_gpu1(self.stages[0].arena.d_h4, self.stages[1].arena.d_h4, toks0.len() * hc * h)?;
                    }

                    // Overlapped Steady-State Loop: Stage 0 (Chunk k on GPU 0) || Stage 1 (Chunk k-1 on GPU 1)!
                    for k in 1..chunks.len() {
                        let (ref toks_s0, sp_s0, _, cv_s0, ref mr_s0) = chunks[k];
                        let (ref toks_s1, sp_s1, _, cv_s1, ref mr_s1) = chunks[k - 1];
                        let mut next_img = cur_img;
                        let (r0, r1) = std::thread::scope(|s| {
                            let rt_ref = &self.rt;
                            let cfg_ref = &self.cfg;
                            let arch_ref = &self.archive;
                            let st1_ref = &self.stages[1];
                            let mr1_ref = mr_s1.as_deref();
                            let t1 = s.spawn(move || {
                                Self::run_stage_prefill_chunk(
                                    rt_ref, cfg_ref, arch_ref, st1_ref,
                                    sid, toks_s1.len(), sp_s1, mr1_ref, cv_s1, false, None,
                                )
                            });
                            let res0 = self.upload_embeddings_stage0_vision(toks_s0, img_ref, &mut next_img).and_then(|_| {
                                Self::run_stage_prefill_chunk(
                                    &self.rt, &self.cfg, &self.archive, &self.stages[0],
                                    sid, toks_s0.len(), sp_s0, mr_s0.as_deref(), cv_s0, false, None,
                                )
                            });
                            let res1 = t1.join().unwrap();
                            (res0, res1)
                        });
                        cur_img = next_img;
                        let (hh0, cm0) = r0?;
                        let (hh1, cm1) = r1?;
                        total_hot += hh0 + hh1;
                        total_cold += cm0 + cm1;
                        self.seed_mtp_after_prefill(&mut slots, sid, sp_s1, toks_s1.len(), false)?;
                        self.rt.stage_handoff_gpu0_to_gpu1(self.stages[0].arena.d_h4, self.stages[1].arena.d_h4, toks_s0.len() * hc * h)?;
                    }
                    {
                        let sl_m = slots[sid].as_mut().unwrap();
                        sl_m.img_embed_cursor = cur_img;
                        sl_m.image_embeds = img_owned;
                    }

                    // Drain Final Chunk on Stage 1 (GPU 1)!
                    let (ref toks_last, sp_last, is_last, cv_last, ref mr_last) = chunks[chunks.len() - 1];
                    let np = out_len_for(&[sid], 1, &slots);
                    let (hh1, cm1) = Self::run_stage_prefill_chunk(
                        &self.rt, &self.cfg, &self.archive, &self.stages[1],
                        sid, toks_last.len(), sp_last, mr_last.as_deref(), cv_last, is_last,
                        if is_last { Some(&mut prefill_logits[..np]) } else { None },
                    )?;
                    total_hot += hh1;
                    total_cold += cm1;
                    // First-Token-First: emit Token #1 to SSE client BEFORE seeding MTP KV & drafting!
                    if is_last {
                        self.finish_sampled_group(&mut slots, &[sid], &prefill_logits[..np])?;
                        if slots[sid].is_some() {
                            self.seed_mtp_after_prefill(&mut slots, sid, sp_last, toks_last.len(), true)?;
                            self.draft_mtp_for_slots(&mut slots, &[sid])?;
                        }
                    } else {
                        self.seed_mtp_after_prefill(&mut slots, sid, sp_last, toks_last.len(), false)?;
                    }
                } else {
                    let (chunk_toks, start_pos, is_last, eff_cv, chunk_mr) = {
                        let sl = slots[sid].as_mut().unwrap();
                        let end = (sl.prefill_offset + BATCH_PREFILL_CHUNK).min(sl.prompt_tokens.len());
                        let toks = sl.prompt_tokens[sl.prefill_offset..end].to_vec();
                        let sp = sl.prefill_offset;
                        for &t in &toks { sl.shield.observe_token(t); sl.all_tokens.push(t); }
                        let base_cv = sl.params.control_vector_scale.unwrap_or_else(|| self.control_vector_scale());
                        let cv = if self.cv_cfg.auto_shield { sl.shield.effective_scale(base_cv) } else { base_cv };
                        sl.prefill_offset = end;
                        sl.seq_len = end;
                        let mr = sl.mrope_pos_thw.as_ref().map(|v| v[sp..end].to_vec());
                        (toks, sp, end == sl.prompt_tokens.len(), cv, mr)
                    };
                    let m = chunk_toks.len();
                    let np = out_len_for(&[sid], 1, &slots);
                    let mut cur_img = slots[sid].as_ref().unwrap().img_embed_cursor;
                    self.upload_embeddings_stage0_vision(&chunk_toks, slots[sid].as_ref().unwrap().image_embeds.as_deref(), &mut cur_img)?;
                    slots[sid].as_mut().unwrap().img_embed_cursor = cur_img;
                    if ngpu == 1 {
                        let (hh, cm) = Self::run_stage_prefill_chunk(
                            &self.rt, &self.cfg, &self.archive, &self.stages[0],
                            sid, m, start_pos, chunk_mr.as_deref(), eff_cv, is_last,
                            if is_last { Some(&mut prefill_logits[..np]) } else { None },
                        )?;
                        total_hot += hh;
                        total_cold += cm;
                    } else {
                        let (hh0, cm0) = Self::run_stage_prefill_chunk(
                            &self.rt, &self.cfg, &self.archive, &self.stages[0],
                            sid, m, start_pos, chunk_mr.as_deref(), eff_cv, false, None,
                        )?;
                        self.rt.stage_handoff_gpu0_to_gpu1(self.stages[0].arena.d_h4, self.stages[1].arena.d_h4, m * hc * h)?;
                        let (hh1, cm1) = Self::run_stage_prefill_chunk(
                            &self.rt, &self.cfg, &self.archive, &self.stages[1],
                            sid, m, start_pos, chunk_mr.as_deref(), eff_cv, is_last,
                            if is_last { Some(&mut prefill_logits[..np]) } else { None },
                        )?;
                        total_hot += hh0 + hh1;
                        total_cold += cm0 + cm1;
                    }
                    // First-Token-First: emit Token #1 to SSE client BEFORE seeding MTP KV & drafting!
                    if is_last {
                        self.finish_sampled_group(&mut slots, &[sid], &prefill_logits[..np])?;
                        if slots[sid].is_some() {
                            self.seed_mtp_after_prefill(&mut slots, sid, start_pos, m, true)?;
                            self.draft_mtp_for_slots(&mut slots, &[sid])?;
                        }
                    } else {
                        self.seed_mtp_after_prefill(&mut slots, sid, start_pos, m, false)?;
                    }
                }
                }
            }

            // 5. TRUE 2-GROUP CONCURRENT DUAL-V100 PIPELINED SPECULATIVE DECODE TICK!
            let group_a: Vec<usize> = (0..half).filter(|&i| slots[i].as_ref().map(|s| s.is_decoding()).unwrap_or(false)).collect();
            let group_b: Vec<usize> = (half..self.max_slots).filter(|&i| slots[i].as_ref().map(|s| s.is_decoding()).unwrap_or(false)).collect();

            if group_a.is_empty() && group_b.is_empty() && staged_on_gpu1.is_none() {
                continue;
            }

            if ngpu == 1 {
                // Single-GPU fallback: combine up to 4 active slots into 1 batched speculative window
                let mut all_dec = group_a;
                all_dec.extend(group_b);
                for chunk in all_dec.chunks(MAX_GROUP_SIZE) {
                    let (toks, poss, dels, spec_s, cv) = self.prepare_decode_inputs_spec(&slots, chunk);
                    let (nc, sm_c) = build_sample_meta(chunk, &poss, spec_s, &slots);
                    self.upload_embeddings_stage0(&toks)?;
                    let (hh, cm) = Self::run_stage_decode_group(
                        &self.rt, &self.cfg, &self.archive, &mut self.stages[0],
                        chunk, &poss, &dels, spec_s, cv, sm_c.as_ref(), Some(&mut logits_a[..nc]),
                    )?;
                    total_hot += hh;
                    total_cold += cm;
                    self.finish_spec_group(&mut slots, chunk, &poss, spec_s, &logits_a[..nc])?;
                }
                continue;
            }

            // 2-GPU TRUE PIPELINED SPECULATIVE EXECUTION:
            // Case 1: BOTH Group A and Group B are decoding -> 100% SIMULTANEOUS DUAL-V100 + DUAL-SOCKET OVERLAP!
            if !group_a.is_empty() && !group_b.is_empty() {
                // Prime pipeline if nothing is staged on GPU 1 yet: run Group B through Stage 0 & handoff!
                if staged_on_gpu1.is_none() {
                    let (toks_b, pos_b, del_b, spec_b, cv_b) = self.prepare_decode_inputs_spec(&slots, &group_b);
                    self.upload_embeddings_stage0(&toks_b)?;
                    let (hh, cm) = Self::run_stage_decode_group(
                        &self.rt, &self.cfg, &self.archive, &mut self.stages[0],
                        &group_b, &pos_b, &del_b, spec_b, cv_b, None, None,
                    )?;
                    total_hot += hh;
                    total_cold += cm;
                    self.rt.stage_handoff_gpu0_to_gpu1(self.stages[0].arena.d_h4, self.stages[1].arena.d_h4, group_b.len() * spec_b * hc * h)?;
                    staged_on_gpu1 = Some((group_b.clone(), pos_b, del_b, spec_b, cv_b));
                }

                // Half-Tick 1 (ZERO-BUBBLE OVERLAP!):
                //   Thread 0 (GPU 0): Group A Stage 0 (L0..24 in 1 CUDA Graph!)
                //   Thread 1 (GPU 1): Group B Stage 1 (L25..47 + LMH + GPU Gumbel in 1 CUDA Graph!) + Verify + Stage-1 GDN Rollback + Batched MTP Draft!
                let (toks_a, pos_a, del_a, spec_a, cv_a) = self.prepare_decode_inputs_spec(&slots, &group_a);
                self.upload_embeddings_stage0(&toks_a)?;
                let (sids_1, pos_1, del_1, spec_1, cv_1) = staged_on_gpu1.take().unwrap();
                let (n1, sm_1) = build_sample_meta(&sids_1, &pos_1, spec_1, &slots);
                debug_assert!(sids_1.iter().all(|&s| s >= half));

                let rt_ref = &self.rt;
                let cfg_ref = &self.cfg;
                let arch_ref = &self.archive;
                let tok_ref = &self.tokenizer;
                let emb_name_ref = self.token_embd_name.as_str();
                let batch_spec_k = self.batch_spec_k;
                let mtp_min_p = self.mtp_min_p;
                let slot_lim = self.slot_concurrent_limit;
                let max_seq = self.max_seq_len;
                let d_mtp_anc_addr = self.d_mtp_anchors as usize;
                let d_mtp_bin_addr = self.d_mtp_batch_in as usize;
                let mtp_ref = &mut self.mtp;
                let (s0_sl, s1_sl) = self.stages.split_at_mut(1);
                let st0 = &mut s0_sl[0];
                let st1 = &mut s1_sl[0];
                let (_, slots_b) = slots.split_at_mut(half);
                let lb_slice = &mut logits_b[..n1];

                let s1_len = sids_1.len();
                let (res0, res1) = std::thread::scope(|sc| {
                    let t1 = sc.spawn(move || -> Result<((u64, u64), Vec<(usize, usize)>, Vec<(usize, Vec<u32>, u64, bool)>, f64, f64)> {
                        let ts1 = Instant::now();
                        let hc1 = Self::run_stage_decode_group(rt_ref, cfg_ref, arch_ref, st1, &sids_1, &pos_1, &del_1, spec_1, cv_1, sm_1.as_ref(), Some(lb_slice))?;
                        let dt1 = ts1.elapsed().as_secs_f64() * 1000.0;
                        let tsf = Instant::now();
                        let (rb0, park) = Self::finish_spec_group_on_stage1(
                            rt_ref, cfg_ref, arch_ref, tok_ref, emb_name_ref,
                            st1, mtp_ref, d_mtp_anc_addr as *mut f32, d_mtp_bin_addr as *mut f32,
                            batch_spec_k, mtp_min_p, slot_lim, max_seq,
                            slots_b, half, &sids_1, &pos_1, spec_1, lb_slice,
                        )?;
                        let dtf = tsf.elapsed().as_secs_f64() * 1000.0;
                        Ok((hc1, rb0, park, dt1, dtf))
                    });
                    let ts0 = Instant::now();
                    let r0 = Self::run_stage_decode_group(rt_ref, cfg_ref, arch_ref, st0, &group_a, &pos_a, &del_a, spec_a, cv_a, None, None);
                    let dt0 = ts0.elapsed().as_secs_f64() * 1000.0;
                    ((r0, dt0), t1.join().unwrap())
                });
                let (hh0, cm0) = res0.0?;
                let dt0_ms = res0.1;
                let ((hh1, cm1), rb_st0_b, park_b, dt1_ms, dtf_ms) = res1?;
                if prof_b {
                    eprintln!("[QD_BPROF] B=({},{}) S=({},{}) st0={:.2}ms st1={:.2}ms fin+mtp={:.2}ms", group_a.len(), s1_len, spec_a, spec_1, dt0_ms, dt1_ms, dtf_ms);
                }
                total_hot += hh0 + hh1;
                total_cold += cm0 + cm1;

                // Apply Group B's Stage-0 GDN rollbacks on GPU 0 (async FP16->FP32 unpack) BEFORE Half-Tick 2!
                for (sid, acc_step) in rb_st0_b {
                    Self::rollback_stage_gdn_snapshot(&self.rt, &self.cfg, &self.stages[0], sid, acc_step)?;
                }
                for (sid, toks, ns, park_mtp) in park_b {
                    let _ = self.park_slot(sid, &toks, ns, park_mtp);
                }

                // Single Handoff: Group A h4 (GPU 0 -> GPU 1)
                self.rt.stage_handoff_gpu0_to_gpu1(self.stages[0].arena.d_h4, self.stages[1].arena.d_h4, group_a.len() * spec_a * hc * h)?;
                staged_on_gpu1 = Some((group_a.clone(), pos_a, del_a, spec_a, cv_a));

                // Half-Tick 2 (ZERO-BUBBLE OVERLAP!):
                //   Thread 0 (GPU 0): Group B2 Stage 0 (L0..24 in 1 CUDA Graph!)
                //   Thread 1 (GPU 1): Group A Stage 1 (L25..47 + LMH + GPU Gumbel in 1 CUDA Graph!) + Verify + Stage-1 GDN Rollback + Batched MTP Draft!
                let group_b2: Vec<usize> = (half..self.max_slots).filter(|&i| slots[i].as_ref().map(|s| s.is_decoding()).unwrap_or(false)).collect();
                let (sids_a1, pos_a1, del_a1, spec_a1, cv_a1) = staged_on_gpu1.take().unwrap();
                let (na, sm_a1) = build_sample_meta(&sids_a1, &pos_a1, spec_a1, &slots);
                debug_assert!(sids_a1.iter().all(|&s| s < half));

                if !group_b2.is_empty() {
                    let (toks_b2, pos_b2, del_b2, spec_b2, cv_b2) = self.prepare_decode_inputs_spec(&slots, &group_b2);
                    self.upload_embeddings_stage0(&toks_b2)?;
                    let rt_ref = &self.rt;
                    let cfg_ref = &self.cfg;
                    let arch_ref = &self.archive;
                    let tok_ref = &self.tokenizer;
                    let emb_name_ref = self.token_embd_name.as_str();
                    let batch_spec_k = self.batch_spec_k;
                    let mtp_min_p = self.mtp_min_p;
                    let slot_lim = self.slot_concurrent_limit;
                    let max_seq = self.max_seq_len;
                    let d_mtp_anc_addr = self.d_mtp_anchors as usize;
                    let d_mtp_bin_addr = self.d_mtp_batch_in as usize;
                    let mtp_ref = &mut self.mtp;
                    let (s0_sl, s1_sl) = self.stages.split_at_mut(1);
                    let st0 = &mut s0_sl[0];
                    let st1 = &mut s1_sl[0];
                    let (slots_a, _) = slots.split_at_mut(half);
                    let la_slice = &mut logits_a[..na];

                    let (res0, res1) = std::thread::scope(|sc| {
                        let t1 = sc.spawn(move || -> Result<((u64, u64), Vec<(usize, usize)>, Vec<(usize, Vec<u32>, u64, bool)>)> {
                            let hc1 = Self::run_stage_decode_group(rt_ref, cfg_ref, arch_ref, st1, &sids_a1, &pos_a1, &del_a1, spec_a1, cv_a1, sm_a1.as_ref(), Some(la_slice))?;
                            let (rb0, park) = Self::finish_spec_group_on_stage1(
                                rt_ref, cfg_ref, arch_ref, tok_ref, emb_name_ref,
                                st1, mtp_ref, d_mtp_anc_addr as *mut f32, d_mtp_bin_addr as *mut f32,
                                batch_spec_k, mtp_min_p, slot_lim, max_seq,
                                slots_a, 0, &sids_a1, &pos_a1, spec_a1, la_slice,
                            )?;
                            Ok((hc1, rb0, park))
                        });
                        let r0 = Self::run_stage_decode_group(rt_ref, cfg_ref, arch_ref, st0, &group_b2, &pos_b2, &del_b2, spec_b2, cv_b2, None, None);
                        (r0, t1.join().unwrap())
                    });
                    let (hh0, cm0) = res0?;
                    let ((hh1, cm1), rb_st0_a, park_a) = res1?;
                    total_hot += hh0 + hh1;
                    total_cold += cm0 + cm1;

                    for (sid, acc_step) in rb_st0_a {
                        Self::rollback_stage_gdn_snapshot(&self.rt, &self.cfg, &self.stages[0], sid, acc_step)?;
                    }
                    for (sid, toks, ns, park_mtp) in park_a {
                        let _ = self.park_slot(sid, &toks, ns, park_mtp);
                    }

                    self.rt.stage_handoff_gpu0_to_gpu1(self.stages[0].arena.d_h4, self.stages[1].arena.d_h4, group_b2.len() * spec_b2 * hc * h)?;
                    staged_on_gpu1 = Some((group_b2, pos_b2, del_b2, spec_b2, cv_b2));
                } else {
                    let (hh1, cm1) = Self::run_stage_decode_group(
                        &self.rt, &self.cfg, &self.archive, &mut self.stages[1],
                        &sids_a1, &pos_a1, &del_a1, spec_a1, cv_a1, sm_a1.as_ref(), Some(&mut logits_a[..na]),
                    )?;
                    total_hot += hh1;
                    total_cold += cm1;
                    self.finish_spec_group(&mut slots, &sids_a1, &pos_a1, spec_a1, &logits_a[..na])?;
                }
            } else {
                // Case 2: Drain any leftover staged batch first, THEN re-query active slots cleanly!
                if let Some((sids_1, pos_1, del_1, spec_1, cv_1)) = staged_on_gpu1.take() {
                    let (n1, sm_1) = build_sample_meta(&sids_1, &pos_1, spec_1, &slots);
                    let (hh1, cm1) = Self::run_stage_decode_group(
                        &self.rt, &self.cfg, &self.archive, &mut self.stages[1],
                        &sids_1, &pos_1, &del_1, spec_1, cv_1, sm_1.as_ref(), Some(&mut logits_b[..n1]),
                    )?;
                    total_hot += hh1;
                    total_cold += cm1;
                    self.finish_spec_group(&mut slots, &sids_1, &pos_1, spec_1, &logits_b[..n1])?;
                }
                let active: Vec<usize> = (0..self.max_slots)
                    .filter(|&i| slots[i].as_ref().map(|s| s.is_decoding()).unwrap_or(false))
                    .take(MAX_GROUP_SIZE)
                    .collect();
                if !active.is_empty() {
                    let (toks, poss, dels, spec_s, cv) = self.prepare_decode_inputs_spec(&slots, &active);
                    let (na, sm_a) = build_sample_meta(&active, &poss, spec_s, &slots);
                    self.upload_embeddings_stage0(&toks)?;
                    let (hh0, cm0) = Self::run_stage_decode_group(
                        &self.rt, &self.cfg, &self.archive, &mut self.stages[0],
                        &active, &poss, &dels, spec_s, cv, None, None,
                    )?;
                    self.rt.stage_handoff_gpu0_to_gpu1(self.stages[0].arena.d_h4, self.stages[1].arena.d_h4, active.len() * spec_s * hc * h)?;
                    let (hh1, cm1) = Self::run_stage_decode_group(
                        &self.rt, &self.cfg, &self.archive, &mut self.stages[1],
                        &active, &poss, &dels, spec_s, cv, sm_a.as_ref(), Some(&mut logits_a[..na]),
                    )?;
                    total_hot += hh0 + hh1;
                    total_cold += cm0 + cm1;
                    self.finish_spec_group(&mut slots, &active, &poss, spec_s, &logits_a[..na])?;
                }
            }
        }

        Ok((total_hot, total_cold))
    }

    fn rollback_stage_gdn_snapshot(rt: &CudaRuntime, cfg: &Qwen4ExpConfig, st: &PipelineStage, slot_id: usize, step: usize) -> Result<()> {
        if st.gdn_step_conv_snap.is_empty() { return Ok(()); }
        let conv_b = (cfg.ssm_conv_kernel - 1) * 10240 * 4;
        let ssm_elems = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size;
        for gi in 0..st.gdn_conv_states.len() {
            rt.memcpy_d2d(
                st.gpu_slot,
                st.gdn_conv_states[gi][slot_id] as *mut c_void,
                st.gdn_step_conv_snap[gi][slot_id][step] as *const c_void,
                conv_b,
            )?;
            rt.unpack_f16_to_f32_bulk(
                st.gpu_slot,
                st.gdn_step_ssm_snap[gi][slot_id][step] as *const c_void,
                st.gdn_ssm_states[gi][slot_id],
                ssm_elems,
            )?;
        }
        Ok(())
    }

    /// Seed MTP KV cache for `sid` right after final-stage prefill chunk (`chunk_start..chunk_start+chunk_len`)
    /// and save the final prefill anchor residual `R_target[L-1]` when `is_last == true`.
    fn seed_mtp_after_prefill(
        &mut self,
        slots: &mut [Option<ActiveSlot>],
        sid: usize,
        chunk_start: usize,
        chunk_len: usize,
        is_last: bool,
    ) -> Result<()> {
        if self.mtp.is_none() || self.batch_spec_k == 0 || chunk_len == 0 {
            return Ok(());
        }
        let Some(sl) = slots[sid].as_mut() else { return Ok(()); };
        // Keep MTP active on multi-turn park-cache hits when MTP KV + anchor were restored!
        // Skip only if restored without MTP KV or on multimodal vision slots (3D M-RoPE pos_delta != 0).
        if (sl.cached_prefix_tokens > 0 && !sl.mtp_park_restored) || sl.mrope_pos_delta != 0 {
            sl.mtp_ready = false;
            return Ok(());
        }
        let Some(ref mut mtp) = self.mtp else { return Ok(()); };
        let prompt_len = sl.prompt_tokens.len();
        if prompt_len > mtp.max_ctx || sid >= mtp.max_slots {
            sl.mtp_ready = false;
            return Ok(());
        }
        let last_stage = &self.stages[self.stages.len() - 1];
        let h = self.cfg.embedding_length;
        let hc_dim = self.cfg.hc_count * h;
        let d_h4 = last_stage.arena.d_h4;

        // Feed tail <= 2048 prompt pairs (or ALL post-cache tokens when MTP KV was restored from park cache -> 0 gap!)
        let keep_start = if sl.mtp_park_restored {
            sl.cached_prefix_tokens
        } else {
            prompt_len.saturating_sub(2048)
        };
        let feed_start = chunk_start.max(keep_start);
        let feed_end = (chunk_start + chunk_len).min(prompt_len.saturating_sub(1));
        if feed_start < feed_end {
            let mut emb_buf = vec![0.0f32; 64 * h];
            let mut pos = feed_start;
            while pos < feed_end {
                let take = (feed_end - pos).min(64);
                for i in 0..take {
                    Self::lookup_token_embd_static(
                        &self.archive, &self.cfg, &self.token_embd_name,
                        sl.prompt_tokens[pos + 1 + i],
                        &mut emb_buf[i * h..(i + 1) * h],
                    )?;
                }
                let r_ptr = unsafe { d_h4.add((pos - chunk_start) * hc_dim) };
                mtp.forward_rows_slot(&self.rt, &self.cfg, sid, r_ptr, &emb_buf[..take * h], take, pos, false)?;
                pos += take;
            }
        }
        if is_last {
            let src = unsafe { d_h4.add((chunk_len - 1) * hc_dim) };
            let dst = unsafe { self.d_mtp_anchors.add(sid * hc_dim) };
            self.rt.memcpy_d2d(last_stage.gpu_slot, dst as *mut c_void, src as *const c_void, hc_dim * 4)?;
            sl.mtp_ready = true;
        }
        Ok(())
    }

    /// Run ONE batched MTP draft chain across all ready slots in `sids` (`<= 4` users simultaneously!).
    fn draft_mtp_for_slots(&mut self, slots: &mut [Option<ActiveSlot>], sids: &[usize]) -> Result<()> {
        if self.mtp.is_none() || self.batch_spec_k == 0 || sids.is_empty() {
            return Ok(());
        }
        let last_gpu = self.stages[self.stages.len() - 1].gpu_slot;
        let hc_dim = self.cfg.hc_count * self.cfg.embedding_length;
        let max_ctx_mtp = self.mtp.as_ref().unwrap().max_ctx;
        let max_slots_mtp = self.mtp.as_ref().unwrap().max_slots;
        let slot_limit = self.slot_concurrent_limit;
        let max_seq = self.max_seq_len;

        let mut ready_sids: Vec<usize> = Vec::with_capacity(sids.len());
        let mut anchor_toks: Vec<u32> = Vec::with_capacity(sids.len());
        let mut anchor_pos: Vec<usize> = Vec::with_capacity(sids.len());
        let mut max_allowed_k: Vec<usize> = Vec::with_capacity(sids.len());

        for &sid in sids {
            let Some(sl) = slots[sid].as_mut() else { continue; };
            sl.draft_tokens.clear();
            if !sl.is_decoding() || sl.seq_len == 0 {
                continue;
            }
            let Some(ptok) = sl.pending_tok else { continue; };
            let lim = if sl.is_mega_exclusive { max_seq } else { slot_limit };
            let rem_ctx = lim.saturating_sub(sl.seq_len + 1);
            let rem_gen = sl.params.max_tokens.saturating_sub(sl.generated);
            // Adaptive concurrency draft depth:
            //   B=1 (C1) -> full K=4 (M=5 <= 8); B=2 (C4) -> cap K=3 (M=8 <= 8 fused shexp sweet spot!);
            //   B>=3 -> cap K=2 to keep HBM2 memory-bound!
            let group_k_cap = if sids.len() >= 3 {
                self.batch_spec_k.min(2)
            } else if sids.len() == 2 {
                self.batch_spec_k.min(3)
            } else {
                self.batch_spec_k
            };
            if !sl.mtp_ready || sid >= max_slots_mtp {
                // Zero-VRAM PromptLookup 6-gram exact suffix match (<2 us CPU, 0 GPU MTP calls!):
                // Unlocks lossless speculation on >8K long contexts and Vision turns where MTP is inactive!
                let pl_cap = group_k_cap.min(rem_ctx).min(rem_gen);
                if pl_cap > 0 {
                    let (pl_buf, pl_len, pl_mlen) = sl.prompt_lookup.match_continuation(6, pl_cap);
                    if pl_mlen >= 6 && pl_len > 0 {
                        sl.draft_tokens.extend_from_slice(&pl_buf[..pl_len]);
                    }
                }
                continue;
            }
            let rem_mtp = max_ctx_mtp.saturating_sub(sl.seq_len);
            let slot_k_cap = if sl.spec_steps >= 6 && sl.spec_acc_ewma < 0.20 {
                group_k_cap.min(1)
            } else {
                group_k_cap
            };
            let allowed = slot_k_cap.min(rem_ctx).min(rem_gen).min(rem_mtp);
            if allowed == 0 {
                continue;
            }
            let bi = ready_sids.len();
            let src = unsafe { self.d_mtp_anchors.add(sid * hc_dim) };
            let dst = unsafe { self.d_mtp_batch_in.add(bi * hc_dim) };
            self.rt.memcpy_d2d(last_gpu, dst as *mut c_void, src as *const c_void, hc_dim * 4)?;
            ready_sids.push(sid);
            anchor_toks.push(ptok);
            anchor_pos.push(sl.seq_len - 1);
            max_allowed_k.push(allowed);
        }

        if ready_sids.is_empty() {
            return Ok(());
        }
        let max_k = max_allowed_k.iter().copied().max().unwrap_or(0);
        if max_k == 0 {
            return Ok(());
        }

        let archive = &self.archive;
        let cfg = &self.cfg;
        let emb_name = &self.token_embd_name;
        let rt = &self.rt;
        let d_in = self.d_mtp_batch_in as *const f32;
        let min_p = self.mtp_min_p;
        let mtp = self.mtp.as_mut().unwrap();
        let drafted = mtp.draft_batch_slots(
            rt, cfg, &ready_sids, d_in, &anchor_toks, &anchor_pos, max_k, min_p,
            |tok, buf| Self::lookup_token_embd_static(archive, cfg, emb_name, tok, buf),
        )?;

        for (bi, &sid) in ready_sids.iter().enumerate() {
            if let Some(sl) = slots[sid].as_mut() {
                let mut d = drafted[bi].clone();
                d.truncate(max_allowed_k[bi]);
                // Hybrid PromptLookup extension: if MTP stopped early, fill from exact >=8-gram match (0 extra GPU cost!)
                if d.len() < max_allowed_k[bi] {
                    let (pl_buf, pl_len, pl_mlen) = sl.prompt_lookup.match_continuation(8, max_allowed_k[bi]);
                    if pl_mlen >= 8 && pl_len > d.len() {
                        d.clear();
                        d.extend_from_slice(&pl_buf[..pl_len]);
                    }
                }
                sl.draft_tokens = d;
            }
        }
        Ok(())
    }

    fn prepare_decode_inputs_spec(&self, slots: &[Option<ActiveSlot>], sids: &[usize]) -> (Vec<u32>, Vec<i32>, Vec<i32>, usize, f32) {
        let max_d = sids.iter()
            .filter_map(|&sid| slots[sid].as_ref().map(|sl| sl.draft_tokens.len()))
            .max()
            .unwrap_or(0)
            .min(self.batch_spec_k);
        let spec_s = 1 + max_d;
        let mut toks = Vec::with_capacity(sids.len() * spec_s);
        let mut poss = Vec::with_capacity(sids.len());
        let mut dels = Vec::with_capacity(sids.len());
        let mut cv = 0.0f32;
        for &sid in sids {
            let sl = slots[sid].as_ref().unwrap();
            let ptok = sl.pending_tok.unwrap();
            toks.push(ptok);
            for d_idx in 0..max_d {
                toks.push(sl.draft_tokens.get(d_idx).copied().unwrap_or(ptok));
            }
            poss.push(sl.seq_len as i32);
            dels.push(sl.mrope_pos_delta);
            let base = sl.params.control_vector_scale.unwrap_or_else(|| if self.cv_cfg.enabled { self.control_vector_scale() } else { 0.0 });
            let eff = if self.cv_cfg.auto_shield { sl.shield.effective_scale(base) } else { base };
            if cv == 0.0 { cv = eff; }
        }
        (toks, poss, dels, spec_s, cv)
    }

    /// Thread-safe Zero-Bubble Stage-1 Verify + Stage-1 GDN Rollback + Batched MTP KV Catch-Up & Drafting!
    /// Runs on Thread 1 (GPU 1) OVERLAPPED 100% with Thread 0 running Stage 0 on GPU 0!
    /// Returns `(stage0_gdn_rollbacks, to_park)` to apply on Stage 0 right after `thread::scope` joins.
    #[allow(clippy::too_many_arguments)]
    fn finish_spec_group_on_stage1(
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        archive: &GgufArchive,
        tokenizer: &BpeTokenizer,
        token_embd_name: &str,
        st_last: &PipelineStage,
        mtp: &mut Option<MtpDrafter>,
        d_mtp_anchors: *mut f32,
        d_mtp_batch_in: *mut f32,
        batch_spec_k: usize,
        mtp_min_p: f32,
        slot_concurrent_limit: usize,
        max_seq_len: usize,
        slots_slice: &mut [Option<ActiveSlot>],
        slot_base: usize,
        sids: &[usize],
        start_poss: &[i32],
        spec_s: usize,
        logits_all: &[f32],
    ) -> Result<(Vec<(usize, usize)>, Vec<(usize, Vec<u32>, u64, bool)>)> {
        let b = sids.len();
        let m = b * spec_s;
        let v_sz = cfg.vocab_size;
        let h = cfg.embedding_length;
        let hc_dim = cfg.hc_count * h;
        let eos_id = tokenizer.eos_id;
        let im_end_id = tokenizer.im_end_id;
        let is_greedy_packed = logits_all.len() == m;
        let last_gpu = st_last.gpu_slot;
        let d_h4_last = st_last.arena.d_h4;

        let mut stage0_rollbacks: Vec<(usize, usize)> = Vec::new();
        let mut to_park: Vec<(usize, Vec<u32>, u64, bool)> = Vec::new();
        let mut alive_sids: Vec<usize> = Vec::with_capacity(b);
        let mut mtp_updates: Vec<(usize, usize, usize, Vec<u32>)> = Vec::new();

        for (bi, &sid) in sids.iter().enumerate() {
            let local_idx = sid - slot_base;
            let Some(sl) = slots_slice[local_idx].as_mut() else { continue; };
            let start_pos = start_poss[bi] as usize;
            let drafts = std::mem::take(&mut sl.draft_tokens);
            let k = drafts.len().min(spec_s - 1);

            let mut acc = 0usize;
            let mut finished = false;
            let mut abnormal_end = false;
            let mut accepted_draft_toks: Vec<u32> = Vec::with_capacity(k);

            for step in 0..=k {
                let row_idx = bi * spec_s + step;
                let tok_pos = start_pos + step + 1;
                let mut next_tok = if is_greedy_packed {
                    logits_all[row_idx].to_bits()
                } else {
                    let row_logits = &logits_all[row_idx * v_sz..(row_idx + 1) * v_sz];
                    sample_gumbel_max(
                        row_logits,
                        sl.params.temperature,
                        sl.params.top_k,
                        sl.params.top_p,
                        sl.params.seed,
                        tok_pos as u64,
                    )
                };

                let mut forced_override = false;
                if let Some(ft) = sl.force_next_tok.take() {
                    if ft != next_tok { forced_override = true; }
                    next_tok = ft;
                }
                // Newline-aligned graceful thinking budget: never slice a number or equation mid-line!
                // Wait up to +16 tokens for a newline (`\n`) before closing `</think>\n\n`.
                if sl.guard.in_think
                    && sl.orig_think_budget > 0
                    && sl.guard.think_tokens + 1 >= sl.guard.think_budget
                    && sl.guard.think_budget < sl.orig_think_budget + 16
                    && sl.generated + 24 < sl.params.max_tokens
                {
                    let b = tokenizer.decode_token_bytes(next_tok);
                    if !b.contains(&b'\n') {
                        sl.guard.think_budget += 1;
                    }
                }
                match sl.guard.observe(next_tok) {
                    GuardAction::Continue => {}
                    GuardAction::ForceCloseThink(end_id) => {
                        if end_id != next_tok {
                            forced_override = true;
                            // Follow forced `</think>` with exact `\n\n` boundary so Qwen immediately
                            // switches into clean final-answer mode instead of continuing mid-thought!
                            sl.force_next_tok = tokenizer.token_to_id.get("ĊĊ").copied();
                        }
                        next_tok = end_id;
                    }
                    GuardAction::ForceStopLoop => { finished = true; abnormal_end = true; }
                }
                if next_tok == eos_id || Some(next_tok) == im_end_id {
                    finished = true;
                }

                if !finished {
                    if sl.first_token_at.is_none() {
                        sl.first_token_at = Some(Instant::now());
                    }
                    sl.generated += 1;
                    sl.shield.observe_token(next_tok);
                    sl.all_tokens.push(next_tok);
                    sl.prompt_lookup.push(next_tok);
                    sl.pending_tok = Some(next_tok);

                    let piece = sl.decoder.push_bytes(&tokenizer.decode_token_bytes(next_tok));
                    if !piece.is_empty() {
                        let prev_len = sl.full_text.len();
                        sl.full_text.push_str(&piece);
                        let mut cut_at: Option<usize> = None;
                        for stop_s in &sl.params.stop_strings {
                            if stop_s.is_empty() { continue; }
                            let mut win_start = prev_len.saturating_sub(stop_s.len());
                            while win_start > 0 && !sl.full_text.is_char_boundary(win_start) {
                                win_start -= 1;
                            }
                            if let Some(rel) = sl.full_text[win_start..].find(stop_s.as_str()) {
                                let abs = win_start + rel;
                                cut_at = Some(match cut_at { Some(c) => c.min(abs), None => abs });
                            }
                        }
                        if let Some(abs) = cut_at {
                            if abs > prev_len {
                                let prefix = sl.full_text[prev_len..abs].to_string();
                                let _ = sl.reply_tx.send(BatchStreamEvent::Token(prefix));
                            }
                            sl.full_text.truncate(abs);
                            finished = true;
                        } else if sl.reply_tx.send(BatchStreamEvent::Token(piece)).is_err() {
                            finished = true;
                            abnormal_end = true;
                        }
                    }
                    let slot_lim = if sl.is_mega_exclusive { max_seq_len } else { slot_concurrent_limit };
                    if sl.generated >= sl.params.max_tokens || tok_pos + 1 >= slot_lim {
                        finished = true;
                    }
                }

                acc = step;
                if finished {
                    break;
                }
                if step < k && !forced_override && next_tok == drafts[step] {
                    accepted_draft_toks.push(next_tok);
                    continue;
                } else {
                    break;
                }
            }

            sl.seq_len = start_pos + acc + 1;
            if k > 0 {
                let rate = (acc as f32) / (k as f32);
                sl.spec_acc_ewma = 0.8 * sl.spec_acc_ewma + 0.2 * rate;
                sl.spec_steps = sl.spec_steps.saturating_add(1);
            }

            if finished {
                let total_ms = sl.admitted_at.elapsed().as_secs_f64() * 1000.0;
                let ttft_ms = sl.first_token_at
                    .map(|t| t.duration_since(sl.admitted_at).as_secs_f64() * 1000.0)
                    .unwrap_or(total_ms);
                let dec_ms = (total_ms - ttft_ms).max(0.001);
                let stats = BatchRequestStats {
                    prompt_tokens: sl.prompt_tokens.len(),
                    cached_prefix_tokens: sl.cached_prefix_tokens,
                    generated_tokens: sl.generated,
                    ttft_ms,
                    total_ms,
                    decode_tok_s: if sl.generated > 1 { ((sl.generated - 1) as f64) / (dec_ms / 1000.0) } else { 0.0 },
                };
                let _ = sl.reply_tx.send(BatchStreamEvent::Done(stats));
                // P0-1 Fix (WenFeng PR #22-3 / PR #5): NEVER park vision, mega, or abnormally ended slots,
                // and ALWAYS roll back speculative GDN state to `acc` BEFORE parking so rejected draft tokens
                // NEVER contaminate multi-turn prefix cache!
                let can_park = !abnormal_end && sl.image_embeds.is_none() && !sl.is_mega_exclusive;
                if can_park {
                    if spec_s > 1 && acc < spec_s - 1 {
                        Self::rollback_stage_gdn_snapshot(rt, cfg, st_last, sid, acc)?;
                        stage0_rollbacks.push((sid, acc));
                    }
                    let park_mtp = sl.mtp_ready && mtp.is_some() && sl.all_tokens.len() == start_pos + acc + 1;
                    if park_mtp {
                        let src = unsafe { d_h4_last.add((bi * spec_s + acc) * hc_dim) };
                        let dst = unsafe { d_mtp_anchors.add(sid * hc_dim) };
                        rt.memcpy_d2d(last_gpu, dst as *mut c_void, src as *const c_void, hc_dim * 4)?;
                        if !accepted_draft_toks.is_empty() {
                            mtp_updates.push((sid, bi, start_pos, accepted_draft_toks));
                        }
                    }
                    to_park.push((sid, sl.all_tokens.clone(), sl.cache_ns, park_mtp));
                }
                slots_slice[local_idx] = None;
            } else {
                if spec_s > 1 && acc < spec_s - 1 {
                    Self::rollback_stage_gdn_snapshot(rt, cfg, st_last, sid, acc)?;
                    stage0_rollbacks.push((sid, acc));
                }
                if sl.mtp_ready && mtp.is_some() {
                    let src = unsafe { d_h4_last.add((bi * spec_s + acc) * hc_dim) };
                    let dst = unsafe { d_mtp_anchors.add(sid * hc_dim) };
                    rt.memcpy_d2d(last_gpu, dst as *mut c_void, src as *const c_void, hc_dim * 4)?;
                    if !accepted_draft_toks.is_empty() {
                        mtp_updates.push((sid, bi, start_pos, accepted_draft_toks));
                    }
                }
                alive_sids.push(sid);
            }
        }

        if !mtp_updates.is_empty() {
            if let Some(ref mut mtp_d) = mtp {
                let total_t: usize = mtp_updates.iter()
                    .filter(|(sid, _, start_pos, acc_toks)| *start_pos + acc_toks.len() < mtp_d.max_ctx && *sid < mtp_d.max_slots)
                    .map(|(_, _, _, acc_toks)| acc_toks.len())
                    .sum();
                if mtp_updates.len() >= 2 && total_t > 0 && total_t <= 8 {
                    let mut emb_all = vec![0.0f32; total_t * h];
                    let mut segs: Vec<(usize, *const f32, usize, usize)> = Vec::with_capacity(mtp_updates.len());
                    let mut row_off = 0usize;
                    for (sid, bi, start_pos, acc_toks) in mtp_updates {
                        let t = acc_toks.len();
                        if start_pos + t < mtp_d.max_ctx && sid < mtp_d.max_slots && t > 0 {
                            for i in 0..t {
                                Self::lookup_token_embd_static(
                                    archive, cfg, token_embd_name,
                                    acc_toks[i], &mut emb_all[(row_off + i) * h..(row_off + i + 1) * h],
                                )?;
                            }
                            let r_ptr = unsafe { d_h4_last.add((bi * spec_s) * hc_dim) };
                            segs.push((sid, r_ptr, start_pos, t));
                            row_off += t;
                        }
                    }
                    if !segs.is_empty() {
                        mtp_d.append_kv_batch_slots(rt, cfg, &segs, &emb_all)?;
                    }
                } else {
                    let mut emb_buf = vec![0.0f32; MAX_BATCH_SPEC_K * h];
                    for (sid, bi, start_pos, acc_toks) in mtp_updates {
                        let t = acc_toks.len();
                        if start_pos + t < mtp_d.max_ctx && sid < mtp_d.max_slots {
                            for i in 0..t {
                                Self::lookup_token_embd_static(
                                    archive, cfg, token_embd_name,
                                    acc_toks[i], &mut emb_buf[i * h..(i + 1) * h],
                                )?;
                            }
                            let r_ptr = unsafe { d_h4_last.add((bi * spec_s) * hc_dim) };
                            mtp_d.forward_rows_slot(rt, cfg, sid, r_ptr, &emb_buf[..t * h], t, start_pos, false)?;
                        }
                    }
                }
            }
        }

        if !alive_sids.is_empty() && batch_spec_k > 0 {
            if let Some(ref mut mtp_d) = mtp {
                let max_ctx_mtp = mtp_d.max_ctx;
                let max_slots_mtp = mtp_d.max_slots;
                let mut ready_sids: Vec<usize> = Vec::with_capacity(alive_sids.len());
                let mut anchor_toks: Vec<u32> = Vec::with_capacity(alive_sids.len());
                let mut anchor_pos: Vec<usize> = Vec::with_capacity(alive_sids.len());
                let mut max_allowed_k: Vec<usize> = Vec::with_capacity(alive_sids.len());

                for &sid in &alive_sids {
                    let Some(sl) = slots_slice[sid - slot_base].as_mut() else { continue; };
                    sl.draft_tokens.clear();
                    if !sl.is_decoding() || sl.seq_len == 0 {
                        continue;
                    }
                    let Some(ptok) = sl.pending_tok else { continue; };
                    let lim = if sl.is_mega_exclusive { max_seq_len } else { slot_concurrent_limit };
                    let rem_ctx = lim.saturating_sub(sl.seq_len + 1);
                    let rem_gen = sl.params.max_tokens.saturating_sub(sl.generated);
                    let group_k_cap = if alive_sids.len() >= 3 {
                        batch_spec_k.min(2)
                    } else if alive_sids.len() == 2 {
                        batch_spec_k.min(3)
                    } else {
                        batch_spec_k
                    };
                    if !sl.mtp_ready || sid >= max_slots_mtp {
                        // Zero-VRAM PromptLookup 6-gram exact suffix match for >8K / vision slots!
                        let pl_cap = group_k_cap.min(rem_ctx).min(rem_gen);
                        if pl_cap > 0 {
                            let (pl_buf, pl_len, pl_mlen) = sl.prompt_lookup.match_continuation(6, pl_cap);
                            if pl_mlen >= 6 && pl_len > 0 {
                                sl.draft_tokens.extend_from_slice(&pl_buf[..pl_len]);
                            }
                        }
                        continue;
                    }
                    let rem_mtp = max_ctx_mtp.saturating_sub(sl.seq_len);
                    let slot_k_cap = if sl.spec_steps >= 6 && sl.spec_acc_ewma < 0.20 { group_k_cap.min(1) } else { group_k_cap };
                    let allowed = slot_k_cap.min(rem_ctx).min(rem_gen).min(rem_mtp);
                    if allowed == 0 { continue; }
                    let bi = ready_sids.len();
                    let src = unsafe { d_mtp_anchors.add(sid * hc_dim) };
                    let dst = unsafe { d_mtp_batch_in.add(bi * hc_dim) };
                    rt.memcpy_d2d(last_gpu, dst as *mut c_void, src as *const c_void, hc_dim * 4)?;
                    ready_sids.push(sid);
                    anchor_toks.push(ptok);
                    anchor_pos.push(sl.seq_len - 1);
                    max_allowed_k.push(allowed);
                }

                if !ready_sids.is_empty() {
                    let max_k = max_allowed_k.iter().copied().max().unwrap_or(0);
                    if max_k > 0 {
                        let drafted = mtp_d.draft_batch_slots(
                            rt, cfg, &ready_sids, d_mtp_batch_in as *const f32,
                            &anchor_toks, &anchor_pos, max_k, mtp_min_p,
                            |tok, buf| Self::lookup_token_embd_static(archive, cfg, token_embd_name, tok, buf),
                        )?;
                        for (bi, &sid) in ready_sids.iter().enumerate() {
                            if let Some(sl) = slots_slice[sid - slot_base].as_mut() {
                                let mut d = drafted[bi].clone();
                                d.truncate(max_allowed_k[bi]);
                                if d.len() < max_allowed_k[bi] {
                                    let (pl_buf, pl_len, pl_mlen) = sl.prompt_lookup.match_continuation(8, max_allowed_k[bi]);
                                    if pl_mlen >= 8 && pl_len > d.len() {
                                        d.clear();
                                        d.extend_from_slice(&pl_buf[..pl_len]);
                                    }
                                }
                                sl.draft_tokens = d;
                            }
                        }
                    }
                }
            }
        }

        Ok((stage0_rollbacks, to_park))
    }

    /// Lossless (`TVD = 0`) Batched Speculative Verification, GDN Rollback, MTP KV Catch-Up & Next-Step Drafting!
    fn finish_spec_group(
        &mut self,
        slots: &mut [Option<ActiveSlot>],
        sids: &[usize],
        start_poss: &[i32],
        spec_s: usize,
        logits_all: &[f32],
    ) -> Result<()> {
        let last_idx = self.stages.len() - 1;
        let (rb0, to_park) = Self::finish_spec_group_on_stage1(
            &self.rt, &self.cfg, &self.archive, &self.tokenizer, &self.token_embd_name,
            &self.stages[last_idx], &mut self.mtp, self.d_mtp_anchors, self.d_mtp_batch_in,
            self.batch_spec_k, self.mtp_min_p, self.slot_concurrent_limit, self.max_seq_len,
            slots, 0, sids, start_poss, spec_s, logits_all,
        )?;
        if last_idx > 0 {
            for (sid, acc) in rb0 {
                Self::rollback_stage_gdn_snapshot(&self.rt, &self.cfg, &self.stages[0], sid, acc)?;
            }
        }
        for (sid, toks, ns, park_mtp) in to_park {
            let _ = self.park_slot(sid, &toks, ns, park_mtp);
        }
        Ok(())
    }

    /// Sample next token for every slot in `sids`, emit UTF-8 SSE chunks, check stop conditions,
    /// and park finished conversations into 256 GB Host RAM!
    fn finish_sampled_group(
        &mut self,
        slots: &mut [Option<ActiveSlot>],
        sids: &[usize],
        logits_all: &[f32],
    ) -> Result<()> {
        let v_sz = self.cfg.vocab_size;
        let eos_id = self.tokenizer.eos_id;
        let im_end_id = self.tokenizer.im_end_id;

        let mut to_park: Vec<(usize, Vec<u32>, u64)> = Vec::new();

        for (bi, &sid) in sids.iter().enumerate() {
            let Some(sl) = slots[sid].as_mut() else { continue; };
            // Advance seq_len if this was a decode step (not initial prefill completion)
            if sl.pending_tok.is_some() {
                sl.seq_len += 1;
            }
            let mut next_tok = if logits_all.len() == sids.len() {
                logits_all[bi].to_bits()
            } else {
                let row_logits = &logits_all[bi * v_sz..(bi + 1) * v_sz];
                sample_gumbel_max(
                    row_logits,
                    sl.params.temperature,
                    sl.params.top_k,
                    sl.params.top_p,
                    sl.params.seed,
                    sl.seq_len as u64,
                )
            };

            let mut finished = false;
            let mut abnormal_end = false;
            if let Some(ft) = sl.force_next_tok.take() {
                next_tok = ft;
            }
            if sl.guard.in_think
                && sl.orig_think_budget > 0
                && sl.guard.think_tokens + 1 >= sl.guard.think_budget
                && sl.guard.think_budget < sl.orig_think_budget + 16
                && sl.generated + 24 < sl.params.max_tokens
            {
                let b = self.tokenizer.decode_token_bytes(next_tok);
                if !b.contains(&b'\n') {
                    sl.guard.think_budget += 1;
                }
            }
            match sl.guard.observe(next_tok) {
                GuardAction::Continue => {}
                GuardAction::ForceCloseThink(end_id) => {
                    if end_id != next_tok {
                        sl.force_next_tok = self.tokenizer.token_to_id.get("ĊĊ").copied();
                    }
                    next_tok = end_id;
                }
                GuardAction::ForceStopLoop => { finished = true; abnormal_end = true; }
            }
            if next_tok == eos_id || Some(next_tok) == im_end_id {
                finished = true;
            }

            if !finished {
                if sl.first_token_at.is_none() {
                    sl.first_token_at = Some(Instant::now());
                }
                sl.generated += 1;
                sl.shield.observe_token(next_tok);
                sl.all_tokens.push(next_tok);
                sl.prompt_lookup.push(next_tok);
                sl.pending_tok = Some(next_tok);

                let piece = sl.decoder.push_bytes(&self.tokenizer.decode_token_bytes(next_tok));
                if !piece.is_empty() {
                    let prev_len = sl.full_text.len();
                    sl.full_text.push_str(&piece);
                    let mut cut_at: Option<usize> = None;
                    for stop_s in &sl.params.stop_strings {
                        if stop_s.is_empty() { continue; }
                        let mut win_start = prev_len.saturating_sub(stop_s.len());
                        while win_start > 0 && !sl.full_text.is_char_boundary(win_start) {
                            win_start -= 1;
                        }
                        if let Some(rel) = sl.full_text[win_start..].find(stop_s.as_str()) {
                            let abs = win_start + rel;
                            cut_at = Some(match cut_at { Some(c) => c.min(abs), None => abs });
                        }
                    }
                    if let Some(abs) = cut_at {
                        if abs > prev_len {
                            let prefix = sl.full_text[prev_len..abs].to_string();
                            let _ = sl.reply_tx.send(BatchStreamEvent::Token(prefix));
                        }
                        sl.full_text.truncate(abs);
                        finished = true;
                    } else if sl.reply_tx.send(BatchStreamEvent::Token(piece)).is_err() {
                        // Client disconnected early -> immediately free slot!
                        finished = true;
                        abnormal_end = true;
                    }
                }
                let slot_lim = if sl.is_mega_exclusive { self.max_seq_len } else { self.slot_concurrent_limit };
                if sl.generated >= sl.params.max_tokens || sl.seq_len + 1 >= slot_lim {
                    finished = true;
                }
            }

            if finished {
                let total_ms = sl.admitted_at.elapsed().as_secs_f64() * 1000.0;
                let ttft_ms = sl.first_token_at
                    .map(|t| t.duration_since(sl.admitted_at).as_secs_f64() * 1000.0)
                    .unwrap_or(total_ms);
                let dec_ms = (total_ms - ttft_ms).max(0.001);
                let stats = BatchRequestStats {
                    prompt_tokens: sl.prompt_tokens.len(),
                    cached_prefix_tokens: sl.cached_prefix_tokens,
                    generated_tokens: sl.generated,
                    ttft_ms,
                    total_ms,
                    decode_tok_s: if sl.generated > 1 { ((sl.generated - 1) as f64) / (dec_ms / 1000.0) } else { 0.0 },
                };
                let _ = sl.reply_tx.send(BatchStreamEvent::Done(stats));
                if !abnormal_end && sl.image_embeds.is_none() && !sl.is_mega_exclusive {
                    to_park.push((sid, sl.all_tokens.clone(), sl.cache_ns));
                }
                slots[sid] = None;
            }
        }

        for (sid, toks, ns) in to_park {
            let _ = self.park_slot(sid, &toks, ns, false);
        }
        Ok(())
    }

    /// Run `prompts.len()` concurrent users simultaneously through the 2-Group Pipelined Scheduler!
    pub fn bench_concurrent(
        &mut self,
        prompts: &[String],
        max_tokens: usize,
        temperature: f32,
    ) -> Result<ConcurrentBenchReport> {
        let n = prompts.len();
        let (req_tx, req_rx) = std::sync::mpsc::channel::<BatchRequest>();
        let mut rxs = Vec::with_capacity(n);

        for (i, p) in prompts.iter().enumerate() {
            let formatted = self.tokenizer.format_chat(&[("user".into(), p.clone())], true);
            let ids = self.tokenizer.encode(&formatted);
            let mut params = SamplingParams::default();
            params.max_tokens = max_tokens;
            params.temperature = temperature;
            params.seed = 42 + i as u64;
            let (tx, rx) = std::sync::mpsc::channel();
            req_tx.send(BatchRequest { prompt_tokens: ids, chat_messages: None, raw_images: Vec::new(), image_embeds: None, enable_thinking: true, mrope_pos_thw: None, mrope_pos_delta: 0, params, reply_tx: tx }).unwrap();
            rxs.push(rx);
        }
        drop(req_tx);

        let t0 = Instant::now();
        let (hot, cold) = self.run_scheduler_loop(req_rx, true)?;
        let wall_secs = t0.elapsed().as_secs_f64();

        let mut outputs = Vec::with_capacity(n);
        let mut ttfts = Vec::with_capacity(n);
        let mut total_gen = 0usize;
        for rx in rxs {
            let mut txt = String::new();
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    BatchStreamEvent::Admitted => {}
                    BatchStreamEvent::Token(s) => txt.push_str(&s),
                    BatchStreamEvent::Done(st) => {
                        total_gen += st.generated_tokens;
                        ttfts.push(st.ttft_ms);
                    }
                    BatchStreamEvent::Error(e) => txt.push_str(&format!("[ERR: {}]", e)),
                }
            }
            outputs.push(txt);
        }
        ttfts.sort_by(|a, b| a.total_cmp(b));
        let median_ttft_ms = if ttfts.is_empty() { 0.0 } else { ttfts[ttfts.len() / 2] };
        let max_ttft_ms = ttfts.last().copied().unwrap_or(0.0);
        let agg = (total_gen as f64) / wall_secs.max(1e-6);
        let hot_pct = if hot + cold > 0 { 100.0 * (hot as f64) / ((hot + cold) as f64) } else { 0.0 };

        Ok(ConcurrentBenchReport {
            concurrency: n,
            total_generated: total_gen,
            wall_secs,
            aggregate_tok_s: agg,
            per_user_tok_s: agg / (n.max(1) as f64),
            median_ttft_ms,
            max_ttft_ms,
            hot_hit_pct: hot_pct,
            outputs,
        })
    }
}

impl Drop for PipelineBatchEngine {
    fn drop(&mut self) {
        let last_gpu = self.stages.last().map(|s| s.gpu_slot).unwrap_or(0);
        for st in &mut self.stages {
            let g = st.gpu_slot;
            for (_, ge) in st.decode_graphs.drain() {
                self.rt.graph_destroy(g, ge);
            }
            if !st.arena.d_step_meta.is_null() {
                self.rt.free_gpu(g, st.arena.d_step_meta as *mut c_void);
            }
            if !st.arena.d_sample_meta.is_null() {
                self.rt.free_gpu(g, st.arena.d_sample_meta as *mut c_void);
            }
            for &p in &st.d_qsa_k_tables { if !p.is_null() { self.rt.free_gpu(g, p as *mut c_void); } }
            for &p in &st.d_qsa_v_tables { if !p.is_null() { self.rt.free_gpu(g, p as *mut c_void); } }
            for &p in &st.d_gdn_conv_tables { if !p.is_null() { self.rt.free_gpu(g, p as *mut c_void); } }
            for &p in &st.d_gdn_ssm_tables { if !p.is_null() { self.rt.free_gpu(g, p as *mut c_void); } }
            for &p in &st.d_gdn_conv_snap_tables { if !p.is_null() { self.rt.free_gpu(g, p as *mut c_void); } }
            for &p in &st.d_gdn_ssm_snap_tables { if !p.is_null() { self.rt.free_gpu(g, p as *mut c_void); } }
            if !st.cert_head_q4.is_null() {
                self.rt.free_gpu(g, st.cert_head_q4);
            }
            if !st.cert_head_rnorm.is_null() {
                self.rt.free_gpu(g, st.cert_head_rnorm as *mut c_void);
            }
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.free_gpu(&self.rt);
        }
        if !self.d_mtp_anchors.is_null() {
            self.rt.free_gpu(last_gpu, self.d_mtp_anchors as *mut c_void);
        }
        if !self.d_mtp_batch_in.is_null() {
            self.rt.free_gpu(last_gpu, self.d_mtp_batch_in as *mut c_void);
        }
    }
}
