//! QiangDong v1.0.0 — Complete 48-Layer `qwen4exp` (`Qwen3.8-Flash-Next` / `Swift-1.5`) Engine:
//! - Exact 4-stream Gated Residual (`gr_read` / `gr_write` with `hc_*_norm/down/up/inject`)
//! - Exact 12L QSA interleaved `[Q, gate]` split + `sigmoid(gate)` + Q8_0 KV Ring
//! - Exact 36L GDN GGML-layout Conv1D + negative-`ssm_a` DeltaNet recurrence
//! - TRUE Batched Volta `wmma.884` Prefill (`CHUNK = 256..512`, `198 TFLOPS` FP16->FP32)
//! - TRUE Dual-GPU Parity Expert Parallelism (`EP=2`: GPU 0 even experts + GPU 1 odd experts in parallel!)
//! - Dynamic `cudaMemGetInfo()` Greedy Reverse Promotion (fills BOTH V100s to 512 MiB headroom!)
//! - 47-Direction Uncensored Control Vector + O(1) Auto-Shield + Auto-Width Speculative Decoding

use crate::mtp::{DraftTree, MtpDrafter};
use crate::ple::PleNgramTable;
use crate::vision::Qwen3VlVisionEncoder;
use qd_core::{
    ControlVectorConfig, ExclusivePlan, HardwareProfile, QdError, Qwen4ExpConfig, Result,
    SamplingParams, TensorDType,
};
use qd_io::{ControlVectorData, GgufArchive};
use qd_kernels::{CudaRuntime, NumaColdPool, QdColdGpuScratch, QdGroupedMoEPlan, QdHotJob, QdM1HotBatch, QdPrefetchColdBuffers, QdSlotLens16, QdSlotPtrs16, QdSlotPtrs8, QdTreeMeta};
use qd_spec::{sample_gumbel_max, AutoDraftWidth, GuardAction, PromptLookupIndex, SpecMem, SuffixAutomaton, ThinkingGuard};
use qd_tokenizer::{BpeTokenizer, SteeringAutoShield, StreamUtf8Decoder};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

const MAX_PREFILL_CHUNK: usize = 1024;
const MAX_SPEC_BATCH: usize = 8; // 1 anchor token + up to 7 MTP/speculative draft tokens (100% single-pass MT=1..8!)
const VRAM_SAFETY_HEADROOM_BYTES: u64 = 384 * 1024 * 1024; // 384 MiB safety floor per V100 (all scratch pre-allocated!)

const IQ4_NL_LUT_HOST: [i8; 16] = [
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
        // Both use HMMA.884 FP16 x_fp16 mirror (IQ/K kernels switch to HMMA at M>=24)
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
struct GpuTensor {
    ptr: *mut c_void,
    dtype: TensorDType,
    dims: Vec<u64>,
    gpu_slot: usize,
    bytes: usize,
}

unsafe impl Send for GpuTensor {}
unsafe impl Sync for GpuTensor {}

/// Exclusive Parity-Split Hot/Cold MoE Storage (`VRAM ∩ RAM = ∅`)
struct LayerMoEWeights {
    gate_inp: GpuTensor,          // [2560, 512] F32 router
    shexp_gate_inp: GpuTensor,    // [2560] F32 scalar shared-expert gate
    shexp_gate: GpuTensor,        // [2560, 640] (or [2560, 320] on GPU 0 when tp2_trunk)
    shexp_up: GpuTensor,          // [2560, 640] (or [2560, 320] on GPU 0 when tp2_trunk)
    shexp_down: GpuTensor,        // [640, 2560] (or [320, 2560] on GPU 0 when tp2_trunk)
    shexp_gate_inp_g1: Option<GpuTensor>,
    shexp_gate_g1: Option<GpuTensor>,
    shexp_up_g1: Option<GpuTensor>,
    shexp_down_g1: Option<GpuTensor>,
    hot_gate_dtype: TensorDType,
    hot_up_dtype: TensorDType,
    hot_down_dtype: TensorDType,
    gate_exp_bytes: usize,
    up_exp_bytes: usize,
    down_exp_bytes: usize,
    /// `hot_slot_map[e] >= 0` -> index into `hot_*_ptrs`; `-1` -> cold (exclusive in mmap RAM)
    hot_slot_map: Vec<i32>,
    hot_gpu_slot: Vec<u8>, // 0 (even) or 1 (odd)
    hot_gate_ptrs: Vec<*mut c_void>,
    hot_up_ptrs: Vec<*mut c_void>,
    hot_down_ptrs: Vec<*mut c_void>,
    // v8.0 Zero-Sync GPU-resident expert tables (non-null when 100% of all E experts fit in dual-V100 VRAM!)
    d_exp_gate_ptrs: [*mut *const c_void; 2],
    d_exp_up_ptrs: [*mut *const c_void; 2],
    d_exp_down_ptrs: [*mut *const c_void; 2],
    d_exp_gpu_slot: [*mut u8; 2],
    // Adaptive LFU/LRU Dynamic Hot Expert Cache (ZERO extra VRAM, pushes hit rate 77% -> 94%+!)
    slot_owner: Vec<usize>,
    slot_last_tick: Vec<u64>,
    exp_freq: Vec<u32>,
    cache_tick: u64,
    gate_tensor_name: String,
    up_tensor_name: String,
    down_tensor_name: String,
}

struct LayerWeights {
    is_qsa: bool,
    q_proj: Option<GpuTensor>,
    k_proj: Option<GpuTensor>,
    v_proj: Option<GpuTensor>,
    o_proj: Option<GpuTensor>,
    q_norm: Option<GpuTensor>,
    k_norm: Option<GpuTensor>,
    ssm_a: Option<GpuTensor>,
    ssm_alpha: Option<GpuTensor>,
    ssm_beta: Option<GpuTensor>,
    ssm_conv1d: Option<GpuTensor>,
    ssm_dt_bias: Option<GpuTensor>,
    ssm_norm: Option<GpuTensor>,
    // v10.0 Pass #16: Solo TP=2 Dense Trunk GPU 1 Mirrors (half GDN/QSA heads -> 2.0x HBM2 BW!)
    q_proj_g1: Option<GpuTensor>,
    k_proj_g1: Option<GpuTensor>,
    v_proj_g1: Option<GpuTensor>,
    o_proj_g1: Option<GpuTensor>,
    q_norm_g1: Option<GpuTensor>,
    k_norm_g1: Option<GpuTensor>,
    ssm_a_g1: Option<GpuTensor>,
    ssm_alpha_g1: Option<GpuTensor>,
    ssm_beta_g1: Option<GpuTensor>,
    ssm_conv1d_g1: Option<GpuTensor>,
    ssm_dt_bias_g1: Option<GpuTensor>,
    ssm_norm_g1: Option<GpuTensor>,
    // Exact 4-stream Gated Residual (`gr_read` / `gr_write`) weights
    hc_attn_norm: GpuTensor,
    hc_attn_down: GpuTensor,
    hc_attn_up: GpuTensor,
    hc_attn_inject: GpuTensor,
    hc_ffn_norm: GpuTensor,
    hc_ffn_down: GpuTensor,
    hc_ffn_up: GpuTensor,
    hc_ffn_inject: GpuTensor,
    // MoE
    moe: LayerMoEWeights,
    // Optional 47-dim Control Vector direction [2560] F32
    cv_dir: Option<GpuTensor>,
}

/// Per-GPU MoE Execution Scratch Buffers (enables TRUE concurrent Parity EP=2 on GPU 0 + GPU 1!)
struct GpuMoEScratch {
    d_hidden: *mut f32,      // [MAX_PREFILL_CHUNK, H]
    d_gather_x: *mut f32,    // [MAX_PREFILL_CHUNK, H]
    d_gate: *mut f32,        // [MAX_PREFILL_CHUNK, 640]
    d_up: *mut f32,          // [MAX_PREFILL_CHUNK, 640]
    d_act: *mut f32,         // [MAX_PREFILL_CHUNK, 640]
    d_down_out: *mut f32,    // [MAX_PREFILL_CHUNK, H]
    d_accum: *mut f32,       // [MAX_PREFILL_CHUNK, H]
    d_tok_idx: *mut i32,     // [MAX_PREFILL_CHUNK * 10]
    d_tok_w: *mut f32,       // [MAX_PREFILL_CHUNK * 10]
    d_cold_gate: [*mut c_void; 2],
    d_cold_up: [*mut c_void; 2],
    d_cold_down: [*mut c_void; 2],
}

#[derive(Debug, Clone)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub hot_expert_hits: u64,
    pub cold_expert_misses: u64,
    pub gpu0_expert_runs: u64,
    pub gpu1_expert_runs: u64,
    pub spec_drafted: u64,
    pub spec_accepted: u64,
}

#[derive(Debug, Clone)]
pub struct BenchMetrics {
    pub load_secs: f64,
    pub hot_expert_pct: f64,
    pub control_vector_layers: usize,
    pub sample_gen: GenerateStats,
}

pub struct QiangDongEngine {
    pub cfg: Qwen4ExpConfig,
    pub cv_cfg: ControlVectorConfig,
    pub plan: ExclusivePlan,
    pub actual_hot_expert_pct: f64,
    pub archive: GgufArchive,
    pub tokenizer: BpeTokenizer,
    pub rt: CudaRuntime,
    layers: Vec<LayerWeights>,
    token_embd_name: String,
    output_weight: GpuTensor,
    output_weight_g1: Option<GpuTensor>,
    cert_head_q4: [*mut c_void; 2],
    cert_head_rnorm: [*mut f32; 2],
    d_logits_g1: *mut f32,
    lm_head_half_v: usize,
    output_hc_norm: GpuTensor,
    output_hc_down: GpuTensor,
    output_hc_up: GpuTensor,
    // Batched [MAX_PREFILL_CHUNK, ...] activation arenas on GPU 0
    d_h4: *mut f32,          // [M, 10240]
    d_xn: *mut f32,          // [M, 10240]
    d_gr_lo: *mut f32,       // [M, 320]
    d_gr_up: *mut f32,       // [M, 10240]
    d_gr_inj: *mut f32,      // [M, 4]
    d_hidden: *mut f32,      // [M, 2560]
    d_q_full: *mut f32,      // [M, 12288] (QSA [Q,gate] or GDN qkv)
    d_q_cur: *mut f32,       // [M, 6144]
    d_q_gate: *mut f32,      // [M, 6144] (QSA gate or GDN attn_gate)
    d_k: *mut f32,           // [M, 512]  (QSA K or GDN alpha)
    d_v: *mut f32,           // [M, 512]  (QSA V or GDN beta)
    d_conv_out: *mut f32,    // [M, 10240]
    d_attn_out: *mut f32,    // [M, 6144]
    d_sub_out: *mut f32,     // [M, 2560]
    d_router: *mut f32,      // [M, 512]
    d_topk_ids: *mut i32,    // [M, 10]
    d_topk_w: *mut f32,      // [M, 10]
    d_ple_emb: *mut f32,     // [M, 2560]
    d_logits: *mut f32,      // [vocab_size] (ONLY last token computed!)
    d_pos: *mut i32,         // [M]
    d_tree_meta: *mut QdTreeMeta, // v10.0 Pass #17: 128B GPU-resident TreeWY metadata (CUDA-Graph safe!)
    // v10.0 Pass #16: Solo TP=2 Dense Trunk GPU 1 Activation Scratch & Half-States
    tp2_trunk: bool,
    d_q_full_g1: *mut f32,
    d_q_cur_g1: *mut f32,
    d_q_gate_g1: *mut f32,
    d_k_g1: *mut f32,
    d_v_g1: *mut f32,
    d_conv_out_g1: *mut f32,
    d_attn_out_g1: *mut f32,
    d_sub_out_g1: *mut f32,
    d_pos_g1: *mut i32,
    qsa_k_cache_g1: Vec<*mut c_void>,
    qsa_v_cache_g1: Vec<*mut c_void>,
    gdn_conv_states_g1: Vec<*mut f32>,
    gdn_ssm_states_g1: Vec<*mut f32>,
    gdn_step_conv_snap_g1: Vec<Vec<*mut f32>>,
    gdn_step_ssm_snap_g1: Vec<Vec<*mut f32>>,
    // Per-GPU Parity EP=2 MoE Scratch (GPU 0 & GPU 1 execute in TRUE parallel!)
    moe_scratch: Vec<GpuMoEScratch>,
    // Zero-Wait Background Dual-PCIe Cold Expert Layer Prefetch Buffers (64 slots/GPU = 128 total!)
    prefetch_cold: QdPrefetchColdBuffers,
    pref_alloc_gate_bytes: usize,
    pref_alloc_up_bytes: usize,
    pref_alloc_down_bytes: usize,
    // Q8_0 KV Cache (12 QSA layers) & GDN states (36 GDN layers) + 0.14ms D2D Speculative Rollback Snapshots!
    qsa_k_cache: Vec<*mut c_void>,
    qsa_v_cache: Vec<*mut c_void>,
    gdn_conv_states: Vec<*mut f32>,
    gdn_ssm_states: Vec<*mut f32>,
    // v8.0/v10.0 Zero-Replay Step-by-Step GDN Snapshots for M=2..7 Speculative Verify (0.14 ms rollback, 0 target replay!)
    gdn_step_conv_snap: Vec<Vec<*mut f32>>,
    gdn_step_ssm_snap: Vec<Vec<*mut f32>>,
    gdn_snap_fp16: bool,
    max_seq_len: usize,
    max_prefill_chunk: usize,
    live_cv_scale_bits: AtomicU32,
    pub spec_mem: SpecMem,
    // v8.0/v10.0 Per-Layer Multi-Token (M = 1..8) Static Trunk + Pass #25 Router-First Graphed MoE!
    mt_gdn_graphs: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    mt_qsa_pre_graphs: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    mt_qsa_post_graphs: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    mt_shexp_rt_graphs: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    mt_shexp_moe_g0_graphs: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    mt_moe_g1_graphs: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    // v10.0 Pass #16: Solo TP=2 Dual-GPU Per-Layer CUDA Graphs (GPU 0 || GPU 1 concurrent!)
    tp2_gr_attn_g0: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    tp2_gdn_mid_g0: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    tp2_gdn_mid_g1: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    tp2_qsa_pre_g0: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    tp2_qsa_pre_g1: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    tp2_qsa_mid_g0: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    tp2_qsa_mid_g1: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    tp2_ffn_gr_g0: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    tp2_shexp_rt_g0: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    tp2_shexp_g1: [Vec<*mut c_void>; MAX_SPEC_BATCH],
    // v7.0 Dual-Socket NUMA 50/50 Row-Split Cold Expert Pool + Persistent 24C Physical Worker Pool
    numa_cold_pool: Option<NumaColdPool>,
    // v8.0 Native Qwen4Exp MTP Drafter (512 Q2_0 experts 100% VRAM + 106K Full-CJK Draft Vocab!)
    mtp: Option<MtpDrafter>,
    d_mtp_anchor: *mut f32,
    // v8.5 Native Qwen3-VL Vision Encoder (loaded on GPU 0 BEFORE expert promotion when --image / QD_MMPROJ is set!)
    pub vision: Option<Qwen3VlVisionEncoder>,
    // v8.5 Multimodal Vision Embedding Buffer (replaces <|image_pad|> 248056 rows during prefill!)
    pending_image_embeds: Vec<f32>,
    pending_image_cursor: usize,
}

unsafe impl Send for QiangDongEngine {}
unsafe impl Sync for QiangDongEngine {}

impl QiangDongEngine {
    pub fn load<P: AsRef<Path>>(
        model_path: P,
        gpu_ids: &[i32],
        cv_cfg: ControlVectorConfig,
        max_seq_len: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let model_path_ref = model_path.as_ref();
        let archive = GgufArchive::open_auto(model_path_ref, true)?;
        let cfg = archive.extract_qwen4exp_config();
        let tokenizer = BpeTokenizer::from_gguf(&archive)?;
        let rt = CudaRuntime::new(gpu_ids)?;
        let ngpu = gpu_ids.len();

        // Compute MAX expert blob sizes across ALL 48 layers (essential for mixed-quant GSQ-RCO IQ3_S!)
        let mut gate_eb0 = 0usize;
        let mut up_eb0 = 0usize;
        let mut down_eb0 = 0usize;
        let mut total_exp_bytes_all = 0u64;
        for l in 0..cfg.block_count {
            let gi = archive.tensor_info(&format!("blk.{}.ffn_gate_exps.weight", l)).ok_or_else(|| QdError::Format("Missing gate_exps".into()))?;
            let ui = archive.tensor_info(&format!("blk.{}.ffn_up_exps.weight", l)).ok_or_else(|| QdError::Format("Missing up_exps".into()))?;
            let di = archive.tensor_info(&format!("blk.{}.ffn_down_exps.weight", l)).ok_or_else(|| QdError::Format("Missing down_exps".into()))?;
            gate_eb0 = gate_eb0.max(gi.byte_size / cfg.expert_count);
            up_eb0   = up_eb0.max(ui.byte_size / cfg.expert_count);
            down_eb0 = down_eb0.max(di.byte_size / cfg.expert_count);
            total_exp_bytes_all += (gi.byte_size + ui.byte_size + di.byte_size) as u64;
        }
        let avg_exp_bytes = total_exp_bytes_all / ((cfg.block_count * cfg.expert_count) as u64).max(1);
        let ple_bytes = archive.tensor_info("per_layer_token_embd.weight").map(|t| t.byte_size as u64).unwrap_or(0);

        let hw = HardwareProfile { num_gpus: ngpu, ..HardwareProfile::dual_v100_x99_256g() };
        let plan = ExclusivePlan::build(&hw, &cfg, 9 * 1024 * 1024 * 1024, ple_bytes, avg_exp_bytes, max_seq_len.min(262_144), 1_048_576, 128);

        let cv_data = if cv_cfg.enabled {
            cv_cfg.path.as_ref().and_then(|p| if Path::new(p).is_file() { ControlVectorData::load(p).ok() } else { None })
        } else {
            None
        };

        let f32_to_f16_bits = |val: f32| -> u16 {
            let bits = val.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32;
            let mant = bits & 0x7FFFFF;
            if exp == 0xFF {
                return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
            }
            let new_exp = exp - 127 + 15;
            if new_exp >= 31 {
                return sign | 0x7C00;
            }
            if new_exp <= 0 {
                if new_exp < -10 { return sign; }
                let m = (mant | 0x800000) >> (14 - new_exp);
                return sign | (m as u16);
            }
            let round = (mant + 0x1000) >> 13;
            sign | ((new_exp as u16) << 10) | (round as u16)
        };

        let use_q8_soa = std::env::var("QD_Q8_SOA").map(|v| v != "0").unwrap_or(true);
        let use_q6_soa = std::env::var("QD_Q6_SOA").map(|v| v != "0").unwrap_or(true);
        let upload = |name: &str, gpu: usize| -> Result<GpuTensor> {
            let info = archive.tensor_info(name).ok_or_else(|| QdError::Format(format!("Missing tensor {}", name)))?;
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
                return Ok(GpuTensor { ptr: dst_soa, dtype: TensorDType::Q6KSoa, dims: info.dims.clone(), gpu_slot: gpu, bytes: bytes.len() });
            }
            // Volta 128-bit SOA Prepack for all 2D Q8_0 trunk matrices (0 extra VRAM, 3.2x faster __dp4a GEMV!)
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
                return Ok(GpuTensor { ptr, dtype: TensorDType::Q8_0Soa, dims: info.dims.clone(), gpu_slot: gpu, bytes: repacked.len() });
            }
            // Convert BF16 `hc_*_inject.weight` -> F32 (80 KB -> 160 KB, unlocks fused Volta N=4 GR kernels!)
            if info.dtype == TensorDType::BF16 && name.ends_with("_inject.weight") {
                let mut f32_buf = Vec::with_capacity(bytes.len() * 2);
                for ch in bytes.chunks_exact(2) {
                    let v = f32::from_bits((u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16);
                    f32_buf.extend_from_slice(&v.to_le_bytes());
                }
                let ptr = rt.malloc_gpu(gpu, f32_buf.len())?;
                rt.upload_bytes(gpu, ptr, &f32_buf, false)?;
                return Ok(GpuTensor { ptr, dtype: TensorDType::F32, dims: info.dims.clone(), gpu_slot: gpu, bytes: f32_buf.len() });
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
                return Ok(GpuTensor { ptr: dst_soa, dtype: TensorDType::Q8_0Soa, dims: info.dims.clone(), gpu_slot: gpu, bytes: soa_bytes });
            }
            // Convert BF16 `ssm_alpha` / `ssm_beta` -> native Volta F16 (2x faster Split-K=4 FP16 GEMV!)
            if info.dtype == TensorDType::BF16 && (name.ends_with(".ssm_alpha.weight") || name.ends_with(".ssm_beta.weight")) {
                let mut f16_buf = Vec::with_capacity(bytes.len());
                for ch in bytes.chunks_exact(2) {
                    let v = f32::from_bits((u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16);
                    f16_buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
                let ptr = rt.malloc_gpu(gpu, f16_buf.len())?;
                rt.upload_bytes(gpu, ptr, &f16_buf, false)?;
                return Ok(GpuTensor { ptr, dtype: TensorDType::F16, dims: info.dims.clone(), gpu_slot: gpu, bytes: f16_buf.len() });
            }
            // Convert F32 router weights (`ffn_gate_inp`) to FP16 at load time: saves 126 MiB VRAM (+45 hot experts) & 2x faster!
            if info.dtype == TensorDType::F32 && name.ends_with(".ffn_gate_inp.weight") {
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
                return Ok(GpuTensor { ptr, dtype: TensorDType::F16, dims: info.dims.clone(), gpu_slot: gpu, bytes: f16_buf.len() });
            }
            let ptr = rt.malloc_gpu(gpu, bytes.len())?;
            rt.upload_bytes(gpu, ptr, bytes, false)?;
            Ok(GpuTensor { ptr, dtype: info.dtype, dims: info.dims.clone(), gpu_slot: gpu, bytes: bytes.len() })
        };

        let alloc_f32 = |gpu: usize, n: usize| -> Result<*mut f32> {
            let p = rt.malloc_gpu(gpu, n * 4)?;
            rt.memset_zero(gpu, p, n * 4)?;
            Ok(p as *mut f32)
        };

        // v10.0 Pass #16: Optional Solo TP=2 Dense Trunk Split (default OFF on non-P2P QPI Dual-V100 where 96x cross-QPI round-trips cost +4.8 ms; toggle QD_TP2_TRUNK=1 on NVLink/P2P!)
        let want_tp2_trunk = std::env::var("QD_TP2_TRUNK").map(|v| v == "1").unwrap_or(false);
        let tp2_dtypes_ok = (0..cfg.block_count).all(|l| {
            let pfx = format!("blk.{}", l);
            let out_name = if cfg.is_qsa_layer(l) { format!("{}.attn_output.weight", pfx) } else { format!("{}.ssm_out.weight", pfx) };
            let shd_name = format!("{}.ffn_down_shexp.weight", pfx);
            let o_ok = archive.tensor_info(&out_name).map(|i| 1024 % i.dtype.block_elems() == 0).unwrap_or(false);
            let s_ok = archive.tensor_info(&shd_name).map(|i| 320 % i.dtype.block_elems() == 0).unwrap_or(false);
            o_ok && s_ok
        });
        let tp2_trunk = ngpu >= 2
            && want_tp2_trunk
            && tp2_dtypes_ok
            && cfg.head_count == 24
            && cfg.head_count_kv == 2
            && cfg.key_length == 256
            && cfg.ssm_group_count == 16
            && cfg.ssm_time_step_rank == 48
            && cfg.ssm_state_size == 128
            && cfg.shared_ffn_len == 640;

        let upload_rows = |name: &str, gpu: usize, row_ranges: &[(usize, usize)]| -> Result<GpuTensor> {
            let info = archive.tensor_info(name).ok_or_else(|| QdError::Format(format!("Missing tensor {}", name)))?;
            let raw = archive.tensor_bytes(name)?;
            if info.dims.len() == 1 {
                let elem_b = info.dtype.block_bytes();
                let mut out_b = Vec::new();
                let mut total_n = 0usize;
                for &(r0, r1) in row_ranges {
                    out_b.extend_from_slice(&raw[r0 * elem_b..r1 * elem_b]);
                    total_n += r1 - r0;
                }
                let ptr = rt.malloc_gpu(gpu, out_b.len())?;
                rt.upload_bytes(gpu, ptr, &out_b, false)?;
                return Ok(GpuTensor { ptr, dtype: info.dtype, dims: vec![total_n as u64], gpu_slot: gpu, bytes: out_b.len() });
            }
            let k = info.dims[0] as usize;
            let rb = info.dtype.row_bytes(k);
            let total_rows: usize = row_ranges.iter().map(|&(r0, r1)| r1 - r0).sum();
            let mut sliced = Vec::with_capacity(total_rows * rb);
            for &(r0, r1) in row_ranges {
                sliced.extend_from_slice(&raw[r0 * rb..r1 * rb]);
            }
            if use_q6_soa && info.dtype == TensorDType::Q6K && k % 256 == 0 {
                let tmp_q6 = rt.malloc_gpu(gpu, sliced.len())?;
                rt.upload_bytes(gpu, tmp_q6, &sliced, false)?;
                let dst_soa = rt.malloc_gpu(gpu, sliced.len())?;
                rt.q6_k_to_q6_k_soa(gpu, tmp_q6, dst_soa, total_rows, k)?;
                rt.sync_gpu(gpu)?;
                rt.free_gpu(gpu, tmp_q6);
                return Ok(GpuTensor { ptr: dst_soa, dtype: TensorDType::Q6KSoa, dims: vec![k as u64, total_rows as u64], gpu_slot: gpu, bytes: sliced.len() });
            }
            if info.dtype == TensorDType::BF16 && (name.ends_with(".ssm_alpha.weight") || name.ends_with(".ssm_beta.weight")) {
                let mut f16_buf = Vec::with_capacity(sliced.len());
                for ch in sliced.chunks_exact(2) {
                    let v = f32::from_bits((u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16);
                    f16_buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
                let ptr = rt.malloc_gpu(gpu, f16_buf.len())?;
                rt.upload_bytes(gpu, ptr, &f16_buf, false)?;
                return Ok(GpuTensor { ptr, dtype: TensorDType::F16, dims: vec![k as u64, total_rows as u64], gpu_slot: gpu, bytes: f16_buf.len() });
            }
            let ptr = rt.malloc_gpu(gpu, sliced.len())?;
            rt.upload_bytes(gpu, ptr, &sliced, false)?;
            Ok(GpuTensor { ptr, dtype: info.dtype, dims: vec![k as u64, total_rows as u64], gpu_slot: gpu, bytes: sliced.len() })
        };

        let upload_cols = |name: &str, gpu: usize, col_elem_ranges: &[(usize, usize)]| -> Result<GpuTensor> {
            let info = archive.tensor_info(name).ok_or_else(|| QdError::Format(format!("Missing tensor {}", name)))?;
            let raw = archive.tensor_bytes(name)?;
            let k = info.dims[0] as usize;
            let n = info.dims[1] as usize;
            let be = info.dtype.block_elems();
            let bb = info.dtype.block_bytes();
            let src_rb = info.dtype.row_bytes(k);
            let dst_k: usize = col_elem_ranges.iter().map(|&(c0, c1)| c1 - c0).sum();
            let dst_rb = info.dtype.row_bytes(dst_k);
            let mut sliced = Vec::with_capacity(n * dst_rb);
            for r in 0..n {
                let row_slice = &raw[r * src_rb..(r + 1) * src_rb];
                for &(c0, c1) in col_elem_ranges {
                    let b0 = (c0 / be) * bb;
                    let b1 = (c1 / be) * bb;
                    sliced.extend_from_slice(&row_slice[b0..b1]);
                }
            }
            if use_q6_soa && info.dtype == TensorDType::Q6K && dst_k % 256 == 0 {
                let tmp_q6 = rt.malloc_gpu(gpu, sliced.len())?;
                rt.upload_bytes(gpu, tmp_q6, &sliced, false)?;
                let dst_soa = rt.malloc_gpu(gpu, sliced.len())?;
                rt.q6_k_to_q6_k_soa(gpu, tmp_q6, dst_soa, n, dst_k)?;
                rt.sync_gpu(gpu)?;
                rt.free_gpu(gpu, tmp_q6);
                return Ok(GpuTensor { ptr: dst_soa, dtype: TensorDType::Q6KSoa, dims: vec![dst_k as u64, n as u64], gpu_slot: gpu, bytes: sliced.len() });
            }
            let ptr = rt.malloc_gpu(gpu, sliced.len())?;
            rt.upload_bytes(gpu, ptr, &sliced, false)?;
            Ok(GpuTensor { ptr, dtype: info.dtype, dims: vec![dst_k as u64, n as u64], gpu_slot: gpu, bytes: sliced.len() })
        };

        // 1. Upload Output Head + Output Gated Residual + All 48 Layers' Trunk Weights FIRST!
        //    (Then call cudaMemGetInfo() to dynamically promote maximum hot experts into remaining HBM2!)
        let mut output_weight = upload("output.weight", 0)?;
        let output_hc_norm = upload("output_hc_norm.weight", 0)?;
        let output_hc_down = upload("output_hc_down.weight", 0)?;
        let output_hc_up = upload("output_hc_up.weight", 0)?;

        let h = cfg.embedding_length;
        // v11.0 Dynamic Prefill Chunk:
        //   - ctx 8K..128K: 4096-tok single-shot chunk (4x higher expert token reuse in BM=64 HMMA MoE -> 2,186 tok/s!)
        //   - ctx <= 4K or >= 256K: 1024-tok chunk (maximizes GPU 0 ECC=OFF expert share for 153+ tok/s Solo & 512K headroom!)
        let default_m_max = if max_seq_len > 4096 && max_seq_len < 262_144 && !tp2_trunk { 4096 } else { MAX_PREFILL_CHUNK };
        let m_max: usize = std::env::var("QD_MAX_CHUNK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_m_max)
            .clamp(256, 4096);

        // Allocate Batched [m_max, ...] Activations + KV/GDN States BEFORE Expert Promotion!
        // Disjoint-lifetime aliasing saves 700+ MiB VRAM at CHUNK=4096 (and -97 MiB vs v10.5 at CHUNK=1024!):
        //   d_gr_up == d_q_full == d_attn_out == sc0.(gather_x, down_out, gate, up, act)
        //   d_xn    == d_conv_out == d_q_cur == d_ple_emb
        let d_h4 = alloc_f32(0, m_max * 4 * h)?;
        let d_conv_out = alloc_f32(0, m_max * 10240)?;
        let d_xn = d_conv_out;
        let d_gr_lo = alloc_f32(0, m_max * cfg.hc_low_rank)?;
        let d_gr_inj = alloc_f32(0, m_max * 4)?;
        let d_hidden = alloc_f32(0, m_max * h)?;
        let d_q_full = alloc_f32(0, m_max * 12288)?;
        let d_gr_up = d_q_full;
        let d_q_cur = d_conv_out;
        let d_q_gate = alloc_f32(0, m_max * 6144)?;
        let d_k = alloc_f32(0, m_max * 512)?;
        let d_v = alloc_f32(0, m_max * 512)?;
        let d_attn_out = d_q_full;
        let d_sub_out = alloc_f32(0, m_max * h)?;
        let d_router = d_q_gate; // Disjoint: d_q_gate is only alive in GDN/QSA, d_router only in MoE!
        let d_topk_ids = rt.malloc_gpu(0, m_max * cfg.expert_used_count * 8)? as *mut i32;
        let d_topk_w = unsafe { (d_topk_ids as *mut f32).add(m_max * cfg.expert_used_count) };
        let d_ple_emb = d_conv_out;
        let d_logits = alloc_f32(0, MAX_SPEC_BATCH * cfg.vocab_size)?;
        let d_pos = rt.malloc_gpu(0, m_max * 4)? as *mut i32;
        let d_tree_meta = rt.malloc_gpu(0, std::mem::size_of::<QdTreeMeta>())? as *mut QdTreeMeta;
        rt.memset_zero(0, d_tree_meta as *mut c_void, std::mem::size_of::<QdTreeMeta>())?;

        // Allocate Per-GPU Parity EP=2 MoE Scratch Arenas on GPU 0 AND GPU 1!
        let mut moe_scratch = Vec::with_capacity(ngpu);
        let packed_cap = m_max * cfg.expert_used_count;
        for g in 0..ngpu {
            if g == 0 {
                // On GPU 0, d_q_full ([m_max, 12288]) is 100% dead during SharedExpert + MoE -> zero extra VRAM!
                let d_gather_x = d_q_full;
                let d_down_out = unsafe { d_q_full.add(m_max * h) };
                let d_gate = unsafe { d_q_full.add(m_max * 2 * h) };
                let d_up   = unsafe { d_gate.add(m_max * cfg.expert_ffn_len) };
                let d_act  = unsafe { d_up.add(m_max * cfg.expert_ffn_len) };
                moe_scratch.push(GpuMoEScratch {
                    d_hidden,
                    d_gather_x,
                    d_gate,
                    d_up,
                    d_act,
                    d_down_out,
                    d_accum: d_sub_out, // Disjoint: d_sub_out consumed by FFN GR before MoE writes d_accum!
                    d_tok_idx: rt.malloc_gpu(0, packed_cap * 4)? as *mut i32,
                    d_tok_w: alloc_f32(0, packed_cap)?,
                    d_cold_gate: [rt.malloc_gpu(0, gate_eb0 * 2)?, rt.malloc_gpu(0, gate_eb0 * 2)?],
                    d_cold_up: [rt.malloc_gpu(0, up_eb0 * 2)?, rt.malloc_gpu(0, up_eb0 * 2)?],
                    d_cold_down: [rt.malloc_gpu(0, down_eb0 * 2)?, rt.malloc_gpu(0, down_eb0 * 2)?],
                });
            } else {
                let d_gate_up = alloc_f32(g, m_max * 2 * cfg.expert_ffn_len)?;
                moe_scratch.push(GpuMoEScratch {
                    d_hidden: alloc_f32(g, m_max * h)?,
                    d_gather_x: alloc_f32(g, m_max * h)?,
                    d_gate: d_gate_up,
                    d_up: unsafe { d_gate_up.add(m_max * cfg.expert_ffn_len) },
                    d_act: alloc_f32(g, m_max * cfg.expert_ffn_len)?,
                    d_down_out: alloc_f32(g, m_max * h)?,
                    d_accum: alloc_f32(g, m_max * h)?,
                    d_tok_idx: rt.malloc_gpu(g, packed_cap * 4)? as *mut i32,
                    d_tok_w: alloc_f32(g, packed_cap)?,
                    d_cold_gate: [rt.malloc_gpu(g, gate_eb0 * 2)?, rt.malloc_gpu(g, gate_eb0 * 2)?],
                    d_cold_up: [rt.malloc_gpu(g, up_eb0 * 2)?, rt.malloc_gpu(g, up_eb0 * 2)?],
                    d_cold_down: [rt.malloc_gpu(g, down_eb0 * 2)?, rt.malloc_gpu(g, down_eb0 * 2)?],
                });
            }
        }

        // Allocate Zero-Wait Background Dual-PCIe Cold Expert Layer Prefetch Staging ONLY when cold experts may exist!
        // When 100% of experts fit in Dual-V100 HBM2 (e.g. Swift-1.5 IQ3_S), skip dead prefetch buffers (+83 MiB GPU 0 VRAM!).
        let est_all_exp_bytes = (gate_eb0 + up_eb0 + down_eb0) * cfg.expert_count * cfg.block_count;
        let total_vram_est: usize = (0..ngpu)
            .filter_map(|g| rt.mem_info(g).ok().map(|(_, tot)| tot as usize))
            .sum();
        let default_pref = if max_seq_len >= 131_072 || (ngpu >= 2 && est_all_exp_bytes * 100 <= total_vram_est * 75) {
            0usize
        } else {
            46usize
        };
        let pref_slots_per_gpu: usize = std::env::var("QD_PREFETCH_SLOTS")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(default_pref);
        // Enable exact YaRN RoPE scaling automatically when extending past native 256K context (e.g. 512K -> 2.0x!)
        let yarn_scale: f32 = std::env::var("QD_ROPE_SCALE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| if max_seq_len > 262_144 { (max_seq_len as f32) / 262_144.0 } else { 1.0 });
        rt.set_rope_yarn(yarn_scale, 262_144);
        if yarn_scale > 1.0 {
            eprintln!("[QiangDong v1.0.0] 512K YaRN RoPE Scaling ACTIVE: scale={:.2}x (orig_ctx=262144 -> max_ctx={})", yarn_scale, max_seq_len);
        }
        let mut prefetch_cold = QdPrefetchColdBuffers {
            d_gate: [std::ptr::null_mut(); 2],
            d_up: [std::ptr::null_mut(); 2],
            d_down: [std::ptr::null_mut(); 2],
            max_slots_per_gpu: pref_slots_per_gpu as i32,
        };
        let pref_alloc_gate_bytes = pref_slots_per_gpu * gate_eb0;
        let pref_alloc_up_bytes   = pref_slots_per_gpu * up_eb0;
        let pref_alloc_down_bytes = pref_slots_per_gpu * down_eb0;
        if pref_slots_per_gpu > 0 {
            for g in 0..ngpu.min(2) {
                prefetch_cold.d_gate[g] = rt.malloc_gpu(g, pref_alloc_gate_bytes)?;
                prefetch_cold.d_up[g]   = rt.malloc_gpu(g, pref_alloc_up_bytes)?;
                prefetch_cold.d_down[g] = rt.malloc_gpu(g, pref_alloc_down_bytes)?;
            }
        }

        // Q8_0 KV Cache (12 QSA layers) + GDN states (36 GDN layers)
        let kv_heads_per_gpu = if tp2_trunk { cfg.head_count_kv / 2 } else { cfg.head_count_kv };
        let gdn_c_per_gpu = if tp2_trunk { 5120 } else { 10240 };
        let gdn_v_per_gpu = if tp2_trunk { cfg.ssm_time_step_rank / 2 } else { cfg.ssm_time_step_rank };
        let q8_kv_bytes = max_seq_len * kv_heads_per_gpu * (cfg.key_length / 32) * 34;
        let mut qsa_k_cache = Vec::with_capacity(cfg.num_qsa_layers());
        let mut qsa_v_cache = Vec::with_capacity(cfg.num_qsa_layers());
        let mut qsa_k_cache_g1 = Vec::new();
        let mut qsa_v_cache_g1 = Vec::new();
        for _ in 0..cfg.num_qsa_layers() {
            let kc = rt.malloc_gpu(0, q8_kv_bytes)?;
            let vc = rt.malloc_gpu(0, q8_kv_bytes)?;
            rt.memset_zero(0, kc, q8_kv_bytes)?;
            rt.memset_zero(0, vc, q8_kv_bytes)?;
            qsa_k_cache.push(kc);
            qsa_v_cache.push(vc);
            if tp2_trunk {
                let kc1 = rt.malloc_gpu(1, q8_kv_bytes)?;
                let vc1 = rt.malloc_gpu(1, q8_kv_bytes)?;
                rt.memset_zero(1, kc1, q8_kv_bytes)?;
                rt.memset_zero(1, vc1, q8_kv_bytes)?;
                qsa_k_cache_g1.push(kc1);
                qsa_v_cache_g1.push(vc1);
            }
        }
        let mut gdn_conv_states = Vec::with_capacity(cfg.num_gdn_layers());
        let mut gdn_ssm_states = Vec::with_capacity(cfg.num_gdn_layers());
        let mut gdn_conv_states_g1 = Vec::new();
        let mut gdn_ssm_states_g1 = Vec::new();
        for _ in 0..cfg.num_gdn_layers() {
            gdn_conv_states.push(alloc_f32(0, (cfg.ssm_conv_kernel - 1) * gdn_c_per_gpu)?);
            gdn_ssm_states.push(alloc_f32(0, gdn_v_per_gpu * cfg.ssm_state_size * cfg.ssm_state_size)?);
            if tp2_trunk {
                gdn_conv_states_g1.push(alloc_f32(1, (cfg.ssm_conv_kernel - 1) * gdn_c_per_gpu)?);
                gdn_ssm_states_g1.push(alloc_f32(1, gdn_v_per_gpu * cfg.ssm_state_size * cfg.ssm_state_size)?);
            }
        }
        let max_spec_snaps = if max_seq_len >= 262_144 { 4 } else { MAX_SPEC_BATCH - 1 };
        let gdn_snap_fp16 = !tp2_trunk && std::env::var("QD_GDN_SNAP_FP16").map(|v| v != "0").unwrap_or(true);
        let mut gdn_step_conv_snap = Vec::with_capacity(max_spec_snaps);
        let mut gdn_step_ssm_snap = Vec::with_capacity(max_spec_snaps);
        let mut gdn_step_conv_snap_g1 = Vec::new();
        let mut gdn_step_ssm_snap_g1 = Vec::new();
        let ssm_snap_elems = gdn_v_per_gpu * cfg.ssm_state_size * cfg.ssm_state_size;
        let ssm_snap_bytes = if gdn_snap_fp16 { ssm_snap_elems * 2 } else { ssm_snap_elems * 4 };
        for _ in 0..max_spec_snaps {
            let mut cs = Vec::with_capacity(cfg.num_gdn_layers());
            let mut ss = Vec::with_capacity(cfg.num_gdn_layers());
            let mut cs1 = Vec::new();
            let mut ss1 = Vec::new();
            for _ in 0..cfg.num_gdn_layers() {
                cs.push(alloc_f32(0, (cfg.ssm_conv_kernel - 1) * gdn_c_per_gpu)?);
                let sp = rt.malloc_gpu(0, ssm_snap_bytes)?;
                rt.memset_zero(0, sp, ssm_snap_bytes)?;
                ss.push(sp as *mut f32);
                if tp2_trunk {
                    cs1.push(alloc_f32(1, (cfg.ssm_conv_kernel - 1) * gdn_c_per_gpu)?);
                    ss1.push(alloc_f32(1, ssm_snap_elems)?);
                }
            }
            gdn_step_conv_snap.push(cs);
            gdn_step_ssm_snap.push(ss);
            if tp2_trunk {
                gdn_step_conv_snap_g1.push(cs1);
                gdn_step_ssm_snap_g1.push(ss1);
            }
        }
        let (d_q_full_g1, d_q_cur_g1, d_q_gate_g1, d_k_g1, d_v_g1, d_conv_out_g1, d_attn_out_g1, d_sub_out_g1, d_pos_g1) = if tp2_trunk {
            (
                alloc_f32(1, m_max * 6144)?,
                alloc_f32(1, m_max * 3072)?,
                alloc_f32(1, m_max * 3072)?,
                alloc_f32(1, m_max * 256)?,
                alloc_f32(1, m_max * 256)?,
                alloc_f32(1, m_max * 5120)?,
                alloc_f32(1, m_max * 3072)?,
                alloc_f32(1, m_max * h)?,
                rt.malloc_gpu(1, m_max * 4)? as *mut i32,
            )
        } else {
            (
                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
            )
        };
        let d_mtp_anchor = alloc_f32(0, cfg.hc_count * h)?;

        // Upload Trunk Weights for All 48 Layers FIRST
        let gdn_qkv_r0: &[(usize, usize)] = &[(0, 1024), (2048, 3072), (4096, 5120), (6144, 7168), (8192, 9216)];
        let gdn_qkv_r1: &[(usize, usize)] = &[(1024, 2048), (3072, 4096), (5120, 6144), (7168, 8192), (9216, 10240)];
        let gdn_v_r0: &[(usize, usize)]   = &[(0, 1024), (2048, 3072), (4096, 5120)];
        let gdn_v_r1: &[(usize, usize)]   = &[(1024, 2048), (3072, 4096), (5120, 6144)];
        let gdn_h_r0: &[(usize, usize)]   = &[(0, 8), (16, 24), (32, 40)];
        let gdn_h_r1: &[(usize, usize)]   = &[(8, 16), (24, 32), (40, 48)];

        let mut layers = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            let is_qsa = cfg.is_qsa_layer(l);
            let pfx = format!("blk.{}", l);
            let (q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, ssm_a, ssm_alpha, ssm_beta, ssm_conv1d, ssm_dt_bias, ssm_norm,
                 q_proj_g1, k_proj_g1, v_proj_g1, o_proj_g1, q_norm_g1, k_norm_g1, ssm_a_g1, ssm_alpha_g1, ssm_beta_g1, ssm_conv1d_g1, ssm_dt_bias_g1, ssm_norm_g1) =
                if is_qsa {
                    if tp2_trunk {
                        (
                            Some(upload_rows(&format!("{}.attn_q.weight", pfx), 0, &[(0, 6144)])?),
                            Some(upload_rows(&format!("{}.attn_k.weight", pfx), 0, &[(0, 256)])?),
                            Some(upload_rows(&format!("{}.attn_v.weight", pfx), 0, &[(0, 256)])?),
                            Some(upload_cols(&format!("{}.attn_output.weight", pfx), 0, &[(0, 3072)])?),
                            Some(upload(&format!("{}.attn_q_norm.weight", pfx), 0)?),
                            Some(upload(&format!("{}.attn_k_norm.weight", pfx), 0)?),
                            None, None, None, None, None, None,
                            Some(upload_rows(&format!("{}.attn_q.weight", pfx), 1, &[(6144, 12288)])?),
                            Some(upload_rows(&format!("{}.attn_k.weight", pfx), 1, &[(256, 512)])?),
                            Some(upload_rows(&format!("{}.attn_v.weight", pfx), 1, &[(256, 512)])?),
                            Some(upload_cols(&format!("{}.attn_output.weight", pfx), 1, &[(3072, 6144)])?),
                            Some(upload(&format!("{}.attn_q_norm.weight", pfx), 1)?),
                            Some(upload(&format!("{}.attn_k_norm.weight", pfx), 1)?),
                            None, None, None, None, None, None,
                        )
                    } else {
                        (
                            Some(upload(&format!("{}.attn_q.weight", pfx), 0)?),
                            Some(upload(&format!("{}.attn_k.weight", pfx), 0)?),
                            Some(upload(&format!("{}.attn_v.weight", pfx), 0)?),
                            Some(upload(&format!("{}.attn_output.weight", pfx), 0)?),
                            Some(upload(&format!("{}.attn_q_norm.weight", pfx), 0)?),
                            Some(upload(&format!("{}.attn_k_norm.weight", pfx), 0)?),
                            None, None, None, None, None, None,
                            None, None, None, None, None, None,
                            None, None, None, None, None, None,
                        )
                    }
                } else if tp2_trunk {
                    (
                        Some(upload_rows(&format!("{}.attn_qkv.weight", pfx), 0, gdn_qkv_r0)?),
                        Some(upload_rows(&format!("{}.attn_gate.weight", pfx), 0, gdn_v_r0)?),
                        None,
                        Some(upload_cols(&format!("{}.ssm_out.weight", pfx), 0, gdn_v_r0)?),
                        None, None,
                        Some(upload_rows(&format!("{}.ssm_a", pfx), 0, gdn_h_r0)?),
                        Some(upload_rows(&format!("{}.ssm_alpha.weight", pfx), 0, gdn_h_r0)?),
                        Some(upload_rows(&format!("{}.ssm_beta.weight", pfx), 0, gdn_h_r0)?),
                        Some(upload_rows(&format!("{}.ssm_conv1d.weight", pfx), 0, gdn_qkv_r0)?),
                        Some(upload_rows(&format!("{}.ssm_dt.bias", pfx), 0, gdn_h_r0)?),
                        Some(upload(&format!("{}.ssm_norm.weight", pfx), 0)?),
                        Some(upload_rows(&format!("{}.attn_qkv.weight", pfx), 1, gdn_qkv_r1)?),
                        Some(upload_rows(&format!("{}.attn_gate.weight", pfx), 1, gdn_v_r1)?),
                        None,
                        Some(upload_cols(&format!("{}.ssm_out.weight", pfx), 1, gdn_v_r1)?),
                        None, None,
                        Some(upload_rows(&format!("{}.ssm_a", pfx), 1, gdn_h_r1)?),
                        Some(upload_rows(&format!("{}.ssm_alpha.weight", pfx), 1, gdn_h_r1)?),
                        Some(upload_rows(&format!("{}.ssm_beta.weight", pfx), 1, gdn_h_r1)?),
                        Some(upload_rows(&format!("{}.ssm_conv1d.weight", pfx), 1, gdn_qkv_r1)?),
                        Some(upload_rows(&format!("{}.ssm_dt.bias", pfx), 1, gdn_h_r1)?),
                        Some(upload(&format!("{}.ssm_norm.weight", pfx), 1)?),
                    )
                } else {
                    (
                        Some(upload(&format!("{}.attn_qkv.weight", pfx), 0)?),
                        Some(upload(&format!("{}.attn_gate.weight", pfx), 0)?),
                        None,
                        Some(upload(&format!("{}.ssm_out.weight", pfx), 0)?),
                        None, None,
                        Some(upload(&format!("{}.ssm_a", pfx), 0)?),
                        Some(upload(&format!("{}.ssm_alpha.weight", pfx), 0)?),
                        Some(upload(&format!("{}.ssm_beta.weight", pfx), 0)?),
                        Some(upload(&format!("{}.ssm_conv1d.weight", pfx), 0)?),
                        Some(upload(&format!("{}.ssm_dt.bias", pfx), 0)?),
                        Some(upload(&format!("{}.ssm_norm.weight", pfx), 0)?),
                        None, None, None, None, None, None,
                        None, None, None, None, None, None,
                    )
                };

            let hc_attn_norm = upload(&format!("{}.hc_attn_norm.weight", pfx), 0)?;
            let hc_attn_down = upload(&format!("{}.hc_attn_down.weight", pfx), 0)?;
            let hc_attn_up = upload(&format!("{}.hc_attn_up.weight", pfx), 0)?;
            let hc_attn_inject = upload(&format!("{}.hc_attn_inject.weight", pfx), 0)?;
            let hc_ffn_norm = upload(&format!("{}.hc_ffn_norm.weight", pfx), 0)?;
            let hc_ffn_down = upload(&format!("{}.hc_ffn_down.weight", pfx), 0)?;
            let hc_ffn_up = upload(&format!("{}.hc_ffn_up.weight", pfx), 0)?;
            let hc_ffn_inject = upload(&format!("{}.hc_ffn_inject.weight", pfx), 0)?;

            let gate_inp = upload(&format!("{}.ffn_gate_inp.weight", pfx), 0)?;
            let (shexp_gate_inp, shexp_gate, shexp_up, shexp_down, shexp_gate_inp_g1, shexp_gate_g1, shexp_up_g1, shexp_down_g1) = if tp2_trunk {
                (
                    upload(&format!("{}.ffn_gate_inp_shexp.weight", pfx), 0)?,
                    upload_rows(&format!("{}.ffn_gate_shexp.weight", pfx), 0, &[(0, 320)])?,
                    upload_rows(&format!("{}.ffn_up_shexp.weight", pfx), 0, &[(0, 320)])?,
                    upload_cols(&format!("{}.ffn_down_shexp.weight", pfx), 0, &[(0, 320)])?,
                    Some(upload(&format!("{}.ffn_gate_inp_shexp.weight", pfx), 1)?),
                    Some(upload_rows(&format!("{}.ffn_gate_shexp.weight", pfx), 1, &[(320, 640)])?),
                    Some(upload_rows(&format!("{}.ffn_up_shexp.weight", pfx), 1, &[(320, 640)])?),
                    Some(upload_cols(&format!("{}.ffn_down_shexp.weight", pfx), 1, &[(320, 640)])?),
                )
            } else {
                (
                    upload(&format!("{}.ffn_gate_inp_shexp.weight", pfx), 0)?,
                    upload(&format!("{}.ffn_gate_shexp.weight", pfx), 0)?,
                    upload(&format!("{}.ffn_up_shexp.weight", pfx), 0)?,
                    upload(&format!("{}.ffn_down_shexp.weight", pfx), 0)?,
                    None, None, None, None,
                )
            };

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
                        let p = rt.malloc_gpu(0, b.len()).ok()?;
                        rt.upload_bytes(0, p, b, false).ok()?;
                        Some(GpuTensor { ptr: p, dtype: TensorDType::F32, dims: vec![v.len() as u64], gpu_slot: 0, bytes: b.len() })
                    })
                } else {
                    None
                }
            });

            layers.push(LayerWeights {
                is_qsa,
                q_proj, k_proj, v_proj, o_proj, q_norm, k_norm,
                ssm_a, ssm_alpha, ssm_beta, ssm_conv1d, ssm_dt_bias, ssm_norm,
                q_proj_g1, k_proj_g1, v_proj_g1, o_proj_g1, q_norm_g1, k_norm_g1,
                ssm_a_g1, ssm_alpha_g1, ssm_beta_g1, ssm_conv1d_g1, ssm_dt_bias_g1, ssm_norm_g1,
                hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject,
                hc_ffn_norm, hc_ffn_down, hc_ffn_up, hc_ffn_inject,
                moe: LayerMoEWeights {
                    gate_inp, shexp_gate_inp, shexp_gate, shexp_up, shexp_down,
                    shexp_gate_inp_g1, shexp_gate_g1, shexp_up_g1, shexp_down_g1,
                    hot_gate_dtype: gi.dtype,
                    hot_up_dtype: ui.dtype,
                    hot_down_dtype: di.dtype,
                    gate_exp_bytes: gi.byte_size / cfg.expert_count,
                    up_exp_bytes: ui.byte_size / cfg.expert_count,
                    down_exp_bytes: di.byte_size / cfg.expert_count,
                    hot_slot_map: vec![-1i32; cfg.expert_count],
                    hot_gpu_slot: Vec::new(),
                    hot_gate_ptrs: Vec::new(),
                    hot_up_ptrs: Vec::new(),
                    hot_down_ptrs: Vec::new(),
                    d_exp_gate_ptrs: [std::ptr::null_mut(); 2],
                    d_exp_up_ptrs: [std::ptr::null_mut(); 2],
                    d_exp_down_ptrs: [std::ptr::null_mut(); 2],
                    d_exp_gpu_slot: [std::ptr::null_mut(); 2],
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

        // 1.5 Load Native Qwen4Exp MTP Drafter on GPU 0 BEFORE Dynamic Expert Promotion
        //     (Auto-discovers `mtp-q2_0.gguf` + Full-CJK 55,328-Han `draft_vocab.bin`! Set QD_MTP=0 to disable.)
        let mtp_enabled = std::env::var("QD_MTP").map(|v| v != "0").unwrap_or(true);
        let mtp = if mtp_enabled {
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
            if let Some(mp) = mtp_path {
                // Cap MTP's own KV cache at 64K (68 MiB) so 512K main context keeps 100% experts in VRAM + MTP works up to 64K!
                let mtp_ctx = max_seq_len.min(65_536);
                match MtpDrafter::load(
                    &rt, 0, &cfg, &mp, vocab_path.as_deref(),
                    output_weight.ptr, output_weight.dtype, mtp_ctx, Some(&tokenizer),
                ) {
                    Ok(d) => Some(d),
                    Err(e) => {
                        eprintln!("[MTP] Warning: failed to load {}: {}", mp.display(), e);
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        // 1.55 v10.0 Pass #10: Solo TP=2 50/50 Row-Split Q6_K_SOA LM Head across GPU 0 & GPU 1!
        // Cuts 248,320-row LM_HEAD latency in half (-0.63 ms/step) AND frees 260 MiB VRAM on GPU 0!
        let want_tp2_lmh = std::env::var("QD_TP2_LMH").map(|v| v != "0").unwrap_or(true);
        let mtp_safe_split = mtp.as_ref().map(|m| m.owns_draft_head()).unwrap_or(true);
        let (output_weight_g1, d_logits_g1, lm_head_half_v) = if ngpu >= 2
            && want_tp2_lmh
            && mtp_safe_split
            && output_weight.dtype == TensorDType::Q6KSoa
            && cfg.vocab_size % 2 == 0
            && h % 256 == 0
        {
            let v0 = (((cfg.vocab_size * 53) / 100) & !15).max(16).min(cfg.vocab_size - 16);
            let v1 = cfg.vocab_size - v0;
            let raw_out = archive.tensor_bytes("output.weight")?;
            let row_bytes = raw_out.len() / cfg.vocab_size;
            let b0 = v0 * row_bytes;
            let b1 = v1 * row_bytes;
            rt.free_gpu(0, output_weight.ptr);
            let tmp0 = rt.malloc_gpu(0, b0)?;
            let tmp1 = rt.malloc_gpu(1, b1)?;
            rt.upload_bytes(0, tmp0, &raw_out[..b0], false)?;
            rt.upload_bytes(1, tmp1, &raw_out[b0..b0 + b1], false)?;
            let dst0 = rt.malloc_gpu(0, b0)?;
            let dst1 = rt.malloc_gpu(1, b1)?;
            rt.q6_k_to_q6_k_soa(0, tmp0, dst0, v0, h)?;
            rt.q6_k_to_q6_k_soa(1, tmp1, dst1, v1, h)?;
            rt.sync_all()?;
            rt.free_gpu(0, tmp0);
            rt.free_gpu(1, tmp1);
            output_weight = GpuTensor {
                ptr: dst0,
                dtype: TensorDType::Q6KSoa,
                dims: vec![h as u64, v0 as u64],
                gpu_slot: 0,
                bytes: b0,
            };
            let ow1 = GpuTensor {
                ptr: dst1,
                dtype: TensorDType::Q6KSoa,
                dims: vec![h as u64, v1 as u64],
                gpu_slot: 1,
                bytes: b1,
            };
            let dl1 = alloc_f32(1, MAX_SPEC_BATCH * v1)?;
            (Some(ow1), dl1, v0)
        } else {
            (None, std::ptr::null_mut(), cfg.vocab_size)
        };

        // 1.6 Load Native Qwen3-VL Vision Encoder BEFORE Dynamic Expert Promotion if requested (`--image` / `QD_MMPROJ`)!
        let want_vision = std::env::var("QD_LOAD_VISION").map(|v| v == "1").unwrap_or(false)
            || std::env::var_os("QD_MMPROJ").is_some();
        let vision = if want_vision {
            if let Some(vp) = Qwen3VlVisionEncoder::auto_discover(model_path_ref) {
                match Qwen3VlVisionEncoder::load(&rt, 0, &vp) {
                    Ok(v) => Some(v),
                    Err(e) => {
                        eprintln!("[Vision] Warning: failed to load {}: {}", vp.display(), e);
                        None
                    }
                }
            } else {
                eprintln!("[Vision] Warning: vision requested but mmproj GGUF not found");
                None
            }
        } else {
            None
        };

        // 2. DYNAMIC `cudaMemGetInfo()` GREEDY REVERSE PROMOTION (inspired by muse-glimmer Patch 0003 + capy-flash Parity Split!)
        //    Fill BOTH V100 GPUs right up to VRAM_SAFETY_HEADROOM_BYTES (640 MiB):
        //    GPU 0 gets EVEN hot experts (e = 0,2,4,...) & GPU 1 gets ODD hot experts (e = 1,3,5,...)
        //    PLUS GPU 1 also promotes extra even experts if GPU 0 hits headroom first!
        let mut free_per_gpu = vec![0u64; ngpu];
        for g in 0..ngpu {
            let (free_b, _) = rt.mem_info(g)?;
            free_per_gpu[g] = free_b.saturating_sub(VRAM_SAFETY_HEADROOM_BYTES);
        }

        // Compute per-layer parity expert budget from exact measured free HBM2
        let all_exp_bytes_exact: u64 = layers.iter().map(|lw| {
            ((lw.moe.gate_exp_bytes + lw.moe.up_exp_bytes + lw.moe.down_exp_bytes) * cfg.expert_count) as u64
        }).sum();
        let total_free_hbm2: u64 = free_per_gpu.iter().sum();
        let all_fit_vram = all_exp_bytes_exact <= total_free_hbm2;
        let mut total_promoted = 0usize;
        for l in 0..cfg.block_count {
            let rem_exp_bytes: u64 = if all_fit_vram {
                layers[l..].iter().map(|lw| {
                    ((lw.moe.gate_exp_bytes + lw.moe.up_exp_bytes + lw.moe.down_exp_bytes) * cfg.expert_count) as u64
                }).sum()
            } else {
                0
            };
            let moe = &mut layers[l].moe;
            let eb_total = (moe.gate_exp_bytes + moe.up_exp_bytes + moe.down_exp_bytes) as u64;
            let rem_layers = (cfg.block_count - l) as u64;

            let g_raw = archive.tensor_bytes(&moe.gate_tensor_name)?;
            let u_raw = archive.tensor_bytes(&moe.up_tensor_name)?;
            let d_raw = archive.tensor_bytes(&moe.down_tensor_name)?;

            // When 100% of all experts fit across both V100s (e.g. Swift-1.5 IQ3_S!), guarantee 512/512
            // per layer with balanced ~50/50 parity split (even -> GPU0 up to budget, odd + overflow -> GPU1)!
            let (g0_cap, g1_cap) = if all_fit_vram {
                let g0_max = (free_per_gpu[0] / eb_total) as usize;
                let g1_max = if ngpu >= 2 { (free_per_gpu[1] / eb_total) as usize } else { 0 };
                // Keep GPU 0 / GPU 1 asymmetrically balanced (~55.5%/44.5% matches GPU0 795 GB/s ECC=OFF vs GPU1 720 GB/s ECC=ON + relay skew!)
                let target_g0_frac: f64 = std::env::var("QD_G0_EXP_FRAC")
                    .ok().and_then(|s| s.parse().ok()).unwrap_or(0.555);
                let g0_share = if ngpu >= 2 && rem_exp_bytes > 0 {
                    let frac = (free_per_gpu[0] as f64) / (rem_exp_bytes as f64);
                    ((cfg.expert_count as f64) * frac.min(target_g0_frac)).floor() as usize
                } else {
                    cfg.expert_count
                };
                let c0 = g0_share.min(g0_max);
                let c1 = (cfg.expert_count - c0).min(g1_max);
                let c0_final = (cfg.expert_count - c1).min(g0_max);
                (c0_final, c1)
            } else {
                let c0 = ((free_per_gpu[0] / rem_layers) / eb_total) as usize;
                let c1 = if ngpu >= 2 { ((free_per_gpu[1] / rem_layers) / eb_total) as usize } else { 0 };
                (c0, c1)
            };

            let mut g0_list: Vec<usize> = Vec::with_capacity(g0_cap);
            let mut g1_list: Vec<usize> = Vec::with_capacity(g1_cap);
            for e in 0..cfg.expert_count {
                if (e & 1) == 0 {
                    if g0_list.len() < g0_cap {
                        g0_list.push(e);
                    } else if ngpu >= 2 && g1_list.len() < g1_cap {
                        // Overflow even experts to GPU 1's massive free HBM2 (30+ GiB!)
                        g1_list.push(e);
                    }
                } else if ngpu >= 2 && g1_list.len() < g1_cap {
                    g1_list.push(e);
                } else if g0_list.len() < g0_cap {
                    g0_list.push(e);
                }
            }

            for (gpu_slot, list) in [(0usize, &g0_list), (1usize, &g1_list)] {
                if gpu_slot >= ngpu || list.is_empty() { continue; }
                let cnt = list.len();
                let gp = rt.malloc_gpu(gpu_slot, cnt * moe.gate_exp_bytes)?;
                let up = rt.malloc_gpu(gpu_slot, cnt * moe.up_exp_bytes)?;
                let dp = rt.malloc_gpu(gpu_slot, cnt * moe.down_exp_bytes)?;
                for (i, &e) in list.iter().enumerate() {
                    let g_dst = unsafe { (gp as *mut u8).add(i * moe.gate_exp_bytes) as *mut c_void };
                    let u_dst = unsafe { (up as *mut u8).add(i * moe.up_exp_bytes) as *mut c_void };
                    let d_dst = unsafe { (dp as *mut u8).add(i * moe.down_exp_bytes) as *mut c_void };
                    rt.upload_bytes(gpu_slot, g_dst, &g_raw[e * moe.gate_exp_bytes..(e + 1) * moe.gate_exp_bytes], true)?;
                    rt.upload_bytes(gpu_slot, u_dst, &u_raw[e * moe.up_exp_bytes..(e + 1) * moe.up_exp_bytes], true)?;
                    rt.upload_bytes(gpu_slot, d_dst, &d_raw[e * moe.down_exp_bytes..(e + 1) * moe.down_exp_bytes], true)?;
                    let slot = moe.hot_gate_ptrs.len();
                    moe.hot_slot_map[e] = slot as i32;
                    moe.hot_gpu_slot.push(gpu_slot as u8);
                    moe.hot_gate_ptrs.push(g_dst);
                    moe.hot_up_ptrs.push(u_dst);
                    moe.hot_down_ptrs.push(d_dst);
                    moe.slot_owner.push(e);
                    moe.slot_last_tick.push(0);
                }
                free_per_gpu[gpu_slot] = free_per_gpu[gpu_slot].saturating_sub((cnt as u64) * eb_total);
                total_promoted += cnt;
            }

            // Disabled by default: AoS IQ2_S/IQ3_XXS/IQ3_S preserves single-cacheline locality on Volta HBM2.
            let want_iq_soa = std::env::var("QD_IQ_SOA").map(|v| v == "1").unwrap_or(false);
            let can_iq_soa = want_iq_soa
                && moe.hot_slot_map.iter().all(|&s| s >= 0)
                && moe.hot_gate_dtype == moe.hot_up_dtype
                && matches!(moe.hot_gate_dtype, TensorDType::IQ2S | TensorDType::IQ3XXS | TensorDType::IQ3S)
                && cfg.embedding_length == 2560
                && (cfg.expert_ffn_len & 31) == 0;
            if can_iq_soa {
                rt.sync_all()?;
                let src_dt = moe.hot_gate_dtype;
                for (gpu_slot, list) in [(0usize, &g0_list), (1usize, &g1_list)] {
                    if gpu_slot >= ngpu || list.is_empty() { continue; }
                    let first_slot = moe.hot_slot_map[list[0]] as usize;
                    let gp_base = moe.hot_gate_ptrs[first_slot];
                    let up_base = moe.hot_up_ptrs[first_slot];
                    rt.repack_iq_experts_soa(gpu_slot, src_dt, gp_base, list.len(), cfg.expert_ffn_len, cfg.embedding_length)?;
                    rt.repack_iq_experts_soa(gpu_slot, src_dt, up_base, list.len(), cfg.expert_ffn_len, cfg.embedding_length)?;
                }
                let dst_dt = match src_dt {
                    TensorDType::IQ2S => TensorDType::IQ2SSoa,
                    TensorDType::IQ3XXS => TensorDType::IQ3XXSSoa,
                    TensorDType::IQ3S => TensorDType::IQ3SSoa,
                    other => other,
                };
                moe.hot_gate_dtype = dst_dt;
                moe.hot_up_dtype = dst_dt;
            }

            // If 100% of all E experts of layer `l` are VRAM-resident (e.g. Swift-1.5 IQ3_S!),
            // upload tiny 12.5 KB pointer tables to GPU 0 & GPU 1 for ZERO-SYNC GPU-built grouped MoE!
            if moe.hot_slot_map.iter().all(|&s| s >= 0) {
                let e_cnt = cfg.expert_count;
                let mut g_ptrs = vec![std::ptr::null::<c_void>(); e_cnt];
                let mut u_ptrs = vec![std::ptr::null::<c_void>(); e_cnt];
                let mut d_ptrs = vec![std::ptr::null::<c_void>(); e_cnt];
                let mut g_slots = vec![0u8; e_cnt];
                for e in 0..e_cnt {
                    let s = moe.hot_slot_map[e] as usize;
                    g_ptrs[e] = moe.hot_gate_ptrs[s] as *const c_void;
                    u_ptrs[e] = moe.hot_up_ptrs[s] as *const c_void;
                    d_ptrs[e] = moe.hot_down_ptrs[s] as *const c_void;
                    g_slots[e] = moe.hot_gpu_slot[s];
                }
                let ptr_bytes = e_cnt * std::mem::size_of::<*const c_void>();
                for g in 0..ngpu.min(2) {
                    let dg = rt.malloc_gpu(g, ptr_bytes)? as *mut *const c_void;
                    let du = rt.malloc_gpu(g, ptr_bytes)? as *mut *const c_void;
                    let dd = rt.malloc_gpu(g, ptr_bytes)? as *mut *const c_void;
                    let ds = rt.malloc_gpu(g, e_cnt)? as *mut u8;
                    rt.upload_bytes(g, dg as *mut c_void, unsafe { std::slice::from_raw_parts(g_ptrs.as_ptr() as *const u8, ptr_bytes) }, false)?;
                    rt.upload_bytes(g, du as *mut c_void, unsafe { std::slice::from_raw_parts(u_ptrs.as_ptr() as *const u8, ptr_bytes) }, false)?;
                    rt.upload_bytes(g, dd as *mut c_void, unsafe { std::slice::from_raw_parts(d_ptrs.as_ptr() as *const u8, ptr_bytes) }, false)?;
                    rt.upload_bytes(g, ds as *mut c_void, &g_slots, false)?;
                    moe.d_exp_gate_ptrs[g] = dg;
                    moe.d_exp_up_ptrs[g] = du;
                    moe.d_exp_down_ptrs[g] = dd;
                    moe.d_exp_gpu_slot[g] = ds;
                }
            }
        }

        rt.sync_all()?;

        // Build Dual-Socket NUMA 50/50 Row-Split Cold Expert Pool for all remaining RAM-resident cold experts!
        // Splits every cold expert's rows 50% on NUMA 0 (cores 0..11) and 50% on NUMA 1 (cores 12..23) (~2x DDR3 BW!)
        let use_numa_pool = std::env::var("QD_NUMA_POOL").map(|v| v != "0").unwrap_or(true);
        let numa_cold_pool = if use_numa_pool {
            let t_np = Instant::now();
            if let Some(pool) = NumaColdPool::new(cfg.block_count, cfg.expert_count) {
                let mut total_cold = 0usize;
                for l in 0..cfg.block_count {
                    let moe = &layers[l].moe;
                    let cold_eids: Vec<i32> = (0..cfg.expert_count)
                        .filter(|&e| moe.hot_slot_map[e] < 0)
                        .map(|e| e as i32)
                        .collect();
                    if !cold_eids.is_empty() {
                        let g_raw = archive.tensor_bytes(&moe.gate_tensor_name)?;
                        let u_raw = archive.tensor_bytes(&moe.up_tensor_name)?;
                        let d_raw = archive.tensor_bytes(&moe.down_tensor_name)?;
                        pool.add_layer(
                            l, g_raw, u_raw, d_raw,
                            moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype,
                            moe.gate_exp_bytes, moe.up_exp_bytes, moe.down_exp_bytes,
                            &cold_eids, cfg.embedding_length, cfg.expert_ffn_len,
                        )?;
                        total_cold += cold_eids.len();
                    }
                }
                eprintln!(
                    "[QiangDong v1.0.0] NUMA 50/50 Cold Expert Pool ready in {:.2}s ({} cold experts split across NUMA0/NUMA1 DDR3)",
                    t_np.elapsed().as_secs_f64(), total_cold
                );
                Some(pool)
            } else {
                None
            }
        } else {
            None
        };

        // v12.0: Optional 0-ULP Certified Q4_0_SOA -> Q6_K_SOA Target LM Head (opt-in via QD_CERT_LMH=1)
        let want_cert_lmh = std::env::var("QD_CERT_LMH").map(|v| v == "1").unwrap_or(false);
        let mut cert_head_q4: [*mut c_void; 2] = [std::ptr::null_mut(); 2];
        let mut cert_head_rnorm: [*mut f32; 2] = [std::ptr::null_mut(); 2];
        if want_cert_lmh && output_weight.dtype == TensorDType::Q6KSoa && cfg.embedding_length == 2560 {
            let v0 = lm_head_half_v;
            let q4_b0 = v0 * (2560 / 2) + v0 * (2560 / 32) * 2;
            let rn_b0 = v0 * 4;
            let (f0_c, _) = rt.mem_info(0)?;
            let can0 = f0_c > (q4_b0 + rn_b0) as u64 + VRAM_SAFETY_HEADROOM_BYTES;
            let can1 = if let Some(ref ow1) = output_weight_g1 {
                let v1 = cfg.vocab_size - v0;
                let q4_b1 = v1 * (2560 / 2) + v1 * (2560 / 32) * 2;
                let rn_b1 = v1 * 4;
                let (f1_c, _) = rt.mem_info(1)?;
                ow1.dtype == TensorDType::Q6KSoa && f1_c > (q4_b1 + rn_b1) as u64 + VRAM_SAFETY_HEADROOM_BYTES
            } else {
                true
            };
            if can0 && can1 {
                let p0 = rt.malloc_gpu(0, q4_b0)?;
                let r0 = rt.malloc_gpu(0, rn_b0)? as *mut f32;
                rt.build_cert_q4_from_q6k_soa(0, output_weight.ptr, p0, r0, v0, 2560)?;
                cert_head_q4[0] = p0;
                cert_head_rnorm[0] = r0;
                if let Some(ref ow1) = output_weight_g1 {
                    let v1 = cfg.vocab_size - v0;
                    let q4_b1 = v1 * (2560 / 2) + v1 * (2560 / 32) * 2;
                    let rn_b1 = v1 * 4;
                    let p1 = rt.malloc_gpu(1, q4_b1)?;
                    let r1 = rt.malloc_gpu(1, rn_b1)? as *mut f32;
                    rt.build_cert_q4_from_q6k_soa(1, ow1.ptr, p1, r1, v1, 2560)?;
                    cert_head_q4[1] = p1;
                    cert_head_rnorm[1] = r1;
                }
                rt.sync_all()?;
            }
        }

        let actual_hot_pct = (total_promoted as f64) / ((cfg.block_count * cfg.expert_count) as f64) * 100.0;
        let (f0, t0_m) = rt.mem_info(0)?;
        let (f1, t1_m) = if ngpu >= 2 { rt.mem_info(1)? } else { (0, 0) };
        eprintln!(
            "[QiangDong v1.0.0] Loaded {} ({}L: {} GDN + {} QSA, TP2_TRUNK={}, CertLMH={}) in {:.2}s | Dynamic VRAM Promote: {}/{} experts ({:.1}%) | GPU0 {:.2}/{:.2} GiB | GPU1 {:.2}/{:.2} GiB",
            cfg.name, cfg.block_count, cfg.num_gdn_layers(), cfg.num_qsa_layers(),
            if tp2_trunk { "ON" } else { "OFF" },
            if !cert_head_q4[0].is_null() { "ON" } else { "OFF" },
            t0.elapsed().as_secs_f64(),
            total_promoted, cfg.block_count * cfg.expert_count, actual_hot_pct,
            (t0_m - f0) as f64 / 1073741824.0, t0_m as f64 / 1073741824.0,
            (t1_m - f1) as f64 / 1073741824.0, t1_m as f64 / 1073741824.0,
        );

        let scale_bits = (if cv_cfg.enabled { cv_cfg.scale } else { 0.0f32 }).to_bits();
        let n_blocks = cfg.block_count;
        let n_qsa = cfg.num_qsa_layers();
        Ok(Self {
            cfg, cv_cfg, plan, actual_hot_expert_pct: actual_hot_pct,
            archive, tokenizer, rt, layers,
            token_embd_name: "token_embd.weight".into(),
            output_weight, output_weight_g1, cert_head_q4, cert_head_rnorm, d_logits_g1, lm_head_half_v, output_hc_norm, output_hc_down, output_hc_up,
            d_h4, d_xn, d_gr_lo, d_gr_up, d_gr_inj, d_hidden,
            d_q_full, d_q_cur, d_q_gate, d_k, d_v, d_conv_out, d_attn_out, d_sub_out,
            d_router, d_topk_ids, d_topk_w, d_ple_emb, d_logits, d_pos, d_tree_meta,
            tp2_trunk,
            d_q_full_g1, d_q_cur_g1, d_q_gate_g1, d_k_g1, d_v_g1, d_conv_out_g1, d_attn_out_g1, d_sub_out_g1, d_pos_g1,
            qsa_k_cache_g1, qsa_v_cache_g1, gdn_conv_states_g1, gdn_ssm_states_g1, gdn_step_conv_snap_g1, gdn_step_ssm_snap_g1,
            moe_scratch, prefetch_cold, pref_alloc_gate_bytes, pref_alloc_up_bytes, pref_alloc_down_bytes, qsa_k_cache, qsa_v_cache, gdn_conv_states, gdn_ssm_states,
            gdn_step_conv_snap, gdn_step_ssm_snap, gdn_snap_fp16,
            max_seq_len,
            max_prefill_chunk: m_max,
            live_cv_scale_bits: AtomicU32::new(scale_bits),
            spec_mem: SpecMem::new(65536),
            mt_gdn_graphs: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_blocks]),
            mt_qsa_pre_graphs: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_qsa]),
            mt_qsa_post_graphs: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_qsa]),
            mt_shexp_rt_graphs: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_blocks]),
            mt_shexp_moe_g0_graphs: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_blocks]),
            mt_moe_g1_graphs: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_blocks]),
            tp2_gr_attn_g0: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_blocks]),
            tp2_gdn_mid_g0: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_blocks]),
            tp2_gdn_mid_g1: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_blocks]),
            tp2_qsa_pre_g0: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_qsa]),
            tp2_qsa_pre_g1: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_qsa]),
            tp2_qsa_mid_g0: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_qsa]),
            tp2_qsa_mid_g1: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_qsa]),
            tp2_ffn_gr_g0: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_blocks]),
            tp2_shexp_rt_g0: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_blocks]),
            tp2_shexp_g1: std::array::from_fn(|_| vec![std::ptr::null_mut(); n_blocks]),
            numa_cold_pool,
            mtp,
            d_mtp_anchor,
            vision,
            pending_image_embeds: Vec::new(),
            pending_image_cursor: 0,
        })
    }

    pub fn set_control_vector_scale(&self, scale: f32) {
        self.live_cv_scale_bits.store(scale.to_bits(), Ordering::Relaxed);
    }

    pub fn control_vector_scale(&self) -> f32 {
        f32::from_bits(self.live_cv_scale_bits.load(Ordering::Relaxed))
    }

    pub fn reset_kv_and_gdn(&self) -> Result<()> {
        let gdn_c = if self.tp2_trunk { 5120 } else { 10240 };
        let gdn_v = if self.tp2_trunk { self.cfg.ssm_time_step_rank / 2 } else { self.cfg.ssm_time_step_rank };
        let conv_bytes = (self.cfg.ssm_conv_kernel - 1) * gdn_c * 4;
        let ssm_bytes = gdn_v * self.cfg.ssm_state_size * self.cfg.ssm_state_size * 4;
        for i in 0..self.gdn_conv_states.len() {
            self.rt.memset_zero(0, self.gdn_conv_states[i] as *mut c_void, conv_bytes)?;
            self.rt.memset_zero(0, self.gdn_ssm_states[i] as *mut c_void, ssm_bytes)?;
            if self.tp2_trunk {
                self.rt.memset_zero(1, self.gdn_conv_states_g1[i] as *mut c_void, conv_bytes)?;
                self.rt.memset_zero(1, self.gdn_ssm_states_g1[i] as *mut c_void, ssm_bytes)?;
            }
        }
        Ok(())
    }

    /// v8.0/v10.0 Zero-Replay Speculative Rollback: restores exact GDN conv+ssm state right after token `step` (`0..MAX_SPEC_BATCH-1`)
    /// in ~0.14 ms async GPU D2D — ZERO target model re-execution!
    fn restore_gdn_step_snapshot(&self, step: usize) -> Result<()> {
        let gdn_c = if self.tp2_trunk { 5120 } else { 10240 };
        let gdn_v = if self.tp2_trunk { self.cfg.ssm_time_step_rank / 2 } else { self.cfg.ssm_time_step_rank };
        let conv_bytes = (self.cfg.ssm_conv_kernel - 1) * gdn_c * 4;
        let ssm_elems = gdn_v * self.cfg.ssm_state_size * self.cfg.ssm_state_size;
        let ssm_bytes = ssm_elems * 4;
        for i in 0..self.gdn_conv_states.len() {
            self.rt.memcpy_d2d(0, self.gdn_conv_states[i] as *mut c_void, self.gdn_step_conv_snap[step][i] as *const c_void, conv_bytes)?;
            if self.gdn_snap_fp16 {
                self.rt.unpack_f16_to_f32_bulk(0, self.gdn_step_ssm_snap[step][i] as *const c_void, self.gdn_ssm_states[i], ssm_elems)?;
            } else {
                self.rt.memcpy_d2d(0, self.gdn_ssm_states[i] as *mut c_void, self.gdn_step_ssm_snap[step][i] as *const c_void, ssm_bytes)?;
            }
            if self.tp2_trunk {
                self.rt.memcpy_d2d(1, self.gdn_conv_states_g1[i] as *mut c_void, self.gdn_step_conv_snap_g1[step][i] as *const c_void, conv_bytes)?;
                self.rt.memcpy_d2d(1, self.gdn_ssm_states_g1[i] as *mut c_void, self.gdn_step_ssm_snap_g1[step][i] as *const c_void, ssm_bytes)?;
            }
        }
        Ok(())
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
                            out[base + j]      = dl * (IQ4_NL_LUT_HOST[(q & 15) as usize] as f32);
                            out[base + 16 + j] = dl * (IQ4_NL_LUT_HOST[(q >> 4) as usize] as f32);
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
                        out[base + j]      = d * (IQ4_NL_LUT_HOST[(q & 15) as usize] as f32);
                        out[base + 16 + j] = d * (IQ4_NL_LUT_HOST[(q >> 4) as usize] as f32);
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
            TensorDType::BF16 => {
                for (i, ch) in src.chunks_exact(2).enumerate() {
                    out[i] = f32::from_bits((u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16);
                }
            }
            TensorDType::F16 => {
                for (i, ch) in src.chunks_exact(2).enumerate() { out[i] = qd_io::f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])); }
            }
            TensorDType::F32 => {
                for (i, ch) in src.chunks_exact(4).enumerate() { out[i] = f32::from_le_bytes(ch.try_into().unwrap()); }
            }
            _ => out.fill(0.0),
        }
        Ok(())
    }

    fn lookup_token_embd(&self, tok_id: u32, out: &mut [f32]) -> Result<()> {
        Self::lookup_token_embd_static(&self.archive, &self.cfg, &self.token_embd_name, tok_id, out)
    }

    /// Execute exact `gr_read` on GPU 0 for batch `M`, optionally FUSING the preceding
    /// sublayer's `gr_inject_add(h4, prev_sub_out, d_gr_inj)` into a SINGLE zero-spill kernel!
    /// - Prefill (M>=8): eliminates 95 x 160 MiB = 15.2 GB HBM2 re-reads of d_h4!
    /// - Decode (M==1): fuses inject + per-stream RMSNorm + direct Q8_1 quantize for hc_down!
    #[allow(clippy::too_many_arguments)]
    fn run_gr_read_fused(
        &self,
        prev_sub_out: Option<*const f32>,
        w_norm: &GpuTensor,
        w_down: &GpuTensor,
        w_up: &GpuTensor,
        w_inject: Option<&GpuTensor>,
        m: usize,
    ) -> Result<()> {
        let h = self.cfg.embedding_length;
        let hc = self.cfg.hc_count;
        let hc_dim = hc * h;
        let lr = self.cfg.hc_low_rank;

        if m >= 24 {
            let w_inj_ptr = w_inject.map(|wi| wi.ptr as *const f32).unwrap_or(std::ptr::null());
            let inj_out = if w_inject.is_some() { self.d_gr_inj } else { std::ptr::null_mut() };
            if let Some(sub_ptr) = prev_sub_out {
                self.rt.gr_inject_and_next_norm(
                    0, self.d_h4, sub_ptr, self.d_gr_inj,
                    w_norm.ptr as *const f32, w_inj_ptr, self.d_xn, inj_out,
                    m, hc, h, self.cfg.rms_norm_eps, true,
                )?;
            } else {
                self.rt.gr_norm_inject(
                    0, self.d_h4, w_norm.ptr as *const f32, w_inj_ptr,
                    self.d_xn, inj_out, m, hc, h, self.cfg.rms_norm_eps, true,
                )?;
            }
            self.rt.linear_forward_ex(0, w_down.ptr, w_down.dtype, self.d_xn, self.d_gr_lo, m, lr, hc_dim, 1.0, false, true)?;
        } else if m <= MAX_SPEC_BATCH {
            let sub_ptr = prev_sub_out.unwrap_or(std::ptr::null());
            let pinj_ptr = if prev_sub_out.is_some() { self.d_gr_inj as *const f32 } else { std::ptr::null() };
            let write_q8 = w_down.dtype == TensorDType::Q8_0Soa;
            self.rt.gr_inject_norm_q8_mt(
                0, self.d_h4, sub_ptr, pinj_ptr,
                w_norm.ptr as *const f32, self.d_xn,
                m, hc, h, self.cfg.rms_norm_eps, write_q8,
            )?;
            self.rt.linear_forward_ex(0, w_down.ptr, w_down.dtype, self.d_xn, self.d_gr_lo, m, lr, hc_dim, 1.0, false, write_q8)?;
            if let Some(wi) = w_inject {
                self.rt.linear_forward(0, wi.ptr, wi.dtype, self.d_xn, self.d_gr_inj, m, hc, hc_dim, false)?;
            }
        } else {
            let w_inj_ptr = w_inject.map(|wi| wi.ptr as *const f32).unwrap_or(std::ptr::null());
            let inj_out = if w_inject.is_some() { self.d_gr_inj } else { std::ptr::null_mut() };
            if let Some(sub_ptr) = prev_sub_out {
                self.rt.gr_inject_and_next_norm(
                    0, self.d_h4, sub_ptr, self.d_gr_inj,
                    w_norm.ptr as *const f32, w_inj_ptr, self.d_xn, inj_out,
                    m, hc, h, self.cfg.rms_norm_eps, false,
                )?;
            } else {
                self.rt.gr_norm_inject(
                    0, self.d_h4, w_norm.ptr as *const f32, w_inj_ptr,
                    self.d_xn, inj_out, m, hc, h, self.cfg.rms_norm_eps, false,
                )?;
            }
            self.rt.linear_forward(0, w_down.ptr, w_down.dtype, self.d_xn, self.d_gr_lo, m, lr, hc_dim, false)?;
        }
        if m <= MAX_SPEC_BATCH && w_up.dtype == TensorDType::Q8_0Soa {
            // Fused M=1..5 GR: SiLU(gr_lo/hc) + Q8_1 quant + hc_up(Q8_0_SOA dp4a) + sigmoid + mean (0 d_gr_up writes!)
            self.rt.gr_up_gated_mean_mt_q8_soa(0, w_up.ptr, self.d_gr_lo, self.d_xn, self.d_hidden, m, hc, h, lr)?;
        } else {
            self.rt.silu_scale_inplace(0, self.d_gr_lo, 1.0 / (hc as f32), m * lr)?;
            self.rt.linear_forward(0, w_up.ptr, w_up.dtype, self.d_gr_lo, self.d_gr_up, m, hc_dim, lr, false)?;
            self.rt.gr_gated_mean(0, self.d_xn, self.d_gr_up, self.d_hidden, m, hc, h)?;
        }
        Ok(())
    }

    /// Emit static M=1..5 GDN dense trunk for layer `l` (Attn GR -> GDN(+Snap) -> FFN GR -> Shexp + Router + TopK).
    fn emit_gdn_trunk_mt(&self, l: usize, prev_ffn_sub: Option<*const f32>, m: usize, save_snaps: bool) -> Result<()> {
        let h = self.cfg.embedding_length;
        let lw = &self.layers[l];
        let gi = self.cfg.gdn_index(l).unwrap();
        let qkv_w = lw.q_proj.as_ref().unwrap();
        let gate_w = lw.k_proj.as_ref().unwrap();
        let out_w = lw.o_proj.as_ref().unwrap();
        let alpha_w = lw.ssm_alpha.as_ref().unwrap();
        let beta_w = lw.ssm_beta.as_ref().unwrap();

        self.run_gr_read_fused(prev_ffn_sub, &lw.hc_attn_norm, &lw.hc_attn_down, &lw.hc_attn_up, Some(&lw.hc_attn_inject), m)?;
        self.rt.linear_forward(0, qkv_w.ptr, qkv_w.dtype, self.d_hidden, self.d_q_full, m, 10240, h, false)?;
        self.rt.linear_forward_ex(0, gate_w.ptr, gate_w.dtype, self.d_hidden, self.d_q_gate, m, 6144, h, 1.0, false, can_reuse_x(qkv_w.dtype, gate_w.dtype, m))?;
        self.rt.linear_forward_ex(0, alpha_w.ptr, alpha_w.dtype, self.d_hidden, self.d_k, m, self.cfg.ssm_time_step_rank, h, 1.0, false, can_reuse_x(gate_w.dtype, alpha_w.dtype, m))?;
        self.rt.linear_forward_ex(0, beta_w.ptr, beta_w.dtype, self.d_hidden, self.d_v, m, self.cfg.ssm_time_step_rank, h, 1.0, false, can_reuse_x(alpha_w.dtype, beta_w.dtype, m))?;
        if save_snaps && m >= 2 {
            let mut conv_snaps = QdSlotPtrs16 { p: [std::ptr::null_mut(); 16] };
            let mut ssm_snaps  = QdSlotPtrs16 { p: [std::ptr::null_mut(); 16] };
            for ts_i in 0..(m - 1) {
                conv_snaps.p[ts_i] = self.gdn_step_conv_snap[ts_i][gi] as *mut c_void;
                ssm_snaps.p[ts_i]  = self.gdn_step_ssm_snap[ts_i][gi] as *mut c_void;
            }
            self.rt.gdn_conv1d_silu_tree(0, self.d_q_full, lw.ssm_conv1d.as_ref().unwrap().ptr as *const f32, self.gdn_conv_states[gi], conv_snaps, self.d_tree_meta, self.d_conv_out, m, 10240)?;
            if self.gdn_snap_fp16 {
                self.rt.gdn_recurrent_step_tree_f16s(
                    0, self.d_conv_out, self.d_k, self.d_v, self.d_q_gate,
                    lw.ssm_a.as_ref().unwrap().ptr as *const f32,
                    lw.ssm_dt_bias.as_ref().unwrap().ptr as *const f32,
                    lw.ssm_norm.as_ref().unwrap().ptr as *const f32,
                    self.gdn_ssm_states[gi], ssm_snaps, self.d_tree_meta, self.d_attn_out,
                    m, self.cfg.ssm_time_step_rank, self.cfg.ssm_state_size, self.cfg.ssm_group_count, self.cfg.rms_norm_eps,
                )?;
            } else {
                self.rt.gdn_recurrent_step_tree(
                    0, self.d_conv_out, self.d_k, self.d_v, self.d_q_gate,
                    lw.ssm_a.as_ref().unwrap().ptr as *const f32,
                    lw.ssm_dt_bias.as_ref().unwrap().ptr as *const f32,
                    lw.ssm_norm.as_ref().unwrap().ptr as *const f32,
                    self.gdn_ssm_states[gi], ssm_snaps, self.d_tree_meta, self.d_attn_out,
                    m, self.cfg.ssm_time_step_rank, self.cfg.ssm_state_size, self.cfg.ssm_group_count, self.cfg.rms_norm_eps,
                )?;
            }
        } else {
            self.rt.gdn_conv1d_silu(0, self.d_q_full, lw.ssm_conv1d.as_ref().unwrap().ptr as *const f32, self.gdn_conv_states[gi], self.d_conv_out, m, 10240, self.cfg.ssm_conv_kernel)?;
            self.rt.gdn_recurrent_step(
                0, self.d_conv_out, self.d_k, self.d_v, self.d_q_gate,
                lw.ssm_a.as_ref().unwrap().ptr as *const f32,
                lw.ssm_dt_bias.as_ref().unwrap().ptr as *const f32,
                lw.ssm_norm.as_ref().unwrap().ptr as *const f32,
                self.gdn_ssm_states[gi], self.d_attn_out,
                m, self.cfg.ssm_time_step_rank, self.cfg.ssm_state_size, self.cfg.ssm_group_count, self.cfg.rms_norm_eps,
            )?;
        }
        self.rt.linear_forward(0, out_w.ptr, out_w.dtype, self.d_attn_out, self.d_sub_out, m, h, 6144, false)?;
        self.run_gr_read_fused(Some(self.d_sub_out), &lw.hc_ffn_norm, &lw.hc_ffn_down, &lw.hc_ffn_up, Some(&lw.hc_ffn_inject), m)?;
        // v10.0 Pass #25: Router-First! Compute TopK BEFORE SharedExpert so GPU 1 receives d_hidden+topk
        // immediately and runs MoE + D2H return IN PARALLEL with GPU 0's 38 us SharedExpert + MoE!
        let moe = &lw.moe;
        self.rt.linear_forward(0, moe.gate_inp.ptr, moe.gate_inp.dtype, self.d_hidden, self.d_router, m, self.cfg.expert_count, h, false)?;
        let topk_w_dst = if m == 1 {
            unsafe { (self.d_topk_ids as *mut f32).add(self.cfg.expert_used_count) }
        } else {
            self.d_topk_w
        };
        self.rt.moe_router_topk(0, self.d_router, self.d_topk_ids, topk_w_dst, m, self.cfg.expert_count, self.cfg.expert_used_count)?;
        Ok(())
    }

    /// v10.0 Pass #25: SharedExpert-Only block (Router+TopK moved into GDN/QSA trunk for 100% PCIe overlap!)
    fn emit_shexp_only_mt(&self, l: usize, m: usize) -> Result<()> {
        let h = self.cfg.embedding_length;
        let moe = &self.layers[l].moe;
        let sc0 = &self.moe_scratch[0];
        if m == 1 && moe.shexp_gate.dtype == TensorDType::Q8_0Soa && moe.shexp_up.dtype == TensorDType::Q8_0Soa {
            self.rt.shexp_m1_gate_up_silu_q8_soa(0, moe.shexp_gate.ptr, moe.shexp_up.ptr, self.d_hidden, sc0.d_act, h, self.cfg.shared_ffn_len)?;
        } else if m <= MAX_SPEC_BATCH && moe.shexp_gate.dtype == TensorDType::IQ4XS && moe.shexp_up.dtype == TensorDType::IQ4XS && h % 256 == 0 {
            self.rt.shexp_mt_gate_up_silu_iq4_xs(0, moe.shexp_gate.ptr, moe.shexp_up.ptr, self.d_hidden, sc0.d_act, m, h, self.cfg.shared_ffn_len)?;
        } else {
            self.rt.linear_forward(0, moe.shexp_gate.ptr, moe.shexp_gate.dtype, self.d_hidden, sc0.d_gate, m, self.cfg.shared_ffn_len, h, false)?;
            self.rt.linear_forward_ex(0, moe.shexp_up.ptr, moe.shexp_up.dtype, self.d_hidden, sc0.d_up, m, self.cfg.shared_ffn_len, h, 1.0, false, can_reuse_x(moe.shexp_gate.dtype, moe.shexp_up.dtype, m))?;
            self.rt.silu_mul(0, sc0.d_gate, sc0.d_up, sc0.d_act, m * self.cfg.shared_ffn_len)?;
        }
        self.rt.linear_forward(0, moe.shexp_down.ptr, moe.shexp_down.dtype, sc0.d_act, sc0.d_accum, m, h, self.cfg.shared_ffn_len, false)?;
        self.rt.shared_expert_gate_scale(0, self.d_hidden, moe.shexp_gate_inp.ptr as *const f32, sc0.d_accum, m, h)?;
        Ok(())
    }

    /// v10.0 Pass #16: Emit Half-GDN (`24V / 8QK / 5120C`) + Column-Split `o_proj` on GPU `g` (`0` or `1`)!
    fn emit_tp2_gdn_mid(&self, l: usize, g: usize, m: usize, save_snaps: bool) -> Result<()> {
        let h = self.cfg.embedding_length;
        let lw = &self.layers[l];
        let gi = self.cfg.gdn_index(l).unwrap();
        let (qkv_w, gate_w, out_w, alpha_w, beta_w, conv_w, ssm_a, ssm_dt, ssm_norm,
             x_in, d_qf, d_qg, d_k, d_v, d_co, d_ao, d_so, conv_st, ssm_st) = if g == 0 {
            (
                lw.q_proj.as_ref().unwrap(), lw.k_proj.as_ref().unwrap(), lw.o_proj.as_ref().unwrap(),
                lw.ssm_alpha.as_ref().unwrap(), lw.ssm_beta.as_ref().unwrap(),
                lw.ssm_conv1d.as_ref().unwrap().ptr as *const f32,
                lw.ssm_a.as_ref().unwrap().ptr as *const f32,
                lw.ssm_dt_bias.as_ref().unwrap().ptr as *const f32,
                lw.ssm_norm.as_ref().unwrap().ptr as *const f32,
                self.d_hidden as *const f32, self.d_q_full, self.d_q_gate, self.d_k, self.d_v,
                self.d_conv_out, self.d_attn_out, self.d_sub_out,
                self.gdn_conv_states[gi], self.gdn_ssm_states[gi],
            )
        } else {
            (
                lw.q_proj_g1.as_ref().unwrap(), lw.k_proj_g1.as_ref().unwrap(), lw.o_proj_g1.as_ref().unwrap(),
                lw.ssm_alpha_g1.as_ref().unwrap(), lw.ssm_beta_g1.as_ref().unwrap(),
                lw.ssm_conv1d_g1.as_ref().unwrap().ptr as *const f32,
                lw.ssm_a_g1.as_ref().unwrap().ptr as *const f32,
                lw.ssm_dt_bias_g1.as_ref().unwrap().ptr as *const f32,
                lw.ssm_norm_g1.as_ref().unwrap().ptr as *const f32,
                self.moe_scratch[1].d_hidden as *const f32, self.d_q_full_g1, self.d_q_gate_g1, self.d_k_g1, self.d_v_g1,
                self.d_conv_out_g1, self.d_attn_out_g1, self.d_sub_out_g1,
                self.gdn_conv_states_g1[gi], self.gdn_ssm_states_g1[gi],
            )
        };
        let half_v = self.cfg.ssm_time_step_rank / 2; // 24
        let half_qk = self.cfg.ssm_group_count / 2;   // 8
        self.rt.linear_forward(g, qkv_w.ptr, qkv_w.dtype, x_in, d_qf, m, 5120, h, false)?;
        self.rt.linear_forward_ex(g, gate_w.ptr, gate_w.dtype, x_in, d_qg, m, 3072, h, 1.0, false, can_reuse_x(qkv_w.dtype, gate_w.dtype, m))?;
        self.rt.linear_forward_ex(g, alpha_w.ptr, alpha_w.dtype, x_in, d_k, m, half_v, h, 1.0, false, can_reuse_x(gate_w.dtype, alpha_w.dtype, m))?;
        self.rt.linear_forward_ex(g, beta_w.ptr, beta_w.dtype, x_in, d_v, m, half_v, h, 1.0, false, can_reuse_x(alpha_w.dtype, beta_w.dtype, m))?;
        if save_snaps && m >= 2 {
            let mut conv_snaps = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
            let mut ssm_snaps  = QdSlotPtrs8 { p: [std::ptr::null_mut(); 8] };
            for ts_i in 0..(m - 1) {
                if g == 0 {
                    conv_snaps.p[ts_i] = self.gdn_step_conv_snap[ts_i][gi] as *mut c_void;
                    ssm_snaps.p[ts_i]  = self.gdn_step_ssm_snap[ts_i][gi] as *mut c_void;
                } else {
                    conv_snaps.p[ts_i] = self.gdn_step_conv_snap_g1[ts_i][gi] as *mut c_void;
                    ssm_snaps.p[ts_i]  = self.gdn_step_ssm_snap_g1[ts_i][gi] as *mut c_void;
                }
            }
            self.rt.gdn_conv1d_silu_snap(g, d_qf, conv_w, conv_st, conv_snaps, d_co, m, 5120)?;
            self.rt.gdn_recurrent_step_snap(
                g, d_co, d_k, d_v, d_qg, ssm_a, ssm_dt, ssm_norm,
                ssm_st, ssm_snaps, d_ao, m, half_v, self.cfg.ssm_state_size, half_qk, self.cfg.rms_norm_eps,
            )?;
        } else {
            self.rt.gdn_conv1d_silu(g, d_qf, conv_w, conv_st, d_co, m, 5120, self.cfg.ssm_conv_kernel)?;
            self.rt.gdn_recurrent_step(
                g, d_co, d_k, d_v, d_qg, ssm_a, ssm_dt, ssm_norm,
                ssm_st, d_ao, m, half_v, self.cfg.ssm_state_size, half_qk, self.cfg.rms_norm_eps,
            )?;
        }
        self.rt.linear_forward(g, out_w.ptr, out_w.dtype, d_ao, d_so, m, h, 3072, false)?;
        Ok(())
    }

    /// v10.0 Pass #16: Emit Half-QSA Pre-Attention (`12Q / 1KV`) on GPU `g` (`0` or `1`)!
    fn emit_tp2_qsa_pre(&self, l: usize, g: usize, m: usize) -> Result<()> {
        let h = self.cfg.embedding_length;
        let lw = &self.layers[l];
        let qi = self.cfg.qsa_index(l).unwrap();
        let (qp, kp, vp, qn, kn, x_in, d_qf, d_qc, d_qg, d_k, d_v, d_p, kc, vc) = if g == 0 {
            (
                lw.q_proj.as_ref().unwrap(), lw.k_proj.as_ref().unwrap(), lw.v_proj.as_ref().unwrap(),
                lw.q_norm.as_ref().unwrap().ptr as *const f32, lw.k_norm.as_ref().unwrap().ptr as *const f32,
                self.d_hidden as *const f32, self.d_q_full, self.d_q_cur, self.d_q_gate, self.d_k, self.d_v,
                self.d_pos as *const i32, self.qsa_k_cache[qi], self.qsa_v_cache[qi],
            )
        } else {
            (
                lw.q_proj_g1.as_ref().unwrap(), lw.k_proj_g1.as_ref().unwrap(), lw.v_proj_g1.as_ref().unwrap(),
                lw.q_norm_g1.as_ref().unwrap().ptr as *const f32, lw.k_norm_g1.as_ref().unwrap().ptr as *const f32,
                self.moe_scratch[1].d_hidden as *const f32, self.d_q_full_g1, self.d_q_cur_g1, self.d_q_gate_g1,
                self.d_k_g1, self.d_v_g1, self.d_pos_g1 as *const i32, self.qsa_k_cache_g1[qi], self.qsa_v_cache_g1[qi],
            )
        };
        let half_h = self.cfg.head_count / 2;       // 12
        let half_kv = self.cfg.head_count_kv / 2;   // 1
        self.rt.linear_forward(g, qp.ptr, qp.dtype, x_in, d_qf, m, half_h * 2 * self.cfg.key_length, h, false)?;
        self.rt.qsa_split_q_gate(g, d_qf, d_qc, d_qg, m, half_h, self.cfg.key_length)?;
        self.rt.linear_forward_ex(g, kp.ptr, kp.dtype, x_in, d_k, m, half_kv * self.cfg.key_length, h, 1.0, false, can_reuse_x(qp.dtype, kp.dtype, m))?;
        self.rt.linear_forward_ex(g, vp.ptr, vp.dtype, x_in, d_v, m, half_kv * self.cfg.value_length, h, 1.0, false, can_reuse_x(kp.dtype, vp.dtype, m))?;
        self.rt.qk_norm_rope(
            g, d_qc, d_k, qn, kn, d_p, m, half_h, half_kv,
            self.cfg.key_length, self.cfg.rope_dim, self.cfg.rope_freq_base, self.cfg.rms_norm_eps,
        )?;
        self.rt.q8_kv_append(g, d_k, d_v, kc, vc, d_p, m, half_kv, self.cfg.key_length)?;
        Ok(())
    }

    /// v10.0 Pass #16: Emit Half-QSA Post-Attention (SigmoidGate + Column-Split `o_proj`) on GPU `g` (`0` or `1`)!
    fn emit_tp2_qsa_mid(&self, l: usize, g: usize, m: usize) -> Result<()> {
        let h = self.cfg.embedding_length;
        let lw = &self.layers[l];
        let (op, d_ao, d_qg, d_so) = if g == 0 {
            (lw.o_proj.as_ref().unwrap(), self.d_attn_out, self.d_q_gate, self.d_sub_out)
        } else {
            (lw.o_proj_g1.as_ref().unwrap(), self.d_attn_out_g1, self.d_q_gate_g1, self.d_sub_out_g1)
        };
        let half_dim = (self.cfg.head_count / 2) * self.cfg.value_length; // 3072
        self.rt.qsa_apply_sigmoid_gate(g, d_ao, d_qg, m * half_dim)?;
        self.rt.linear_forward(g, op.ptr, op.dtype, d_ao, d_so, m, h, half_dim, false)?;
        Ok(())
    }

    /// v10.0 Pass #16: Emit GPU 0 Half-SharedExpert (`320`) + Router + TopK!
    fn emit_tp2_shexp_rt_g0(&self, l: usize, m: usize) -> Result<()> {
        let h = self.cfg.embedding_length;
        let half_sh = self.cfg.shared_ffn_len / 2; // 320
        let moe = &self.layers[l].moe;
        let sc0 = &self.moe_scratch[0];
        self.rt.linear_forward(0, moe.shexp_gate.ptr, moe.shexp_gate.dtype, self.d_hidden, sc0.d_gate, m, half_sh, h, false)?;
        self.rt.linear_forward_ex(0, moe.shexp_up.ptr, moe.shexp_up.dtype, self.d_hidden, sc0.d_up, m, half_sh, h, 1.0, false, can_reuse_x(moe.shexp_gate.dtype, moe.shexp_up.dtype, m))?;
        self.rt.linear_forward_ex(0, moe.gate_inp.ptr, moe.gate_inp.dtype, self.d_hidden, self.d_router, m, self.cfg.expert_count, h, 1.0, false, can_reuse_x(moe.shexp_up.dtype, moe.gate_inp.dtype, m))?;
        self.rt.silu_mul(0, sc0.d_gate, sc0.d_up, sc0.d_act, m * half_sh)?;
        self.rt.linear_forward(0, moe.shexp_down.ptr, moe.shexp_down.dtype, sc0.d_act, sc0.d_accum, m, h, half_sh, false)?;
        self.rt.shared_expert_gate_scale(0, self.d_hidden, moe.shexp_gate_inp.ptr as *const f32, sc0.d_accum, m, h)?;
        let topk_w_dst = if m == 1 {
            unsafe { (self.d_topk_ids as *mut f32).add(self.cfg.expert_used_count) }
        } else {
            self.d_topk_w
        };
        self.rt.moe_router_topk(0, self.d_router, self.d_topk_ids, topk_w_dst, m, self.cfg.expert_count, self.cfg.expert_used_count)?;
        Ok(())
    }

    /// v10.0 Pass #16: Emit GPU 1 Half-SharedExpert (`320`) directly into `sc1.d_accum` (overwrites, 0 memset!)!
    fn emit_tp2_shexp_g1(&self, l: usize, m: usize) -> Result<()> {
        let h = self.cfg.embedding_length;
        let half_sh = self.cfg.shared_ffn_len / 2; // 320
        let moe = &self.layers[l].moe;
        let sc1 = &self.moe_scratch[1];
        let sg = moe.shexp_gate_g1.as_ref().unwrap();
        let su = moe.shexp_up_g1.as_ref().unwrap();
        let sd = moe.shexp_down_g1.as_ref().unwrap();
        let sgi = moe.shexp_gate_inp_g1.as_ref().unwrap();
        self.rt.linear_forward(1, sg.ptr, sg.dtype, sc1.d_hidden, sc1.d_gate, m, half_sh, h, false)?;
        self.rt.linear_forward_ex(1, su.ptr, su.dtype, sc1.d_hidden, sc1.d_up, m, half_sh, h, 1.0, false, can_reuse_x(sg.dtype, su.dtype, m))?;
        self.rt.silu_mul(1, sc1.d_gate, sc1.d_up, sc1.d_act, m * half_sh)?;
        self.rt.linear_forward(1, sd.ptr, sd.dtype, sc1.d_act, sc1.d_accum, m, h, half_sh, false)?;
        self.rt.shared_expert_gate_scale(1, sc1.d_hidden, sgi.ptr as *const f32, sc1.d_accum, m, h)?;
        Ok(())
    }

    /// Emit static M=1..5 QSA pre-attention trunk (Attn GR -> Q/K/V -> Split -> QK-Norm+RoPE -> KV Append).
    fn emit_qsa_pre_mt(&self, l: usize, prev_ffn_sub: Option<*const f32>, m: usize) -> Result<()> {
        let h = self.cfg.embedding_length;
        let lw = &self.layers[l];
        let qi = self.cfg.qsa_index(l).unwrap();
        let qp = lw.q_proj.as_ref().unwrap();
        let kp = lw.k_proj.as_ref().unwrap();
        let vp = lw.v_proj.as_ref().unwrap();

        self.run_gr_read_fused(prev_ffn_sub, &lw.hc_attn_norm, &lw.hc_attn_down, &lw.hc_attn_up, Some(&lw.hc_attn_inject), m)?;
        self.rt.linear_forward(0, qp.ptr, qp.dtype, self.d_hidden, self.d_q_full, m, self.cfg.head_count * 2 * self.cfg.key_length, h, false)?;
        self.rt.qsa_split_q_gate(0, self.d_q_full, self.d_q_cur, self.d_q_gate, m, self.cfg.head_count, self.cfg.key_length)?;
        self.rt.linear_forward_ex(0, kp.ptr, kp.dtype, self.d_hidden, self.d_k, m, self.cfg.head_count_kv * self.cfg.key_length, h, 1.0, false, can_reuse_x(qp.dtype, kp.dtype, m))?;
        self.rt.linear_forward_ex(0, vp.ptr, vp.dtype, self.d_hidden, self.d_v, m, self.cfg.head_count_kv * self.cfg.value_length, h, 1.0, false, can_reuse_x(kp.dtype, vp.dtype, m))?;
        let d_rope_ptr = unsafe { std::ptr::addr_of!((*self.d_tree_meta).rope_pos[0]) };
        let d_kv_ptr   = unsafe { std::ptr::addr_of!((*self.d_tree_meta).kv_slots[0]) };
        self.rt.qk_norm_rope(
            0, self.d_q_cur, self.d_k,
            lw.q_norm.as_ref().unwrap().ptr as *const f32,
            lw.k_norm.as_ref().unwrap().ptr as *const f32,
            d_rope_ptr, m, self.cfg.head_count, self.cfg.head_count_kv,
            self.cfg.key_length, self.cfg.rope_dim, self.cfg.rope_freq_base, self.cfg.rms_norm_eps,
        )?;
        self.rt.q8_kv_append(0, self.d_k, self.d_v, self.qsa_k_cache[qi], self.qsa_v_cache[qi], d_kv_ptr, m, self.cfg.head_count_kv, self.cfg.key_length)?;
        Ok(())
    }

    /// Emit static M=1..8 QSA post-attention trunk (SigmoidGate -> OProj -> FFN GR; Shexp+Router split out for Early Relay!).
    fn emit_qsa_post_mt(&self, l: usize, m: usize) -> Result<()> {
        let h = self.cfg.embedding_length;
        let lw = &self.layers[l];
        let op = lw.o_proj.as_ref().unwrap();

        self.rt.qsa_apply_sigmoid_gate(0, self.d_attn_out, self.d_q_gate, m * self.cfg.head_count * self.cfg.value_length)?;
        self.rt.linear_forward(0, op.ptr, op.dtype, self.d_attn_out, self.d_sub_out, m, h, self.cfg.head_count * self.cfg.value_length, false)?;
        self.run_gr_read_fused(Some(self.d_sub_out), &lw.hc_ffn_norm, &lw.hc_ffn_down, &lw.hc_ffn_up, Some(&lw.hc_ffn_inject), m)?;
        // v10.0 Pass #25: Router-First! Compute TopK BEFORE SharedExpert for 100% PCIe overlap!
        let moe = &lw.moe;
        self.rt.linear_forward(0, moe.gate_inp.ptr, moe.gate_inp.dtype, self.d_hidden, self.d_router, m, self.cfg.expert_count, h, false)?;
        let topk_w_dst = if m == 1 {
            unsafe { (self.d_topk_ids as *mut f32).add(self.cfg.expert_used_count) }
        } else {
            self.d_topk_w
        };
        self.rt.moe_router_topk(0, self.d_router, self.d_topk_ids, topk_w_dst, m, self.cfg.expert_count, self.cfg.expert_used_count)?;
        Ok(())
    }

    /// TRUE Batched Forward (`M = 1` Hybrid AVX2+GPU Decode OR `M = 16..4096` WY-GDN + HMMA.884 + 3-Way Hetero Prefill!)
    /// with Adaptive LFU/LRU Hot Expert Cache (`77% -> 94%+` hit rate!)
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch(
        &mut self,
        tokens: &[u32],
        prev_prefix: (u32, u32), // (tok[-2], tok[-1]) before `tokens[0]` for PLE N-gram continuity
        start_pos: usize,
        cv_scale: f32,
        compute_last_logits: bool,
        logits_out: &mut [f32],
        hot_hits: &mut u64,
        cold_misses: &mut u64,
        gpu0_runs: &mut u64,
        gpu1_runs: &mut u64,
    ) -> Result<()> {
        self.forward_batch_inner(
            tokens, prev_prefix, start_pos, cv_scale, compute_last_logits,
            None, logits_out, hot_hits, cold_misses, gpu0_runs, gpu1_runs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batch_inner(
        &mut self,
        tokens: &[u32],
        prev_prefix: (u32, u32),
        start_pos: usize,
        cv_scale: f32,
        compute_last_logits: bool,
        tree_meta: Option<&QdTreeMeta>,
        logits_out: &mut [f32],
        hot_hits: &mut u64,
        cold_misses: &mut u64,
        gpu0_runs: &mut u64,
        gpu1_runs: &mut u64,
    ) -> Result<()> {
        let m = tokens.len();
        assert!(m >= 1 && m <= self.max_prefill_chunk);
        let h = self.cfg.embedding_length;
        let hc = self.cfg.hc_count;
        let ngpu = self.moe_scratch.len();
        let prefill_cpu_pct: usize = std::env::var("QD_PREFILL_CPU_PCT")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let adaptive_cache_on = std::env::var("QD_ADAPTIVE_CACHE").map(|v| v != "0").unwrap_or(true);
        let gpu_greedy_batch = compute_last_logits && logits_out.len() == m && m <= MAX_SPEC_BATCH;
        let is_spec_verify = m >= 2 && m <= MAX_SPEC_BATCH && compute_last_logits && (gpu_greedy_batch || logits_out.len() >= m * self.cfg.vocab_size);
        let want_cpu_prefill = m >= 64 && prefill_cpu_pct > 0;

        // 1. Gather embeddings [M, H] (8-thread parallel CPU Q6_K dequant for M >= 256 non-vision!)
        let mut emb_host = vec![0.0f32; m * h];
        let mut pos_host = Vec::with_capacity(m);
        let img_tok_id = self.cfg.ple_image_token_id;
        if m >= 256 && self.pending_image_embeds.is_empty() {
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
            for i in 0..m { pos_host.push((start_pos + i) as i32); }
        } else {
            for (i, &tok) in tokens.iter().enumerate() {
                if tok == img_tok_id && (self.pending_image_cursor + 1) * h <= self.pending_image_embeds.len() {
                    let base = self.pending_image_cursor * h;
                    emb_host[i * h..(i + 1) * h].copy_from_slice(&self.pending_image_embeds[base..base + h]);
                    self.pending_image_cursor += 1;
                } else {
                    self.lookup_token_embd(tok, &mut emb_host[i * h..(i + 1) * h])?;
                }
                pos_host.push((start_pos + i) as i32);
            }
        }
        self.rt.upload_bytes(0, self.d_hidden as *mut c_void, unsafe {
            std::slice::from_raw_parts(emb_host.as_ptr() as *const u8, emb_host.len() * 4)
        }, false)?;
        self.rt.broadcast_emb_to_h4(0, self.d_hidden, self.d_h4, m, hc, h)?;
        self.rt.upload_bytes(0, self.d_pos as *mut c_void, unsafe {
            std::slice::from_raw_parts(pos_host.as_ptr() as *const u8, pos_host.len() * 4)
        }, false)?;
        if m <= MAX_SPEC_BATCH {
            let tm = if let Some(t) = tree_meta {
                *t
            } else {
                let mut lin = QdTreeMeta::default();
                for i in 0..m {
                    lin.parents[i]   = (i as i32) - 1;
                    lin.anc_masks[i] = (1i32 << (i + 1)) - 1;
                    lin.kv_slots[i]  = (start_pos + i) as i32;
                    lin.rope_pos[i]  = (start_pos + i) as i32;
                }
                lin
            };
            self.rt.upload_bytes(0, self.d_tree_meta as *mut c_void, unsafe {
                std::slice::from_raw_parts((&tm as *const QdTreeMeta) as *const u8, std::mem::size_of::<QdTreeMeta>())
            }, false)?;
        }
        if self.tp2_trunk {
            self.rt.upload_bytes(1, self.d_pos_g1 as *mut c_void, unsafe {
                std::slice::from_raw_parts(pos_host.as_ptr() as *const u8, pos_host.len() * 4)
            }, false)?;
        }

        // Optional PLE N-Gram table prepared for cross-gated Layer-1 injection
        let _ = prev_prefix;
        let _ = &self.d_ple_emb;
        let _ = PleNgramTable::new;

        let mut topk_ids_h = vec![0i32; m * self.cfg.expert_used_count];
        let mut topk_w_h = vec![0.0f32; m * self.cfg.expert_used_count];
        let need_host_x = m <= 8 || want_cpu_prefill;
        let mut x_host_buf = vec![0.0f32; if need_host_x { m * h } else { 0 }];
        let mut cpu_cold_out = vec![0.0f32; if need_host_x { m * h } else { 0 }];
        let prof = std::env::var("QD_PROFILE").map(|v| v == "1").unwrap_or(false);
        let mut any_promoted = false;
        let (mut t_gr, mut t_gdn, mut t_qsa, mut t_shexp_rt, mut t_mirror, mut t_hot, mut t_cold, mut t_tp2) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);

        // Full-layer blind cold prefetch ONLY for M >= 3072 (~98% cold hit rate & 21.8ms compute window!)
        // For M < 3072, on-demand streaming avoids over-fetching unused cold experts while Grouped WMMA accelerates hot MoE!
        let use_prefetch_cold = std::env::var("QD_PREFETCH_COLD").map(|v| v != "0").unwrap_or(true)
            && m >= 3072
            && self.prefetch_cold.max_slots_per_gpu > 0;
        let mut pref_loc: Vec<(i8, i32)> = vec![(-1, -1); self.cfg.expert_count];
        let mut pref_g0: Vec<i32> = Vec::with_capacity(64);
        let mut pref_g1: Vec<i32> = Vec::with_capacity(64);

        let use_cuda_graph = std::env::var("QD_CUDA_GRAPH").map(|v| v != "0").unwrap_or(true)
            && (m == 1 || (m <= MAX_SPEC_BATCH && is_spec_verify))
            && !prof;
        let mut pending_ffn_inject = false;

        for l in 0..self.cfg.block_count {
            // EXPLOIT #1: ZERO-WAIT BACKGROUND DUAL-PCIe COLD EXPERT LAYER PREFETCH!
            // While GPU 0 computes gr + gdn/qsa + shexp (~21.8 ms at pp4096), BOTH PCIe Gen3 x16 links
            // stream ALL ~120 cold experts of Layer L into GPU 0 & GPU 1 HBM2 VRAM at 21.2 GB/s!
            let mut prefetched_this_layer = false;
            if use_prefetch_cold {
                pref_loc.fill((-1, -1));
                pref_g0.clear();
                pref_g1.clear();
                let moe = &self.layers[l].moe;
                // Strictly bound slots per layer (handles mixed Q5_1/Q8_0 down_exps & Q4_K/Q5_K gate/up layers!)
                let max_s = (self.prefetch_cold.max_slots_per_gpu as usize)
                    .min(self.pref_alloc_gate_bytes / moe.gate_exp_bytes.max(1))
                    .min(self.pref_alloc_up_bytes / moe.up_exp_bytes.max(1))
                    .min(self.pref_alloc_down_bytes / moe.down_exp_bytes.max(1));
                let g_raw_p = self.archive.tensor_bytes(&moe.gate_tensor_name)?;
                let u_raw_p = self.archive.tensor_bytes(&moe.up_tensor_name)?;
                let d_raw_p = self.archive.tensor_bytes(&moe.down_tensor_name)?;
                let mut idx_c = 0usize;
                for eid in 0..self.cfg.expert_count {
                    if moe.hot_slot_map[eid] < 0 {
                        let gpu = if ngpu >= 2 { idx_c & 1 } else { 0 };
                        idx_c += 1;
                        if gpu == 0 && pref_g0.len() < max_s {
                            pref_loc[eid] = (0, pref_g0.len() as i32);
                            pref_g0.push(eid as i32);
                        } else if gpu == 1 && pref_g1.len() < max_s {
                            pref_loc[eid] = (1, pref_g1.len() as i32);
                            pref_g1.push(eid as i32);
                        } else if pref_g0.len() < max_s {
                            pref_loc[eid] = (0, pref_g0.len() as i32);
                            pref_g0.push(eid as i32);
                        } else if ngpu >= 2 && pref_g1.len() < max_s {
                            pref_loc[eid] = (1, pref_g1.len() as i32);
                            pref_g1.push(eid as i32);
                        }
                    }
                }
                if !pref_g0.is_empty() || !pref_g1.is_empty() {
                    self.rt.prefetch_cold_start(
                        &self.prefetch_cold,
                        g_raw_p, u_raw_p, d_raw_p,
                        moe.gate_exp_bytes, moe.up_exp_bytes, moe.down_exp_bytes,
                        &pref_g0, &pref_g1,
                    )?;
                    prefetched_this_layer = true;
                }
            }

            let prev_ffn_sub = if pending_ffn_inject {
                Some(self.moe_scratch[0].d_accum as *const f32)
            } else {
                None
            };
            pending_ffn_inject = false;
            let mut async_mirror_launched = false;
            let mut small_mirror_started = false;

            if use_cuda_graph && self.tp2_trunk {
                // =========================================================================
                // v10.0 Pass #16: SOLO TRUE TP=2 DUAL-V100 CUDA GRAPH PIPELINE (M = 1..8!)
                // Runs GDN (24V/8QK), QSA (12Q/1KV), SharedExpert (320), AND MoE (53%/47%)
                // in TRUE parallel across BOTH Tesla V100s with ZERO CPU syncs across all 48L!
                // =========================================================================
                let gidx = m - 1;
                if self.tp2_gr_attn_g0[gidx][l].is_null() {
                    self.rt.graph_begin_capture(0)?;
                    let lw = &self.layers[l];
                    self.run_gr_read_fused(prev_ffn_sub, &lw.hc_attn_norm, &lw.hc_attn_down, &lw.hc_attn_up, Some(&lw.hc_attn_inject), m)?;
                    self.tp2_gr_attn_g0[gidx][l] = self.rt.graph_end_capture(0)?;
                }
                self.rt.graph_launch(0, self.tp2_gr_attn_g0[gidx][l])?;
                self.rt.mirror_tp2_readonly_g0_to_g1(self.d_hidden, self.moe_scratch[1].d_hidden, m * h)?;

                if !self.layers[l].is_qsa {
                    if self.tp2_gdn_mid_g0[gidx][l].is_null() {
                        self.rt.graph_begin_capture(0)?;
                        self.emit_tp2_gdn_mid(l, 0, m, is_spec_verify)?;
                        self.tp2_gdn_mid_g0[gidx][l] = self.rt.graph_end_capture(0)?;
                    }
                    if self.tp2_gdn_mid_g1[gidx][l].is_null() {
                        self.rt.graph_begin_capture(1)?;
                        self.emit_tp2_gdn_mid(l, 1, m, is_spec_verify)?;
                        self.tp2_gdn_mid_g1[gidx][l] = self.rt.graph_end_capture(1)?;
                    }
                    self.rt.graph_launch(0, self.tp2_gdn_mid_g0[gidx][l])?;
                    self.rt.graph_launch(1, self.tp2_gdn_mid_g1[gidx][l])?;
                } else {
                    let qi = self.cfg.qsa_index(l).unwrap();
                    if self.tp2_qsa_pre_g0[gidx][qi].is_null() {
                        self.rt.graph_begin_capture(0)?;
                        self.emit_tp2_qsa_pre(l, 0, m)?;
                        self.tp2_qsa_pre_g0[gidx][qi] = self.rt.graph_end_capture(0)?;
                    }
                    if self.tp2_qsa_pre_g1[gidx][qi].is_null() {
                        self.rt.graph_begin_capture(1)?;
                        self.emit_tp2_qsa_pre(l, 1, m)?;
                        self.tp2_qsa_pre_g1[gidx][qi] = self.rt.graph_end_capture(1)?;
                    }
                    self.rt.graph_launch(0, self.tp2_qsa_pre_g0[gidx][qi])?;
                    self.rt.graph_launch(1, self.tp2_qsa_pre_g1[gidx][qi])?;
                    self.rt.qsa_causal_attn(0, self.d_q_cur, self.qsa_k_cache[qi], self.qsa_v_cache[qi], self.d_attn_out, m, start_pos, 12, 1, 256)?;
                    self.rt.qsa_causal_attn(1, self.d_q_cur_g1, self.qsa_k_cache_g1[qi], self.qsa_v_cache_g1[qi], self.d_attn_out_g1, m, start_pos, 12, 1, 256)?;
                    if self.tp2_qsa_mid_g0[gidx][qi].is_null() {
                        self.rt.graph_begin_capture(0)?;
                        self.emit_tp2_qsa_mid(l, 0, m)?;
                        self.tp2_qsa_mid_g0[gidx][qi] = self.rt.graph_end_capture(0)?;
                    }
                    if self.tp2_qsa_mid_g1[gidx][qi].is_null() {
                        self.rt.graph_begin_capture(1)?;
                        self.emit_tp2_qsa_mid(l, 1, m)?;
                        self.tp2_qsa_mid_g1[gidx][qi] = self.rt.graph_end_capture(1)?;
                    }
                    self.rt.graph_launch(0, self.tp2_qsa_mid_g0[gidx][qi])?;
                    self.rt.graph_launch(1, self.tp2_qsa_mid_g1[gidx][qi])?;
                }
                self.rt.reduce_gpu1_into_gpu0_f32(self.d_sub_out, self.d_sub_out_g1 as *const f32, None, m * h)?;

                if self.tp2_ffn_gr_g0[gidx][l].is_null() {
                    self.rt.graph_begin_capture(0)?;
                    let lw = &self.layers[l];
                    self.run_gr_read_fused(Some(self.d_sub_out), &lw.hc_ffn_norm, &lw.hc_ffn_down, &lw.hc_ffn_up, Some(&lw.hc_ffn_inject), m)?;
                    self.tp2_ffn_gr_g0[gidx][l] = self.rt.graph_end_capture(0)?;
                }
                self.rt.graph_launch(0, self.tp2_ffn_gr_g0[gidx][l])?;
                self.rt.mirror_tp2_readonly_g0_to_g1(self.d_hidden, self.moe_scratch[1].d_hidden, m * h)?;

                if self.tp2_shexp_rt_g0[gidx][l].is_null() {
                    self.rt.graph_begin_capture(0)?;
                    self.emit_tp2_shexp_rt_g0(l, m)?;
                    self.tp2_shexp_rt_g0[gidx][l] = self.rt.graph_end_capture(0)?;
                }
                if self.tp2_shexp_g1[gidx][l].is_null() {
                    self.rt.graph_begin_capture(1)?;
                    self.emit_tp2_shexp_g1(l, m)?;
                    self.tp2_shexp_g1[gidx][l] = self.rt.graph_end_capture(1)?;
                }
                self.rt.graph_launch(0, self.tp2_shexp_rt_g0[gidx][l])?;
                self.rt.graph_launch(1, self.tp2_shexp_g1[gidx][l])?;

                let moe = &self.layers[l].moe;
                let sc0 = &self.moe_scratch[0];
                let can_fused_q4k = moe.hot_gate_dtype == TensorDType::Q4K
                    && moe.hot_up_dtype == TensorDType::Q4K
                    && moe.hot_down_dtype == TensorDType::Q5_1;
                let can_fused_iq = is_iq_fused_moe(moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype);
                if m >= 1 && !moe.d_exp_gate_ptrs[0].is_null() && (can_fused_q4k || can_fused_iq) {
                    let topk_w_src = if m == 1 {
                        unsafe { (self.d_topk_ids as *const f32).add(self.cfg.expert_used_count) }
                    } else {
                        self.d_topk_w as *const f32
                    };
                    // Hidden is ALREADY on GPU 1 (`sc1.d_hidden`) -> relay ONLY TopK (<= 640 bytes!)!
                    self.rt.relay_hidden_and_topk_start(
                        self.d_hidden, 0,
                        self.d_topk_ids, topk_w_src,
                        m * self.cfg.expert_used_count,
                        true,
                    )?;
                    self.rt.moe_hot_grouped_from_topk(
                        0, self.d_topk_ids, topk_w_src,
                        moe.d_exp_gate_ptrs[0] as *const *const c_void,
                        moe.d_exp_up_ptrs[0] as *const *const c_void,
                        moe.d_exp_down_ptrs[0] as *const *const c_void,
                        moe.d_exp_gpu_slot[0] as *const u8, 0,
                        moe.hot_gate_dtype, moe.hot_down_dtype,
                        self.d_hidden, sc0.d_act, sc0.d_accum,
                        m, self.cfg.expert_count, self.cfg.expert_used_count, h, self.cfg.expert_ffn_len,
                    )?;
                    let sc1 = &self.moe_scratch[1];
                    self.rt.relay_hidden_and_topk_finish(
                        std::ptr::null_mut(), 0,
                        sc1.d_tok_idx, sc1.d_tok_w,
                        m * self.cfg.expert_used_count,
                    )?;
                    // NOTE: sc1.d_accum already holds GPU 1 Half-SharedExpert -> accumulate routed MoE directly!
                    self.rt.moe_hot_grouped_from_topk(
                        1, sc1.d_tok_idx, sc1.d_tok_w,
                        moe.d_exp_gate_ptrs[1] as *const *const c_void,
                        moe.d_exp_up_ptrs[1] as *const *const c_void,
                        moe.d_exp_down_ptrs[1] as *const *const c_void,
                        moe.d_exp_gpu_slot[1] as *const u8, 1,
                        moe.hot_gate_dtype, moe.hot_down_dtype,
                        sc1.d_hidden, sc1.d_act, sc1.d_accum,
                        m, self.cfg.expert_count, self.cfg.expert_used_count, h, self.cfg.expert_ffn_len,
                    )?;
                    *hot_hits += (m * self.cfg.expert_used_count) as u64;
                    *gpu0_runs += 1;
                    *gpu1_runs += 1;
                    self.rt.reduce_gpu1_into_gpu0_f32(sc0.d_accum, sc1.d_accum as *const f32, None, m * h)?;
                    if cv_scale != 0.0 {
                        if let Some(ref cv) = self.layers[l].cv_dir {
                            self.rt.control_vector_steer(0, sc0.d_accum, cv.ptr as *const f32, cv_scale, m, h)?;
                        }
                    }
                    if l + 1 < self.cfg.block_count {
                        pending_ffn_inject = true;
                    } else if compute_last_logits && self.mtp.is_none() {
                        pending_ffn_inject = true;
                    } else {
                        self.rt.gr_inject_add(0, self.d_h4, sc0.d_accum, self.d_gr_inj, m, hc, h)?;
                    }
                    continue;
                }
                if m == 1 {
                    let mut packed = [0u8; 80];
                    let k_len = self.cfg.expert_used_count;
                    if k_len <= 10 {
                        self.rt.download_bytes(0, &mut packed[..k_len * 8], self.d_topk_ids as *const c_void)?;
                        for j in 0..k_len {
                            topk_ids_h[j] = i32::from_le_bytes(packed[j * 4..j * 4 + 4].try_into().unwrap());
                            topk_w_h[j] = f32::from_le_bytes(packed[(k_len + j) * 4..(k_len + j) * 4 + 4].try_into().unwrap());
                        }
                    } else {
                        let topk_w_dst = unsafe { (self.d_topk_ids as *mut f32).add(k_len) };
                        self.rt.download_bytes(0, unsafe { std::slice::from_raw_parts_mut(topk_ids_h.as_mut_ptr() as *mut u8, topk_ids_h.len() * 4) }, self.d_topk_ids as *const c_void)?;
                        self.rt.download_f32(0, &mut topk_w_h, topk_w_dst)?;
                    }
                } else {
                    self.rt.download_bytes(0, unsafe {
                        std::slice::from_raw_parts_mut(topk_ids_h.as_mut_ptr() as *mut u8, topk_ids_h.len() * 4)
                    }, self.d_topk_ids as *const c_void)?;
                    self.rt.download_f32(0, &mut topk_w_h, self.d_topk_w)?;
                }
            } else if use_cuda_graph {
                // =========================================================================
                // v8.0 PER-LAYER M=1..5 STATIC TRUNK CUDA GRAPH (1,344 launches/verify -> 60!)
                // =========================================================================
                let gidx = m - 1;
                if !self.layers[l].is_qsa {
                    if self.mt_gdn_graphs[gidx][l].is_null() {
                        self.rt.graph_begin_capture(0)?;
                        self.emit_gdn_trunk_mt(l, prev_ffn_sub, m, is_spec_verify)?;
                        self.mt_gdn_graphs[gidx][l] = self.rt.graph_end_capture(0)?;
                    }
                    self.rt.graph_launch(0, self.mt_gdn_graphs[gidx][l])?;
                } else {
                    let qi = self.cfg.qsa_index(l).unwrap();
                    if self.mt_qsa_pre_graphs[gidx][qi].is_null() {
                        self.rt.graph_begin_capture(0)?;
                        self.emit_qsa_pre_mt(l, prev_ffn_sub, m)?;
                        self.mt_qsa_pre_graphs[gidx][qi] = self.rt.graph_end_capture(0)?;
                    }
                    self.rt.graph_launch(0, self.mt_qsa_pre_graphs[gidx][qi])?;
                    if tree_meta.is_some() {
                        self.rt.qsa_tree_attn(
                            0, self.d_q_cur, self.qsa_k_cache[qi], self.qsa_v_cache[qi],
                            self.d_tree_meta, self.d_attn_out, m, start_pos, m,
                            self.cfg.head_count, self.cfg.head_count_kv, self.cfg.key_length,
                        )?;
                    } else {
                        self.rt.qsa_causal_attn(
                            0, self.d_q_cur, self.qsa_k_cache[qi], self.qsa_v_cache[qi],
                            self.d_attn_out, m, start_pos,
                            self.cfg.head_count, self.cfg.head_count_kv, self.cfg.key_length,
                        )?;
                    }
                    if self.mt_qsa_post_graphs[gidx][qi].is_null() {
                        self.rt.graph_begin_capture(0)?;
                        self.emit_qsa_post_mt(l, m)?;
                        self.mt_qsa_post_graphs[gidx][qi] = self.rt.graph_end_capture(0)?;
                    }
                    self.rt.graph_launch(0, self.mt_qsa_post_graphs[gidx][qi])?;
                }

                // v10.0 Pass #25: ROUTER-FIRST OVERLAPPED EP=2 + FULL CUDA-GRAPHED MoE!
                // Router+TopK ALREADY ran at the end of mt_gdn_graphs / mt_qsa_post_graphs -> d_hidden + topk are ready at t=0!
                // Immediately relay d_hidden + topk -> GPU 1 & launch GPU 1 MoE IN PARALLEL with GPU 0's 38us SharedExpert + MoE!
                let moe = &self.layers[l].moe;
                let sc0 = &self.moe_scratch[0];
                let can_fused_q4k = moe.hot_gate_dtype == TensorDType::Q4K
                    && moe.hot_up_dtype == TensorDType::Q4K
                    && moe.hot_down_dtype == TensorDType::Q5_1;
                let can_fused_iq = is_iq_fused_moe(moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype);
                if m >= 1 && !moe.d_exp_gate_ptrs[0].is_null() && (can_fused_q4k || can_fused_iq) {
                    let topk_w_src = if m == 1 {
                        unsafe { (self.d_topk_ids as *const f32).add(self.cfg.expert_used_count) }
                    } else {
                        self.d_topk_w as *const f32
                    };
                    if ngpu >= 2 {
                        let sc1 = &self.moe_scratch[1];
                        // 1. Start GPU 0 -> Host D2H of d_hidden + topk immediately on dma_streams[0]!
                        self.rt.relay_hidden_and_topk_start(
                            self.d_hidden, m * h,
                            self.d_topk_ids, topk_w_src,
                            m * self.cfg.expert_used_count,
                            false,
                        )?;
                        // 2. Zero GPU 1 d_accum BEFORE waiting on dma_done (100% hidden during GPU 0 trunk -> 0 us!)
                        self.rt.memset_zero(1, sc1.d_accum as *mut c_void, m * h * 4)?;
                        // 3. H2D d_hidden + topk -> GPU 1 & immediately launch 1-call CUDA-Graphed GPU 1 MoE!
                        self.rt.relay_hidden_and_topk_finish(
                            sc1.d_hidden, m * h,
                            sc1.d_tok_idx, sc1.d_tok_w,
                            m * self.cfg.expert_used_count,
                        )?;
                        if self.mt_moe_g1_graphs[gidx][l].is_null() {
                            self.rt.moe_init_carveouts(1)?;
                            self.rt.graph_begin_capture(1)?;
                            self.rt.moe_hot_grouped_from_topk(
                                1, sc1.d_tok_idx, sc1.d_tok_w,
                                moe.d_exp_gate_ptrs[1] as *const *const c_void,
                                moe.d_exp_up_ptrs[1] as *const *const c_void,
                                moe.d_exp_down_ptrs[1] as *const *const c_void,
                                moe.d_exp_gpu_slot[1] as *const u8, 1,
                                moe.hot_gate_dtype, moe.hot_down_dtype,
                                sc1.d_hidden, sc1.d_act, sc1.d_accum,
                                m, self.cfg.expert_count, self.cfg.expert_used_count, h, self.cfg.expert_ffn_len,
                            )?;
                            self.mt_moe_g1_graphs[gidx][l] = self.rt.graph_end_capture(1)?;
                        }
                        self.rt.graph_launch(1, self.mt_moe_g1_graphs[gidx][l])?;
                    }
                    // 4. Launch 1-call CUDA-Graphed GPU 0 SharedExpert (38 us) + MoE IN PARALLEL with GPU 1!
                    if self.mt_shexp_moe_g0_graphs[gidx][l].is_null() {
                        self.rt.moe_init_carveouts(0)?;
                        self.rt.graph_begin_capture(0)?;
                        self.emit_shexp_only_mt(l, m)?;
                        self.rt.moe_hot_grouped_from_topk(
                            0, self.d_topk_ids, topk_w_src,
                            moe.d_exp_gate_ptrs[0] as *const *const c_void,
                            moe.d_exp_up_ptrs[0] as *const *const c_void,
                            moe.d_exp_down_ptrs[0] as *const *const c_void,
                            moe.d_exp_gpu_slot[0] as *const u8, 0,
                            moe.hot_gate_dtype, moe.hot_down_dtype,
                            self.d_hidden, sc0.d_act, sc0.d_accum,
                            m, self.cfg.expert_count, self.cfg.expert_used_count, h, self.cfg.expert_ffn_len,
                        )?;
                        self.mt_shexp_moe_g0_graphs[gidx][l] = self.rt.graph_end_capture(0)?;
                    }
                    self.rt.graph_launch(0, self.mt_shexp_moe_g0_graphs[gidx][l])?;
                    *hot_hits += (m * self.cfg.expert_used_count) as u64;
                    *gpu0_runs += 1;
                    if ngpu >= 2 {
                        *gpu1_runs += 1;
                        self.rt.reduce_gpu1_into_gpu0_f32(sc0.d_accum, self.moe_scratch[1].d_accum as *const f32, None, m * h)?;
                    }
                    if cv_scale != 0.0 {
                        if let Some(ref cv) = self.layers[l].cv_dir {
                            self.rt.control_vector_steer(0, sc0.d_accum, cv.ptr as *const f32, cv_scale, m, h)?;
                        }
                    }
                    if l + 1 < self.cfg.block_count {
                        pending_ffn_inject = true;
                    } else if compute_last_logits && self.mtp.is_none() {
                        pending_ffn_inject = true;
                    } else {
                        self.rt.gr_inject_add(0, self.d_h4, sc0.d_accum, self.d_gr_inj, m, hc, h)?;
                    }
                    continue;
                }
                if self.mt_shexp_rt_graphs[gidx][l].is_null() {
                    self.rt.graph_begin_capture(0)?;
                    self.emit_shexp_only_mt(l, m)?;
                    self.mt_shexp_rt_graphs[gidx][l] = self.rt.graph_end_capture(0)?;
                }
                self.rt.graph_launch(0, self.mt_shexp_rt_graphs[gidx][l])?;

                if m == 1 {
                    let mut packed = [0u8; 80];
                    let k_len = self.cfg.expert_used_count;
                    if k_len <= 10 {
                        self.rt.download_bytes(0, &mut packed[..k_len * 8], self.d_topk_ids as *const c_void)?;
                        for j in 0..k_len {
                            topk_ids_h[j] = i32::from_le_bytes(packed[j * 4..j * 4 + 4].try_into().unwrap());
                            topk_w_h[j] = f32::from_le_bytes(packed[(k_len + j) * 4..(k_len + j) * 4 + 4].try_into().unwrap());
                        }
                    } else {
                        let topk_w_dst = unsafe { (self.d_topk_ids as *mut f32).add(k_len) };
                        self.rt.download_bytes(0, unsafe { std::slice::from_raw_parts_mut(topk_ids_h.as_mut_ptr() as *mut u8, topk_ids_h.len() * 4) }, self.d_topk_ids as *const c_void)?;
                        self.rt.download_f32(0, &mut topk_w_h, topk_w_dst)?;
                    }
                } else {
                    self.rt.download_bytes(0, unsafe {
                        std::slice::from_raw_parts_mut(topk_ids_h.as_mut_ptr() as *mut u8, topk_ids_h.len() * 4)
                    }, self.d_topk_ids as *const c_void)?;
                    self.rt.download_f32(0, &mut topk_w_h, self.d_topk_w)?;
                }
            } else {
                // ---- A. Exact 4-Stream Gated Residual Read (Attn/GDN) + Fused Prev-Layer FFN Inject! ----
                let ts = if prof { let _ = self.rt.sync_all(); Some(Instant::now()) } else { None };
                {
                    let lw = &self.layers[l];
                    self.run_gr_read_fused(prev_ffn_sub, &lw.hc_attn_norm, &lw.hc_attn_down, &lw.hc_attn_up, Some(&lw.hc_attn_inject), m)?;
                }
                if let Some(t0) = ts { let _ = self.rt.sync_all(); t_gr += t0.elapsed().as_secs_f64() * 1000.0; }

                // ---- B. Batched Sequence Mixer (36L WY-GDN vs 12L HMMA QSA) ----
                let ts = if prof { Some(Instant::now()) } else { None };
                let is_qsa = self.layers[l].is_qsa;
                if self.tp2_trunk {
                    self.rt.mirror_tp2_readonly_g0_to_g1(self.d_hidden, self.moe_scratch[1].d_hidden, m * h)?;
                    if is_qsa {
                        let qi = self.cfg.qsa_index(l).unwrap();
                        self.emit_tp2_qsa_pre(l, 0, m)?;
                        self.emit_tp2_qsa_pre(l, 1, m)?;
                        self.rt.qsa_causal_attn(0, self.d_q_cur, self.qsa_k_cache[qi], self.qsa_v_cache[qi], self.d_attn_out, m, start_pos, 12, 1, 256)?;
                        self.rt.qsa_causal_attn(1, self.d_q_cur_g1, self.qsa_k_cache_g1[qi], self.qsa_v_cache_g1[qi], self.d_attn_out_g1, m, start_pos, 12, 1, 256)?;
                        self.emit_tp2_qsa_mid(l, 0, m)?;
                        self.emit_tp2_qsa_mid(l, 1, m)?;
                    } else {
                        self.emit_tp2_gdn_mid(l, 0, m, is_spec_verify)?;
                        self.emit_tp2_gdn_mid(l, 1, m, is_spec_verify)?;
                    }
                    self.rt.reduce_gpu1_into_gpu0_f32(self.d_sub_out, self.d_sub_out_g1 as *const f32, None, m * h)?;
                } else if is_qsa {
                    let lw = &self.layers[l];
                    let qi = self.cfg.qsa_index(l).unwrap();
                    let qp = lw.q_proj.as_ref().unwrap();
                    let kp = lw.k_proj.as_ref().unwrap();
                    let vp = lw.v_proj.as_ref().unwrap();
                    let op = lw.o_proj.as_ref().unwrap();

                    self.rt.linear_forward_ex(0, qp.ptr, qp.dtype, self.d_hidden, self.d_q_full, m, self.cfg.head_count * 2 * self.cfg.key_length, h, 1.0, false, m >= 24 && qp.dtype != TensorDType::W4NL64)?;
                    self.rt.qsa_split_q_gate(0, self.d_q_full, self.d_q_cur, self.d_q_gate, m, self.cfg.head_count, self.cfg.key_length)?;
                    self.rt.linear_forward_ex(0, kp.ptr, kp.dtype, self.d_hidden, self.d_k, m, self.cfg.head_count_kv * self.cfg.key_length, h, 1.0, false, can_reuse_x(qp.dtype, kp.dtype, m))?;
                    self.rt.linear_forward_ex(0, vp.ptr, vp.dtype, self.d_hidden, self.d_v, m, self.cfg.head_count_kv * self.cfg.value_length, h, 1.0, false, can_reuse_x(kp.dtype, vp.dtype, m))?;

                    let (d_rope_p, d_kv_p) = if tree_meta.is_some() {
                        unsafe { (std::ptr::addr_of!((*self.d_tree_meta).rope_pos[0]), std::ptr::addr_of!((*self.d_tree_meta).kv_slots[0])) }
                    } else {
                        (self.d_pos as *const i32, self.d_pos as *const i32)
                    };
                    self.rt.qk_norm_rope(
                        0, self.d_q_cur, self.d_k,
                        lw.q_norm.as_ref().unwrap().ptr as *const f32,
                        lw.k_norm.as_ref().unwrap().ptr as *const f32,
                        d_rope_p, m, self.cfg.head_count, self.cfg.head_count_kv,
                        self.cfg.key_length, self.cfg.rope_dim, self.cfg.rope_freq_base, self.cfg.rms_norm_eps,
                    )?;
                    self.rt.q8_kv_append(0, self.d_k, self.d_v, self.qsa_k_cache[qi], self.qsa_v_cache[qi], d_kv_p, m, self.cfg.head_count_kv, self.cfg.key_length)?;
                    if tree_meta.is_some() {
                        self.rt.qsa_tree_attn(0, self.d_q_cur, self.qsa_k_cache[qi], self.qsa_v_cache[qi], self.d_tree_meta, self.d_attn_out, m, start_pos, m, self.cfg.head_count, self.cfg.head_count_kv, self.cfg.key_length)?;
                    } else {
                        self.rt.qsa_causal_attn(0, self.d_q_cur, self.qsa_k_cache[qi], self.qsa_v_cache[qi], self.d_attn_out, m, start_pos, self.cfg.head_count, self.cfg.head_count_kv, self.cfg.key_length)?;
                    }
                    self.rt.qsa_apply_sigmoid_gate(0, self.d_attn_out, self.d_q_gate, m * self.cfg.head_count * self.cfg.value_length)?;
                    self.rt.linear_forward_ex(0, op.ptr, op.dtype, self.d_attn_out, self.d_sub_out, m, h, self.cfg.head_count * self.cfg.value_length, 1.0, false, m >= 24 && op.dtype != TensorDType::W4NL64)?;
                } else {
                    let lw = &self.layers[l];
                    let gi = self.cfg.gdn_index(l).unwrap();
                    let qkv_w = lw.q_proj.as_ref().unwrap();
                    let gate_w = lw.k_proj.as_ref().unwrap();
                    let out_w = lw.o_proj.as_ref().unwrap();
                    let alpha_w = lw.ssm_alpha.as_ref().unwrap();
                    let beta_w = lw.ssm_beta.as_ref().unwrap();

                    self.rt.linear_forward_ex(0, qkv_w.ptr, qkv_w.dtype, self.d_hidden, self.d_q_full, m, 10240, h, 1.0, false, m >= 24 && qkv_w.dtype != TensorDType::W4NL64)?;
                    self.rt.linear_forward_ex(0, gate_w.ptr, gate_w.dtype, self.d_hidden, self.d_q_gate, m, 6144, h, 1.0, false, can_reuse_x(qkv_w.dtype, gate_w.dtype, m))?;
                    self.rt.linear_forward_ex(0, alpha_w.ptr, alpha_w.dtype, self.d_hidden, self.d_k, m, self.cfg.ssm_time_step_rank, h, 1.0, false, can_reuse_x(gate_w.dtype, alpha_w.dtype, m))?;
                    self.rt.linear_forward_ex(0, beta_w.ptr, beta_w.dtype, self.d_hidden, self.d_v, m, self.cfg.ssm_time_step_rank, h, 1.0, false, can_reuse_x(alpha_w.dtype, beta_w.dtype, m))?;

                    let save_step_snaps = is_spec_verify;
                    if save_step_snaps {
                        let mut conv_snaps = QdSlotPtrs16 { p: [std::ptr::null_mut(); 16] };
                        let mut ssm_snaps  = QdSlotPtrs16 { p: [std::ptr::null_mut(); 16] };
                        for ts_i in 0..(m - 1) {
                            conv_snaps.p[ts_i] = self.gdn_step_conv_snap[ts_i][gi] as *mut c_void;
                            ssm_snaps.p[ts_i]  = self.gdn_step_ssm_snap[ts_i][gi] as *mut c_void;
                        }
                        self.rt.gdn_conv1d_silu_tree(
                            0, self.d_q_full, lw.ssm_conv1d.as_ref().unwrap().ptr as *const f32,
                            self.gdn_conv_states[gi], conv_snaps, self.d_tree_meta, self.d_conv_out, m, 10240,
                        )?;
                        if self.gdn_snap_fp16 {
                            self.rt.gdn_recurrent_step_tree_f16s(
                                0, self.d_conv_out, self.d_k, self.d_v, self.d_q_gate,
                                lw.ssm_a.as_ref().unwrap().ptr as *const f32,
                                lw.ssm_dt_bias.as_ref().unwrap().ptr as *const f32,
                                lw.ssm_norm.as_ref().unwrap().ptr as *const f32,
                                self.gdn_ssm_states[gi], ssm_snaps, self.d_tree_meta, self.d_attn_out,
                                m, self.cfg.ssm_time_step_rank, self.cfg.ssm_state_size, self.cfg.ssm_group_count, self.cfg.rms_norm_eps,
                            )?;
                        } else {
                            self.rt.gdn_recurrent_step_tree(
                                0, self.d_conv_out, self.d_k, self.d_v, self.d_q_gate,
                                lw.ssm_a.as_ref().unwrap().ptr as *const f32,
                                lw.ssm_dt_bias.as_ref().unwrap().ptr as *const f32,
                                lw.ssm_norm.as_ref().unwrap().ptr as *const f32,
                                self.gdn_ssm_states[gi], ssm_snaps, self.d_tree_meta, self.d_attn_out,
                                m, self.cfg.ssm_time_step_rank, self.cfg.ssm_state_size, self.cfg.ssm_group_count, self.cfg.rms_norm_eps,
                            )?;
                        }
                    } else {
                        self.rt.gdn_conv1d_silu(0, self.d_q_full, lw.ssm_conv1d.as_ref().unwrap().ptr as *const f32, self.gdn_conv_states[gi], self.d_conv_out, m, 10240, self.cfg.ssm_conv_kernel)?;
                        self.rt.gdn_recurrent_step(
                            0, self.d_conv_out, self.d_k, self.d_v, self.d_q_gate,
                            lw.ssm_a.as_ref().unwrap().ptr as *const f32,
                            lw.ssm_dt_bias.as_ref().unwrap().ptr as *const f32,
                            lw.ssm_norm.as_ref().unwrap().ptr as *const f32,
                            self.gdn_ssm_states[gi], self.d_attn_out,
                            m, self.cfg.ssm_time_step_rank, self.cfg.ssm_state_size, self.cfg.ssm_group_count, self.cfg.rms_norm_eps,
                        )?;
                    }
                    self.rt.linear_forward_ex(0, out_w.ptr, out_w.dtype, self.d_attn_out, self.d_sub_out, m, h, 6144, 1.0, false, m >= 24 && !save_step_snaps && out_w.dtype != TensorDType::W4NL64)?;
                }
                if let Some(t0) = ts {
                    let _ = self.rt.sync_all();
                    let dt = t0.elapsed().as_secs_f64() * 1000.0;
                    if is_qsa { t_qsa += dt; } else { t_gdn += dt; }
                }

                // ---- C. FUSED Attn GR Write + FFN GR Read (eliminates 48 x 160 MiB HBM2 re-read!) ----
                let ts = if prof { Some(Instant::now()) } else { None };
                {
                    let lw = &self.layers[l];
                    self.run_gr_read_fused(Some(self.d_sub_out), &lw.hc_ffn_norm, &lw.hc_ffn_down, &lw.hc_ffn_up, Some(&lw.hc_ffn_inject), m)?;
                }
                if let Some(t0) = ts { let _ = self.rt.sync_all(); t_gr += t0.elapsed().as_secs_f64() * 1000.0; }

                let use_pf_hmma_layer = {
                    let moe = &self.layers[l].moe;
                    let can_pf_hmma = matches!(moe.hot_gate_dtype, TensorDType::IQ2S | TensorDType::IQ3XXS | TensorDType::IQ3S | TensorDType::IQ4XS)
                        && moe.hot_up_dtype == moe.hot_gate_dtype
                        && matches!(moe.hot_down_dtype, TensorDType::IQ4NL | TensorDType::Q2_0)
                        && std::env::var("QD_PF_HMMA").map(|v| v != "0").unwrap_or(true);
                    m > 64 && m <= 4096 && !self.tp2_trunk && !moe.d_exp_gate_ptrs[0].is_null() && can_pf_hmma
                };

                // v6.0/v8.0/v11.1 TBO OVERLAP: Launch Async Mirror (GPU 0 -> Host/GPU 1) RIGHT NOW!
                // When use_pf_hmma_layer is active (m > 64), d_x_fp16[0] ALREADY holds exact FP16 hidden from gr_gated_mean
                // AND GPU 1 consumes d_x_fp16[1] directly -> ZERO GPU0 pack, ZERO GPU1 unpack, ZERO GPU1 re-pack!
                if self.tp2_trunk {
                    if prefetched_this_layer {
                        self.rt.prefetch_cold_wait()?;
                    }
                    self.rt.mirror_tp2_readonly_g0_to_g1(self.d_hidden, self.moe_scratch[1].d_hidden, m * h)?;
                } else if use_pf_hmma_layer && ngpu >= 2 {
                    if prefetched_this_layer {
                        self.rt.prefetch_cold_wait()?;
                    }
                    self.rt.mirror_gpu0_to_gpu1_async_start(std::ptr::null(), std::ptr::null_mut(), m * h)?;
                    async_mirror_launched = true;
                } else if m >= 16 && ngpu >= 2 && !want_cpu_prefill {
                    if prefetched_this_layer {
                        self.rt.prefetch_cold_wait()?;
                    }
                    self.rt.mirror_gpu0_to_gpu1_async_start(self.d_hidden, self.moe_scratch[1].d_hidden, m * h)?;
                    async_mirror_launched = true;
                } else if m <= 8 && ngpu >= 2 {
                    self.rt.mirror_small_start(self.d_hidden, m * h)?;
                    small_mirror_started = true;
                }

                // Shared Expert (with exact per-token sigmoid scalar gate `ffn_gate_inp_shexp`!)
                let ts = if prof { Some(Instant::now()) } else { None };
                {
                    let moe = &self.layers[l].moe;
                    let sc0 = &self.moe_scratch[0];

                    // v11.0/v11.1 ROUTER-FIRST + ZERO-COPY FP16 OVERLAPPED EP=2 HMMA MoE PREFILL (M > 64):
                    if use_pf_hmma_layer {
                        self.rt.linear_forward_ex(0, moe.shexp_gate.ptr, moe.shexp_gate.dtype, self.d_hidden, sc0.d_gate, m, self.cfg.shared_ffn_len, h, 1.0, false, m >= 24 && moe.shexp_gate.dtype != TensorDType::W4NL64)?;
                        self.rt.linear_forward_ex(0, moe.shexp_up.ptr, moe.shexp_up.dtype, self.d_hidden, sc0.d_up, m, self.cfg.shared_ffn_len, h, 1.0, false, can_reuse_x(moe.shexp_gate.dtype, moe.shexp_up.dtype, m))?;
                        self.rt.linear_forward_ex(0, moe.gate_inp.ptr, moe.gate_inp.dtype, self.d_hidden, self.d_router, m, self.cfg.expert_count, h, 1.0, false, can_reuse_x(moe.shexp_up.dtype, moe.gate_inp.dtype, m))?;
                        self.rt.silu_mul(0, sc0.d_gate, sc0.d_up, sc0.d_act, m * self.cfg.shared_ffn_len)?;
                        self.rt.moe_router_topk(0, self.d_router, self.d_topk_ids, self.d_topk_w, m, self.cfg.expert_count, self.cfg.expert_used_count)?;
                        if let Some(t0) = ts { let _ = self.rt.sync_all(); t_shexp_rt += t0.elapsed().as_secs_f64() * 1000.0; }

                        let ts_m = if prof { Some(Instant::now()) } else { None };
                        if ngpu >= 2 {
                            let sc1 = &self.moe_scratch[1];
                            if async_mirror_launched {
                                self.rt.mirror_gpu0_to_gpu1_async_wait()?;
                                self.rt.memset_zero(1, sc1.d_accum as *mut c_void, m * h * 4)?;
                            } else {
                                if prefetched_this_layer {
                                    self.rt.prefetch_cold_wait()?;
                                }
                                self.rt.mirror_gpu0_to_gpu1_f32(self.d_hidden, sc1.d_hidden, None, m * h)?;
                                self.rt.memset_zero(1, sc1.d_accum as *mut c_void, m * h * 4)?;
                            }
                            self.rt.mirror_topk_g0_to_g1(
                                self.d_topk_ids, self.d_topk_w,
                                sc1.d_tok_idx, sc1.d_tok_w,
                                m * self.cfg.expert_used_count,
                            )?;
                        }
                        if let Some(t0) = ts_m { let _ = self.rt.sync_all(); t_mirror += t0.elapsed().as_secs_f64() * 1000.0; }

                        let ts_h = if prof { Some(Instant::now()) } else { None };
                        if ngpu >= 2 {
                            let sc1 = &self.moe_scratch[1];
                            // Pass NULL x_gpu when async_mirror_launched -> GPU 1 reads d_x_fp16[1] directly (0 unpack/re-pack)!
                            let g1_x_ptr = if async_mirror_launched { std::ptr::null() } else { sc1.d_hidden as *const f32 };
                            self.rt.moe_prefill_hmma_from_topk(
                                1, sc1.d_tok_idx, sc1.d_tok_w,
                                moe.d_exp_gate_ptrs[1] as *const *const c_void,
                                moe.d_exp_up_ptrs[1] as *const *const c_void,
                                moe.d_exp_down_ptrs[1] as *const *const c_void,
                                moe.d_exp_gpu_slot[1] as *const u8, 1,
                                moe.hot_gate_dtype, moe.hot_down_dtype,
                                g1_x_ptr, sc1.d_accum,
                                m, self.cfg.expert_count, self.cfg.expert_used_count, h, self.cfg.expert_ffn_len,
                            )?;
                        }
                        // Overlap GPU 0 ShexpDown + GateScale + GPU 0 HMMA MoE concurrently with GPU 1!
                        self.rt.linear_forward(0, moe.shexp_down.ptr, moe.shexp_down.dtype, sc0.d_act, sc0.d_accum, m, h, self.cfg.shared_ffn_len, false)?;
                        self.rt.shared_expert_gate_scale(0, self.d_hidden, moe.shexp_gate_inp.ptr as *const f32, sc0.d_accum, m, h)?;
                        self.rt.moe_prefill_hmma_from_topk(
                            0, self.d_topk_ids, self.d_topk_w,
                            moe.d_exp_gate_ptrs[0] as *const *const c_void,
                            moe.d_exp_up_ptrs[0] as *const *const c_void,
                            moe.d_exp_down_ptrs[0] as *const *const c_void,
                            moe.d_exp_gpu_slot[0] as *const u8, 0,
                            moe.hot_gate_dtype, moe.hot_down_dtype,
                            self.d_hidden, sc0.d_accum,
                            m, self.cfg.expert_count, self.cfg.expert_used_count, h, self.cfg.expert_ffn_len,
                        )?;
                        *hot_hits += (m * self.cfg.expert_used_count) as u64;
                        *gpu0_runs += 1;
                        if ngpu >= 2 { *gpu1_runs += 1; }
                        if let Some(t0) = ts_h { let _ = self.rt.sync_all(); t_hot += t0.elapsed().as_secs_f64() * 1000.0; }

                        let ts_tp = if prof { Some(Instant::now()) } else { None };
                        if ngpu >= 2 {
                            self.rt.reduce_gpu1_into_gpu0_f32(sc0.d_accum, self.moe_scratch[1].d_accum as *const f32, None, m * h)?;
                        }
                        if let Some(t0) = ts_tp { let _ = self.rt.sync_all(); t_tp2 += t0.elapsed().as_secs_f64() * 1000.0; }

                        if cv_scale != 0.0 {
                            if let Some(ref cv) = self.layers[l].cv_dir {
                                self.rt.control_vector_steer(0, sc0.d_accum, cv.ptr as *const f32, cv_scale, m, h)?;
                            }
                        }
                        if l + 1 < self.cfg.block_count {
                            pending_ffn_inject = true;
                        } else if compute_last_logits && self.mtp.is_none() {
                            pending_ffn_inject = true;
                        } else {
                            self.rt.gr_inject_add(0, self.d_h4, sc0.d_accum, self.d_gr_inj, m, hc, h)?;
                        }
                        continue;
                    }

                    if self.tp2_trunk {
                        self.emit_tp2_shexp_rt_g0(l, m)?;
                        self.emit_tp2_shexp_g1(l, m)?;
                    } else {
                        if m == 1 && moe.shexp_gate.dtype == TensorDType::Q8_0Soa && moe.shexp_up.dtype == TensorDType::Q8_0Soa {
                            self.rt.shexp_m1_gate_up_silu_q8_soa(0, moe.shexp_gate.ptr, moe.shexp_up.ptr, self.d_hidden, sc0.d_act, h, self.cfg.shared_ffn_len)?;
                            self.rt.linear_forward(0, moe.gate_inp.ptr, moe.gate_inp.dtype, self.d_hidden, self.d_router, 1, self.cfg.expert_count, h, false)?;
                        } else {
                            self.rt.linear_forward(0, moe.shexp_gate.ptr, moe.shexp_gate.dtype, self.d_hidden, sc0.d_gate, m, self.cfg.shared_ffn_len, h, false)?;
                            self.rt.linear_forward_ex(0, moe.shexp_up.ptr, moe.shexp_up.dtype, self.d_hidden, sc0.d_up, m, self.cfg.shared_ffn_len, h, 1.0, false, can_reuse_x(moe.shexp_gate.dtype, moe.shexp_up.dtype, m))?;
                            self.rt.linear_forward_ex(0, moe.gate_inp.ptr, moe.gate_inp.dtype, self.d_hidden, self.d_router, m, self.cfg.expert_count, h, 1.0, false, can_reuse_x(moe.shexp_up.dtype, moe.gate_inp.dtype, m))?;
                            self.rt.silu_mul(0, sc0.d_gate, sc0.d_up, sc0.d_act, m * self.cfg.shared_ffn_len)?;
                        }
                        self.rt.linear_forward(0, moe.shexp_down.ptr, moe.shexp_down.dtype, sc0.d_act, sc0.d_accum, m, h, self.cfg.shared_ffn_len, false)?;
                        self.rt.shared_expert_gate_scale(0, self.d_hidden, moe.shexp_gate_inp.ptr as *const f32, sc0.d_accum, m, h)?;
                        let topk_w_dst = if m == 1 {
                            unsafe { (self.d_topk_ids as *mut f32).add(self.cfg.expert_used_count) }
                        } else {
                            self.d_topk_w
                        };
                        self.rt.moe_router_topk(0, self.d_router, self.d_topk_ids, topk_w_dst, m, self.cfg.expert_count, self.cfg.expert_used_count)?;
                    }
                    let topk_w_dst = if m == 1 {
                        unsafe { (self.d_topk_ids as *mut f32).add(self.cfg.expert_used_count) }
                    } else {
                        self.d_topk_w
                    };

                    // v8.0 ZERO-SYNC GPU-BUILT EP=2 GROUPED MoE (100%-resident layers like Swift-1.5 IQ3_S!):
                    // Eliminates 96 topk D2H stalls + 48 CPU Vec allocs + 96 plan H2D uploads!
                    let can_fused_q4k = moe.hot_gate_dtype == TensorDType::Q4K
                        && moe.hot_up_dtype == TensorDType::Q4K
                        && moe.hot_down_dtype == TensorDType::Q5_1;
                    let can_fused_iq = is_iq_fused_moe(moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype);
                    if m >= 1 && m <= MAX_SPEC_BATCH && !moe.d_exp_gate_ptrs[0].is_null() && (can_fused_q4k || can_fused_iq) {
                        if let Some(t0) = ts { let _ = self.rt.sync_all(); t_shexp_rt += t0.elapsed().as_secs_f64() * 1000.0; }
                        let ts_h = if prof { Some(Instant::now()) } else { None };
                        if ngpu >= 2 {
                            self.rt.relay_hidden_and_topk_start(
                                self.d_hidden, if self.tp2_trunk { 0 } else { m * h },
                                self.d_topk_ids, topk_w_dst,
                                m * self.cfg.expert_used_count,
                                small_mirror_started || self.tp2_trunk,
                            )?;
                        }
                        self.rt.moe_hot_grouped_from_topk(
                            0, self.d_topk_ids, topk_w_dst,
                            moe.d_exp_gate_ptrs[0] as *const *const c_void,
                            moe.d_exp_up_ptrs[0] as *const *const c_void,
                            moe.d_exp_down_ptrs[0] as *const *const c_void,
                            moe.d_exp_gpu_slot[0] as *const u8, 0,
                            moe.hot_gate_dtype, moe.hot_down_dtype,
                            self.d_hidden, sc0.d_act, sc0.d_accum,
                            m, self.cfg.expert_count, self.cfg.expert_used_count, h, self.cfg.expert_ffn_len,
                        )?;
                        if ngpu >= 2 {
                            let sc1 = &self.moe_scratch[1];
                            self.rt.relay_hidden_and_topk_finish(
                                if self.tp2_trunk { std::ptr::null_mut() } else { sc1.d_hidden },
                                if self.tp2_trunk { 0 } else { m * h },
                                sc1.d_tok_idx, sc1.d_tok_w,
                                m * self.cfg.expert_used_count,
                            )?;
                            if !self.tp2_trunk {
                                self.rt.memset_zero(1, sc1.d_accum as *mut c_void, m * h * 4)?;
                            }
                            self.rt.moe_hot_grouped_from_topk(
                                1, sc1.d_tok_idx, sc1.d_tok_w,
                                moe.d_exp_gate_ptrs[1] as *const *const c_void,
                                moe.d_exp_up_ptrs[1] as *const *const c_void,
                                moe.d_exp_down_ptrs[1] as *const *const c_void,
                                moe.d_exp_gpu_slot[1] as *const u8, 1,
                                moe.hot_gate_dtype, moe.hot_down_dtype,
                                sc1.d_hidden, sc1.d_act, sc1.d_accum,
                                m, self.cfg.expert_count, self.cfg.expert_used_count, h, self.cfg.expert_ffn_len,
                            )?;
                        }
                        *hot_hits += (m * self.cfg.expert_used_count) as u64;
                        *gpu0_runs += 1;
                        if ngpu >= 2 { *gpu1_runs += 1; }
                        if let Some(t0) = ts_h { let _ = self.rt.sync_all(); t_hot += t0.elapsed().as_secs_f64() * 1000.0; }

                        let ts_tp = if prof { Some(Instant::now()) } else { None };
                        if ngpu >= 2 {
                            self.rt.reduce_gpu1_into_gpu0_f32(sc0.d_accum, self.moe_scratch[1].d_accum as *const f32, None, m * h)?;
                        }
                        if let Some(t0) = ts_tp { let _ = self.rt.sync_all(); t_tp2 += t0.elapsed().as_secs_f64() * 1000.0; }

                        if cv_scale != 0.0 {
                            if let Some(ref cv) = self.layers[l].cv_dir {
                                self.rt.control_vector_steer(0, sc0.d_accum, cv.ptr as *const f32, cv_scale, m, h)?;
                            }
                        }
                        if l + 1 < self.cfg.block_count {
                            pending_ffn_inject = true;
                        } else if compute_last_logits && self.mtp.is_none() {
                            pending_ffn_inject = true;
                        } else {
                            self.rt.gr_inject_add(0, self.d_h4, sc0.d_accum, self.d_gr_inj, m, hc, h)?;
                        }
                        continue;
                    }
                    // v11.1 ZERO-SYNC SHORT-PROMPT EP=2 GROUPED MoE (M = 9..64):
                    // Eliminates 142ms CPU-bucketed fallback for short prompts -> ~5x faster TTFT with bit-exact dp4a!
                    if m > MAX_SPEC_BATCH && m <= 64 && !self.tp2_trunk && !moe.d_exp_gate_ptrs[0].is_null() && (can_fused_q4k || can_fused_iq) {
                        if let Some(t0) = ts { let _ = self.rt.sync_all(); t_shexp_rt += t0.elapsed().as_secs_f64() * 1000.0; }
                        let ts_m = if prof { Some(Instant::now()) } else { None };
                        if ngpu >= 2 {
                            let sc1 = &self.moe_scratch[1];
                            if async_mirror_launched {
                                self.rt.mirror_gpu0_to_gpu1_async_wait()?;
                            } else {
                                if prefetched_this_layer { self.rt.prefetch_cold_wait()?; }
                                self.rt.mirror_gpu0_to_gpu1_f32(self.d_hidden, sc1.d_hidden, None, m * h)?;
                            }
                            self.rt.memset_zero(1, sc1.d_accum as *mut c_void, m * h * 4)?;
                            self.rt.mirror_topk_g0_to_g1(
                                self.d_topk_ids, topk_w_dst,
                                sc1.d_tok_idx, sc1.d_tok_w,
                                m * self.cfg.expert_used_count,
                            )?;
                        }
                        if let Some(t0) = ts_m { let _ = self.rt.sync_all(); t_mirror += t0.elapsed().as_secs_f64() * 1000.0; }
                        let ts_h = if prof { Some(Instant::now()) } else { None };
                        let k_used = self.cfg.expert_used_count;
                        let mut t0_m = 0usize;
                        while t0_m < m {
                            let take = (m - t0_m).min(16);
                            if ngpu >= 2 {
                                let sc1 = &self.moe_scratch[1];
                                self.rt.moe_hot_grouped_from_topk(
                                    1,
                                    unsafe { sc1.d_tok_idx.add(t0_m * k_used) },
                                    unsafe { sc1.d_tok_w.add(t0_m * k_used) },
                                    moe.d_exp_gate_ptrs[1] as *const *const c_void,
                                    moe.d_exp_up_ptrs[1] as *const *const c_void,
                                    moe.d_exp_down_ptrs[1] as *const *const c_void,
                                    moe.d_exp_gpu_slot[1] as *const u8, 1,
                                    moe.hot_gate_dtype, moe.hot_down_dtype,
                                    unsafe { sc1.d_hidden.add(t0_m * h) },
                                    sc1.d_act,
                                    unsafe { sc1.d_accum.add(t0_m * h) },
                                    take, self.cfg.expert_count, k_used, h, self.cfg.expert_ffn_len,
                                )?;
                            }
                            self.rt.moe_hot_grouped_from_topk(
                                0,
                                unsafe { self.d_topk_ids.add(t0_m * k_used) },
                                unsafe { topk_w_dst.add(t0_m * k_used) },
                                moe.d_exp_gate_ptrs[0] as *const *const c_void,
                                moe.d_exp_up_ptrs[0] as *const *const c_void,
                                moe.d_exp_down_ptrs[0] as *const *const c_void,
                                moe.d_exp_gpu_slot[0] as *const u8, 0,
                                moe.hot_gate_dtype, moe.hot_down_dtype,
                                unsafe { self.d_hidden.add(t0_m * h) },
                                sc0.d_act,
                                unsafe { sc0.d_accum.add(t0_m * h) },
                                take, self.cfg.expert_count, k_used, h, self.cfg.expert_ffn_len,
                            )?;
                            t0_m += take;
                        }
                        *hot_hits += (m * k_used) as u64;
                        *gpu0_runs += 1;
                        if ngpu >= 2 { *gpu1_runs += 1; }
                        if let Some(t0) = ts_h { let _ = self.rt.sync_all(); t_hot += t0.elapsed().as_secs_f64() * 1000.0; }

                        let ts_tp = if prof { Some(Instant::now()) } else { None };
                        if ngpu >= 2 {
                            self.rt.reduce_gpu1_into_gpu0_f32(sc0.d_accum, self.moe_scratch[1].d_accum as *const f32, None, m * h)?;
                        }
                        if let Some(t0) = ts_tp { let _ = self.rt.sync_all(); t_tp2 += t0.elapsed().as_secs_f64() * 1000.0; }

                        if cv_scale != 0.0 {
                            if let Some(ref cv) = self.layers[l].cv_dir {
                                self.rt.control_vector_steer(0, sc0.d_accum, cv.ptr as *const f32, cv_scale, m, h)?;
                            }
                        }
                        if l + 1 < self.cfg.block_count {
                            pending_ffn_inject = true;
                        } else if compute_last_logits && self.mtp.is_none() {
                            pending_ffn_inject = true;
                        } else {
                            self.rt.gr_inject_add(0, self.d_h4, sc0.d_accum, self.d_gr_inj, m, hc, h)?;
                        }
                        continue;
                    }

                    // v11.0 SINGLE-LAUNCH FUSED GROUPED VOLTA HMMA.884 IN-REGISTER DEQUANT MoE PREFILL (M >= 16):
                    // Eliminates ~98,000 per-expert dequant/gather/cuBLAS/scatter launches & 100% of HBM2 FP16 weight materialization!
                    let can_pf_hmma = matches!(moe.hot_gate_dtype, TensorDType::IQ2S | TensorDType::IQ3XXS | TensorDType::IQ3S | TensorDType::IQ4XS)
                        && moe.hot_up_dtype == moe.hot_gate_dtype
                        && matches!(moe.hot_down_dtype, TensorDType::IQ4NL | TensorDType::Q2_0)
                        && std::env::var("QD_PF_HMMA").map(|v| v != "0").unwrap_or(true);
                    if m > 64 && m <= 4096 && !moe.d_exp_gate_ptrs[0].is_null() && can_pf_hmma {
                        if let Some(t0) = ts { let _ = self.rt.sync_all(); t_shexp_rt += t0.elapsed().as_secs_f64() * 1000.0; }
                        let ts_m = if prof { Some(Instant::now()) } else { None };
                        if ngpu >= 2 {
                            let sc1 = &self.moe_scratch[1];
                            if self.tp2_trunk {
                                // Hidden is already on GPU 1 & sc1.d_accum holds GPU 1 Half-Shexp
                            } else if async_mirror_launched {
                                self.rt.mirror_gpu0_to_gpu1_async_wait()?;
                                self.rt.memset_zero(1, sc1.d_accum as *mut c_void, m * h * 4)?;
                            } else {
                                if prefetched_this_layer {
                                    self.rt.prefetch_cold_wait()?;
                                }
                                self.rt.mirror_gpu0_to_gpu1_f32(self.d_hidden, sc1.d_hidden, None, m * h)?;
                                self.rt.memset_zero(1, sc1.d_accum as *mut c_void, m * h * 4)?;
                            }
                            self.rt.mirror_topk_g0_to_g1(
                                self.d_topk_ids, self.d_topk_w,
                                sc1.d_tok_idx, sc1.d_tok_w,
                                m * self.cfg.expert_used_count,
                            )?;
                        }
                        if let Some(t0) = ts_m { let _ = self.rt.sync_all(); t_mirror += t0.elapsed().as_secs_f64() * 1000.0; }

                        let ts_h = if prof { Some(Instant::now()) } else { None };
                        if ngpu >= 2 {
                            let sc1 = &self.moe_scratch[1];
                            self.rt.moe_prefill_hmma_from_topk(
                                1, sc1.d_tok_idx, sc1.d_tok_w,
                                moe.d_exp_gate_ptrs[1] as *const *const c_void,
                                moe.d_exp_up_ptrs[1] as *const *const c_void,
                                moe.d_exp_down_ptrs[1] as *const *const c_void,
                                moe.d_exp_gpu_slot[1] as *const u8, 1,
                                moe.hot_gate_dtype, moe.hot_down_dtype,
                                sc1.d_hidden, sc1.d_accum,
                                m, self.cfg.expert_count, self.cfg.expert_used_count, h, self.cfg.expert_ffn_len,
                            )?;
                        }
                        self.rt.moe_prefill_hmma_from_topk(
                            0, self.d_topk_ids, self.d_topk_w,
                            moe.d_exp_gate_ptrs[0] as *const *const c_void,
                            moe.d_exp_up_ptrs[0] as *const *const c_void,
                            moe.d_exp_down_ptrs[0] as *const *const c_void,
                            moe.d_exp_gpu_slot[0] as *const u8, 0,
                            moe.hot_gate_dtype, moe.hot_down_dtype,
                            self.d_hidden, sc0.d_accum,
                            m, self.cfg.expert_count, self.cfg.expert_used_count, h, self.cfg.expert_ffn_len,
                        )?;
                        *hot_hits += (m * self.cfg.expert_used_count) as u64;
                        *gpu0_runs += 1;
                        if ngpu >= 2 { *gpu1_runs += 1; }
                        if let Some(t0) = ts_h { let _ = self.rt.sync_all(); t_hot += t0.elapsed().as_secs_f64() * 1000.0; }

                        let ts_tp = if prof { Some(Instant::now()) } else { None };
                        if ngpu >= 2 {
                            self.rt.reduce_gpu1_into_gpu0_f32(sc0.d_accum, self.moe_scratch[1].d_accum as *const f32, None, m * h)?;
                        }
                        if let Some(t0) = ts_tp { let _ = self.rt.sync_all(); t_tp2 += t0.elapsed().as_secs_f64() * 1000.0; }

                        if cv_scale != 0.0 {
                            if let Some(ref cv) = self.layers[l].cv_dir {
                                self.rt.control_vector_steer(0, sc0.d_accum, cv.ptr as *const f32, cv_scale, m, h)?;
                            }
                        }
                        if l + 1 < self.cfg.block_count {
                            pending_ffn_inject = true;
                        } else if compute_last_logits && self.mtp.is_none() {
                            pending_ffn_inject = true;
                        } else {
                            self.rt.gr_inject_add(0, self.d_h4, sc0.d_accum, self.d_gr_inj, m, hc, h)?;
                        }
                        continue;
                    }

                    if m == 1 {
                        let mut packed = [0u8; 80];
                        let k_len = self.cfg.expert_used_count;
                        if k_len <= 10 {
                            self.rt.download_bytes(0, &mut packed[..k_len * 8], self.d_topk_ids as *const c_void)?;
                            for j in 0..k_len {
                                topk_ids_h[j] = i32::from_le_bytes(packed[j * 4..j * 4 + 4].try_into().unwrap());
                                topk_w_h[j] = f32::from_le_bytes(packed[(k_len + j) * 4..(k_len + j) * 4 + 4].try_into().unwrap());
                            }
                        } else {
                            self.rt.download_bytes(0, unsafe { std::slice::from_raw_parts_mut(topk_ids_h.as_mut_ptr() as *mut u8, topk_ids_h.len() * 4) }, self.d_topk_ids as *const c_void)?;
                            self.rt.download_f32(0, &mut topk_w_h, topk_w_dst)?;
                        }
                    } else {
                        self.rt.download_bytes(0, unsafe {
                            std::slice::from_raw_parts_mut(topk_ids_h.as_mut_ptr() as *mut u8, topk_ids_h.len() * 4)
                        }, self.d_topk_ids as *const c_void)?;
                        self.rt.download_f32(0, &mut topk_w_h, self.d_topk_w)?;
                    }
                }
                if let Some(t0) = ts { t_shexp_rt += t0.elapsed().as_secs_f64() * 1000.0; }
            }

            // Update Adaptive LFU/LRU Cache Telemetry & Bucket (token_idx, weight) by expert_id
            let ts = if prof { Some(Instant::now()) } else { None };
            let mut by_expert: Vec<Vec<(i32, f32)>> = vec![Vec::new(); self.cfg.expert_count];
            let mut gpu1_has_work = self.tp2_trunk || (ngpu >= 2 && m > 8);
            let mut has_cold = false;
            let mut cold_promote_candidates: Vec<(usize, u32)> = Vec::new();
            {
                let moe = &mut self.layers[l].moe;
                moe.cache_tick += 1;
                if (moe.cache_tick & 255) == 0 {
                    for f in &mut moe.exp_freq { *f >>= 1; }
                }
                let tick = moe.cache_tick;
                for tok_i in 0..m {
                    for k in 0..self.cfg.expert_used_count {
                        let eid = (topk_ids_h[tok_i * self.cfg.expert_used_count + k] as usize).min(self.cfg.expert_count - 1);
                        let w = topk_w_h[tok_i * self.cfg.expert_used_count + k];
                        by_expert[eid].push((tok_i as i32, w));
                        let slot = moe.hot_slot_map[eid];
                        if slot >= 0 {
                            let s = slot as usize;
                            moe.slot_last_tick[s] = tick;
                            if moe.hot_gpu_slot[s] == 1 { gpu1_has_work = true; }
                        } else {
                            has_cold = true;
                        }
                    }
                }
                for (eid, list) in by_expert.iter().enumerate() {
                    if list.is_empty() { continue; }
                    if !is_spec_verify {
                        moe.exp_freq[eid] = moe.exp_freq[eid].saturating_add(list.len() as u32);
                        if adaptive_cache_on && moe.hot_slot_map[eid] < 0 {
                            // Record cold experts that deserve VRAM promotion (zero overhead during large M>=512 Prefill!)
                            if m <= 8 || (m >= 16 && m < 512 && list.len() >= 2) {
                                cold_promote_candidates.push((eid, moe.exp_freq[eid]));
                            }
                        }
                    }
                }
            }

            // Complete background cold prefetch BEFORE synchronous mirror uses dma_streams[0]!
            if prefetched_this_layer && !async_mirror_launched {
                self.rt.prefetch_cold_wait()?;
            }

            // FAST ZERO-COPY PINNED MIRROR (with ZERO-EXTRA-PCIe 24-core F16C unpack to x_host_buf!)
            if self.tp2_trunk {
                // Hidden is ALREADY on GPU 1 (`moe_scratch[1].d_hidden`) AND `sc1.d_accum` already holds GPU 1 Half-Shexp!
                if has_cold && (m <= 8 || want_cpu_prefill) {
                    self.rt.download_f32(0, &mut x_host_buf[..m * h], self.d_hidden)?;
                }
            } else if async_mirror_launched {
                self.rt.mirror_gpu0_to_gpu1_async_wait()?;
                self.rt.memset_zero(1, self.moe_scratch[1].d_accum as *mut c_void, m * h * 4)?;
            } else if m <= 8 {
                let dst_g1 = if ngpu >= 2 && gpu1_has_work { self.moe_scratch[1].d_hidden } else { std::ptr::null_mut() };
                if small_mirror_started {
                    let x_opt = if has_cold { Some(&mut x_host_buf[..m * h]) } else { None };
                    self.rt.mirror_small_finish(dst_g1, x_opt, m * h)?;
                } else if has_cold || (ngpu >= 2 && gpu1_has_work) {
                    let x_opt = if has_cold { Some(&mut x_host_buf[..m * h]) } else { None };
                    self.rt.mirror_gpu0_to_gpu1_f32(self.d_hidden, dst_g1, x_opt, m * h)?;
                }
                if ngpu >= 2 && gpu1_has_work {
                    self.rt.memset_zero(1, self.moe_scratch[1].d_accum as *mut c_void, m * h * 4)?;
                }
            } else if ngpu >= 2 && gpu1_has_work {
                let x_opt = if want_cpu_prefill && has_cold { Some(&mut x_host_buf[..m * h]) } else { None };
                self.rt.mirror_gpu0_to_gpu1_f32(self.d_hidden, self.moe_scratch[1].d_hidden, x_opt, m * h)?;
                self.rt.memset_zero(1, self.moe_scratch[1].d_accum as *mut c_void, m * h * 4)?;
            }
            if let Some(t0) = ts { let _ = self.rt.sync_all(); t_mirror += t0.elapsed().as_secs_f64() * 1000.0; }

            let g_raw = self.archive.tensor_bytes(&self.layers[l].moe.gate_tensor_name)?;
            let u_raw = self.archive.tensor_bytes(&self.layers[l].moe.up_tensor_name)?;
            let d_raw = self.archive.tensor_bytes(&self.layers[l].moe.down_tensor_name)?;

            let mut cpu_cold_ran = false;

            if m <= 8 {
                let moe = &self.layers[l].moe;
                let mut cpu_eids: Vec<i32> = Vec::new();
                let mut cpu_offs: Vec<i32> = Vec::new();
                let mut cpu_cnts: Vec<i32> = Vec::new();
                let mut cpu_idx: Vec<i32> = Vec::new();
                let mut cpu_w: Vec<f32> = Vec::new();

                let ts_h = if prof { Some(Instant::now()) } else { None };
                let can_fused_q4k = moe.hot_gate_dtype == TensorDType::Q4K
                    && moe.hot_up_dtype == TensorDType::Q4K
                    && moe.hot_down_dtype == TensorDType::Q5_1;
                let can_fused_iq = is_iq_fused_moe(moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype);
                let use_fused_m1 = m == 1 && (can_fused_q4k || can_fused_iq);
                let use_grouped_mt = m >= 2 && m <= MAX_SPEC_BATCH && (can_fused_q4k || can_fused_iq);
                let empty_batch = QdM1HotBatch {
                    gate_ptrs: [std::ptr::null(); 10],
                    up_ptrs: [std::ptr::null(); 10],
                    down_ptrs: [std::ptr::null(); 10],
                    scales: [0.0; 10],
                    count: 0,
                };
                let mut m1_batches = [empty_batch; 2];
                let mut grp_plans = [QdGroupedMoEPlan::empty(m); 2];

                for (eid, assignments) in by_expert.iter().enumerate() {
                    if assignments.is_empty() { continue; }
                    let slot = moe.hot_slot_map[eid];
                    if slot >= 0 {
                        *hot_hits += assignments.len() as u64;
                        let s = slot as usize;
                        let gpu = moe.hot_gpu_slot[s] as usize;
                        if gpu == 0 { *gpu0_runs += 1; } else { *gpu1_runs += 1; }
                        if use_fused_m1 && gpu < 2 && (m1_batches[gpu].count as usize) < 10 {
                            let idx = m1_batches[gpu].count as usize;
                            m1_batches[gpu].gate_ptrs[idx] = moe.hot_gate_ptrs[s] as *const c_void;
                            m1_batches[gpu].up_ptrs[idx]   = moe.hot_up_ptrs[s] as *const c_void;
                            m1_batches[gpu].down_ptrs[idx] = moe.hot_down_ptrs[s] as *const c_void;
                            m1_batches[gpu].scales[idx]    = assignments[0].1;
                            m1_batches[gpu].count += 1;
                            continue;
                        }
                        if use_grouped_mt && gpu < 2 {
                            let p = &mut grp_plans[gpu];
                            let j = p.num_jobs as usize;
                            let e0 = p.num_entries as usize;
                            if j < 50 && e0 + assignments.len() <= 50 {
                                p.gate_ptrs[j] = moe.hot_gate_ptrs[s] as *const c_void;
                                p.up_ptrs[j]   = moe.hot_up_ptrs[s] as *const c_void;
                                let d_ptr = moe.hot_down_ptrs[s] as *const c_void;
                                p.down_ptrs[j] = d_ptr;
                                p.job_off[j]   = e0 as i32;
                                p.job_cnt[j]   = assignments.len() as i32;
                                for (c, &(ti_raw, w)) in assignments.iter().enumerate() {
                                    let aidx = e0 + c;
                                    let ti = ti_raw as usize;
                                    p.entry_tok[aidx] = ti_raw;
                                    p.entry_scale[aidx] = w;
                                    let tk = p.tok_cnt[ti] as usize;
                                    if tk < 10 {
                                        p.tok_down_ptrs[ti][tk] = d_ptr;
                                        p.tok_act_idx[ti][tk]   = aidx as i32;
                                        p.tok_scales[ti][tk]    = w;
                                        p.tok_cnt[ti] = (tk + 1) as i32;
                                    }
                                }
                                p.num_jobs += 1;
                                p.num_entries += assignments.len() as i32;
                                continue;
                            }
                        }
                        let sc = &self.moe_scratch[gpu];
                        let x_src = if gpu == 0 { self.d_hidden } else { sc.d_hidden };
                        if m == 1 {
                            let w_scale = assignments[0].1;
                            self.rt.linear_forward(gpu, moe.hot_gate_ptrs[s] as *const c_void, moe.hot_gate_dtype, x_src, sc.d_gate, 1, self.cfg.expert_ffn_len, h, false)?;
                            self.rt.linear_forward_ex(gpu, moe.hot_up_ptrs[s] as *const c_void, moe.hot_up_dtype, x_src, sc.d_up, 1, self.cfg.expert_ffn_len, h, 1.0, false, can_reuse_x(moe.hot_gate_dtype, moe.hot_up_dtype, 1))?;
                            self.rt.silu_mul(gpu, sc.d_gate, sc.d_up, sc.d_act, self.cfg.expert_ffn_len)?;
                            self.rt.linear_forward_scaled(gpu, moe.hot_down_ptrs[s] as *const c_void, moe.hot_down_dtype, sc.d_act, sc.d_accum, 1, h, self.cfg.expert_ffn_len, w_scale, true)?;
                        } else {
                            let cnt = assignments.len();
                            let idxs: Vec<i32> = assignments.iter().map(|&(t, _)| t).collect();
                            let ws: Vec<f32> = assignments.iter().map(|&(_, w)| w).collect();
                            self.rt.upload_bytes(gpu, sc.d_tok_idx as *mut c_void, unsafe { std::slice::from_raw_parts(idxs.as_ptr() as *const u8, cnt * 4) }, false)?;
                            self.rt.upload_bytes(gpu, sc.d_tok_w as *mut c_void, unsafe { std::slice::from_raw_parts(ws.as_ptr() as *const u8, cnt * 4) }, false)?;
                            self.rt.gather_rows(gpu, x_src, sc.d_tok_idx, sc.d_gather_x, cnt, h)?;
                            self.rt.linear_forward(gpu, moe.hot_gate_ptrs[s] as *const c_void, moe.hot_gate_dtype, sc.d_gather_x, sc.d_gate, cnt, self.cfg.expert_ffn_len, h, false)?;
                            self.rt.linear_forward_ex(gpu, moe.hot_up_ptrs[s] as *const c_void, moe.hot_up_dtype, sc.d_gather_x, sc.d_up, cnt, self.cfg.expert_ffn_len, h, 1.0, false, can_reuse_x(moe.hot_gate_dtype, moe.hot_up_dtype, cnt))?;
                            self.rt.silu_mul(gpu, sc.d_gate, sc.d_up, sc.d_act, cnt * self.cfg.expert_ffn_len)?;
                            self.rt.linear_forward(gpu, moe.hot_down_ptrs[s] as *const c_void, moe.hot_down_dtype, sc.d_act, sc.d_down_out, cnt, h, self.cfg.expert_ffn_len, false)?;
                            self.rt.scatter_add_weighted(gpu, sc.d_down_out, sc.d_tok_idx, sc.d_tok_w, sc.d_accum, cnt, h)?;
                        }
                    } else {
                        *cold_misses += assignments.len() as u64;
                        let off = cpu_idx.len() as i32;
                        for &(t, w) in assignments { cpu_idx.push(t); cpu_w.push(w); }
                        cpu_eids.push(eid as i32);
                        cpu_offs.push(off);
                        cpu_cnts.push(assignments.len() as i32);
                    }
                }
                if use_fused_m1 {
                    for g in 0..ngpu.min(2) {
                        if m1_batches[g].count > 0 {
                            let sc = &self.moe_scratch[g];
                            let x_src = if g == 0 { self.d_hidden } else { sc.d_hidden };
                            if can_fused_q4k {
                                self.rt.moe_hot_m1_q4k_q51(g, &m1_batches[g], x_src, sc.d_act, sc.d_accum, h, self.cfg.expert_ffn_len)?;
                            } else {
                                self.rt.moe_hot_m1_iq(g, &m1_batches[g], moe.hot_gate_dtype, moe.hot_down_dtype, x_src, sc.d_act, sc.d_accum, h, self.cfg.expert_ffn_len)?;
                            }
                        }
                    }
                } else if use_grouped_mt {
                    for g in 0..ngpu.min(2) {
                        if grp_plans[g].num_jobs > 0 {
                            let sc = &self.moe_scratch[g];
                            let x_src = if g == 0 { self.d_hidden } else { sc.d_hidden };
                            self.rt.moe_hot_grouped(g, &grp_plans[g], moe.hot_gate_dtype, moe.hot_down_dtype, x_src, sc.d_act, sc.d_accum, h, self.cfg.expert_ffn_len)?;
                        }
                    }
                }
                if prof {
                    if let Some(t0) = ts_h { let _ = self.rt.sync_all(); t_hot += t0.elapsed().as_secs_f64() * 1000.0; }
                }

                if !cpu_eids.is_empty() {
                    let ts_c = if prof { Some(Instant::now()) } else { None };
                    cpu_cold_out[..m * h].fill(0.0);
                    if let Some(ref pool) = self.numa_cold_pool {
                        pool.run_cold_layer(
                            l, &x_host_buf[..m * h], &mut cpu_cold_out[..m * h],
                            g_raw, u_raw, d_raw,
                            moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype,
                            moe.gate_exp_bytes, moe.up_exp_bytes, moe.down_exp_bytes,
                            &cpu_eids, &cpu_offs, &cpu_cnts, &cpu_idx, &cpu_w,
                            m, h, self.cfg.expert_ffn_len,
                        )?;
                    } else {
                        self.rt.cpu_moe_cold_f32(
                            &x_host_buf[..m * h], &mut cpu_cold_out[..m * h],
                            g_raw, u_raw, d_raw,
                            moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype,
                            moe.gate_exp_bytes, moe.up_exp_bytes, moe.down_exp_bytes,
                            &cpu_eids, &cpu_offs, &cpu_cnts, &cpu_idx, &cpu_w,
                            m, h, self.cfg.expert_ffn_len,
                        )?;
                    }
                    cpu_cold_ran = true;
                    if let Some(t0) = ts_c { t_cold += t0.elapsed().as_secs_f64() * 1000.0; }
                }
            } else {
                // =========================================================================
                // HYPER-PREFILL 3-WAY HETEROGENEOUS PATH (GPU 0 + GPU 1 + 24C AVX2 CPU!):
                // 1. Hot experts -> resident GPU 0 / GPU 1
                // 2. Smallest-cnt tail cold experts (~18%) -> 24-Core AVX2 CPU in parallel (0 PCIe!)
                // 3. Remaining cold experts -> Strict 50/50 Dual-PCIe Interleaved [Cold, Hot] Pipeline!
                // =========================================================================
                let moe = &self.layers[l].moe;
                let mut packed_idx: Vec<Vec<i32>> = vec![Vec::new(); ngpu];
                let mut packed_w: Vec<Vec<f32>> = vec![Vec::new(); ngpu];
                let mut hot_jobs_gpu: Vec<Vec<QdHotJob>> = vec![Vec::new(); ngpu];
                let mut cold_eids: Vec<Vec<i32>> = vec![Vec::new(); ngpu];
                let mut cold_offs: Vec<Vec<i32>> = vec![Vec::new(); ngpu];
                let mut cold_cnts: Vec<Vec<i32>> = vec![Vec::new(); ngpu];
                let mut cold_list: Vec<(usize, usize)> = Vec::new();

                for (eid, assignments) in by_expert.iter().enumerate() {
                    if assignments.is_empty() { continue; }
                    let slot = moe.hot_slot_map[eid];
                    if slot >= 0 {
                        let s = slot as usize;
                        let gpu = moe.hot_gpu_slot[s] as usize;
                        let off = packed_idx[gpu].len();
                        for &(t, w) in assignments {
                            packed_idx[gpu].push(t);
                            packed_w[gpu].push(w);
                        }
                        if gpu == 0 { *gpu0_runs += 1; } else { *gpu1_runs += 1; }
                        *hot_hits += assignments.len() as u64;
                        hot_jobs_gpu[gpu].push(QdHotJob {
                            gate_ptr: moe.hot_gate_ptrs[s] as *const c_void,
                            up_ptr: moe.hot_up_ptrs[s] as *const c_void,
                            down_ptr: moe.hot_down_ptrs[s] as *const c_void,
                            off: off as i32,
                            cnt: assignments.len() as i32,
                        });
                    } else if prefetched_this_layer && pref_loc[eid].0 >= 0 {
                        // ALREADY IN HBM2 VRAM AT 1,583 GB/s via Background Dual-PCIe Prefetch!
                        let gpu = pref_loc[eid].0 as usize;
                        let pslot = pref_loc[eid].1 as usize;
                        let off = packed_idx[gpu].len();
                        for &(t, w) in assignments {
                            packed_idx[gpu].push(t);
                            packed_w[gpu].push(w);
                        }
                        if gpu == 0 { *gpu0_runs += 1; } else { *gpu1_runs += 1; }
                        *cold_misses += assignments.len() as u64;
                        hot_jobs_gpu[gpu].push(QdHotJob {
                            gate_ptr: unsafe { (self.prefetch_cold.d_gate[gpu] as *const u8).add(pslot * moe.gate_exp_bytes) as *const c_void },
                            up_ptr:   unsafe { (self.prefetch_cold.d_up[gpu] as *const u8).add(pslot * moe.up_exp_bytes) as *const c_void },
                            down_ptr: unsafe { (self.prefetch_cold.d_down[gpu] as *const u8).add(pslot * moe.down_exp_bytes) as *const c_void },
                            off: off as i32,
                            cnt: assignments.len() as i32,
                        });
                    } else {
                        cold_list.push((eid, assignments.len()));
                    }
                }

                // Route smallest-cnt tail cold experts to 24-core AVX2 CPU (0 PCIe weight transfer!)
                let mut cpu_eids: Vec<i32> = Vec::new();
                let mut cpu_offs: Vec<i32> = Vec::new();
                let mut cpu_cnts: Vec<i32> = Vec::new();
                let mut cpu_idx: Vec<i32> = Vec::new();
                let mut cpu_w: Vec<f32> = Vec::new();

                let mut gpu_cold_start = 0usize;
                if want_cpu_prefill && !cold_list.is_empty() {
                    cold_list.sort_unstable_by_key(|&(_, cnt)| cnt);
                    let cpu_quota = (cold_list.len() * prefill_cpu_pct) / 100;
                    // Strict cap: ONLY steal tiny tail experts (cnt <= 4, total <= 64 tokens/layer -> <3 ms on 24 cores!)
                    // Guarantees CPU NEVER delays t_cpu.join() while saving GPU PCIe weight transfers for free!
                    let max_cpu_tokens = 64usize;
                    let mut cpu_tok_sum = 0usize;
                    while gpu_cold_start < cpu_quota && gpu_cold_start < cold_list.len() {
                        let (eid, cnt) = cold_list[gpu_cold_start];
                        if cnt > 4 || cpu_tok_sum + cnt > max_cpu_tokens { break; }
                        let off = cpu_idx.len() as i32;
                        for &(t, w) in &by_expert[eid] { cpu_idx.push(t); cpu_w.push(w); }
                        cpu_eids.push(eid as i32);
                        cpu_offs.push(off);
                        cpu_cnts.push(cnt as i32);
                        *cold_misses += cnt as u64;
                        cpu_tok_sum += cnt;
                        gpu_cold_start += 1;
                    }
                }

                // Strict 50/50 Dual-PCIe split for remaining GPU cold experts!
                for (idx_c, &(eid, cnt)) in cold_list[gpu_cold_start..].iter().enumerate() {
                    let gpu = if ngpu >= 2 { idx_c & 1 } else { 0 };
                    let off = packed_idx[gpu].len();
                    for &(t, w) in &by_expert[eid] {
                        packed_idx[gpu].push(t);
                        packed_w[gpu].push(w);
                    }
                    if gpu == 0 { *gpu0_runs += 1; } else { *gpu1_runs += 1; }
                    *cold_misses += cnt as u64;
                    cold_eids[gpu].push(eid as i32);
                    cold_offs[gpu].push(off as i32);
                    cold_cnts[gpu].push(cnt as i32);
                }

                for g in 0..ngpu {
                    if !packed_idx[g].is_empty() {
                        self.rt.upload_bytes(g, self.moe_scratch[g].d_tok_idx as *mut c_void, unsafe {
                            std::slice::from_raw_parts(packed_idx[g].as_ptr() as *const u8, packed_idx[g].len() * 4)
                        }, false)?;
                        self.rt.upload_bytes(g, self.moe_scratch[g].d_tok_w as *mut c_void, unsafe {
                            std::slice::from_raw_parts(packed_w[g].as_ptr() as *const u8, packed_w[g].len() * 4)
                        }, false)?;
                    }
                }

                let make_sc = |g: usize| -> QdColdGpuScratch {
                    let s = &self.moe_scratch[g];
                    QdColdGpuScratch {
                        d_hidden: if g == 0 { self.d_hidden } else { s.d_hidden },
                        d_gather_x: s.d_gather_x,
                        d_gate: s.d_gate,
                        d_up: s.d_up,
                        d_act: s.d_act,
                        d_down_out: s.d_down_out,
                        d_accum: s.d_accum,
                        d_tok_idx: s.d_tok_idx,
                        d_tok_w: s.d_tok_w,
                        d_cold_gate: s.d_cold_gate,
                        d_cold_up: s.d_cold_up,
                        d_cold_down: s.d_cold_down,
                        max_rows: self.max_prefill_chunk as i32,
                    }
                };
                let csc0 = make_sc(0);
                let csc1 = if ngpu >= 2 { Some(make_sc(1)) } else { None };
                let (g1_h, g1_e, g1_o, g1_c) = if ngpu >= 2 {
                    (hot_jobs_gpu[1].as_slice(), cold_eids[1].as_slice(), cold_offs[1].as_slice(), cold_cnts[1].as_slice())
                } else {
                    (&[][..], &[][..], &[][..], &[][..])
                };

                let (cx_opt, co_opt) = if !cpu_eids.is_empty() {
                    cpu_cold_out[..m * h].fill(0.0);
                    cpu_cold_ran = true;
                    (Some(&x_host_buf[..m * h]), Some(&mut cpu_cold_out[..m * h]))
                } else {
                    (None, None)
                };

                let ts_hc = if prof { let _ = self.rt.sync_all(); Some(Instant::now()) } else { None };
                self.rt.dispatch_moe_interleaved_dual_gpu(
                    &csc0, csc1.as_ref(),
                    g_raw, u_raw, d_raw,
                    moe.hot_gate_dtype, moe.hot_up_dtype, moe.hot_down_dtype,
                    moe.gate_exp_bytes, moe.up_exp_bytes, moe.down_exp_bytes,
                    &hot_jobs_gpu[0], &cold_eids[0], &cold_offs[0], &cold_cnts[0],
                    g1_h, g1_e, g1_o, g1_c,
                    cx_opt, co_opt, &cpu_eids, &cpu_offs, &cpu_cnts, &cpu_idx, &cpu_w, m,
                    h, self.cfg.expert_ffn_len,
                )?;
                if prefetched_this_layer {
                    self.rt.mark_moe_done()?;
                }
                if let Some(t0) = ts_hc { let _ = self.rt.sync_all(); t_cold += t0.elapsed().as_secs_f64() * 1000.0; }
            }

            // One-Way FP16 EP=2 Reduce: GPU 0 d_accum += GPU 1 d_accum (+ ZERO-EXTRA-PCIe CPU cold fold!)
            let ts_tp = if prof { Some(Instant::now()) } else { None };
            let g1_acc = if ngpu >= 2 && gpu1_has_work { self.moe_scratch[1].d_accum as *const f32 } else { std::ptr::null() };
            let cpu_opt = if cpu_cold_ran { Some(&cpu_cold_out[..m * h]) } else { None };
            if !g1_acc.is_null() || cpu_opt.is_some() {
                self.rt.reduce_gpu1_into_gpu0_f32(self.moe_scratch[0].d_accum, g1_acc, cpu_opt, m * h)?;
            }
            if let Some(t0) = ts_tp { let _ = self.rt.sync_all(); t_tp2 += t0.elapsed().as_secs_f64() * 1000.0; }

            // 47-Direction Uncensored Control Vector Steering (layers 4..=44)
            if cv_scale != 0.0 {
                if let Some(ref cv) = self.layers[l].cv_dir {
                    self.rt.control_vector_steer(0, self.moe_scratch[0].d_accum, cv.ptr as *const f32, cv_scale, m, h)?;
                }
            }

            // Defer FFN residual write into Layer l+1's Attn Norm (fuses 47 x HBM2 re-reads for ALL m!)
            if l + 1 < self.cfg.block_count && (m <= MAX_SPEC_BATCH || m >= 8) {
                pending_ffn_inject = true;
            } else if l + 1 == self.cfg.block_count && compute_last_logits && m <= MAX_SPEC_BATCH && self.mtp.is_none() {
                pending_ffn_inject = true;
            } else {
                self.rt.gr_inject_add(0, self.d_h4, self.moe_scratch[0].d_accum, self.d_gr_inj, m, hc, h)?;
            }

            // ADAPTIVE LFU/LRU HOT EXPERT PROMOTION (ZERO extra VRAM, pushes Decode hit rate 77% -> 94%+!):
            // Promote recurring cold experts into untouched/coldest VRAM slots (victim slot was NOT used this layer!)
            if !cold_promote_candidates.is_empty() {
                cold_promote_candidates.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                let max_swaps = if m <= 8 { 2 } else { 6 };
                let moe = &mut self.layers[l].moe;
                let tick = moe.cache_tick;
                let mut swapped = 0usize;
                for (eid, freq) in cold_promote_candidates {
                    if swapped >= max_swaps { break; }
                    if moe.hot_slot_map[eid] >= 0 { continue; }
                    // Find coldest untouched slot (slot_last_tick < tick guarantees GPU compute isn't reading it!)
                    let mut best_slot: Option<usize> = None;
                    let mut best_key = (freq, u64::MAX);
                    for s in 0..moe.slot_owner.len() {
                        if moe.slot_last_tick[s] == tick { continue; }
                        let owner = moe.slot_owner[s];
                        let key = (moe.exp_freq[owner], moe.slot_last_tick[s]);
                        if key < best_key {
                            best_key = key;
                            best_slot = Some(s);
                        }
                    }
                    if let Some(v_slot) = best_slot {
                        let old_owner = moe.slot_owner[v_slot];
                        let gpu = moe.hot_gpu_slot[v_slot] as usize;
                        // Upload newly-hot expert asynchronously on dma_stream into victim VRAM slot!
                        self.rt.upload_bytes(gpu, moe.hot_gate_ptrs[v_slot], &g_raw[eid * moe.gate_exp_bytes..(eid + 1) * moe.gate_exp_bytes], true)?;
                        self.rt.upload_bytes(gpu, moe.hot_up_ptrs[v_slot],   &u_raw[eid * moe.up_exp_bytes..(eid + 1) * moe.up_exp_bytes], true)?;
                        self.rt.upload_bytes(gpu, moe.hot_down_ptrs[v_slot], &d_raw[eid * moe.down_exp_bytes..(eid + 1) * moe.down_exp_bytes], true)?;
                        moe.hot_slot_map[old_owner] = -1;
                        moe.hot_slot_map[eid] = v_slot as i32;
                        moe.slot_owner[v_slot] = eid;
                        moe.slot_last_tick[v_slot] = tick;
                        swapped += 1;
                        any_promoted = true;
                    }
                }
            }
        }

        if any_promoted {
            self.rt.sync_all()?;
        }

        if prof {
            let tot = t_gr + t_gdn + t_qsa + t_shexp_rt + t_mirror + t_hot + t_cold + t_tp2;
            eprintln!(
                "[QD_PROFILE M={:4}] total={:7.1}ms | gr={:5.1} ({:4.1}%) | gdn={:5.1} ({:4.1}%) | qsa={:5.1} ({:4.1}%) | shexp+rt={:5.1} | mirror={:5.1} | moe_hot={:6.1} ({:4.1}%) | moe_cold={:6.1} ({:4.1}%) | tp2={:5.1}",
                m, tot,
                t_gr, 100.0 * t_gr / tot.max(0.01),
                t_gdn, 100.0 * t_gdn / tot.max(0.01),
                t_qsa, 100.0 * t_qsa / tot.max(0.01),
                t_shexp_rt, t_mirror,
                t_hot, 100.0 * t_hot / tot.max(0.01),
                t_cold, 100.0 * t_cold / tot.max(0.01),
                t_tp2
            );
        }

        // ---- D. Final Output Gated Residual + LM Head (1 token OR all M <= 5 spec-verify tokens!) ----
        if compute_last_logits {
            let gpu_greedy_single = logits_out.len() == 1;
            let n_out = if gpu_greedy_batch {
                m
            } else if !gpu_greedy_single && logits_out.len() >= m * self.cfg.vocab_size && m <= MAX_SPEC_BATCH {
                m
            } else {
                1
            };
            let h4_src = if n_out == m { self.d_h4 } else { unsafe { self.d_h4.add((m - 1) * hc * h) } };
            if n_out <= MAX_SPEC_BATCH && n_out == m {
                let sub_ptr = if pending_ffn_inject { self.moe_scratch[0].d_accum as *const f32 } else { std::ptr::null() };
                let pinj_ptr = if pending_ffn_inject { self.d_gr_inj as *const f32 } else { std::ptr::null() };
                let write_q8 = self.output_hc_down.dtype == TensorDType::Q8_0Soa;
                self.rt.gr_inject_norm_q8_mt(0, h4_src, sub_ptr, pinj_ptr, self.output_hc_norm.ptr as *const f32, self.d_xn, n_out, hc, h, self.cfg.rms_norm_eps, write_q8)?;
                self.rt.linear_forward_ex(0, self.output_hc_down.ptr, self.output_hc_down.dtype, self.d_xn, self.d_gr_lo, n_out, self.cfg.hc_low_rank, hc * h, 1.0, false, write_q8)?;
            } else {
                self.rt.per_stream_rmsnorm(0, h4_src, self.output_hc_norm.ptr as *const f32, self.d_xn, n_out, hc, h, self.cfg.rms_norm_eps)?;
                self.rt.linear_forward(0, self.output_hc_down.ptr, self.output_hc_down.dtype, self.d_xn, self.d_gr_lo, n_out, self.cfg.hc_low_rank, hc * h, false)?;
            }
            if n_out <= MAX_SPEC_BATCH && self.output_hc_up.dtype == TensorDType::Q8_0Soa {
                self.rt.gr_up_gated_mean_mt_q8_soa(0, self.output_hc_up.ptr, self.d_gr_lo, self.d_xn, self.d_hidden, n_out, hc, h, self.cfg.hc_low_rank)?;
            } else {
                self.rt.silu_scale_inplace(0, self.d_gr_lo, 1.0 / (hc as f32), n_out * self.cfg.hc_low_rank)?;
                self.rt.linear_forward(0, self.output_hc_up.ptr, self.output_hc_up.dtype, self.d_gr_lo, self.d_gr_up, n_out, hc * h, self.cfg.hc_low_rank, false)?;
                self.rt.gr_gated_mean(0, self.d_xn, self.d_gr_up, self.d_hidden, n_out, hc, h)?;
            }
            let ts_lm = if prof { Some(Instant::now()) } else { None };
            let use_cert = (gpu_greedy_batch || gpu_greedy_single)
                && !self.cert_head_q4[0].is_null()
                && n_out <= 20
                && h == 2560
                && self.output_weight.dtype == TensorDType::Q6KSoa;
            if let Some(ref ow1) = self.output_weight_g1 {
                let v0 = self.lm_head_half_v;
                let v1 = self.cfg.vocab_size - v0;
                self.rt.mirror_tp2_readonly_g0_to_g1(self.d_hidden, self.moe_scratch[1].d_hidden, n_out * h)?;
                if use_cert && !self.cert_head_q4[1].is_null() {
                    self.rt.cert_lmhead_argmax_q4_q6k_soa(0, self.cert_head_q4[0] as *const c_void, self.cert_head_rnorm[0] as *const f32, self.output_weight.ptr, self.d_hidden, n_out, v0, h)?;
                    self.rt.cert_lmhead_argmax_q4_q6k_soa(1, self.cert_head_q4[1] as *const c_void, self.cert_head_rnorm[1] as *const f32, ow1.ptr, self.moe_scratch[1].d_hidden, n_out, v1, h)?;
                    let mut idx0 = [0u32; MAX_SPEC_BATCH];
                    let mut val0 = [0.0f32; MAX_SPEC_BATCH];
                    let mut idx1 = [0u32; MAX_SPEC_BATCH];
                    let mut val1 = [0.0f32; MAX_SPEC_BATCH];
                    self.rt.argmax_val_batch_readback(0, n_out, &mut idx0[..n_out], &mut val0[..n_out])?;
                    self.rt.argmax_val_batch_readback(1, n_out, &mut idx1[..n_out], &mut val1[..n_out])?;
                    if std::env::var("QD_CERT_DEBUG").map(|v| v == "1").unwrap_or(false) {
                        let mut c0 = [0i32; MAX_SPEC_BATCH];
                        let mut c1 = [0i32; MAX_SPEC_BATCH];
                        let _ = self.rt.cert_lmhead_read_surv_counts(0, &mut c0[..n_out]);
                        let _ = self.rt.cert_lmhead_read_surv_counts(1, &mut c1[..n_out]);
                        eprintln!("[QD_CERT_DEBUG n_out={}] surv_g0={:?} surv_g1={:?}", n_out, &c0[..n_out], &c1[..n_out]);
                    }
                    for j in 0..n_out {
                        let best_tok = if val1[j] > val0[j] { (v0 as u32) + idx1[j] } else { idx0[j] };
                        logits_out[j] = f32::from_bits(best_tok);
                    }
                } else {
                    self.rt.linear_forward(0, self.output_weight.ptr, self.output_weight.dtype, self.d_hidden, self.d_logits, n_out, v0, h, false)?;
                    self.rt.linear_forward(1, ow1.ptr, ow1.dtype, self.moe_scratch[1].d_hidden, self.d_logits_g1, n_out, v1, h, false)?;
                    if gpu_greedy_batch || gpu_greedy_single {
                        self.rt.argmax_batch_launch(0, self.d_logits, n_out, v0)?;
                        self.rt.argmax_batch_launch(1, self.d_logits_g1, n_out, v1)?;
                        let mut idx0 = [0u32; MAX_SPEC_BATCH];
                        let mut val0 = [0.0f32; MAX_SPEC_BATCH];
                        let mut idx1 = [0u32; MAX_SPEC_BATCH];
                        let mut val1 = [0.0f32; MAX_SPEC_BATCH];
                        self.rt.argmax_val_batch_readback(0, n_out, &mut idx0[..n_out], &mut val0[..n_out])?;
                        self.rt.argmax_val_batch_readback(1, n_out, &mut idx1[..n_out], &mut val1[..n_out])?;
                        for j in 0..n_out {
                            let best_tok = if val1[j] > val0[j] { (v0 as u32) + idx1[j] } else { idx0[j] };
                            logits_out[j] = f32::from_bits(best_tok);
                        }
                    } else {
                        let mut buf0 = vec![0.0f32; n_out * v0];
                        let mut buf1 = vec![0.0f32; n_out * v1];
                        self.rt.download_f32(0, &mut buf0, self.d_logits)?;
                        self.rt.download_f32(1, &mut buf1, self.d_logits_g1)?;
                        let v = self.cfg.vocab_size;
                        for j in 0..n_out {
                            logits_out[j * v..j * v + v0].copy_from_slice(&buf0[j * v0..(j + 1) * v0]);
                            logits_out[j * v + v0..(j + 1) * v].copy_from_slice(&buf1[j * v1..(j + 1) * v1]);
                        }
                    }
                }
            } else if use_cert {
                let mut tok_ids = [0u32; MAX_SPEC_BATCH];
                self.rt.cert_lmhead_argmax_q4_q6k_soa(0, self.cert_head_q4[0] as *const c_void, self.cert_head_rnorm[0] as *const f32, self.output_weight.ptr, self.d_hidden, n_out, self.cfg.vocab_size, h)?;
                self.rt.argmax_batch_readback(0, n_out, &mut tok_ids[..n_out])?;
                for j in 0..n_out {
                    logits_out[j] = f32::from_bits(tok_ids[j]);
                }
            } else {
                self.rt.linear_forward(0, self.output_weight.ptr, self.output_weight.dtype, self.d_hidden, self.d_logits, n_out, self.cfg.vocab_size, h, false)?;
                if gpu_greedy_batch {
                    let mut tok_ids = [0u32; MAX_SPEC_BATCH];
                    self.rt.argmax_batch_launch(0, self.d_logits, n_out, self.cfg.vocab_size)?;
                    self.rt.argmax_batch_readback(0, n_out, &mut tok_ids[..n_out])?;
                    for j in 0..n_out {
                        logits_out[j] = f32::from_bits(tok_ids[j]);
                    }
                } else if gpu_greedy_single {
                    let tok_id = self.rt.argmax_f32(0, self.d_logits, self.cfg.vocab_size)?;
                    logits_out[0] = f32::from_bits(tok_id);
                } else {
                    self.rt.download_f32(0, &mut logits_out[..n_out * self.cfg.vocab_size], self.d_logits)?;
                }
            }
            if let Some(t0) = ts_lm {
                eprintln!("[QD_PROFILE LM_HEAD n_out={}] {:.2}ms", n_out, t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
        Ok(())
    }

    /// End-to-end Generation with:
    /// - TRUE Batched Volta WMMA.884 Chunked Prefill (`CHUNK = 512`)
    /// - Parity EP=2 Dual-V100 Execution
    /// - Auto-Width Speculative Decoding (`muse-glimmer Patch 0004`) + 16-gram SAM + SpecMem
    /// - Stateless Counter-Based Gumbel-Max (`TVD = 0`) + ThinkingGuard + O(1) Control Vector Auto-Shield
    pub fn generate<F>(
        &mut self,
        prompt_tokens: &[u32],
        params: &SamplingParams,
        on_text: F,
    ) -> Result<(String, GenerateStats)>
    where
        F: FnMut(&str),
    {
        self.generate_with_vision(prompt_tokens, &[], params, on_text)
    }

    pub fn generate_with_vision<F>(
        &mut self,
        prompt_tokens: &[u32],
        image_embeds: &[f32],
        params: &SamplingParams,
        mut on_text: F,
    ) -> Result<(String, GenerateStats)>
    where
        F: FnMut(&str),
    {
        self.pending_image_embeds.clear();
        self.pending_image_embeds.extend_from_slice(image_embeds);
        self.pending_image_cursor = 0;
        if prompt_tokens.len() + params.max_tokens > self.max_seq_len {
            return Err(QdError::ContextExceeded {
                requested: prompt_tokens.len() + params.max_tokens,
                limit: self.max_seq_len,
            });
        }

        self.reset_kv_and_gdn()?;
        if let Some(ref mut mtp) = self.mtp {
            mtp.reset();
        }
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        let (mut hot_hits, mut cold_misses, mut gpu0_runs, mut gpu1_runs) = (0u64, 0u64, 0u64, 0u64);
        let h_dim = self.cfg.embedding_length;
        let hc_dim = self.cfg.hc_count * h_dim;
        let max_spec_k_cap = self.gdn_step_conv_snap.len().min(MAX_SPEC_BATCH - 1);
        let mtp_spec_k: usize = std::env::var("QD_SPEC_K").ok().and_then(|s| s.parse().ok()).unwrap_or(7).min(max_spec_k_cap);
        let mtp_min_p: f32 = std::env::var("QD_SPEC_MIN_P").ok().and_then(|s| s.parse().ok()).unwrap_or(0.55);

        let base_cv_scale = params.control_vector_scale.unwrap_or_else(|| self.control_vector_scale());
        let mut shield = SteeringAutoShield::new(&self.tokenizer);
        let mut guard = ThinkingGuard::new(
            params.thinking_budget,
            params.loop_guard_ngram,
            self.tokenizer.think_start_id,
            self.tokenizer.think_end_id,
        );
        let mut sam = SuffixAutomaton::new(prompt_tokens.len() + params.max_tokens);
        sam.extend(prompt_tokens);
        let mut pld = PromptLookupIndex::new(prompt_tokens.len() + params.max_tokens);
        pld.extend(prompt_tokens);
        let pld_enabled = std::env::var("QD_PLD").map(|v| v != "0").unwrap_or(true);
        let mut auto_width = AutoDraftWidth::new(15, 0.042);

        let mut decoder = StreamUtf8Decoder::default();
        let mut full_text = String::new();
        let mut history: Vec<u32> = prompt_tokens.to_vec();

        // 1. TRUE BATCHED VOLTA HMMA.884 PREFILL + FIRST-TOKEN-FIRST (emit token #1 before final-chunk MTP seed!)
        let max_chunk: usize = std::env::var("QD_CHUNK").ok().and_then(|s| s.parse().ok()).unwrap_or(self.max_prefill_chunk).min(self.max_prefill_chunk).max(1);
        let t_pf = Instant::now();
        let mut offset = 0usize;
        let mut greedy_pf_slot = [0.0f32; 1];
        let use_greedy_pf = params.temperature <= 0.0;
        let mut deferred_mtp_chunk: Option<(usize, usize)> = None;
        while offset < prompt_tokens.len() {
            let chunk_end = (offset + max_chunk).min(prompt_tokens.len());
            let is_last = chunk_end == prompt_tokens.len();
            let p2 = if offset >= 2 { prompt_tokens[offset - 2] } else { self.cfg.bos_token_id };
            let p1 = if offset >= 1 { prompt_tokens[offset - 1] } else { self.cfg.bos_token_id };
            for &tok in &prompt_tokens[offset..chunk_end] {
                shield.observe_token(tok);
            }
            let eff_cv = if self.cv_cfg.auto_shield { shield.effective_scale(base_cv_scale) } else { base_cv_scale };
            let pf_out: &mut [f32] = if is_last && use_greedy_pf { &mut greedy_pf_slot } else { &mut logits };
            self.forward_batch(
                &prompt_tokens[offset..chunk_end],
                (p2, p1),
                offset,
                eff_cv,
                is_last,
                pf_out,
                &mut hot_hits,
                &mut cold_misses,
                &mut gpu0_runs,
                &mut gpu1_runs,
            )?;
            // For non-final chunks, seed MTP KV before d_h4 is overwritten by the next chunk.
            // For the final chunk, defer MTP seeding until AFTER Token #1 is published (First-Token-First)!
            if is_last {
                deferred_mtp_chunk = Some((offset, chunk_end - offset));
            } else if let Some(ref mut mtp) = self.mtp {
                if prompt_tokens.len() + params.max_tokens < mtp.max_ctx {
                    let chunk_len = chunk_end - offset;
                    let keep_start = prompt_tokens.len().saturating_sub(2048);
                    let mut r_idx = keep_start.saturating_sub(offset);
                    let mut emb_chunk = vec![0.0f32; 64 * h_dim];
                    while r_idx < chunk_len {
                        let take = (chunk_len - r_idx).min(64);
                        for j in 0..take {
                            let next_tok = prompt_tokens[offset + r_idx + j + 1];
                            Self::lookup_token_embd_static(&self.archive, &self.cfg, &self.token_embd_name, next_tok, &mut emb_chunk[j * h_dim..(j + 1) * h_dim])?;
                        }
                        let d_r_slice = unsafe { self.d_h4.add(r_idx * hc_dim) };
                        mtp.forward_rows(&self.rt, &self.cfg, d_r_slice, &emb_chunk[..take * h_dim], take, offset + r_idx, false)?;
                        r_idx += take;
                    }
                }
            }
            offset = chunk_end;
            if prompt_tokens.len() >= 32_768 && (offset % 32_768 < max_chunk || is_last) {
                let el = t_pf.elapsed().as_secs_f64();
                eprintln!(
                    "  [Prefill] {}/{} tok ({:.1}%) | {:.1}s | avg {:.1} tok/s",
                    offset, prompt_tokens.len(),
                    100.0 * (offset as f64) / (prompt_tokens.len() as f64),
                    el, (offset as f64) / el.max(1e-6)
                );
            }
        }
        let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

        // 2. TRUE LOSSLESS MULTI-TOKEN SPECULATIVE DECODE LOOP (`TVD = 0`!)
        //    Combines SAM + SpecMem + AutoDraftWidth + 0.14ms GPU D2D GDN state rollback!
        let t_dec = Instant::now();
        let mut generated = 0usize;
        let mut spec_drafted = 0u64;
        let mut spec_accepted = 0u64;
        let v_sz = self.cfg.vocab_size;
        let mut spec_logits = vec![0.0f32; MAX_SPEC_BATCH * v_sz];
        let spec_enabled = std::env::var("QD_SPEC").map(|v| v != "0").unwrap_or(true);

        // v10.0 Pass #25/#27: Enable 100% Lossless 3-Band Exact-UTF8 Script-Aware Draft Head (0=40K Latin, 1=94K Latin+CJK, 2=106K Full)
        if let Some(ref mut mtp) = self.mtp {
            let mut band = 0u8;
            for &t in prompt_tokens {
                band = band.max(MtpDrafter::classify_token_bytes(&self.tokenizer.decode_token_bytes(t)));
                if band == 2 { break; }
            }
            mtp.set_vocab_band(band);
        }

        // Current sampled token pending emission & forward step
        let mut pending_tok = if use_greedy_pf {
            greedy_pf_slot[0].to_bits()
        } else {
            sample_gumbel_max(&logits, params.temperature, params.top_k, params.top_p, params.seed, prompt_tokens.len() as u64)
        };
        let mut need_deferred_mtp_seed = deferred_mtp_chunk.is_some();

        while generated < params.max_tokens {
            let mut cur_tok = pending_tok;
            if let Some(ref mut mtp) = self.mtp {
                let tb = MtpDrafter::classify_token_bytes(&self.tokenizer.decode_token_bytes(cur_tok));
                mtp.observe_token_band(tb);
            }
            match guard.observe(cur_tok) {
                GuardAction::Continue => {}
                GuardAction::ForceCloseThink(end_id) => { cur_tok = end_id; }
                GuardAction::ForceStopLoop => break,
            }
            if cur_tok == self.tokenizer.eos_id || Some(cur_tok) == self.tokenizer.im_end_id {
                break;
            }

            if history.len() >= 3 {
                self.spec_mem.record_history(&history, cur_tok);
            }
            sam.push(cur_tok);
            pld.push(cur_tok);
            history.push(cur_tok);
            shield.observe_token(cur_tok);
            generated += 1;

            let piece = decoder.push_bytes(&self.tokenizer.decode_token_bytes(cur_tok));
            if !piece.is_empty() {
                on_text(&piece);
                full_text.push_str(&piece);
                if params.stop_strings.iter().any(|s| !s.is_empty() && full_text.ends_with(s)) {
                    break;
                }
            }
            if generated >= params.max_tokens { break; }

            // First-Token-First: Token #1 has already been emitted to on_text; now seed final-chunk MTP KV!
            if need_deferred_mtp_seed {
                need_deferred_mtp_seed = false;
                if let (Some((last_off, chunk_len)), Some(ref mut mtp)) = (deferred_mtp_chunk, self.mtp.as_mut()) {
                    if prompt_tokens.len() + params.max_tokens < mtp.max_ctx && chunk_len > 0 {
                        let keep_start = prompt_tokens.len().saturating_sub(2048);
                        let mut r_idx = keep_start.saturating_sub(last_off);
                        let max_r_idx = chunk_len.saturating_sub(1);
                        let mut emb_chunk = vec![0.0f32; 64 * h_dim];
                        while r_idx < max_r_idx {
                            let take = (max_r_idx - r_idx).min(64);
                            for j in 0..take {
                                let next_tok = prompt_tokens[last_off + r_idx + j + 1];
                                Self::lookup_token_embd_static(&self.archive, &self.cfg, &self.token_embd_name, next_tok, &mut emb_chunk[j * h_dim..(j + 1) * h_dim])?;
                            }
                            let d_r_slice = unsafe { self.d_h4.add(r_idx * hc_dim) };
                            mtp.forward_rows(&self.rt, &self.cfg, d_r_slice, &emb_chunk[..take * h_dim], take, last_off + r_idx, false)?;
                            r_idx += take;
                        }
                        let last_r = unsafe { self.d_h4.add((chunk_len - 1) * hc_dim) };
                        self.rt.memcpy_d2d(0, self.d_mtp_anchor as *mut c_void, last_r as *const c_void, hc_dim * 4)?;
                    }
                }
            }

            let step_pos = prompt_tokens.len() + generated - 1;
            let eff_cv = if self.cv_cfg.auto_shield { shield.effective_scale(base_cv_scale) } else { base_cv_scale };

            // Draft up to K <= 4 speculative tokens:
            // Priority 1: Native Qwen4Exp MTP Drafter (--spec 4 --spec-min-p 0.70, Full-CJK 55,328 Han vocab!)
            // Priority 2: Lossless SAM / Multi-Order SpecMem fallback
            let max_k = (params.max_tokens - generated).min(mtp_spec_k).min(MAX_SPEC_BATCH - 1);
            let tree_spec_on = std::env::var("QD_TREE_SPEC").map(|v| v != "0").unwrap_or(true) && !self.tp2_trunk;
            let tree_max_nodes: usize = std::env::var("QD_TREE_MAX_NODES")
                .ok().and_then(|s| s.parse().ok()).unwrap_or(MAX_SPEC_BATCH).clamp(2, MAX_SPEC_BATCH);

            // v10.0 Pass #17 + v12.0 Zero-Alloc 4-Gram PLD Neural Bypass + DualConf Tree (M <= 8, 100% Lossless TVD=0!)
            if spec_enabled && tree_spec_on && max_k >= 2 && self.mtp.is_some() {
                let can_tree = {
                    let mtp_ref = self.mtp.as_ref().unwrap();
                    step_pos >= 1 && step_pos + 10 < mtp_ref.max_ctx && prompt_tokens.len() + params.max_tokens < mtp_ref.max_ctx
                };
                if can_tree {
                    let t_mtp0 = Instant::now();
                    let rem_gen = params.max_tokens - generated;
                    let m_cap = tree_max_nodes.min(1 + rem_gen).min(max_spec_k_cap + 1);
                    let d_cap = rem_gen.min(max_k).min(m_cap.saturating_sub(1));

                    // v12.0 Priority 0: Zero-Alloc 4-Gram PLD Neural Bypass (< 1 us vs 4-6 ms MTP draft!)
                    // Require strong verbatim match (>= 8 tokens) & continuation (>= 4 tokens) so prose/<think>
                    // never false-triggers while verbatim code/document copy bypasses MTP completely!
                    let mut pld_bypassed_mtp = false;
                    let tree = if pld_enabled && d_cap >= 4 {
                        let (pld_toks, pld_len, _mlen) = pld.match_continuation(8, d_cap);
                        if pld_len >= 4 {
                            pld_bypassed_mtp = true;
                            let mut t = DraftTree {
                                tokens: Vec::with_capacity(pld_len + 1),
                                parents: [-1; 12],
                                depths: [0; 12],
                                anc_masks: [0; 12],
                                cum_p: [1.0; 12],
                            };
                            t.tokens.push(cur_tok);
                            t.anc_masks[0] = 1;
                            for i in 0..pld_len {
                                let idx = i + 1;
                                t.tokens.push(pld_toks[i]);
                                t.parents[idx] = i as i32;
                                t.depths[idx] = idx as i32;
                                t.anc_masks[idx] = t.anc_masks[i] | (1 << idx);
                            }
                            t
                        } else {
                            let mtp = self.mtp.as_mut().unwrap();
                            let arch = &self.archive;
                            let cfg_ref = &self.cfg;
                            let emb_name = &self.token_embd_name;
                            mtp.draft_tree(
                                &self.rt, cfg_ref, self.d_mtp_anchor, cur_tok,
                                step_pos - 1, m_cap, d_cap,
                                |tid, buf| Self::lookup_token_embd_static(arch, cfg_ref, emb_name, tid, buf),
                            )?
                        }
                    } else {
                        let mtp = self.mtp.as_mut().unwrap();
                        let arch = &self.archive;
                        let cfg_ref = &self.cfg;
                        let emb_name = &self.token_embd_name;
                        mtp.draft_tree(
                            &self.rt, cfg_ref, self.d_mtp_anchor, cur_tok,
                            step_pos - 1, m_cap, d_cap,
                            |tid, buf| Self::lookup_token_embd_static(arch, cfg_ref, emb_name, tid, buf),
                        )?
                    };
                    if std::env::var("QD_PROFILE").map(|v| v == "1").unwrap_or(false) {
                        eprintln!(
                            "[QD_PROFILE {} nodes={}] {:.2}ms",
                            if pld_bypassed_mtp { "PLD_BYPASS" } else { "MTP_TREE" },
                            tree.tokens.len(),
                            t_mtp0.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    if tree.tokens.len() >= 2 {
                        let n_b = tree.tokens.len();
                        spec_drafted += (n_b - 1) as u64;
                        let mut tm = QdTreeMeta {
                            parents: tree.parents,
                            anc_masks: tree.anc_masks,
                            kv_slots: [0; 12],
                            rope_pos: [0; 12],
                            tree_base: step_pos as i32,
                            tree_len: n_b as i32,
                            r_src: [-1; 2],
                            r_dst: [0; 2],
                        };
                        for i in 0..n_b {
                            tm.kv_slots[i] = (step_pos + i) as i32;
                            tm.rope_pos[i] = (step_pos + tree.depths[i] as usize) as i32;
                        }
                        let n = history.len();
                        let p2 = if n >= 3 { history[n - 3] } else { self.cfg.bos_token_id };
                        let p1 = if n >= 2 { history[n - 2] } else { self.cfg.bos_token_id };
                        let mut greedy_toks = [0.0f32; MAX_SPEC_BATCH];
                        let use_gpu_greedy_verify = params.temperature <= 0.0;
                        if use_gpu_greedy_verify {
                            self.forward_batch_inner(
                                &tree.tokens, (p2, p1), step_pos, eff_cv, true, Some(&tm),
                                &mut greedy_toks[..n_b],
                                &mut hot_hits, &mut cold_misses, &mut gpu0_runs, &mut gpu1_runs,
                            )?;
                        } else {
                            self.forward_batch_inner(
                                &tree.tokens, (p2, p1), step_pos, eff_cv, true, Some(&tm),
                                &mut spec_logits[..n_b * v_sz],
                                &mut hot_hits, &mut cold_misses, &mut gpu0_runs, &mut gpu1_runs,
                            )?;
                        }

                        // Exact Lossless TVD=0 Tree Walk (bit-exact greedy / Gumbel-Max parity!)
                        let mut cur = 0usize;
                        let mut path: Vec<usize> = Vec::with_capacity(n_b);
                        path.push(0);
                        let mut accepted_toks: Vec<u32> = Vec::with_capacity(n_b - 1);
                        let next_verified: u32;
                        loop {
                            let v_tok = if use_gpu_greedy_verify {
                                greedy_toks[cur].to_bits()
                            } else {
                                sample_gumbel_max(
                                    &spec_logits[cur * v_sz..(cur + 1) * v_sz],
                                    params.temperature, params.top_k, params.top_p, params.seed,
                                    (step_pos + 1 + tree.depths[cur] as usize) as u64,
                                )
                            };
                            if let Some(child) = (cur + 1..n_b).find(|&c| tree.parents[c] == cur as i32 && tree.tokens[c] == v_tok) {
                                path.push(child);
                                accepted_toks.push(v_tok);
                                cur = child;
                            } else {
                                next_verified = v_tok;
                                break;
                            }
                        }
                        let acc = accepted_toks.len();
                        spec_accepted += acc as u64;

                        // Exact GDN state rollback (0.14 ms D2D when last_node != n_b - 1)
                        if cur < n_b - 1 {
                            self.restore_gdn_step_snapshot(cur)?;
                        }
                        // Exact QSA Q8_0 KV compaction (12 us across all 12 QSA layers if branch jumped!)
                        if path.iter().enumerate().any(|(j, &nid)| nid != j) {
                            let mut src_offs = QdSlotLens16 { v: [0; 16] };
                            for (j, &nid) in path.iter().enumerate() {
                                src_offs.v[j] = nid as i32;
                            }
                            for qi in 0..self.qsa_k_cache.len() {
                                self.rt.q8_kv_compact_rows(
                                    0, self.qsa_k_cache[qi], self.qsa_v_cache[qi],
                                    step_pos, src_offs, path.len(),
                                    self.cfg.head_count_kv, self.cfg.key_length,
                                )?;
                            }
                        }
                        // Sync MTP KV with Target's exact accepted path residuals & anchor `d_h4[cur]`!
                        // When PLD bypassed MTP drafting, also write the 1 skipped anchor row at `step_pos - 1`
                        // (~0.22 ms KV-only pass vs 5 ms draft) so MTP KV stays 100% bit-exact!
                        if let Some(ref mut mtp) = self.mtp {
                            if pld_bypassed_mtp {
                                let mut emb_root = vec![0.0f32; h_dim];
                                Self::lookup_token_embd_static(&self.archive, &self.cfg, &self.token_embd_name, cur_tok, &mut emb_root)?;
                                mtp.forward_rows(&self.rt, &self.cfg, self.d_mtp_anchor, &emb_root, 1, step_pos - 1, false)?;
                            }
                            if acc > 0 {
                                let mut emb_acc = vec![0.0f32; acc * h_dim];
                                for j in 0..acc {
                                    Self::lookup_token_embd_static(&self.archive, &self.cfg, &self.token_embd_name, accepted_toks[j], &mut emb_acc[j * h_dim..(j + 1) * h_dim])?;
                                }
                                mtp.append_kv_from_nodes(&self.rt, &self.cfg, self.d_h4, &path[..acc], &emb_acc, step_pos)?;
                            }
                            let anchor_src = unsafe { self.d_h4.add(cur * hc_dim) };
                            self.rt.memcpy_d2d(0, self.d_mtp_anchor as *mut c_void, anchor_src as *const c_void, hc_dim * 4)?;
                        }

                        // Emit accepted tokens!
                        let mut stopped = false;
                        for &dtok in &accepted_toks {
                            if let Some(ref mut mtp) = self.mtp {
                                let tb = MtpDrafter::classify_token_bytes(&self.tokenizer.decode_token_bytes(dtok));
                                mtp.observe_token_band(tb);
                            }
                            if dtok == self.tokenizer.eos_id || Some(dtok) == self.tokenizer.im_end_id {
                                stopped = true;
                                break;
                            }
                            if history.len() >= 3 {
                                self.spec_mem.record_history(&history, dtok);
                            }
                            sam.push(dtok);
                            pld.push(dtok);
                            history.push(dtok);
                            shield.observe_token(dtok);
                            generated += 1;
                            let pc = decoder.push_bytes(&self.tokenizer.decode_token_bytes(dtok));
                            if !pc.is_empty() {
                                on_text(&pc);
                                full_text.push_str(&pc);
                                if params.stop_strings.iter().any(|s| !s.is_empty() && full_text.ends_with(s)) {
                                    stopped = true;
                                    break;
                                }
                            }
                            if generated >= params.max_tokens { stopped = true; break; }
                        }
                        if stopped { break; }
                        pending_tok = next_verified;
                        continue;
                    }
                }
            }
            let mut spec_mem_handle: Option<(usize, u64, u32)> = None;
            let mut used_mtp = false;
            let mut draft: Vec<u32> = if spec_enabled && max_k >= 1 {
                let mut d_out = Vec::new();
                if let Some(ref mut mtp) = self.mtp {
                    if step_pos >= 1 && step_pos + max_k + 2 < mtp.max_ctx && prompt_tokens.len() + params.max_tokens < mtp.max_ctx {
                        let arch = &self.archive;
                        let cfg_ref = &self.cfg;
                        let emb_name = &self.token_embd_name;
                        let t_mtp0 = Instant::now();
                        d_out = mtp.draft_chain(
                            &self.rt, cfg_ref, self.d_mtp_anchor, cur_tok,
                            step_pos - 1, max_k, mtp_min_p,
                            |tid, buf| Self::lookup_token_embd_static(arch, cfg_ref, emb_name, tid, buf),
                        )?;
                        if std::env::var("QD_PROFILE").map(|v| v == "1").unwrap_or(false) {
                            eprintln!("[QD_PROFILE MTP k={}] {:.2}ms", d_out.len(), t_mtp0.elapsed().as_secs_f64() * 1000.0);
                        }
                        used_mtp = true;
                    }
                }
                if d_out.is_empty() {
                    let w_k = max_k.min(auto_width.width);
                    let d = sam.draft(&history, 4, w_k);
                    if !d.is_empty() {
                        d
                    } else {
                        let (sm_d, hdl) = self.spec_mem.draft_multi(&history, w_k);
                        spec_mem_handle = hdl;
                        sm_d
                    }
                } else {
                    // v10.0 Pass #21: Opt-in zero-cost SAM suffix tail extension (default OFF: unconfident SAM tail inflates M & hurts CN-512)
                    if d_out.len() < max_k && std::env::var("QD_SAM_TAIL").map(|v| v == "1").unwrap_or(false) {
                        let tail_cap = (max_k - d_out.len()).min(2);
                        let mut ext_ctx = Vec::with_capacity(history.len().min(32) + d_out.len());
                        let h_start = history.len().saturating_sub(32);
                        ext_ctx.extend_from_slice(&history[h_start..]);
                        ext_ctx.extend_from_slice(&d_out);
                        let tail = sam.draft(&ext_ctx, 4, tail_cap);
                        if !tail.is_empty() {
                            d_out.extend_from_slice(&tail);
                        }
                    }
                    d_out
                }
            } else {
                Vec::new()
            };
            draft.truncate(max_k);

            if !draft.is_empty() {
                let k = draft.len();
                if !used_mtp { auto_width.sent = k; }
                spec_drafted += k as u64;

                let mut batch = Vec::with_capacity(1 + k);
                batch.push(cur_tok);
                batch.extend_from_slice(&draft);
                let n_b = batch.len();
                let n = history.len();
                let p2 = if n >= 3 { history[n - 3] } else { self.cfg.bos_token_id };
                let p1 = if n >= 2 { history[n - 2] } else { self.cfg.bos_token_id };

                let mut greedy_toks = [0.0f32; MAX_SPEC_BATCH];
                let use_gpu_greedy_verify = params.temperature <= 0.0;
                if use_gpu_greedy_verify {
                    self.forward_batch(
                        &batch, (p2, p1), step_pos, eff_cv, true,
                        &mut greedy_toks[..n_b],
                        &mut hot_hits, &mut cold_misses, &mut gpu0_runs, &mut gpu1_runs,
                    )?;
                } else {
                    self.forward_batch(
                        &batch, (p2, p1), step_pos, eff_cv, true,
                        &mut spec_logits[..n_b * v_sz],
                        &mut hot_hits, &mut cold_misses, &mut gpu0_runs, &mut gpu1_runs,
                    )?;
                }

                // Lossless TVD=0 token-by-token verification!
                let mut acc = 0usize;
                let mut next_verified = 0u32;
                for j in 0..k {
                    let v_tok = if use_gpu_greedy_verify {
                        greedy_toks[j].to_bits()
                    } else {
                        sample_gumbel_max(
                            &spec_logits[j * v_sz..(j + 1) * v_sz],
                            params.temperature, params.top_k, params.top_p, params.seed,
                            (step_pos + 1 + j) as u64,
                        )
                    };
                    if v_tok == draft[j] {
                        acc += 1;
                    } else {
                        next_verified = v_tok;
                        break;
                    }
                }
                spec_accepted += acc as u64;
                if !used_mtp {
                    auto_width.observe_accept(acc);
                    self.spec_mem.observe_feedback(spec_mem_handle, acc > 0);
                }

                if acc == k {
                    // ALL K draft tokens accepted! Sample bonus token from logits[k] (ZERO rollback!)
                    next_verified = if use_gpu_greedy_verify {
                        greedy_toks[k].to_bits()
                    } else {
                        sample_gumbel_max(
                            &spec_logits[k * v_sz..(k + 1) * v_sz],
                            params.temperature, params.top_k, params.top_p, params.seed,
                            (step_pos + 1 + k) as u64,
                        )
                    };
                } else {
                    // v8.0 ZERO-REPLAY ROLLBACK: restore exact post-step `acc` GDN state in 0.14 ms (NO target replay!)
                    self.restore_gdn_step_snapshot(acc)?;
                }

                // Update MTP KV for intermediate accepted rows `0..acc` and save anchor `R(step_pos + acc)`!
                if let Some(ref mut mtp) = self.mtp {
                    if step_pos + acc + 2 < mtp.max_ctx && prompt_tokens.len() + params.max_tokens < mtp.max_ctx {
                        if acc > 0 {
                            let mut emb_acc = vec![0.0f32; acc * h_dim];
                            for j in 0..acc {
                                Self::lookup_token_embd_static(&self.archive, &self.cfg, &self.token_embd_name, draft[j], &mut emb_acc[j * h_dim..(j + 1) * h_dim])?;
                            }
                            mtp.forward_rows(&self.rt, &self.cfg, self.d_h4, &emb_acc, acc, step_pos, false)?;
                        }
                        let anchor_src = unsafe { self.d_h4.add(acc * hc_dim) };
                        self.rt.memcpy_d2d(0, self.d_mtp_anchor as *mut c_void, anchor_src as *const c_void, hc_dim * 4)?;
                    }
                }

                // Emit all `acc` accepted draft tokens immediately!
                let mut stopped = false;
                for &dtok in &draft[..acc] {
                    if dtok == self.tokenizer.eos_id || Some(dtok) == self.tokenizer.im_end_id {
                        stopped = true;
                        break;
                    }
                    if history.len() >= 3 {
                        self.spec_mem.record_history(&history, dtok);
                    }
                    sam.push(dtok);
                    history.push(dtok);
                    shield.observe_token(dtok);
                    generated += 1;
                    let pc = decoder.push_bytes(&self.tokenizer.decode_token_bytes(dtok));
                    if !pc.is_empty() {
                        on_text(&pc);
                        full_text.push_str(&pc);
                        if params.stop_strings.iter().any(|s| !s.is_empty() && full_text.ends_with(s)) {
                            stopped = true;
                            break;
                        }
                    }
                    if generated >= params.max_tokens { stopped = true; break; }
                }
                if stopped { break; }
                pending_tok = next_verified;
            } else {
                let n = history.len();
                let p2 = if n >= 3 { history[n - 3] } else { self.cfg.bos_token_id };
                let p1 = if n >= 2 { history[n - 2] } else { self.cfg.bos_token_id };
                if params.temperature <= 0.0 {
                    // 8 us GPU Greedy Argmax -> downloads 4 bytes instead of 1 MiB!
                    let mut greedy_slot = [0.0f32; 1];
                    self.forward_batch(
                        &[cur_tok], (p2, p1), step_pos, eff_cv, true,
                        &mut greedy_slot,
                        &mut hot_hits, &mut cold_misses, &mut gpu0_runs, &mut gpu1_runs,
                    )?;
                    pending_tok = greedy_slot[0].to_bits();
                } else {
                    self.forward_batch(
                        &[cur_tok], (p2, p1), step_pos, eff_cv, true,
                        &mut logits,
                        &mut hot_hits, &mut cold_misses, &mut gpu0_runs, &mut gpu1_runs,
                    )?;
                    pending_tok = sample_gumbel_max(
                        &logits, params.temperature, params.top_k, params.top_p, params.seed,
                        (step_pos + 1) as u64,
                    );
                }
                if self.mtp.is_some() {
                    self.rt.memcpy_d2d(0, self.d_mtp_anchor as *mut c_void, self.d_h4 as *const c_void, hc_dim * 4)?;
                }
            }
        }

        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let stats = GenerateStats {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens: generated,
            prefill_ms,
            decode_ms,
            prefill_tok_s: if prefill_ms > 0.0 { (prompt_tokens.len() as f64) / (prefill_ms / 1000.0) } else { 0.0 },
            decode_tok_s: if decode_ms > 0.0 { (generated as f64) / (decode_ms / 1000.0) } else { 0.0 },
            hot_expert_hits: hot_hits,
            cold_expert_misses: cold_misses,
            gpu0_expert_runs: gpu0_runs,
            gpu1_expert_runs: gpu1_runs,
            spec_drafted,
            spec_accepted,
        };
        Ok((full_text, stats))
    }
}

impl Drop for QiangDongEngine {
    fn drop(&mut self) {
        if let Some(ref mut mtp) = self.mtp {
            mtp.free_gpu(&self.rt);
        }
        if let Some(ref ow1) = self.output_weight_g1 {
            self.rt.free_gpu(1, ow1.ptr);
        }
        for g in 0..2 {
            if !self.cert_head_q4[g].is_null() {
                self.rt.free_gpu(g, self.cert_head_q4[g]);
            }
            if !self.cert_head_rnorm[g].is_null() {
                self.rt.free_gpu(g, self.cert_head_rnorm[g] as *mut c_void);
            }
        }
        if !self.d_logits_g1.is_null() {
            self.rt.free_gpu(1, self.d_logits_g1 as *mut c_void);
        }
        if !self.d_mtp_anchor.is_null() {
            self.rt.free_gpu(0, self.d_mtp_anchor as *mut c_void);
        }
        if !self.d_tree_meta.is_null() {
            self.rt.free_gpu(0, self.d_tree_meta as *mut c_void);
        }
        for v in &self.mt_gdn_graphs {
            for &g in v { if !g.is_null() { self.rt.graph_destroy(0, g); } }
        }
        for v in &self.mt_qsa_pre_graphs {
            for &g in v { if !g.is_null() { self.rt.graph_destroy(0, g); } }
        }
        for v in &self.mt_qsa_post_graphs {
            for &g in v { if !g.is_null() { self.rt.graph_destroy(0, g); } }
        }
        for v in &self.mt_shexp_rt_graphs {
            for &g in v { if !g.is_null() { self.rt.graph_destroy(0, g); } }
        }
        for v in &self.mt_shexp_moe_g0_graphs {
            for &g in v { if !g.is_null() { self.rt.graph_destroy(0, g); } }
        }
        for v in &self.mt_moe_g1_graphs {
            for &g in v { if !g.is_null() { self.rt.graph_destroy(1, g); } }
        }
        for arr in [&self.tp2_gr_attn_g0, &self.tp2_gdn_mid_g0, &self.tp2_qsa_pre_g0, &self.tp2_qsa_mid_g0, &self.tp2_ffn_gr_g0, &self.tp2_shexp_rt_g0] {
            for v in arr { for &g in v { if !g.is_null() { self.rt.graph_destroy(0, g); } } }
        }
        for arr in [&self.tp2_gdn_mid_g1, &self.tp2_qsa_pre_g1, &self.tp2_qsa_mid_g1, &self.tp2_shexp_g1] {
            for v in arr { for &g in v { if !g.is_null() { self.rt.graph_destroy(1, g); } } }
        }
    }
}
