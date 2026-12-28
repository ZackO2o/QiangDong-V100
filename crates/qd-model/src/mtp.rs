//! QiangDong v1.0.0 — Native Volta (`sm_70`) Multi-Token Prediction (MTP) Drafter
//!
//! 100% Clean-Room Pure-Rust + Native Volta `__dp4a` implementation of the `qwen4exp` MTP head:
//! - Loads standard `mtp-q2_0.gguf` (848 MiB) + optional Full-CJK `draft_vocab.bin` (106,299 tokens,
//!   covering all 55,328 Han characters!)
//! - Bakes exact `1.0 + w` on all 9 zero-centered Qwen3Next RMSNorm weights at load time
//! - Auto-quantizes BF16 dense projections -> 128-bit `Q8_0_SOA` on GPU for Volta `__dp4a` speed
//! - Keeps ALL 512 routed `Q2_0` experts 100% resident in GPU VRAM (675 MiB) -> 2-launch fused MoE!
//! - Gathers the 106,299-row CJK pruned draft LM Head from the target model's LM Head on GPU (~213 MiB,
//!   2.35x faster than full 248K head!)
//! - Confidence-gated drafting (`--spec 4 --spec-min-p 0.70`) via GPU exact softmax `argmax_prob_f32`!

use qd_core::{QdError, Qwen4ExpConfig, Result, TensorDType};
use qd_io::GgufArchive;
use qd_kernels::{CudaRuntime, QdBatchStepMeta, QdTreeMeta};
use qd_spec::DualConfTreeGate;
use qd_tokenizer::BpeTokenizer;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;

/// Dynamic Confidence Speculative Tree produced by `MtpDrafter::draft_tree` (up to `M <= 12` nodes!)
#[derive(Debug, Clone)]
pub struct DraftTree {
    pub tokens: Vec<u32>,
    pub parents: [i32; 12],
    pub depths: [i32; 12],
    pub anc_masks: [i32; 12],
    pub cum_p: [f32; 12],
}

struct MtpTensor {
    ptr: *mut c_void,
    dtype: TensorDType,
}

unsafe impl Send for MtpTensor {}
unsafe impl Sync for MtpTensor {}

pub struct MtpDrafter {
    pub gpu_slot: usize,
    pub max_ctx: usize,
    pub max_slots: usize,
    pub vocab_subset_len: usize,
    /// Maps local draft index `0..vocab_subset_len` -> full vocab token ID (empty = full vocab)
    draft_vocab: Vec<u32>,
    // Norm weights (F32 with +1.0f baked!)
    pre_fc_norm_emb: MtpTensor,
    pre_fc_norm_hid: MtpTensor,
    hc_attn_norm: MtpTensor,
    hc_mlp_norm: MtpTensor,
    hc_out_norm: MtpTensor,
    q_norm: MtpTensor,
    k_norm: MtpTensor,
    // Projections (Q8_0_SOA on GPU for Volta __dp4a!)
    fc_embedding: MtpTensor,
    fc_hidden: MtpTensor,
    hc_attn_down: MtpTensor,
    hc_attn_up: MtpTensor,
    hc_attn_inject: MtpTensor, // F32 [4, 10240]
    q_proj: MtpTensor,
    k_proj: MtpTensor,
    v_proj: MtpTensor,
    o_proj: MtpTensor,
    hc_mlp_down: MtpTensor,
    hc_mlp_up: MtpTensor,
    hc_mlp_inject: MtpTensor,  // F32 [4, 10240]
    hc_out_down: MtpTensor,
    hc_out_up: MtpTensor,
    // MoE (100% resident in VRAM + Zero-Sync GPU pointer tables!)
    router_gate: MtpTensor,      // F16 [512, 2560]
    shexp_gate_inp: MtpTensor,   // F32 [2560]
    shexp_gate: MtpTensor,       // Q8_0_SOA [640, 2560]
    shexp_up: MtpTensor,         // Q8_0_SOA [640, 2560]
    shexp_down: MtpTensor,       // Q8_0_SOA [2560, 640]
    exp_gate_up: *mut c_void,    // 512 x (2 * 460800) B Q2_0
    exp_down: *mut c_void,       // 512 x 460800 B Q2_0
    d_exp_gate_ptrs: *mut *const c_void,
    d_exp_up_ptrs: *mut *const c_void,
    d_exp_down_ptrs: *mut *const c_void,
    // Pruned CJK Draft LM Head (Q4_0_SOA 4.5 bpw by default -> ~4x faster & -77 MiB VRAM!)
    // v10.0 Pass #20: Optional TP=2 50/50 split across GPU 0 & GPU 1 in Solo mode (192 us -> ~105 us/draft!)
    draft_head_ptr: *mut c_void,
    draft_head_ptr_g1: *mut c_void,
    draft_head_v0: usize,
    draft_head_v1: usize,
    draft_head_v0_latin: usize,
    draft_head_v1_latin: usize,
    draft_head_v0_cjk: usize,
    draft_head_v1_cjk: usize,
    vocab_band: u8, // 0 = Latin (~40K), 1 = Latin+CJK (~94K), 2 = Full (106K)
    latin_fast_enabled: bool,
    tok_band_lut: Vec<u8>,
    d_hidden_g1: *mut f32,
    d_logits_g1: *mut f32,
    draft_head_dtype: TensorDType,
    owns_draft_head: bool,
    // Per-Slot Q8_0 KV Caches [max_slots] each [max_ctx, n_kv_heads * (head_dim / 32) * 34]
    d_k_caches: Vec<*mut c_void>,
    d_v_caches: Vec<*mut c_void>,
    // v10.0 Static GPU KV pointer tables + step metadata + CUDA Graphs (22 launches/draft -> 1 Graph Launch!)
    d_k_table: *mut *mut c_void,
    d_v_table: *mut *mut c_void,
    d_step_meta: *mut QdBatchStepMeta,
    d_tree_meta: *mut QdTreeMeta,
    d_r_tree: *mut f32,     // [9, 4*H] cached MTP residuals for TreeWY nodes 0..7 + slot 8 = fixed root!
    m1_graphs: HashMap<u8, *mut c_void>,                 // keyed by regime for slot 0 M=1!
    batch_graphs: HashMap<(usize, u8, u8), *mut c_void>, // keyed by (b, regime, band) for multi-slot B=1..4!
    tree_graphs: HashMap<(usize, usize, u8, u8), *mut c_void>,  // keyed by (slot_id, b, regime, band) for TreeWY B=1..2!
    kv_sync_graphs: HashMap<usize, *mut c_void>,     // v10.0 Pass #22: keyed by t=1..7 for 1-launch MTP KV catch-up!
    // Activation scratch (up to MAX_M = 8 tokens for batched catch-up or B<=4 multi-user drafting!)
    d_emb: *mut f32,        // [8, H]
    d_en: *mut f32,         // [8, H]
    d_e2: *mut f32,         // [8, H]
    d_hn: *mut f32,         // [8, 4*H]
    d_h2: *mut f32,         // [8, 4*H]
    d_r: *mut f32,          // [8, 4*H]
    d_xn: *mut f32,         // [8, 4*H]
    d_gr_lo: *mut f32,      // [8, 320]
    d_gr_up: *mut f32,      // [8, 4*H]
    d_gr_inj: *mut f32,     // [8, 4]
    d_hidden: *mut f32,     // [8, H]
    d_q_full: *mut f32,     // [8, 12288]
    d_q_cur: *mut f32,      // [8, 6144]
    d_q_gate: *mut f32,     // [8, 6144]
    d_k: *mut f32,          // [8, 512]
    d_v: *mut f32,          // [8, 512]
    d_attn_out: *mut f32,   // [8, 6144]
    d_sub_out: *mut f32,    // [8, H]
    d_router: *mut f32,     // [8, 512]
    d_topk_ids: *mut i32,   // [8, 10]
    d_topk_w: *mut f32,     // [8, 10]
    d_act: *mut f32,        // [80, 640]
    d_accum: *mut f32,      // [8, H]
    d_pos: *mut i32,        // [8]
    d_logits: *mut f32,     // [max_logits_rows, vocab_subset_len]
    /// Next position expected by MTP KV cache for slot 0
    pub kv_len: usize,
}

unsafe impl Send for MtpDrafter {}
unsafe impl Sync for MtpDrafter {}

#[inline]
fn bf16_to_f32_scalar(raw: u16) -> f32 {
    f32::from_bits((raw as u32) << 16)
}

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = (bits >> 13) & 0x03FF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | (frac as u16)
    }
}

impl MtpDrafter {
    /// Load standard `mtp-q2_0.gguf` onto `gpu_slot` (typically final stage GPU holding `output.weight`)
    /// and optionally prune the draft LM head using `draft_vocab_path` (raw `u32[]` CJK subset).
    #[allow(clippy::too_many_arguments)]
    pub fn load<P: AsRef<Path>>(
        rt: &CudaRuntime,
        gpu_slot: usize,
        cfg: &Qwen4ExpConfig,
        mtp_gguf_path: P,
        draft_vocab_path: Option<&Path>,
        target_head_ptr: *const c_void,
        target_head_dtype: TensorDType,
        max_ctx: usize,
        tokenizer: Option<&BpeTokenizer>,
    ) -> Result<Self> {
        Self::load_multi_slot(rt, gpu_slot, cfg, mtp_gguf_path, draft_vocab_path, target_head_ptr, target_head_dtype, max_ctx, 1, tokenizer)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_multi_slot<P: AsRef<Path>>(
        rt: &CudaRuntime,
        gpu_slot: usize,
        cfg: &Qwen4ExpConfig,
        mtp_gguf_path: P,
        draft_vocab_path: Option<&Path>,
        target_head_ptr: *const c_void,
        target_head_dtype: TensorDType,
        max_ctx: usize,
        max_slots: usize,
        tokenizer: Option<&BpeTokenizer>,
    ) -> Result<Self> {
        let archive = GgufArchive::open_paths(&[mtp_gguf_path.as_ref().to_path_buf()], false)?;
        let h = cfg.embedding_length;
        let hc = cfg.hc_count;
        let hc_dim = hc * h;
        let max_m = 8usize;
        let max_slots = max_slots.clamp(1, 8);

        // Upload F32 norm with exact `+1.0f` baking (Qwen3Next zero-centered RMSNorm convention!)
        let upload_norm_plus1 = |name: &str| -> Result<MtpTensor> {
            let raw = archive.tensor_bytes(name)?;
            let mut vals = Vec::with_capacity(raw.len() / 4);
            for ch in raw.chunks_exact(4) {
                vals.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) + 1.0f32);
            }
            let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
            let ptr = rt.malloc_gpu(gpu_slot, bytes.len())?;
            rt.upload_bytes(gpu_slot, ptr, bytes, false)?;
            Ok(MtpTensor { ptr, dtype: TensorDType::F32 })
        };

        // Upload BF16 -> F32 (tiny tensors: hc_*_inject [4, 10240], shared_expert_gate [1, 2560])
        let upload_as_f32 = |name: &str| -> Result<MtpTensor> {
            let info = archive.tensor_info(name).ok_or_else(|| QdError::Format(format!("MTP missing {}", name)))?;
            let raw = archive.tensor_bytes(name)?;
            if info.dtype == TensorDType::F32 {
                let ptr = rt.malloc_gpu(gpu_slot, raw.len())?;
                rt.upload_bytes(gpu_slot, ptr, raw, false)?;
                return Ok(MtpTensor { ptr, dtype: TensorDType::F32 });
            }
            let mut vals = Vec::with_capacity(raw.len() / 2);
            for ch in raw.chunks_exact(2) {
                vals.push(bf16_to_f32_scalar(u16::from_le_bytes([ch[0], ch[1]])));
            }
            let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
            let ptr = rt.malloc_gpu(gpu_slot, bytes.len())?;
            rt.upload_bytes(gpu_slot, ptr, bytes, false)?;
            Ok(MtpTensor { ptr, dtype: TensorDType::F32 })
        };

        // Upload BF16 -> F16 (for small router gate [512, 2560])
        let upload_as_f16 = |name: &str| -> Result<MtpTensor> {
            let raw = archive.tensor_bytes(name)?;
            let mut f16_buf = Vec::with_capacity(raw.len());
            for ch in raw.chunks_exact(2) {
                let v = bf16_to_f32_scalar(u16::from_le_bytes([ch[0], ch[1]]));
                f16_buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            let ptr = rt.malloc_gpu(gpu_slot, f16_buf.len())?;
            rt.upload_bytes(gpu_slot, ptr, &f16_buf, false)?;
            Ok(MtpTensor { ptr, dtype: TensorDType::F16 })
        };

        // Upload BF16 -> Q8_0_SOA directly on GPU (halves VRAM & unlocks Volta __dp4a!)
        let upload_as_q8_soa = |name: &str| -> Result<MtpTensor> {
            let info = archive.tensor_info(name).ok_or_else(|| QdError::Format(format!("MTP missing {}", name)))?;
            let raw = archive.tensor_bytes(name)?;
            let k = info.dims[0] as usize;
            let n = info.dims[1] as usize;
            if info.dtype == TensorDType::BF16 && k % 32 == 0 {
                let tmp_bf16 = rt.malloc_gpu(gpu_slot, raw.len())?;
                rt.upload_bytes(gpu_slot, tmp_bf16, raw, false)?;
                let soa_bytes = (n * k) + (n * (k / 32) * 2);
                let dst_soa = rt.malloc_gpu(gpu_slot, soa_bytes)?;
                rt.bf16_to_q8_0_soa(gpu_slot, tmp_bf16, dst_soa, n, k)?;
                rt.sync_gpu(gpu_slot)?;
                rt.free_gpu(gpu_slot, tmp_bf16);
                return Ok(MtpTensor { ptr: dst_soa, dtype: TensorDType::Q8_0Soa });
            }
            let ptr = rt.malloc_gpu(gpu_slot, raw.len())?;
            rt.upload_bytes(gpu_slot, ptr, raw, false)?;
            Ok(MtpTensor { ptr, dtype: info.dtype })
        };

        // v10.0 Pass #21: Opt-in Q4_0_SOA for MTP dense projections (default OFF: Q8_0_SOA preserves +2.5% MTP acceptance -> +9 tok/s!)
        let use_dense_q4 = std::env::var("QD_MTP_DENSE_Q4").map(|v| v == "1").unwrap_or(false);
        let upload_as_q4_or_q8_soa = |name: &str| -> Result<MtpTensor> {
            if !use_dense_q4 {
                return upload_as_q8_soa(name);
            }
            let info = archive.tensor_info(name).ok_or_else(|| QdError::Format(format!("MTP missing {}", name)))?;
            let raw = archive.tensor_bytes(name)?;
            let k = info.dims[0] as usize;
            let n = info.dims[1] as usize;
            if info.dtype == TensorDType::BF16 && k % 32 == 0 {
                let tmp_bf16 = rt.malloc_gpu(gpu_slot, raw.len())?;
                rt.upload_bytes(gpu_slot, tmp_bf16, raw, false)?;
                let soa_bytes = (n * (k / 2)) + (n * (k / 32) * 2);
                let dst_soa = rt.malloc_gpu(gpu_slot, soa_bytes)?;
                rt.bf16_to_q4_0_soa(gpu_slot, tmp_bf16, dst_soa, n, k)?;
                rt.sync_gpu(gpu_slot)?;
                rt.free_gpu(gpu_slot, tmp_bf16);
                return Ok(MtpTensor { ptr: dst_soa, dtype: TensorDType::Q4_0Soa });
            }
            upload_as_q8_soa(name)
        };

        let pre_fc_norm_emb = upload_norm_plus1("mtp.pre_fc_norm_embedding.weight")?;
        let pre_fc_norm_hid = upload_norm_plus1("mtp.pre_fc_norm_hidden.weight")?;
        let hc_attn_norm = upload_norm_plus1("mtp.layers.0.attn_hyper_connection.hc_norm.weight")?;
        let hc_mlp_norm = upload_norm_plus1("mtp.layers.0.mlp_hyper_connection.hc_norm.weight")?;
        let hc_out_norm = upload_norm_plus1("mtp.hyper_connection_mixer.hc_norm.weight")?;
        let q_norm = upload_norm_plus1("mtp.layers.0.self_attn.q_norm.weight")?;
        let k_norm = upload_norm_plus1("mtp.layers.0.self_attn.k_norm.weight")?;

        let fc_embedding = upload_as_q4_or_q8_soa("mtp.fc_embedding.weight")?;
        let fc_hidden = upload_as_q4_or_q8_soa("mtp.fc_hidden.weight")?;
        let hc_attn_down = upload_as_q8_soa("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight")?;
        let hc_attn_up = upload_as_q8_soa("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight")?;
        let hc_attn_inject = upload_as_f32("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight")?;
        let q_proj = upload_as_q4_or_q8_soa("mtp.layers.0.self_attn.q_proj.weight")?;
        let k_proj = upload_as_q8_soa("mtp.layers.0.self_attn.k_proj.weight")?;
        let v_proj = upload_as_q8_soa("mtp.layers.0.self_attn.v_proj.weight")?;
        let o_proj = upload_as_q4_or_q8_soa("mtp.layers.0.self_attn.o_proj.weight")?;
        let hc_mlp_down = upload_as_q8_soa("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight")?;
        let hc_mlp_up = upload_as_q8_soa("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight")?;
        let hc_mlp_inject = upload_as_f32("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight")?;
        let hc_out_down = upload_as_q8_soa("mtp.hyper_connection_mixer.input_mix_weight_down.weight")?;
        let hc_out_up = upload_as_q8_soa("mtp.hyper_connection_mixer.input_mix_weight_up.weight")?;

        let router_gate = upload_as_f16("mtp.layers.0.mlp.gate.weight")?;
        let shexp_gate_inp = upload_as_f32("mtp.layers.0.mlp.shared_expert_gate.weight")?;
        let shexp_gate = upload_as_q8_soa("mtp.layers.0.mlp.shared_expert.gate_proj.weight")?;
        let shexp_up = upload_as_q8_soa("mtp.layers.0.mlp.shared_expert.up_proj.weight")?;
        let shexp_down = upload_as_q4_or_q8_soa("mtp.layers.0.mlp.shared_expert.down_proj.weight")?;

        // Upload ALL 512 Q2_0 routed experts (675 MiB total, 100% resident!) + GPU pointer tables for ZERO-SYNC MoE!
        let gu_raw = archive.tensor_bytes("mtp.layers.0.mlp.experts.gate_up_proj")?;
        let dn_raw = archive.tensor_bytes("mtp.layers.0.mlp.experts.down_proj")?;
        let exp_gate_up = rt.malloc_gpu(gpu_slot, gu_raw.len())?;
        rt.upload_bytes(gpu_slot, exp_gate_up, gu_raw, false)?;
        let exp_down = rt.malloc_gpu(gpu_slot, dn_raw.len())?;
        rt.upload_bytes(gpu_slot, exp_down, dn_raw, false)?;
        let exp_gu_stride = gu_raw.len() / cfg.expert_count;
        let exp_g_bytes = exp_gu_stride / 2;
        let exp_dn_stride = dn_raw.len() / cfg.expert_count;

        let e_cnt = cfg.expert_count;
        let mut g_ptrs = vec![std::ptr::null::<c_void>(); e_cnt];
        let mut u_ptrs = vec![std::ptr::null::<c_void>(); e_cnt];
        let mut d_ptrs = vec![std::ptr::null::<c_void>(); e_cnt];
        for e in 0..e_cnt {
            unsafe {
                let gp = (exp_gate_up as *const u8).add(e * exp_gu_stride);
                g_ptrs[e] = gp as *const c_void;
                u_ptrs[e] = gp.add(exp_g_bytes) as *const c_void;
                d_ptrs[e] = (exp_down as *const u8).add(e * exp_dn_stride) as *const c_void;
            }
        }
        let ptr_bytes = e_cnt * std::mem::size_of::<*const c_void>();
        let d_exp_gate_ptrs = rt.malloc_gpu(gpu_slot, ptr_bytes)? as *mut *const c_void;
        let d_exp_up_ptrs   = rt.malloc_gpu(gpu_slot, ptr_bytes)? as *mut *const c_void;
        let d_exp_down_ptrs = rt.malloc_gpu(gpu_slot, ptr_bytes)? as *mut *const c_void;
        rt.upload_bytes(gpu_slot, d_exp_gate_ptrs as *mut c_void, unsafe { std::slice::from_raw_parts(g_ptrs.as_ptr() as *const u8, ptr_bytes) }, false)?;
        rt.upload_bytes(gpu_slot, d_exp_up_ptrs   as *mut c_void, unsafe { std::slice::from_raw_parts(u_ptrs.as_ptr() as *const u8, ptr_bytes) }, false)?;
        rt.upload_bytes(gpu_slot, d_exp_down_ptrs as *mut c_void, unsafe { std::slice::from_raw_parts(d_ptrs.as_ptr() as *const u8, ptr_bytes) }, false)?;

        // Pruned CJK Draft Vocab LM Head (106,299 rows -> Q4_0_SOA 4.5 bpw = 146 MiB)
        // v10.0 Pass #25: 100% Lossless Script-Aware Dual-Band Partitioning (Band 0: ~38K Latin/Code, Band 1: ~68K CJK)
        let mut draft_vocab: Vec<u32> = Vec::new();
        if let Some(vp) = draft_vocab_path {
            if vp.is_file() {
                let raw_v = std::fs::read(vp)?;
                let frspec_on = std::env::var("QD_MTP_FRSPEC").map(|v| v == "1").unwrap_or(false);
                let en_max: u32  = std::env::var("QD_MTP_EN_MAX").ok().and_then(|s| s.parse().ok()).unwrap_or(32768);
                let mid_max: u32 = std::env::var("QD_MTP_MID_MAX").ok().and_then(|s| s.parse().ok()).unwrap_or(65536);
                let cjk_max: u32 = std::env::var("QD_MTP_CJK_MAX").ok().and_then(|s| s.parse().ok()).unwrap_or(122880);
                draft_vocab.reserve(raw_v.len() / 4);
                for ch in raw_v.chunks_exact(4) {
                    let id = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    if (id as usize) < cfg.vocab_size {
                        if !frspec_on || id < en_max || (id >= 32768 && id < mid_max) || (id >= 98304 && id < cjk_max) || id >= 247800 {
                            draft_vocab.push(id);
                        }
                    }
                }
            }
        }
        let latin_fast_enabled = std::env::var("QD_MTP_LATIN_FAST").map(|v| v != "0").unwrap_or(true);
        let force_q6k_head = std::env::var("QD_MTP_HEAD_Q6K").map(|v| v == "1").unwrap_or(false);
        let want_tp2_head = max_slots == 1 && gpu_slot == 0 && rt.gpu_ids.len() >= 2
            && std::env::var("QD_MTP_TP2_HEAD").map(|v| v != "0").unwrap_or(true);
        let (draft_head_ptr, draft_head_ptr_g1, draft_head_v0, draft_head_v1, draft_head_v0_latin, draft_head_v1_latin, draft_head_v0_cjk, draft_head_v1_cjk, d_hidden_g1, d_logits_g1, draft_head_dtype, vocab_subset_len, owns_draft_head) =
        if !draft_vocab.is_empty() && (target_head_dtype == TensorDType::Q6K || target_head_dtype == TensorDType::Q6KSoa) && !force_q6k_head && h % 256 == 0 {
            let n_sub = draft_vocab.len();
            let row_bytes = TensorDType::Q4_0Soa.row_bytes(h);
            if want_tp2_head && n_sub >= 1024 {
                // v10.0 Pass #25/#27: Asymmetric 55% GPU 0 (795 GB/s ECC=OFF) / 45% GPU 1 (720 GB/s ECC=ON) 3-Band Script-Aware Split!
                // Band 0: ~40K Latin/Code | Band 1: ~54K CJK+CNPunct+PartialUTF8 (Band0+1 = ~94K) | Band 2: ~12K Other MB (Full = 106K)
                let g0_pct: usize = std::env::var("QD_MTP_TP2_G0_PCT").ok().and_then(|s| s.parse().ok()).unwrap_or(55).clamp(40, 75);
                let mut band0: Vec<u32> = Vec::with_capacity(n_sub);
                let mut band1: Vec<u32> = Vec::with_capacity(n_sub);
                let mut band2: Vec<u32> = Vec::with_capacity(n_sub / 4);
                for &id in &draft_vocab {
                    let b = if let Some(tok) = tokenizer {
                        Self::classify_token_bytes(&tok.decode_token_bytes(id))
                    } else if id < 65536 || id >= 247800 {
                        0u8
                    } else {
                        1u8
                    };
                    match b {
                        0 => band0.push(id),
                        1 => band1.push(id),
                        _ => band2.push(id),
                    }
                }
                let (g0_ids, g1_ids, v0_lat, v1_lat, v0_cjk, v1_cjk) = if band0.len() >= 1024 && !band1.is_empty() {
                    let v0_0 = ((band0.len() * g0_pct) / 100).max(256).min(band0.len() - 256);
                    let v0_1 = (band1.len() * g0_pct) / 100;
                    let v0_2 = (band2.len() * g0_pct) / 100;
                    let mut g0 = Vec::with_capacity(v0_0 + v0_1 + v0_2);
                    g0.extend_from_slice(&band0[..v0_0]);
                    g0.extend_from_slice(&band1[..v0_1]);
                    g0.extend_from_slice(&band2[..v0_2]);
                    let mut g1 = Vec::with_capacity((band0.len() - v0_0) + (band1.len() - v0_1) + (band2.len() - v0_2));
                    g1.extend_from_slice(&band0[v0_0..]);
                    g1.extend_from_slice(&band1[v0_1..]);
                    g1.extend_from_slice(&band2[v0_2..]);
                    (g0, g1, v0_0, band0.len() - v0_0, v0_0 + v0_1, (band0.len() - v0_0) + (band1.len() - v0_1))
                } else {
                    let v0_s = ((n_sub * g0_pct) / 100).max(256).min(n_sub - 256);
                    (draft_vocab[..v0_s].to_vec(), draft_vocab[v0_s..].to_vec(), 0usize, 0usize, 0usize, 0usize)
                };
                let v0 = g0_ids.len();
                let v1 = g1_ids.len();
                draft_vocab.clear();
                draft_vocab.extend_from_slice(&g0_ids);
                draft_vocab.extend_from_slice(&g1_ids);

                // Build GPU 0 half [0..v0) directly on GPU 0
                let ids0_gpu = rt.malloc_gpu(0, v0 * 4)?;
                rt.upload_bytes(0, ids0_gpu, unsafe { std::slice::from_raw_parts(draft_vocab.as_ptr() as *const u8, v0 * 4) }, false)?;
                let dst0 = rt.malloc_gpu(0, v0 * row_bytes)?;
                if target_head_dtype == TensorDType::Q6KSoa {
                    rt.q6_k_soa_rows_to_q4_0_soa(0, target_head_ptr, cfg.vocab_size, ids0_gpu as *const u32, dst0, v0, h)?;
                } else {
                    rt.q6_k_rows_to_q4_0_soa(0, target_head_ptr, ids0_gpu as *const u32, dst0, v0, h)?;
                }
                rt.sync_gpu(0)?;
                rt.free_gpu(0, ids0_gpu);

                // Build GPU 1 half [v0..n_sub) on GPU 0 tmp -> copy to GPU 1 -> free GPU 0 tmp
                let ids1_gpu = rt.malloc_gpu(0, v1 * 4)?;
                rt.upload_bytes(0, ids1_gpu, unsafe { std::slice::from_raw_parts(draft_vocab[v0..].as_ptr() as *const u8, v1 * 4) }, false)?;
                let tmp1 = rt.malloc_gpu(0, v1 * row_bytes)?;
                if target_head_dtype == TensorDType::Q6KSoa {
                    rt.q6_k_soa_rows_to_q4_0_soa(0, target_head_ptr, cfg.vocab_size, ids1_gpu as *const u32, tmp1, v1, h)?;
                } else {
                    rt.q6_k_rows_to_q4_0_soa(0, target_head_ptr, ids1_gpu as *const u32, tmp1, v1, h)?;
                }
                rt.sync_gpu(0)?;
                rt.free_gpu(0, ids1_gpu);
                let mut host_tmp = vec![0u8; v1 * row_bytes];
                rt.download_bytes(0, &mut host_tmp, tmp1)?;
                rt.free_gpu(0, tmp1);
                let dst1 = rt.malloc_gpu(1, v1 * row_bytes)?;
                rt.upload_bytes(1, dst1, &host_tmp, false)?;
                let dh1 = rt.malloc_gpu(1, max_m * h * 4)? as *mut f32;
                let dl1 = rt.malloc_gpu(1, 2 * v1 * 4)? as *mut f32;
                rt.sync_gpu(1)?;
                (dst0, dst1, v0, v1, v0_lat, v1_lat, v0_cjk, v1_cjk, dh1, dl1, TensorDType::Q4_0Soa, n_sub, true)
            } else {
                // TP=1 3-Band Script-Aware Contiguous Draft Head (Band0: ~40K Latin/Code/JSON | Band1: ~54K CJK | Band2: ~12K Other)
                // Enables 2.6x faster strided Q4_0_SOA draft head on English/Code/JSON with ZERO extra VRAM & TVD=0!
                let mut band0: Vec<u32> = Vec::with_capacity(n_sub);
                let mut band1: Vec<u32> = Vec::with_capacity(n_sub);
                let mut band2: Vec<u32> = Vec::with_capacity(n_sub / 4);
                for &id in &draft_vocab {
                    let b = if let Some(tok) = tokenizer {
                        Self::classify_token_bytes(&tok.decode_token_bytes(id))
                    } else if id < 65536 || id >= 247800 {
                        0u8
                    } else {
                        1u8
                    };
                    match b {
                        0 => band0.push(id),
                        1 => band1.push(id),
                        _ => band2.push(id),
                    }
                }
                let (v0_lat, v0_cjk) = if band0.len() >= 1024 && !band1.is_empty() {
                    let vl = band0.len();
                    let vc = vl + band1.len();
                    draft_vocab.clear();
                    draft_vocab.extend_from_slice(&band0);
                    draft_vocab.extend_from_slice(&band1);
                    draft_vocab.extend_from_slice(&band2);
                    (vl, vc)
                } else {
                    (0usize, 0usize)
                };
                let ids_gpu = rt.malloc_gpu(gpu_slot, n_sub * 4)?;
                let ids_bytes = unsafe { std::slice::from_raw_parts(draft_vocab.as_ptr() as *const u8, n_sub * 4) };
                rt.upload_bytes(gpu_slot, ids_gpu, ids_bytes, false)?;
                let dst_head = rt.malloc_gpu(gpu_slot, n_sub * row_bytes)?;
                if target_head_dtype == TensorDType::Q6KSoa {
                    rt.q6_k_soa_rows_to_q4_0_soa(gpu_slot, target_head_ptr, cfg.vocab_size, ids_gpu as *const u32, dst_head, n_sub, h)?;
                } else {
                    rt.q6_k_rows_to_q4_0_soa(gpu_slot, target_head_ptr, ids_gpu as *const u32, dst_head, n_sub, h)?;
                }
                rt.sync_gpu(gpu_slot)?;
                rt.free_gpu(gpu_slot, ids_gpu);
                (dst_head, std::ptr::null_mut(), n_sub, 0, v0_lat, 0, v0_cjk, 0, std::ptr::null_mut(), std::ptr::null_mut(), TensorDType::Q4_0Soa, n_sub, true)
            }
        } else if !draft_vocab.is_empty() && target_head_dtype != TensorDType::Q8_0Soa && target_head_dtype != TensorDType::Q6KSoa {
            let n_sub = draft_vocab.len();
            let row_bytes = target_head_dtype.row_bytes(h);
            let ids_gpu = rt.malloc_gpu(gpu_slot, n_sub * 4)?;
            let ids_bytes = unsafe { std::slice::from_raw_parts(draft_vocab.as_ptr() as *const u8, n_sub * 4) };
            rt.upload_bytes(gpu_slot, ids_gpu, ids_bytes, false)?;
            let dst_head = rt.malloc_gpu(gpu_slot, n_sub * row_bytes)?;
            rt.gather_raw_rows(gpu_slot, target_head_ptr, ids_gpu as *const u32, dst_head, n_sub, row_bytes)?;
            rt.sync_gpu(gpu_slot)?;
            rt.free_gpu(gpu_slot, ids_gpu);
            (dst_head, std::ptr::null_mut(), n_sub, 0, 0, 0, 0, 0, std::ptr::null_mut(), std::ptr::null_mut(), target_head_dtype, n_sub, true)
        } else {
            draft_vocab.clear();
            (target_head_ptr as *mut c_void, std::ptr::null_mut(), cfg.vocab_size, 0, 0, 0, 0, 0, std::ptr::null_mut(), std::ptr::null_mut(), target_head_dtype, cfg.vocab_size, false)
        };

        // Per-Slot Q8_0 KV Caches + static GPU pointer tables + step metadata for 1-launch CUDA-Graphed MTP!
        let kv_row_bytes = cfg.head_count_kv * (cfg.key_length / 32) * 34;
        let kv_bytes = max_ctx * kv_row_bytes;
        let mut d_k_caches = Vec::with_capacity(max_slots);
        let mut d_v_caches = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            let kc = rt.malloc_gpu(gpu_slot, kv_bytes)?;
            let vc = rt.malloc_gpu(gpu_slot, kv_bytes)?;
            rt.memset_zero(gpu_slot, kc, kv_bytes)?;
            rt.memset_zero(gpu_slot, vc, kv_bytes)?;
            d_k_caches.push(kc);
            d_v_caches.push(vc);
        }
        let tbl_b = max_slots * std::mem::size_of::<*mut c_void>();
        let d_k_table = rt.malloc_gpu(gpu_slot, tbl_b)? as *mut *mut c_void;
        let d_v_table = rt.malloc_gpu(gpu_slot, tbl_b)? as *mut *mut c_void;
        rt.upload_bytes(gpu_slot, d_k_table as *mut c_void, unsafe {
            std::slice::from_raw_parts(d_k_caches.as_ptr() as *const u8, tbl_b)
        }, false)?;
        rt.upload_bytes(gpu_slot, d_v_table as *mut c_void, unsafe {
            std::slice::from_raw_parts(d_v_caches.as_ptr() as *const u8, tbl_b)
        }, false)?;
        let d_step_meta = rt.malloc_gpu(gpu_slot, std::mem::size_of::<QdBatchStepMeta>())? as *mut QdBatchStepMeta;
        rt.memset_zero(gpu_slot, d_step_meta as *mut c_void, std::mem::size_of::<QdBatchStepMeta>())?;
        let d_tree_meta = rt.malloc_gpu(gpu_slot, std::mem::size_of::<QdTreeMeta>())? as *mut QdTreeMeta;
        rt.memset_zero(gpu_slot, d_tree_meta as *mut c_void, std::mem::size_of::<QdTreeMeta>())?;

        let alloc_f32 = |n: usize| -> Result<*mut f32> {
            let p = rt.malloc_gpu(gpu_slot, n * 4)?;
            rt.memset_zero(gpu_slot, p, n * 4)?;
            Ok(p as *mut f32)
        };

        let d_topk_ids = rt.malloc_gpu(gpu_slot, max_m * cfg.expert_used_count * 4)? as *mut i32;
        let seed_m = 64usize; // v11.1: 8x larger KV-seed batch (hits Volta HMMA cuBLAS -> ~7x faster MTP prefill seed!)
        let d_pos = rt.malloc_gpu(gpu_slot, seed_m * 4)? as *mut i32;
        let max_logits_rows = if max_slots > 1 { 4 } else { 2 };

        // Build O(1) per-token script band LUT (0=Latin/Code/JSON, 1=CJK, 2=Other) for TP=1 3-band strided draft head!
        let mut tok_band_lut = vec![0u8; cfg.vocab_size];
        if let Some(tok) = tokenizer {
            let n_lut = tok.id_to_token.len().min(cfg.vocab_size);
            for id in 0..n_lut {
                tok_band_lut[id] = Self::classify_token_bytes(&tok.decode_token_bytes(id as u32));
            }
        }

        println!(
            "  [MTP] Loaded Native Zero-Sync Qwen4Exp MTP on GPU {} (512 Q2_0 experts 100% VRAM + {} CJK {} {} draft head [Band0={} Band1={}], {} KV slots x {})",
            gpu_slot, vocab_subset_len, draft_head_dtype.name(),
            if !draft_head_ptr_g1.is_null() { "TP=2" } else { "TP=1" },
            draft_head_v0_latin, draft_head_v0_cjk,
            max_slots, max_ctx
        );

        Ok(Self {
            gpu_slot,
            max_ctx,
            max_slots,
            vocab_subset_len,
            draft_vocab,
            pre_fc_norm_emb,
            pre_fc_norm_hid,
            hc_attn_norm,
            hc_mlp_norm,
            hc_out_norm,
            q_norm,
            k_norm,
            fc_embedding,
            fc_hidden,
            hc_attn_down,
            hc_attn_up,
            hc_attn_inject,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            hc_mlp_down,
            hc_mlp_up,
            hc_mlp_inject,
            hc_out_down,
            hc_out_up,
            router_gate,
            shexp_gate_inp,
            shexp_gate,
            shexp_up,
            shexp_down,
            exp_gate_up,
            exp_down,
            d_exp_gate_ptrs,
            d_exp_up_ptrs,
            d_exp_down_ptrs,
            draft_head_ptr,
            draft_head_ptr_g1,
            draft_head_v0,
            draft_head_v1,
            draft_head_v0_latin,
            draft_head_v1_latin,
            draft_head_v0_cjk,
            draft_head_v1_cjk,
            vocab_band: 2,
            latin_fast_enabled,
            tok_band_lut,
            d_hidden_g1,
            d_logits_g1,
            draft_head_dtype,
            owns_draft_head,
            d_k_caches,
            d_v_caches,
            d_k_table,
            d_v_table,
            d_step_meta,
            d_tree_meta,
            d_r_tree: alloc_f32((max_m.max(12) + 1) * hc_dim)?,
            m1_graphs: HashMap::new(),
            batch_graphs: HashMap::new(),
            tree_graphs: HashMap::new(),
            kv_sync_graphs: HashMap::new(),
            d_emb: alloc_f32(seed_m * h)?,
            d_en: alloc_f32(seed_m * h)?,
            d_e2: alloc_f32(seed_m * h)?,
            d_hn: alloc_f32(seed_m * hc_dim)?,
            d_h2: alloc_f32(seed_m * hc_dim)?,
            d_r: alloc_f32(seed_m * hc_dim)?,
            d_xn: alloc_f32(seed_m * hc_dim)?,
            d_gr_lo: alloc_f32(seed_m * cfg.hc_low_rank)?,
            d_gr_up: alloc_f32(seed_m * hc_dim)?,
            d_gr_inj: alloc_f32(seed_m * 4)?,
            d_hidden: alloc_f32(seed_m * h)?,
            d_q_full: alloc_f32(max_m * 12288)?,
            d_q_cur: alloc_f32(max_m * 6144)?,
            d_q_gate: alloc_f32(max_m * 6144)?,
            d_k: alloc_f32(seed_m * 512)?,
            d_v: alloc_f32(seed_m * 512)?,
            d_attn_out: alloc_f32(max_m * 6144)?,
            d_sub_out: alloc_f32(max_m * h)?,
            d_router: alloc_f32(max_m * cfg.expert_count)?,
            d_topk_ids,
            d_topk_w: alloc_f32(max_m * cfg.expert_used_count)?,
            d_act: alloc_f32(max_m * cfg.expert_used_count * cfg.expert_ffn_len)?,
            d_accum: alloc_f32(max_m * h)?,
            d_pos,
            d_logits: alloc_f32(max_logits_rows * vocab_subset_len)?,
            kv_len: 0,
        })
    }

    pub fn reset(&mut self) {
        self.kv_len = 0;
    }

    pub fn owns_draft_head(&self) -> bool {
        self.owns_draft_head
    }

    /// v10.0 Pass #10: Single-Pass Batched MTP KV Catch-Up across multiple active users (`total_t <= 8`).
    /// Runs `fc_embedding`, `fc_hidden`, `hc_attn`, `k_proj`, `v_proj`, and `qk_norm_rope` ONCE for all users!
    /// Each entry in `segments` is `(slot_id, d_r_src_ptr, start_pos, count)`.
    #[allow(clippy::too_many_arguments)]
    pub fn append_kv_batch_slots(
        &mut self,
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        segments: &[(usize, *const f32, usize, usize)],
        emb_host: &[f32],
    ) -> Result<()> {
        let total_t: usize = segments.iter().map(|s| s.3).sum();
        if total_t == 0 || total_t > 8 {
            return Ok(());
        }
        let g = self.gpu_slot;
        let h = cfg.embedding_length;
        let hc = cfg.hc_count;
        let hc_dim = hc * h;
        let eps = cfg.rms_norm_eps;

        let mut pos_v: Vec<i32> = Vec::with_capacity(total_t);
        let mut row_off = 0usize;
        for &(sid, r_ptr, start_pos, cnt) in segments {
            if cnt == 0 || sid >= self.max_slots || start_pos + cnt > self.max_ctx {
                return Ok(());
            }
            let dst_r = unsafe { self.d_r.add(row_off * hc_dim) };
            rt.memcpy_d2d(g, dst_r as *mut c_void, r_ptr as *const c_void, cnt * hc_dim * 4)?;
            for i in 0..cnt {
                pos_v.push((start_pos + i) as i32);
            }
            row_off += cnt;
        }

        let emb_bytes = unsafe { std::slice::from_raw_parts(emb_host.as_ptr() as *const u8, total_t * h * 4) };
        rt.upload_bytes(g, self.d_emb as *mut c_void, emb_bytes, false)?;
        let pos_bytes = unsafe { std::slice::from_raw_parts(pos_v.as_ptr() as *const u8, total_t * 4) };
        rt.upload_bytes(g, self.d_pos as *mut c_void, pos_bytes, false)?;

        rt.per_stream_rmsnorm(g, self.d_emb, self.pre_fc_norm_emb.ptr as *const f32, self.d_en, total_t, 1, h, eps)?;
        rt.linear_forward(g, self.fc_embedding.ptr, self.fc_embedding.dtype, self.d_en, self.d_e2, total_t, h, h, false)?;
        rt.per_stream_rmsnorm(g, self.d_r, self.pre_fc_norm_hid.ptr as *const f32, self.d_hn, total_t, 1, hc_dim, eps)?;
        rt.linear_forward(g, self.fc_hidden.ptr, self.fc_hidden.dtype, self.d_hn, self.d_h2, total_t * hc, h, h, false)?;
        rt.mtp_add_streams_broadcast(g, self.d_h2, self.d_e2, self.d_r, total_t, hc, h)?;

        self.run_gr_read(rt, cfg, None, &self.hc_attn_norm, &self.hc_attn_down, &self.hc_attn_up, None, total_t)?;

        rt.linear_forward(g, self.k_proj.ptr, self.k_proj.dtype, self.d_hidden, self.d_k, total_t, 512, h, false)?;
        rt.linear_forward_ex(g, self.v_proj.ptr, self.v_proj.dtype, self.d_hidden, self.d_v, total_t, 512, h, 1.0, false, true)?;
        rt.qk_norm_rope(
            g, self.d_q_cur, self.d_k,
            self.q_norm.ptr as *const f32, self.k_norm.ptr as *const f32,
            self.d_pos, total_t, 0, cfg.head_count_kv, cfg.key_length, cfg.rope_dim, cfg.rope_freq_base, eps,
        )?;

        let kv_dim = cfg.head_count_kv * cfg.key_length;
        let mut off = 0usize;
        for &(sid, _, _, cnt) in segments {
            let k_ptr = unsafe { self.d_k.add(off * kv_dim) };
            let v_ptr = unsafe { self.d_v.add(off * kv_dim) };
            let p_ptr = unsafe { self.d_pos.add(off) };
            rt.q8_kv_append(g, k_ptr, v_ptr, self.d_k_caches[sid], self.d_v_caches[sid], p_ptr, cnt, cfg.head_count_kv, cfg.key_length)?;
            off += cnt;
        }
        Ok(())
    }

    /// Run `T` tokens (`1 <= T <= 8`) through the MTP layer, updating MTP KV cache at `start_pos..start_pos+T`.
    /// When `compute_last_logit` is true, runs final mixer + draft LM Head on row `T-1` -> returns `(tok_id, max_prob)`!
    /// Also leaves final residual `R_out` in `self.d_r` so autoregressive draft step `j+1` reads directly from `self.d_r`!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_rows(
        &mut self,
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        d_r_in: *const f32, // [T, 4*H] on `self.gpu_slot`
        emb_host: &[f32],   // [T * H]
        t: usize,
        start_pos: usize,
        compute_last_logit: bool,
    ) -> Result<Option<(u32, f32)>> {
        self.forward_rows_slot(rt, cfg, 0, d_r_in, emb_host, t, start_pos, compute_last_logit)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_rows_slot(
        &mut self,
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        slot_id: usize,
        d_r_in: *const f32,
        emb_host: &[f32],
        t: usize,
        start_pos: usize,
        compute_last_logit: bool,
    ) -> Result<Option<(u32, f32)>> {
        let max_t = if compute_last_logit { 8 } else { 64 };
        if t == 0 || t > max_t || slot_id >= self.max_slots || start_pos + t > self.max_ctx {
            return Ok(None);
        }
        let g = self.gpu_slot;
        let h = cfg.embedding_length;
        let hc = cfg.hc_count;
        let hc_dim = hc * h;
        let lr = cfg.hc_low_rank;
        let eps = cfg.rms_norm_eps;
        let k_cache = self.d_k_caches[slot_id];
        let v_cache = self.d_v_caches[slot_id];

        // v10.0 1-Launch CUDA-Graphed M=1 Solo Draft Step (collapses ~22 CPU kernel launches/draft -> 1 Graph Launch!)
        let use_mtp_graph = std::env::var("QD_MTP_GRAPH").map(|v| v != "0").unwrap_or(true);
        if t == 1 && slot_id == 0 && compute_last_logit && use_mtp_graph {
            if d_r_in != self.d_r as *const f32 {
                rt.memcpy_d2d(g, self.d_r as *mut c_void, d_r_in as *const c_void, hc_dim * 4)?;
            }
            let emb_bytes = unsafe { std::slice::from_raw_parts(emb_host.as_ptr() as *const u8, h * 4) };
            rt.upload_bytes(g, self.d_emb as *mut c_void, emb_bytes, false)?;
            let pos_i32 = start_pos as i32;
            rt.upload_bytes(g, self.d_pos as *mut c_void, unsafe {
                std::slice::from_raw_parts((&pos_i32 as *const i32) as *const u8, 4)
            }, false)?;

            let causal_len = start_pos + 1;
            let (regime, split_k): (u8, usize) = if causal_len < 48 {
                (0, 0)
            } else if causal_len < 256 {
                (1, 8)
            } else if causal_len < 16384 {
                (2, 16)
            } else {
                (3, 80)
            };

            let tp2_head = !self.draft_head_ptr_g1.is_null();
            let exec = if let Some(&cached) = self.m1_graphs.get(&regime) {
                cached
            } else {
                rt.graph_begin_capture(g)?;
                rt.per_stream_rmsnorm(g, self.d_emb, self.pre_fc_norm_emb.ptr as *const f32, self.d_en, 1, 1, h, eps)?;
                rt.linear_forward(g, self.fc_embedding.ptr, self.fc_embedding.dtype, self.d_en, self.d_e2, 1, h, h, false)?;
                rt.per_stream_rmsnorm(g, self.d_r, self.pre_fc_norm_hid.ptr as *const f32, self.d_hn, 1, 1, hc_dim, eps)?;
                rt.linear_forward(g, self.fc_hidden.ptr, self.fc_hidden.dtype, self.d_hn, self.d_h2, hc, h, h, false)?;
                rt.mtp_add_streams_broadcast(g, self.d_h2, self.d_e2, self.d_r, 1, hc, h)?;
                self.run_gr_read(rt, cfg, None, &self.hc_attn_norm, &self.hc_attn_down, &self.hc_attn_up, Some(&self.hc_attn_inject), 1)?;
                rt.linear_forward(g, self.k_proj.ptr, self.k_proj.dtype, self.d_hidden, self.d_k, 1, 512, h, false)?;
                rt.linear_forward_ex(g, self.v_proj.ptr, self.v_proj.dtype, self.d_hidden, self.d_v, 1, 512, h, 1.0, false, true)?;
                rt.linear_forward_ex(g, self.q_proj.ptr, self.q_proj.dtype, self.d_hidden, self.d_q_full, 1, 12288, h, 1.0, false, true)?;
                rt.qsa_split_q_gate(g, self.d_q_full, self.d_q_cur, self.d_q_gate, 1, cfg.head_count, cfg.key_length)?;
                rt.qk_norm_rope(
                    g, self.d_q_cur, self.d_k,
                    self.q_norm.ptr as *const f32, self.k_norm.ptr as *const f32,
                    self.d_pos, 1, cfg.head_count, cfg.head_count_kv, cfg.key_length, cfg.rope_dim, cfg.rope_freq_base, eps,
                )?;
                rt.q8_kv_append(g, self.d_k, self.d_v, k_cache, v_cache, self.d_pos, 1, cfg.head_count_kv, cfg.key_length)?;
                rt.qsa_decode_m1_dpos(g, self.d_q_cur, k_cache, v_cache, self.d_pos, self.d_attn_out, cfg.head_count, cfg.head_count_kv, cfg.key_length, split_k)?;
                rt.qsa_apply_sigmoid_gate(g, self.d_attn_out, self.d_q_gate, 6144)?;
                rt.linear_forward(g, self.o_proj.ptr, self.o_proj.dtype, self.d_attn_out, self.d_sub_out, 1, h, 6144, false)?;
                self.run_gr_read(rt, cfg, Some(self.d_sub_out), &self.hc_mlp_norm, &self.hc_mlp_down, &self.hc_mlp_up, Some(&self.hc_mlp_inject), 1)?;
                rt.linear_forward(g, self.router_gate.ptr, self.router_gate.dtype, self.d_hidden, self.d_router, 1, cfg.expert_count, h, false)?;
                rt.moe_router_topk(g, self.d_router, self.d_topk_ids, self.d_topk_w, 1, cfg.expert_count, cfg.expert_used_count)?;
                rt.shexp_m1_gate_up_silu_q8_soa(g, self.shexp_gate.ptr, self.shexp_up.ptr, self.d_hidden, self.d_act, h, cfg.shared_ffn_len)?;
                rt.linear_forward(g, self.shexp_down.ptr, self.shexp_down.dtype, self.d_act, self.d_accum, 1, h, cfg.shared_ffn_len, false)?;
                rt.shared_expert_gate_scale(g, self.d_hidden, self.shexp_gate_inp.ptr as *const f32, self.d_accum, 1, h)?;
                rt.moe_hot_grouped_from_topk(
                    g, self.d_topk_ids, self.d_topk_w,
                    self.d_exp_gate_ptrs as *const *const c_void,
                    self.d_exp_up_ptrs as *const *const c_void,
                    self.d_exp_down_ptrs as *const *const c_void,
                    std::ptr::null(), 0,
                    TensorDType::Q2_0, TensorDType::Q2_0,
                    self.d_hidden, self.d_act, self.d_accum,
                    1, cfg.expert_count, cfg.expert_used_count, h, cfg.expert_ffn_len,
                )?;
                rt.gr_inject_add(g, self.d_r, self.d_accum, self.d_gr_inj, 1, hc, h)?;
                let write_q8 = self.hc_out_down.dtype == TensorDType::Q8_0Soa;
                rt.gr_inject_norm_q8_m1(g, self.d_r, std::ptr::null(), std::ptr::null(), self.hc_out_norm.ptr as *const f32, self.d_xn, hc, h, eps, write_q8)?;
                rt.linear_forward_ex(g, self.hc_out_down.ptr, self.hc_out_down.dtype, self.d_xn, self.d_gr_lo, 1, lr, hc_dim, 1.0, false, write_q8)?;
                if self.hc_out_up.dtype == TensorDType::Q8_0Soa {
                    rt.gr_up_gated_mean_m1_q8_soa(g, self.hc_out_up.ptr, self.d_gr_lo, self.d_xn, self.d_hidden, hc, h, lr)?;
                } else {
                    rt.silu_scale_inplace(g, self.d_gr_lo, 1.0 / (hc as f32), lr)?;
                    rt.linear_forward(g, self.hc_out_up.ptr, self.hc_out_up.dtype, self.d_gr_lo, self.d_gr_up, 1, hc_dim, lr, false)?;
                    rt.gr_gated_mean(g, self.d_xn, self.d_gr_up, self.d_hidden, 1, hc, h)?;
                }
                if !tp2_head {
                    rt.linear_forward(g, self.draft_head_ptr, self.draft_head_dtype, self.d_hidden, self.d_logits, 1, self.vocab_subset_len, h, false)?;
                    rt.argmax_prob_batch_launch(g, self.d_logits, 1, self.vocab_subset_len)?;
                }
                let ge = rt.graph_end_capture(g)?;
                self.m1_graphs.insert(regime, ge);
                ge
            };
            rt.graph_launch(g, exec)?;
            let (local_idx, prob) = if tp2_head {
                let res = self.eval_tp2_draft_head(rt, 1, h)?;
                (res[0].0, res[0].1)
            } else {
                let mut idx_arr = [0u32; 1];
                let mut prob_arr = [0.0f32; 1];
                rt.argmax_prob_batch_readback(g, 1, &mut idx_arr, &mut prob_arr)?;
                (idx_arr[0], prob_arr[0])
            };
            self.kv_len = start_pos + 1;
            let real_tok = if !self.draft_vocab.is_empty() {
                self.draft_vocab[local_idx as usize]
            } else {
                local_idx
            };
            return Ok(Some((real_tok, prob)));
        }

        // v10.0 Pass #22: 1-Launch CUDA-Graphed MTP KV Catch-Up (compute_last_logit=false, t=1..11, slot 0!)
        if !compute_last_logit && slot_id == 0 && t <= 11 && use_mtp_graph {
            if d_r_in != self.d_r as *const f32 {
                rt.memcpy_d2d(g, self.d_r as *mut c_void, d_r_in as *const c_void, t * hc_dim * 4)?;
            }
            let emb_bytes = unsafe { std::slice::from_raw_parts(emb_host.as_ptr() as *const u8, t * h * 4) };
            rt.upload_bytes(g, self.d_emb as *mut c_void, emb_bytes, false)?;
            let mut pos_v = [0i32; 12];
            for i in 0..t { pos_v[i] = (start_pos + i) as i32; }
            rt.upload_bytes(g, self.d_pos as *mut c_void, unsafe {
                std::slice::from_raw_parts(pos_v.as_ptr() as *const u8, t * 4)
            }, false)?;
            let exec = if let Some(&cached) = self.kv_sync_graphs.get(&t) {
                cached
            } else {
                rt.graph_begin_capture(g)?;
                rt.per_stream_rmsnorm(g, self.d_emb, self.pre_fc_norm_emb.ptr as *const f32, self.d_en, t, 1, h, eps)?;
                rt.linear_forward(g, self.fc_embedding.ptr, self.fc_embedding.dtype, self.d_en, self.d_e2, t, h, h, false)?;
                rt.per_stream_rmsnorm(g, self.d_r, self.pre_fc_norm_hid.ptr as *const f32, self.d_hn, t, 1, hc_dim, eps)?;
                rt.linear_forward(g, self.fc_hidden.ptr, self.fc_hidden.dtype, self.d_hn, self.d_h2, t * hc, h, h, false)?;
                rt.mtp_add_streams_broadcast(g, self.d_h2, self.d_e2, self.d_r, t, hc, h)?;
                self.run_gr_read(rt, cfg, None, &self.hc_attn_norm, &self.hc_attn_down, &self.hc_attn_up, None, t)?;
                rt.linear_forward(g, self.k_proj.ptr, self.k_proj.dtype, self.d_hidden, self.d_k, t, 512, h, false)?;
                rt.linear_forward_ex(g, self.v_proj.ptr, self.v_proj.dtype, self.d_hidden, self.d_v, t, 512, h, 1.0, false, true)?;
                rt.qk_norm_rope(
                    g, self.d_q_cur, self.d_k,
                    self.q_norm.ptr as *const f32, self.k_norm.ptr as *const f32,
                    self.d_pos, t, 0, cfg.head_count_kv, cfg.key_length, cfg.rope_dim, cfg.rope_freq_base, eps,
                )?;
                rt.q8_kv_append(g, self.d_k, self.d_v, k_cache, v_cache, self.d_pos, t, cfg.head_count_kv, cfg.key_length)?;
                let ge = rt.graph_end_capture(g)?;
                self.kv_sync_graphs.insert(t, ge);
                ge
            };
            rt.graph_launch(g, exec)?;
            self.kv_len = start_pos + t;
            return Ok(None);
        }

        // 1. Upload embeddings & positions
        let emb_bytes = unsafe { std::slice::from_raw_parts(emb_host.as_ptr() as *const u8, t * h * 4) };
        rt.upload_bytes(g, self.d_emb as *mut c_void, emb_bytes, false)?;
        let pos_v: Vec<i32> = (0..t).map(|i| (start_pos + i) as i32).collect();
        let pos_bytes = unsafe { std::slice::from_raw_parts(pos_v.as_ptr() as *const u8, t * 4) };
        rt.upload_bytes(g, self.d_pos as *mut c_void, pos_bytes, false)?;

        // 2. Input branches:
        rt.per_stream_rmsnorm(g, self.d_emb, self.pre_fc_norm_emb.ptr as *const f32, self.d_en, t, 1, h, eps)?;
        rt.linear_forward(g, self.fc_embedding.ptr, self.fc_embedding.dtype, self.d_en, self.d_e2, t, h, h, false)?;
        rt.per_stream_rmsnorm(g, d_r_in, self.pre_fc_norm_hid.ptr as *const f32, self.d_hn, t, 1, hc_dim, eps)?;
        rt.linear_forward(g, self.fc_hidden.ptr, self.fc_hidden.dtype, self.d_hn, self.d_h2, t * hc, h, h, false)?;
        rt.mtp_add_streams_broadcast(g, self.d_h2, self.d_e2, self.d_r, t, hc, h)?;

        // 3. Attention Hyper-Connection gr_read (skip unused hc_attn_inject when KV-seeding!)
        self.run_gr_read(
            rt, cfg, None,
            &self.hc_attn_norm, &self.hc_attn_down, &self.hc_attn_up,
            if compute_last_logit { Some(&self.hc_attn_inject) } else { None },
            t,
        )?;

        // 4. QSA Attention (K, V into slot's Q8_0 KV cache)
        rt.linear_forward(g, self.k_proj.ptr, self.k_proj.dtype, self.d_hidden, self.d_k, t, 512, h, false)?;
        rt.linear_forward_ex(g, self.v_proj.ptr, self.v_proj.dtype, self.d_hidden, self.d_v, t, 512, h, 1.0, false, true)?;
        if compute_last_logit {
            rt.linear_forward_ex(g, self.q_proj.ptr, self.q_proj.dtype, self.d_hidden, self.d_q_full, t, 12288, h, 1.0, false, true)?;
            rt.qsa_split_q_gate(g, self.d_q_full, self.d_q_cur, self.d_q_gate, t, cfg.head_count, cfg.key_length)?;
        }
        let qk_n_heads = if compute_last_logit { cfg.head_count } else { 0 };
        rt.qk_norm_rope(
            g, self.d_q_cur, self.d_k,
            self.q_norm.ptr as *const f32, self.k_norm.ptr as *const f32,
            self.d_pos, t, qk_n_heads, cfg.head_count_kv, cfg.key_length, cfg.rope_dim, cfg.rope_freq_base, eps,
        )?;
        rt.q8_kv_append(g, self.d_k, self.d_v, k_cache, v_cache, self.d_pos, t, cfg.head_count_kv, cfg.key_length)?;
        if !compute_last_logit {
            if slot_id == 0 { self.kv_len = start_pos + t; }
            return Ok(None);
        }
        rt.qsa_causal_attn(g, self.d_q_cur, k_cache, v_cache, self.d_attn_out, t, start_pos, cfg.head_count, cfg.head_count_kv, cfg.key_length)?;
        rt.qsa_apply_sigmoid_gate(g, self.d_attn_out, self.d_q_gate, t * 6144)?;
        rt.linear_forward(g, self.o_proj.ptr, self.o_proj.dtype, self.d_attn_out, self.d_sub_out, t, h, 6144, false)?;

        // 5. MLP Hyper-Connection gr_read (fused with Attn gr_inject_add!)
        self.run_gr_read(rt, cfg, Some(self.d_sub_out), &self.hc_mlp_norm, &self.hc_mlp_down, &self.hc_mlp_up, Some(&self.hc_mlp_inject), t)?;

        // 6. MoE (Shared Expert + 512 Q2_0 Routed Experts via ZERO-SYNC GPU-built grouped MoE!)
        rt.linear_forward(g, self.router_gate.ptr, self.router_gate.dtype, self.d_hidden, self.d_router, t, cfg.expert_count, h, false)?;
        rt.moe_router_topk(g, self.d_router, self.d_topk_ids, self.d_topk_w, t, cfg.expert_count, cfg.expert_used_count)?;

        if t == 1 {
            rt.shexp_m1_gate_up_silu_q8_soa(g, self.shexp_gate.ptr, self.shexp_up.ptr, self.d_hidden, self.d_act, h, cfg.shared_ffn_len)?;
            rt.linear_forward(g, self.shexp_down.ptr, self.shexp_down.dtype, self.d_act, self.d_accum, 1, h, cfg.shared_ffn_len, false)?;
        } else {
            rt.linear_forward(g, self.shexp_gate.ptr, self.shexp_gate.dtype, self.d_hidden, self.d_q_cur, t, cfg.shared_ffn_len, h, false)?;
            rt.linear_forward_ex(g, self.shexp_up.ptr, self.shexp_up.dtype, self.d_hidden, self.d_q_gate, t, cfg.shared_ffn_len, h, 1.0, false, true)?;
            rt.silu_mul(g, self.d_q_cur, self.d_q_gate, self.d_q_cur, t * cfg.shared_ffn_len)?;
            rt.linear_forward(g, self.shexp_down.ptr, self.shexp_down.dtype, self.d_q_cur, self.d_accum, t, h, cfg.shared_ffn_len, false)?;
        }
        rt.shared_expert_gate_scale(g, self.d_hidden, self.shexp_gate_inp.ptr as *const f32, self.d_accum, t, h)?;

        // v10.0 ZERO-SYNC GPU-Built Grouped Q2_0 MoE (eliminates 2 blocking D2H syncs/draft!)
        rt.moe_hot_grouped_from_topk(
            g, self.d_topk_ids, self.d_topk_w,
            self.d_exp_gate_ptrs as *const *const c_void,
            self.d_exp_up_ptrs as *const *const c_void,
            self.d_exp_down_ptrs as *const *const c_void,
            std::ptr::null(), 0,
            TensorDType::Q2_0, TensorDType::Q2_0,
            self.d_hidden, self.d_act, self.d_accum,
            t, cfg.expert_count, cfg.expert_used_count, h, cfg.expert_ffn_len,
        )?;

        // 7. MLP gr_inject_add -> updates self.d_r in-place!
        rt.gr_inject_add(g, self.d_r, self.d_accum, self.d_gr_inj, t, hc, h)?;
        if slot_id == 0 { self.kv_len = start_pos + t; }

        // 8. Final Hyper-Connection Mixer on row (t - 1) + Pruned CJK Q4_0_SOA Draft LM Head!
        let r_last = unsafe { self.d_r.add((t - 1) * hc_dim) };
        let write_q8 = self.hc_out_down.dtype == TensorDType::Q8_0Soa;
        rt.gr_inject_norm_q8_m1(g, r_last, std::ptr::null(), std::ptr::null(), self.hc_out_norm.ptr as *const f32, self.d_xn, hc, h, eps, write_q8)?;
        rt.linear_forward_ex(g, self.hc_out_down.ptr, self.hc_out_down.dtype, self.d_xn, self.d_gr_lo, 1, lr, hc_dim, 1.0, false, write_q8)?;
        if self.hc_out_up.dtype == TensorDType::Q8_0Soa {
            rt.gr_up_gated_mean_m1_q8_soa(g, self.hc_out_up.ptr, self.d_gr_lo, self.d_xn, self.d_hidden, hc, h, lr)?;
        } else {
            rt.silu_scale_inplace(g, self.d_gr_lo, 1.0 / (hc as f32), lr)?;
            rt.linear_forward(g, self.hc_out_up.ptr, self.hc_out_up.dtype, self.d_gr_lo, self.d_gr_up, 1, hc_dim, lr, false)?;
            rt.gr_gated_mean(g, self.d_xn, self.d_gr_up, self.d_hidden, 1, hc, h)?;
        }

        let (local_idx, prob) = if !self.draft_head_ptr_g1.is_null() {
            let res = self.eval_tp2_draft_head(rt, 1, h)?;
            (res[0].0, res[0].1)
        } else {
            rt.linear_forward(g, self.draft_head_ptr, self.draft_head_dtype, self.d_hidden, self.d_logits, 1, self.vocab_subset_len, h, false)?;
            rt.argmax_prob_f32(g, self.d_logits, self.vocab_subset_len)?
        };
        let real_tok = if !self.draft_vocab.is_empty() {
            self.draft_vocab[local_idx as usize]
        } else {
            local_idx
        };
        Ok(Some((real_tok, prob)))
    }

    /// v10.0: Single-Pass Batched MTP Forward across `B <= 4` Independent User Slots!
    /// Reads all 512 Q2_0 experts + 106K Q4_0_SOA draft head ONCE for all `B` users -> ~0.55 ms/step for 4 users!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_slots(
        &mut self,
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        slot_ids: &[usize],
        d_r_in: *const f32,  // [B, 4*H]
        emb_host: &[f32],    // [B * H]
        positions: &[usize], // [B]
        band: u8,            // 0=Latin(~40K), 1=Latin+CJK(~94K), 2=Full(106K)
    ) -> Result<Vec<(u32, f32)>> {
        let b = slot_ids.len();
        if b == 0 || b > 4 {
            return Ok(Vec::new());
        }
        let g = self.gpu_slot;
        let h = cfg.embedding_length;
        let hc = cfg.hc_count;
        let hc_dim = hc * h;
        let lr = cfg.hc_low_rank;
        let eps = cfg.rms_norm_eps;

        if d_r_in != self.d_r as *const f32 {
            rt.memcpy_d2d(g, self.d_r as *mut c_void, d_r_in as *const c_void, b * hc_dim * 4)?;
        }
        let emb_bytes = unsafe { std::slice::from_raw_parts(emb_host.as_ptr() as *const u8, b * h * 4) };
        rt.upload_bytes(g, self.d_emb as *mut c_void, emb_bytes, false)?;

        let mut meta = QdBatchStepMeta { slot_ids: [0; 8], start_pos: [0; 8], pos_flat: [0; 24] };
        let mut max_len = 0usize;
        for (bi, &sid) in slot_ids.iter().enumerate() {
            let p = positions[bi].min(self.max_ctx - 1) as i32;
            meta.slot_ids[bi] = sid as i32;
            meta.start_pos[bi] = p;
            meta.pos_flat[bi] = p;
            max_len = max_len.max((p + 1) as usize);
        }
        rt.upload_bytes(g, self.d_step_meta as *mut c_void, unsafe {
            std::slice::from_raw_parts((&meta as *const QdBatchStepMeta) as *const u8, std::mem::size_of::<QdBatchStepMeta>())
        }, false)?;

        // 2-regime CUDA Graph keying: eliminates mid-request recapture spikes across 1..8192 tokens!
        let (regime, split_k): (u8, usize) = if max_len < 8192 {
            (0, 8)
        } else {
            (1, 32)
        };
        let d_pos_ptr = unsafe { std::ptr::addr_of!((*self.d_step_meta).pos_flat[0]) };

        let use_strided = self.latin_fast_enabled
            && self.draft_head_dtype == TensorDType::Q4_0Soa
            && self.draft_head_v0_latin > 0
            && self.draft_head_v0_cjk > self.draft_head_v0_latin;
        let (eff_band, active_rows): (u8, usize) = if use_strided {
            match band {
                0 => (0, self.draft_head_v0_latin),
                1 => (1, self.draft_head_v0_cjk),
                _ => (2, self.vocab_subset_len),
            }
        } else {
            (2, self.vocab_subset_len)
        };

        let use_mtp_graph = std::env::var("QD_MTP_GRAPH").map(|v| v != "0").unwrap_or(true);
        let key = (b, regime, eff_band);
        if use_mtp_graph {
            let exec = if let Some(&cached) = self.batch_graphs.get(&key) {
                cached
            } else {
                rt.graph_begin_capture(g)?;
                rt.per_stream_rmsnorm(g, self.d_emb, self.pre_fc_norm_emb.ptr as *const f32, self.d_en, b, 1, h, eps)?;
                rt.linear_forward(g, self.fc_embedding.ptr, self.fc_embedding.dtype, self.d_en, self.d_e2, b, h, h, false)?;
                rt.per_stream_rmsnorm(g, self.d_r, self.pre_fc_norm_hid.ptr as *const f32, self.d_hn, b, 1, hc_dim, eps)?;
                rt.linear_forward(g, self.fc_hidden.ptr, self.fc_hidden.dtype, self.d_hn, self.d_h2, b * hc, h, h, false)?;
                rt.mtp_add_streams_broadcast(g, self.d_h2, self.d_e2, self.d_r, b, hc, h)?;

                self.run_gr_read(rt, cfg, None, &self.hc_attn_norm, &self.hc_attn_down, &self.hc_attn_up, Some(&self.hc_attn_inject), b)?;

                rt.linear_forward(g, self.k_proj.ptr, self.k_proj.dtype, self.d_hidden, self.d_k, b, 512, h, false)?;
                rt.linear_forward_ex(g, self.v_proj.ptr, self.v_proj.dtype, self.d_hidden, self.d_v, b, 512, h, 1.0, false, true)?;
                rt.linear_forward_ex(g, self.q_proj.ptr, self.q_proj.dtype, self.d_hidden, self.d_q_full, b, 12288, h, 1.0, false, true)?;
                rt.qsa_split_norm_rope(
                    g, self.d_q_full, self.d_q_cur, self.d_q_gate, self.d_k,
                    self.q_norm.ptr as *const f32, self.k_norm.ptr as *const f32,
                    d_pos_ptr, b, cfg.head_count, cfg.head_count_kv, cfg.key_length, cfg.rope_dim, cfg.rope_freq_base, eps,
                )?;
                rt.q8_kv_append_batch_graph(g, self.d_k, self.d_v, self.d_k_table, self.d_v_table, self.d_step_meta, b, 1, cfg.head_count_kv, cfg.key_length)?;
                rt.qsa_batch_attn_graph(g, self.d_q_cur, self.d_k_table, self.d_v_table, self.d_step_meta, self.d_attn_out, b, 1, cfg.head_count, cfg.head_count_kv, cfg.key_length, split_k)?;
                rt.qsa_apply_sigmoid_gate(g, self.d_attn_out, self.d_q_gate, b * 6144)?;
                rt.linear_forward(g, self.o_proj.ptr, self.o_proj.dtype, self.d_attn_out, self.d_sub_out, b, h, 6144, false)?;

                self.run_gr_read(rt, cfg, Some(self.d_sub_out), &self.hc_mlp_norm, &self.hc_mlp_down, &self.hc_mlp_up, Some(&self.hc_mlp_inject), b)?;

                rt.linear_forward(g, self.router_gate.ptr, self.router_gate.dtype, self.d_hidden, self.d_router, b, cfg.expert_count, h, false)?;
                rt.moe_router_topk(g, self.d_router, self.d_topk_ids, self.d_topk_w, b, cfg.expert_count, cfg.expert_used_count)?;

                if b == 1 {
                    rt.shexp_m1_gate_up_silu_q8_soa(g, self.shexp_gate.ptr, self.shexp_up.ptr, self.d_hidden, self.d_act, h, cfg.shared_ffn_len)?;
                    rt.linear_forward(g, self.shexp_down.ptr, self.shexp_down.dtype, self.d_act, self.d_accum, 1, h, cfg.shared_ffn_len, false)?;
                } else {
                    rt.linear_forward(g, self.shexp_gate.ptr, self.shexp_gate.dtype, self.d_hidden, self.d_q_cur, b, cfg.shared_ffn_len, h, false)?;
                    rt.linear_forward_ex(g, self.shexp_up.ptr, self.shexp_up.dtype, self.d_hidden, self.d_q_gate, b, cfg.shared_ffn_len, h, 1.0, false, true)?;
                    rt.silu_mul(g, self.d_q_cur, self.d_q_gate, self.d_q_cur, b * cfg.shared_ffn_len)?;
                    rt.linear_forward(g, self.shexp_down.ptr, self.shexp_down.dtype, self.d_q_cur, self.d_accum, b, h, cfg.shared_ffn_len, false)?;
                }
                rt.shared_expert_gate_scale(g, self.d_hidden, self.shexp_gate_inp.ptr as *const f32, self.d_accum, b, h)?;

                rt.moe_hot_grouped_from_topk(
                    g, self.d_topk_ids, self.d_topk_w,
                    self.d_exp_gate_ptrs as *const *const c_void,
                    self.d_exp_up_ptrs as *const *const c_void,
                    self.d_exp_down_ptrs as *const *const c_void,
                    std::ptr::null(), 0,
                    TensorDType::Q2_0, TensorDType::Q2_0,
                    self.d_hidden, self.d_act, self.d_accum,
                    b, cfg.expert_count, cfg.expert_used_count, h, cfg.expert_ffn_len,
                )?;

                rt.gr_inject_add(g, self.d_r, self.d_accum, self.d_gr_inj, b, hc, h)?;

                let write_q8 = self.hc_out_down.dtype == TensorDType::Q8_0Soa;
                rt.gr_inject_norm_q8_mt(g, self.d_r, std::ptr::null(), std::ptr::null(), self.hc_out_norm.ptr as *const f32, self.d_xn, b, hc, h, eps, write_q8)?;
                rt.linear_forward_ex(g, self.hc_out_down.ptr, self.hc_out_down.dtype, self.d_xn, self.d_gr_lo, b, lr, hc_dim, 1.0, false, write_q8)?;
                if self.hc_out_up.dtype == TensorDType::Q8_0Soa {
                    rt.gr_up_gated_mean_mt_q8_soa(g, self.hc_out_up.ptr, self.d_gr_lo, self.d_xn, self.d_hidden, b, hc, h, lr)?;
                } else {
                    rt.silu_scale_inplace(g, self.d_gr_lo, 1.0 / (hc as f32), b * lr)?;
                    rt.linear_forward(g, self.hc_out_up.ptr, self.hc_out_up.dtype, self.d_gr_lo, self.d_gr_up, b, hc_dim, lr, false)?;
                    rt.gr_gated_mean(g, self.d_xn, self.d_gr_up, self.d_hidden, b, hc, h)?;
                }

                if active_rows < self.vocab_subset_len && self.draft_head_dtype == TensorDType::Q4_0Soa {
                    rt.linear_q4_0_soa_strided(g, self.draft_head_ptr, self.vocab_subset_len, active_rows, h, self.d_hidden, self.d_logits, b)?;
                } else {
                    rt.linear_forward(g, self.draft_head_ptr, self.draft_head_dtype, self.d_hidden, self.d_logits, b, self.vocab_subset_len, h, false)?;
                }
                rt.argmax_prob_batch_launch(g, self.d_logits, b, active_rows)?;
                let ge = rt.graph_end_capture(g)?;
                self.batch_graphs.insert(key, ge);
                ge
            };
            rt.graph_launch(g, exec)?;
            let mut idxs = vec![0u32; b];
            let mut probs = vec![0.0f32; b];
            rt.argmax_prob_batch_readback(g, b, &mut idxs, &mut probs)?;
            let mut out = Vec::with_capacity(b);
            for bi in 0..b {
                let real_tok = if !self.draft_vocab.is_empty() {
                    self.draft_vocab[idxs[bi] as usize]
                } else {
                    idxs[bi]
                };
                out.push((real_tok, probs[bi]));
            }
            return Ok(out);
        }

        rt.per_stream_rmsnorm(g, self.d_emb, self.pre_fc_norm_emb.ptr as *const f32, self.d_en, b, 1, h, eps)?;
        rt.linear_forward(g, self.fc_embedding.ptr, self.fc_embedding.dtype, self.d_en, self.d_e2, b, h, h, false)?;
        rt.per_stream_rmsnorm(g, self.d_r, self.pre_fc_norm_hid.ptr as *const f32, self.d_hn, b, 1, hc_dim, eps)?;
        rt.linear_forward(g, self.fc_hidden.ptr, self.fc_hidden.dtype, self.d_hn, self.d_h2, b * hc, h, h, false)?;
        rt.mtp_add_streams_broadcast(g, self.d_h2, self.d_e2, self.d_r, b, hc, h)?;

        self.run_gr_read(rt, cfg, None, &self.hc_attn_norm, &self.hc_attn_down, &self.hc_attn_up, Some(&self.hc_attn_inject), b)?;

        rt.linear_forward(g, self.k_proj.ptr, self.k_proj.dtype, self.d_hidden, self.d_k, b, 512, h, false)?;
        rt.linear_forward_ex(g, self.v_proj.ptr, self.v_proj.dtype, self.d_hidden, self.d_v, b, 512, h, 1.0, false, true)?;
        rt.linear_forward_ex(g, self.q_proj.ptr, self.q_proj.dtype, self.d_hidden, self.d_q_full, b, 12288, h, 1.0, false, true)?;
        rt.qsa_split_q_gate(g, self.d_q_full, self.d_q_cur, self.d_q_gate, b, cfg.head_count, cfg.key_length)?;
        rt.qk_norm_rope(
            g, self.d_q_cur, self.d_k,
            self.q_norm.ptr as *const f32, self.k_norm.ptr as *const f32,
            d_pos_ptr, b, cfg.head_count, cfg.head_count_kv, cfg.key_length, cfg.rope_dim, cfg.rope_freq_base, eps,
        )?;
        rt.q8_kv_append_batch_graph(g, self.d_k, self.d_v, self.d_k_table, self.d_v_table, self.d_step_meta, b, 1, cfg.head_count_kv, cfg.key_length)?;
        rt.qsa_batch_attn_graph(g, self.d_q_cur, self.d_k_table, self.d_v_table, self.d_step_meta, self.d_attn_out, b, 1, cfg.head_count, cfg.head_count_kv, cfg.key_length, split_k)?;
        rt.qsa_apply_sigmoid_gate(g, self.d_attn_out, self.d_q_gate, b * 6144)?;
        rt.linear_forward(g, self.o_proj.ptr, self.o_proj.dtype, self.d_attn_out, self.d_sub_out, b, h, 6144, false)?;

        self.run_gr_read(rt, cfg, Some(self.d_sub_out), &self.hc_mlp_norm, &self.hc_mlp_down, &self.hc_mlp_up, Some(&self.hc_mlp_inject), b)?;

        rt.linear_forward(g, self.router_gate.ptr, self.router_gate.dtype, self.d_hidden, self.d_router, b, cfg.expert_count, h, false)?;
        rt.moe_router_topk(g, self.d_router, self.d_topk_ids, self.d_topk_w, b, cfg.expert_count, cfg.expert_used_count)?;

        if b == 1 {
            rt.shexp_m1_gate_up_silu_q8_soa(g, self.shexp_gate.ptr, self.shexp_up.ptr, self.d_hidden, self.d_act, h, cfg.shared_ffn_len)?;
            rt.linear_forward(g, self.shexp_down.ptr, self.shexp_down.dtype, self.d_act, self.d_accum, 1, h, cfg.shared_ffn_len, false)?;
        } else {
            rt.linear_forward(g, self.shexp_gate.ptr, self.shexp_gate.dtype, self.d_hidden, self.d_q_cur, b, cfg.shared_ffn_len, h, false)?;
            rt.linear_forward_ex(g, self.shexp_up.ptr, self.shexp_up.dtype, self.d_hidden, self.d_q_gate, b, cfg.shared_ffn_len, h, 1.0, false, true)?;
            rt.silu_mul(g, self.d_q_cur, self.d_q_gate, self.d_q_cur, b * cfg.shared_ffn_len)?;
            rt.linear_forward(g, self.shexp_down.ptr, self.shexp_down.dtype, self.d_q_cur, self.d_accum, b, h, cfg.shared_ffn_len, false)?;
        }
        rt.shared_expert_gate_scale(g, self.d_hidden, self.shexp_gate_inp.ptr as *const f32, self.d_accum, b, h)?;

        rt.moe_hot_grouped_from_topk(
            g, self.d_topk_ids, self.d_topk_w,
            self.d_exp_gate_ptrs as *const *const c_void,
            self.d_exp_up_ptrs as *const *const c_void,
            self.d_exp_down_ptrs as *const *const c_void,
            std::ptr::null(), 0,
            TensorDType::Q2_0, TensorDType::Q2_0,
            self.d_hidden, self.d_act, self.d_accum,
            b, cfg.expert_count, cfg.expert_used_count, h, cfg.expert_ffn_len,
        )?;

        rt.gr_inject_add(g, self.d_r, self.d_accum, self.d_gr_inj, b, hc, h)?;

        let write_q8 = self.hc_out_down.dtype == TensorDType::Q8_0Soa;
        rt.gr_inject_norm_q8_mt(g, self.d_r, std::ptr::null(), std::ptr::null(), self.hc_out_norm.ptr as *const f32, self.d_xn, b, hc, h, eps, write_q8)?;
        rt.linear_forward_ex(g, self.hc_out_down.ptr, self.hc_out_down.dtype, self.d_xn, self.d_gr_lo, b, lr, hc_dim, 1.0, false, write_q8)?;
        if self.hc_out_up.dtype == TensorDType::Q8_0Soa {
            rt.gr_up_gated_mean_mt_q8_soa(g, self.hc_out_up.ptr, self.d_gr_lo, self.d_xn, self.d_hidden, b, hc, h, lr)?;
        } else {
            rt.silu_scale_inplace(g, self.d_gr_lo, 1.0 / (hc as f32), b * lr)?;
            rt.linear_forward(g, self.hc_out_up.ptr, self.hc_out_up.dtype, self.d_gr_lo, self.d_gr_up, b, hc_dim, lr, false)?;
            rt.gr_gated_mean(g, self.d_xn, self.d_gr_up, self.d_hidden, b, hc, h)?;
        }

        if active_rows < self.vocab_subset_len && self.draft_head_dtype == TensorDType::Q4_0Soa {
            rt.linear_q4_0_soa_strided(g, self.draft_head_ptr, self.vocab_subset_len, active_rows, h, self.d_hidden, self.d_logits, b)?;
        } else {
            rt.linear_forward(g, self.draft_head_ptr, self.draft_head_dtype, self.d_hidden, self.d_logits, b, self.vocab_subset_len, h, false)?;
        }
        let mut idxs = vec![0u32; b];
        let mut probs = vec![0.0f32; b];
        rt.argmax_prob_batch_f32(g, self.d_logits, b, active_rows, &mut idxs, &mut probs)?;
        let mut out = Vec::with_capacity(b);
        for bi in 0..b {
            let real_tok = if !self.draft_vocab.is_empty() {
                self.draft_vocab[idxs[bi] as usize]
            } else {
                idxs[bi]
            };
            out.push((real_tok, probs[bi]));
        }
        Ok(out)
    }

    /// v10.0: Draft up to `max_k` confident tokens for `B <= 4` independent users simultaneously!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_batch_slots_with_conf<F>(
        &mut self,
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        slot_ids: &[usize],
        d_r_anchors: *const f32, // [B, 4*H]
        anchor_toks: &[u32],     // [B]
        anchor_pos: &[usize],    // [B]
        max_k: usize,
        min_p: f32,
        mut lookup_emb: F,
    ) -> Result<Vec<(Vec<u32>, Vec<f32>)>>
    where
        F: FnMut(u32, &mut [f32]) -> Result<()>,
    {
        let b = slot_ids.len();
        let mut all_drafts: Vec<(Vec<u32>, Vec<f32>)> = (0..b)
            .map(|_| (Vec::with_capacity(max_k), Vec::with_capacity(max_k)))
            .collect();
        if b == 0 || max_k == 0 {
            return Ok(all_drafts);
        }
        let h = cfg.embedding_length;
        let mut emb_buf = vec![0.0f32; b * h];
        let mut cur_toks: Vec<u32> = anchor_toks.to_vec();
        let active: Vec<bool> = anchor_pos.iter().map(|&p| p + max_k < self.max_ctx).collect();
        if !active.iter().any(|&a| a) {
            return Ok(all_drafts);
        }

        let mut step_pos = vec![0usize; b];
        let mut cum_p = vec![1.0f32; b];
        let mut band: u8 = 0;
        for &t in anchor_toks {
            if let Some(&tb) = self.tok_band_lut.get(t as usize) {
                if tb > band { band = tb; }
            }
        }
        let env_keep_p = std::env::var("QD_BATCH_SPEC_KEEP_P").ok().and_then(|s| s.parse::<f32>().ok());
        // Exact Online Dinkelbach Renewal-Rate Stopping for Dual-V100 128-bit uint4 MoE (TVD=0):
        //   C1 empirical cost: base=15.0ms, verify=+2.20ms/tok, mtp=+0.50ms/tok (up to K=11 borrowed pool!)
        //   C4 (b=2) empirical half-tick cost: base=10.5ms, verify=+2.80ms/step, mtp=+0.60ms/step
        let (mut expected_toks, mut est_ms, verify_ms, mtp_ms) = if b == 1 {
            (1.0f32, 15.0f32, 2.20f32, 0.50f32)
        } else {
            (b as f32, 10.5f32, 1.05f32 * (b as f32), 0.35f32 * (b as f32))
        };
        for step in 0..max_k {
            for bi in 0..b {
                lookup_emb(cur_toks[bi], &mut emb_buf[bi * h..(bi + 1) * h])?;
                step_pos[bi] = (anchor_pos[bi] + step).min(self.max_ctx - 1);
            }
            let r_in = if step == 0 { d_r_anchors } else { self.d_r as *const f32 };
            let res = self.forward_batch_slots(rt, cfg, slot_ids, r_in, &emb_buf, &step_pos, band)?;
            est_ms += mtp_ms;
            let mut sum_cum_p = 0.0f32;
            for bi in 0..b {
                if active[bi] {
                    cum_p[bi] *= res[bi].1;
                    sum_cum_p += cum_p[bi];
                } else {
                    cum_p[bi] = 0.0;
                }
            }
            let keep_ok = if let Some(kp) = env_keep_p {
                (0..b).any(|bi| active[bi] && cum_p[bi] >= kp)
            } else if b == 1 {
                let keep_thr = ((expected_toks / est_ms) * verify_ms).clamp(0.24, 0.62).max(min_p);
                cum_p[0] >= keep_thr
            } else {
                let keep_thr = ((expected_toks / est_ms) * verify_ms).clamp(0.30 * (b as f32), 0.58 * (b as f32));
                sum_cum_p >= keep_thr
            };
            if !keep_ok {
                break;
            }
            for bi in 0..b {
                let (tok, prob) = res[bi];
                all_drafts[bi].0.push(tok);
                all_drafts[bi].1.push(prob);
                cur_toks[bi] = tok;
                if let Some(&tb) = self.tok_band_lut.get(tok as usize) {
                    if tb > band { band = tb; }
                }
            }
            expected_toks += sum_cum_p;
            est_ms += verify_ms;
            if env_keep_p.is_none() {
                let cont_ok = if b == 1 {
                    let cont_thr = ((expected_toks / est_ms) * (verify_ms + mtp_ms)).clamp(0.30, 0.68).max(min_p);
                    cum_p[0] >= cont_thr
                } else {
                    let cont_thr = ((expected_toks / est_ms) * (verify_ms + mtp_ms)).clamp(0.36 * (b as f32), 0.64 * (b as f32));
                    sum_cum_p >= cont_thr
                };
                if !cont_ok {
                    break;
                }
            }
        }
        Ok(all_drafts)
    }

    pub fn draft_batch_slots<F>(
        &mut self,
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        slot_ids: &[usize],
        d_r_anchors: *const f32, // [B, 4*H]
        anchor_toks: &[u32],     // [B]
        anchor_pos: &[usize],    // [B]
        max_k: usize,
        min_p: f32,
        lookup_emb: F,
    ) -> Result<Vec<Vec<u32>>>
    where
        F: FnMut(u32, &mut [f32]) -> Result<()>,
    {
        Ok(self
            .draft_batch_slots_with_conf(rt, cfg, slot_ids, d_r_anchors, anchor_toks, anchor_pos, max_k, min_p, lookup_emb)?
            .into_iter()
            .map(|(t, _)| t)
            .collect())
    }

    /// Propose up to `max_k` (`--spec 4`) draft tokens starting from anchor `(d_r_anchor, anchor_tok)`
    /// at MTP cell `anchor_pos` (predicting tokens at `anchor_pos+2 .. anchor_pos+1+max_k`).
    /// Stops early if confidence `< min_p` (e.g., `0.70`), matching the proven V100 optimum!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_chain<F>(
        &mut self,
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        d_r_anchor: *const f32, // [4*H] target's final residual at `anchor_pos`
        anchor_tok: u32,        // target's sampled token at `anchor_pos + 1`
        anchor_pos: usize,
        max_k: usize,
        min_p: f32,
        mut lookup_emb: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32, &mut [f32]) -> Result<()>,
    {
        let mut drafts = Vec::with_capacity(max_k);
        if max_k == 0 || anchor_pos + max_k >= self.max_ctx {
            return Ok(drafts);
        }
        let h = cfg.embedding_length;
        let hc_dim = cfg.hc_count * h;
        let mut emb_buf = vec![0.0f32; h];

        // v10.0 Pass #11: Cumulative-Probability Keep + Continue Stopping (100% lossless TVD=0!):
        // Once MTP has already paid ~0.64 ms to compute step `j`, verifying `tok` only costs +2.2 ms on Target,
        // so keeping any already-computed draft with `cum_p >= keep_min_p` (0.28) beats falling back to M=1 (48 tok/s),
        // while only continuing to pay another MTP step when `prob >= min_p && cum_p >= cont_min_p` (0.38)!
        let keep_min_p: f32 = std::env::var("QD_SPEC_KEEP_P").ok().and_then(|s| s.parse().ok()).unwrap_or(0.22);
        let cont_min_p: f32 = std::env::var("QD_SPEC_CONT_P").ok().and_then(|s| s.parse().ok()).unwrap_or(0.30);
        let mut cum_p = 1.0f32;

        // Step 0 uses target's `d_r_anchor` and `anchor_tok` at `anchor_pos`
        lookup_emb(anchor_tok, &mut emb_buf)?;
        let Some((mut tok, mut prob)) = self.forward_rows(rt, cfg, d_r_anchor, &emb_buf, 1, anchor_pos, true)? else {
            return Ok(drafts);
        };
        cum_p *= prob;
        if cum_p < keep_min_p {
            return Ok(drafts);
        }
        drafts.push(tok);
        if prob < min_p || cum_p < cont_min_p {
            return Ok(drafts);
        }

        // Steps 1..max_k-1 feed MTP's OWN `self.d_r` (forward_rows reads d_r_in -> d_hn -> d_h2 before writing d_r)
        let d_r_self = self.d_r as *const f32;
        for step in 1..max_k {
            lookup_emb(tok, &mut emb_buf)?;
            let _ = hc_dim;
            let Some((next_tok, next_prob)) = self.forward_rows(rt, cfg, d_r_self, &emb_buf, 1, anchor_pos + step, true)? else {
                break;
            };
            tok = next_tok;
            prob = next_prob;
            cum_p *= prob;
            if cum_p >= keep_min_p {
                drafts.push(tok);
            }
            if prob < min_p || cum_p < cont_min_p {
                break;
            }
        }
        Ok(drafts)
    }

    /// v10.0 Pass #17/#21: Single Batched (`B = 1..2`) CUDA-Graphed TreeWY MTP Step with Shared-Prefix Tree Attention + Top-2 Softmax!
    /// Reads each node's parent residual (`d_r_root` via slot 8 or `self.d_r_tree[parent]`), updates MTP KV at `meta.kv_slots[bi]`,
    /// stores each node's post-MTP residual into `self.d_r_tree[dst_nodes[bi]]`, and returns Top-2 `(t1, p1, t2, p2)`!
    #[allow(clippy::too_many_arguments)]
    fn forward_tree_step(
        &mut self,
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        slot_id: usize,
        b: usize,
        r_src_nodes: &[Option<usize>],
        d_r_root: *const f32,
        emb_host: &[f32],
        tree_base: usize,
        tree_len: usize,
        meta: &QdTreeMeta,
        dst_nodes: &[usize],
        band: u8,
    ) -> Result<Vec<(u32, f32, u32, f32)>> {
        let g = self.gpu_slot;
        let h = cfg.embedding_length;
        let hc = cfg.hc_count;
        let hc_dim = hc * h;
        let lr = cfg.hc_low_rank;
        let eps = cfg.rms_norm_eps;
        let k_cache = self.d_k_caches[slot_id];
        let v_cache = self.d_v_caches[slot_id];

        let mut meta_full = *meta;
        meta_full.tree_base = tree_base as i32;
        meta_full.tree_len  = tree_len as i32;
        let mut need_root = false;
        for bi in 0..b {
            match r_src_nodes[bi] {
                None => { meta_full.r_src[bi] = 12; need_root = true; }
                Some(p_node) => { meta_full.r_src[bi] = p_node as i32; }
            }
            meta_full.r_dst[bi] = dst_nodes[bi] as i32;
        }
        if need_root {
            let root_slot = unsafe { self.d_r_tree.add(12 * hc_dim) };
            rt.memcpy_d2d(g, root_slot as *mut c_void, d_r_root as *const c_void, hc_dim * 4)?;
        }
        let emb_bytes = unsafe { std::slice::from_raw_parts(emb_host.as_ptr() as *const u8, b * h * 4) };
        rt.upload_bytes(g, self.d_emb as *mut c_void, emb_bytes, false)?;
        rt.upload_bytes(g, self.d_tree_meta as *mut c_void, unsafe {
            std::slice::from_raw_parts((&meta_full as *const QdTreeMeta) as *const u8, std::mem::size_of::<QdTreeMeta>())
        }, false)?;

        let total_len = tree_base + tree_len;
        let (regime, split_k): (u8, usize) = if total_len < 8192 {
            (0, 8)
        } else {
            (1, 32)
        };
        let tp2_head = !self.draft_head_ptr_g1.is_null();
        let eff_band: u8 = if !tp2_head && self.draft_head_dtype == TensorDType::Q4_0Soa && self.latin_fast_enabled {
            band.min(2)
        } else {
            2
        };
        let active_rows = match eff_band {
            0 if self.draft_head_v0_latin > 0 => self.draft_head_v0_latin,
            1 if self.draft_head_v0_cjk > 0 => self.draft_head_v0_cjk,
            _ => self.vocab_subset_len,
        };
        let use_tree_graph = std::env::var("QD_MTP_GRAPH").map(|v| v != "0").unwrap_or(true);
        let d_rope_ptr = unsafe { std::ptr::addr_of!((*self.d_tree_meta).rope_pos[0]) };
        let d_kv_ptr   = unsafe { std::ptr::addr_of!((*self.d_tree_meta).kv_slots[0]) };

        if use_tree_graph {
            let key = (slot_id, b, regime, eff_band);
            let exec = if let Some(&cached) = self.tree_graphs.get(&key) {
                cached
            } else {
                rt.graph_begin_capture(g)?;
                rt.mtp_tree_gather_r(g, self.d_r_tree, self.d_r_tree, self.d_r, self.d_tree_meta, b, hc_dim)?;
                rt.per_stream_rmsnorm(g, self.d_emb, self.pre_fc_norm_emb.ptr as *const f32, self.d_en, b, 1, h, eps)?;
                rt.linear_forward(g, self.fc_embedding.ptr, self.fc_embedding.dtype, self.d_en, self.d_e2, b, h, h, false)?;
                rt.per_stream_rmsnorm(g, self.d_r, self.pre_fc_norm_hid.ptr as *const f32, self.d_hn, b, 1, hc_dim, eps)?;
                rt.linear_forward(g, self.fc_hidden.ptr, self.fc_hidden.dtype, self.d_hn, self.d_h2, b * hc, h, h, false)?;
                rt.mtp_add_streams_broadcast(g, self.d_h2, self.d_e2, self.d_r, b, hc, h)?;

                self.run_gr_read(rt, cfg, None, &self.hc_attn_norm, &self.hc_attn_down, &self.hc_attn_up, Some(&self.hc_attn_inject), b)?;

                rt.linear_forward(g, self.k_proj.ptr, self.k_proj.dtype, self.d_hidden, self.d_k, b, 512, h, false)?;
                rt.linear_forward_ex(g, self.v_proj.ptr, self.v_proj.dtype, self.d_hidden, self.d_v, b, 512, h, 1.0, false, true)?;
                rt.linear_forward_ex(g, self.q_proj.ptr, self.q_proj.dtype, self.d_hidden, self.d_q_full, b, 12288, h, 1.0, false, self.q_proj.dtype == self.v_proj.dtype)?;
                rt.qsa_split_norm_rope(
                    g, self.d_q_full, self.d_q_cur, self.d_q_gate, self.d_k,
                    self.q_norm.ptr as *const f32, self.k_norm.ptr as *const f32,
                    d_rope_ptr, b, cfg.head_count, cfg.head_count_kv, cfg.key_length, cfg.rope_dim, cfg.rope_freq_base, eps,
                )?;
                rt.q8_kv_append(g, self.d_k, self.d_v, k_cache, v_cache, d_kv_ptr, b, cfg.head_count_kv, cfg.key_length)?;
                rt.qsa_tree_attn_dmeta(
                    g, self.d_q_cur, k_cache, v_cache, self.d_tree_meta, self.d_attn_out,
                    b, cfg.head_count, cfg.head_count_kv, cfg.key_length, split_k,
                )?;
                let op_q8 = matches!(
                    self.o_proj.dtype,
                    TensorDType::Q6KSoa | TensorDType::Q6K | TensorDType::IQ4XS | TensorDType::IQ4NL
                    | TensorDType::Q4K | TensorDType::Q5K | TensorDType::Q8_0Soa | TensorDType::Q4_0Soa
                );
                if op_q8 {
                    rt.qsa_apply_sigmoid_gate_q8(g, self.d_attn_out, self.d_q_gate, b * 6144)?;
                } else {
                    rt.qsa_apply_sigmoid_gate(g, self.d_attn_out, self.d_q_gate, b * 6144)?;
                }
                rt.linear_forward_ex(g, self.o_proj.ptr, self.o_proj.dtype, self.d_attn_out, self.d_sub_out, b, h, 6144, 1.0, false, op_q8)?;

                self.run_gr_read(rt, cfg, Some(self.d_sub_out), &self.hc_mlp_norm, &self.hc_mlp_down, &self.hc_mlp_up, Some(&self.hc_mlp_inject), b)?;

                rt.linear_forward(g, self.router_gate.ptr, self.router_gate.dtype, self.d_hidden, self.d_router, b, cfg.expert_count, h, false)?;
                rt.moe_router_topk(g, self.d_router, self.d_topk_ids, self.d_topk_w, b, cfg.expert_count, cfg.expert_used_count)?;

                if b == 1 {
                    rt.shexp_m1_gate_up_silu_q8_soa(g, self.shexp_gate.ptr, self.shexp_up.ptr, self.d_hidden, self.d_act, h, cfg.shared_ffn_len)?;
                    rt.linear_forward(g, self.shexp_down.ptr, self.shexp_down.dtype, self.d_act, self.d_accum, 1, h, cfg.shared_ffn_len, false)?;
                } else {
                    rt.linear_forward(g, self.shexp_gate.ptr, self.shexp_gate.dtype, self.d_hidden, self.d_q_cur, b, cfg.shared_ffn_len, h, false)?;
                    rt.linear_forward_ex(g, self.shexp_up.ptr, self.shexp_up.dtype, self.d_hidden, self.d_q_gate, b, cfg.shared_ffn_len, h, 1.0, false, true)?;
                    rt.silu_mul(g, self.d_q_cur, self.d_q_gate, self.d_q_cur, b * cfg.shared_ffn_len)?;
                    rt.linear_forward(g, self.shexp_down.ptr, self.shexp_down.dtype, self.d_q_cur, self.d_accum, b, h, cfg.shared_ffn_len, false)?;
                }
                rt.shared_expert_gate_scale(g, self.d_hidden, self.shexp_gate_inp.ptr as *const f32, self.d_accum, b, h)?;

                rt.moe_hot_grouped_from_topk(
                    g, self.d_topk_ids, self.d_topk_w,
                    self.d_exp_gate_ptrs as *const *const c_void,
                    self.d_exp_up_ptrs as *const *const c_void,
                    self.d_exp_down_ptrs as *const *const c_void,
                    std::ptr::null(), 0,
                    TensorDType::Q2_0, TensorDType::Q2_0,
                    self.d_hidden, self.d_act, self.d_accum,
                    b, cfg.expert_count, cfg.expert_used_count, h, cfg.expert_ffn_len,
                )?;
                rt.gr_inject_add(g, self.d_r, self.d_accum, self.d_gr_inj, b, hc, h)?;
                rt.mtp_tree_scatter_r(g, self.d_r, self.d_r_tree, self.d_tree_meta, b, hc_dim)?;

                let write_q8 = self.hc_out_down.dtype == TensorDType::Q8_0Soa;
                rt.gr_inject_norm_q8_mt(g, self.d_r, std::ptr::null(), std::ptr::null(), self.hc_out_norm.ptr as *const f32, self.d_xn, b, hc, h, eps, write_q8)?;
                rt.linear_forward_ex(g, self.hc_out_down.ptr, self.hc_out_down.dtype, self.d_xn, self.d_gr_lo, b, lr, hc_dim, 1.0, false, write_q8)?;
                if self.hc_out_up.dtype == TensorDType::Q8_0Soa {
                    rt.gr_up_gated_mean_mt_q8_soa(g, self.hc_out_up.ptr, self.d_gr_lo, self.d_xn, self.d_hidden, b, hc, h, lr)?;
                } else {
                    rt.silu_scale_inplace(g, self.d_gr_lo, 1.0 / (hc as f32), b * lr)?;
                    rt.linear_forward(g, self.hc_out_up.ptr, self.hc_out_up.dtype, self.d_gr_lo, self.d_gr_up, b, hc_dim, lr, false)?;
                    rt.gr_gated_mean(g, self.d_xn, self.d_gr_up, self.d_hidden, b, hc, h)?;
                }
                if !tp2_head {
                    if active_rows < self.vocab_subset_len && self.draft_head_dtype == TensorDType::Q4_0Soa {
                        rt.linear_q4_0_soa_strided(g, self.draft_head_ptr, self.vocab_subset_len, active_rows, h, self.d_hidden, self.d_logits, b)?;
                    } else {
                        rt.linear_forward(g, self.draft_head_ptr, self.draft_head_dtype, self.d_hidden, self.d_logits, b, self.vocab_subset_len, h, false)?;
                    }
                    rt.argmax_top2_prob_batch_launch(g, self.d_logits, b, active_rows)?;
                }
                let ge = rt.graph_end_capture(g)?;
                self.tree_graphs.insert(key, ge);
                ge
            };
            rt.graph_launch(g, exec)?;
            let mut out = Vec::with_capacity(b);
            if tp2_head {
                let merged = self.eval_tp2_draft_head(rt, b, h)?;
                for bi in 0..b {
                    let (i1, p1, i2, p2) = merged[bi];
                    let t1 = if !self.draft_vocab.is_empty() { self.draft_vocab[i1 as usize] } else { i1 };
                    let t2 = if !self.draft_vocab.is_empty() { self.draft_vocab[i2 as usize] } else { i2 };
                    out.push((t1, p1, t2, p2));
                }
            } else {
                let mut idx1 = [0u32; 2];
                let mut prb1 = [0.0f32; 2];
                let mut idx2 = [0u32; 2];
                let mut prb2 = [0.0f32; 2];
                rt.argmax_top2_prob_batch_readback(g, b, &mut idx1[..b], &mut prb1[..b], &mut idx2[..b], &mut prb2[..b])?;
                for bi in 0..b {
                    let t1 = if !self.draft_vocab.is_empty() { self.draft_vocab[idx1[bi] as usize] } else { idx1[bi] };
                    let t2 = if !self.draft_vocab.is_empty() { self.draft_vocab[idx2[bi] as usize] } else { idx2[bi] };
                    out.push((t1, prb1[bi], t2, prb2[bi]));
                }
            }
            return Ok(out);
        }

        for bi in 0..b {
            let src = match r_src_nodes[bi] {
                None => d_r_root,
                Some(p_node) => unsafe { self.d_r_tree.add(p_node * hc_dim) as *const f32 },
            };
            let dst = unsafe { self.d_r.add(bi * hc_dim) };
            rt.memcpy_d2d(g, dst as *mut c_void, src as *const c_void, hc_dim * 4)?;
        }

        rt.per_stream_rmsnorm(g, self.d_emb, self.pre_fc_norm_emb.ptr as *const f32, self.d_en, b, 1, h, eps)?;
        rt.linear_forward(g, self.fc_embedding.ptr, self.fc_embedding.dtype, self.d_en, self.d_e2, b, h, h, false)?;
        rt.per_stream_rmsnorm(g, self.d_r, self.pre_fc_norm_hid.ptr as *const f32, self.d_hn, b, 1, hc_dim, eps)?;
        rt.linear_forward(g, self.fc_hidden.ptr, self.fc_hidden.dtype, self.d_hn, self.d_h2, b * hc, h, h, false)?;
        rt.mtp_add_streams_broadcast(g, self.d_h2, self.d_e2, self.d_r, b, hc, h)?;

        self.run_gr_read(rt, cfg, None, &self.hc_attn_norm, &self.hc_attn_down, &self.hc_attn_up, Some(&self.hc_attn_inject), b)?;

        rt.linear_forward(g, self.k_proj.ptr, self.k_proj.dtype, self.d_hidden, self.d_k, b, 512, h, false)?;
        rt.linear_forward_ex(g, self.v_proj.ptr, self.v_proj.dtype, self.d_hidden, self.d_v, b, 512, h, 1.0, false, true)?;
        rt.linear_forward_ex(g, self.q_proj.ptr, self.q_proj.dtype, self.d_hidden, self.d_q_full, b, 12288, h, 1.0, false, false)?;
        rt.qsa_split_q_gate(g, self.d_q_full, self.d_q_cur, self.d_q_gate, b, cfg.head_count, cfg.key_length)?;
        rt.qk_norm_rope(
            g, self.d_q_cur, self.d_k,
            self.q_norm.ptr as *const f32, self.k_norm.ptr as *const f32,
            d_rope_ptr, b, cfg.head_count, cfg.head_count_kv, cfg.key_length, cfg.rope_dim, cfg.rope_freq_base, eps,
        )?;
        rt.q8_kv_append(g, self.d_k, self.d_v, k_cache, v_cache, d_kv_ptr, b, cfg.head_count_kv, cfg.key_length)?;
        rt.qsa_tree_attn(
            g, self.d_q_cur, k_cache, v_cache, self.d_tree_meta, self.d_attn_out,
            b, tree_base, tree_len, cfg.head_count, cfg.head_count_kv, cfg.key_length,
        )?;
        rt.qsa_apply_sigmoid_gate(g, self.d_attn_out, self.d_q_gate, b * 6144)?;
        rt.linear_forward(g, self.o_proj.ptr, self.o_proj.dtype, self.d_attn_out, self.d_sub_out, b, h, 6144, false)?;

        self.run_gr_read(rt, cfg, Some(self.d_sub_out), &self.hc_mlp_norm, &self.hc_mlp_down, &self.hc_mlp_up, Some(&self.hc_mlp_inject), b)?;

        rt.linear_forward(g, self.router_gate.ptr, self.router_gate.dtype, self.d_hidden, self.d_router, b, cfg.expert_count, h, false)?;
        rt.moe_router_topk(g, self.d_router, self.d_topk_ids, self.d_topk_w, b, cfg.expert_count, cfg.expert_used_count)?;

        if b == 1 {
            rt.shexp_m1_gate_up_silu_q8_soa(g, self.shexp_gate.ptr, self.shexp_up.ptr, self.d_hidden, self.d_act, h, cfg.shared_ffn_len)?;
            rt.linear_forward(g, self.shexp_down.ptr, self.shexp_down.dtype, self.d_act, self.d_accum, 1, h, cfg.shared_ffn_len, false)?;
        } else {
            rt.linear_forward(g, self.shexp_gate.ptr, self.shexp_gate.dtype, self.d_hidden, self.d_q_cur, b, cfg.shared_ffn_len, h, false)?;
            rt.linear_forward_ex(g, self.shexp_up.ptr, self.shexp_up.dtype, self.d_hidden, self.d_q_gate, b, cfg.shared_ffn_len, h, 1.0, false, true)?;
            rt.silu_mul(g, self.d_q_cur, self.d_q_gate, self.d_q_cur, b * cfg.shared_ffn_len)?;
            rt.linear_forward(g, self.shexp_down.ptr, self.shexp_down.dtype, self.d_q_cur, self.d_accum, b, h, cfg.shared_ffn_len, false)?;
        }
        rt.shared_expert_gate_scale(g, self.d_hidden, self.shexp_gate_inp.ptr as *const f32, self.d_accum, b, h)?;

        rt.moe_hot_grouped_from_topk(
            g, self.d_topk_ids, self.d_topk_w,
            self.d_exp_gate_ptrs as *const *const c_void,
            self.d_exp_up_ptrs as *const *const c_void,
            self.d_exp_down_ptrs as *const *const c_void,
            std::ptr::null(), 0,
            TensorDType::Q2_0, TensorDType::Q2_0,
            self.d_hidden, self.d_act, self.d_accum,
            b, cfg.expert_count, cfg.expert_used_count, h, cfg.expert_ffn_len,
        )?;
        rt.gr_inject_add(g, self.d_r, self.d_accum, self.d_gr_inj, b, hc, h)?;

        for bi in 0..b {
            let src_r = unsafe { self.d_r.add(bi * hc_dim) };
            let dst_r = unsafe { self.d_r_tree.add(dst_nodes[bi] * hc_dim) };
            rt.memcpy_d2d(g, dst_r as *mut c_void, src_r as *const c_void, hc_dim * 4)?;
        }

        let write_q8 = self.hc_out_down.dtype == TensorDType::Q8_0Soa;
        rt.gr_inject_norm_q8_mt(g, self.d_r, std::ptr::null(), std::ptr::null(), self.hc_out_norm.ptr as *const f32, self.d_xn, b, hc, h, eps, write_q8)?;
        rt.linear_forward_ex(g, self.hc_out_down.ptr, self.hc_out_down.dtype, self.d_xn, self.d_gr_lo, b, lr, hc_dim, 1.0, false, write_q8)?;
        if self.hc_out_up.dtype == TensorDType::Q8_0Soa {
            rt.gr_up_gated_mean_mt_q8_soa(g, self.hc_out_up.ptr, self.d_gr_lo, self.d_xn, self.d_hidden, b, hc, h, lr)?;
        } else {
            rt.silu_scale_inplace(g, self.d_gr_lo, 1.0 / (hc as f32), b * lr)?;
            rt.linear_forward(g, self.hc_out_up.ptr, self.hc_out_up.dtype, self.d_gr_lo, self.d_gr_up, b, hc_dim, lr, false)?;
            rt.gr_gated_mean(g, self.d_xn, self.d_gr_up, self.d_hidden, b, hc, h)?;
        }

        let mut out = Vec::with_capacity(b);
        if !self.draft_head_ptr_g1.is_null() {
            let merged = self.eval_tp2_draft_head(rt, b, h)?;
            for bi in 0..b {
                let (i1, p1, i2, p2) = merged[bi];
                let t1 = if !self.draft_vocab.is_empty() { self.draft_vocab[i1 as usize] } else { i1 };
                let t2 = if !self.draft_vocab.is_empty() { self.draft_vocab[i2 as usize] } else { i2 };
                out.push((t1, p1, t2, p2));
            }
        } else {
            rt.linear_forward(g, self.draft_head_ptr, self.draft_head_dtype, self.d_hidden, self.d_logits, b, self.vocab_subset_len, h, false)?;
            rt.argmax_top2_prob_batch_launch(g, self.d_logits, b, self.vocab_subset_len)?;
            let mut idx1 = [0u32; 2];
            let mut prb1 = [0.0f32; 2];
            let mut idx2 = [0u32; 2];
            let mut prb2 = [0.0f32; 2];
            rt.argmax_top2_prob_batch_readback(g, b, &mut idx1[..b], &mut prb1[..b], &mut idx2[..b], &mut prb2[..b])?;
            for bi in 0..b {
                let t1 = if !self.draft_vocab.is_empty() { self.draft_vocab[idx1[bi] as usize] } else { idx1[bi] };
                let t2 = if !self.draft_vocab.is_empty() { self.draft_vocab[idx2[bi] as usize] } else { idx2[bi] };
                out.push((t1, prb1[bi], t2, prb2[bi]));
            }
        }
        Ok(out)
    }

    /// Classify raw UTF-8 token bytes into Exact Lossless Script Band:
    ///   0 = Latin / ASCII / Code (no byte >= 0xE0)
    ///   1 = Simplified/Traditional CJK + CN Punctuation + Partial UTF-8 continuation
    ///   2 = Other multi-byte scripts (Japanese/Korean/Arabic/Emoji/etc.)
    pub fn classify_token_bytes(bytes: &[u8]) -> u8 {
        if !bytes.iter().any(|&b| b >= 0xE0) {
            return 0;
        }
        match std::str::from_utf8(bytes) {
            Ok(s) => {
                for ch in s.chars() {
                    let cp = ch as u32;
                    if cp >= 0x0800
                        && !((0x4E00..=0x9FFF).contains(&cp)
                            || (0x3000..=0x303F).contains(&cp)
                            || (0xFF00..=0xFFEF).contains(&cp)
                            || (0x2000..=0x206F).contains(&cp))
                    {
                        return 2;
                    }
                }
                1
            }
            Err(_) => 1,
        }
    }

    /// v10.0 Pass #25/#27: Set 100% Lossless 3-Band Script-Aware Draft Head Band (0=40K Latin, 1=94K Latin+CJK, 2=106K Full)!
    pub fn set_vocab_band(&mut self, band: u8) {
        if !self.latin_fast_enabled || self.draft_head_v0_latin == 0 || self.draft_head_v1_latin == 0 {
            self.vocab_band = 2;
        } else {
            self.vocab_band = band.min(2);
        }
    }

    /// Expand script band monotonically when a higher-band token is observed (0 -> 1 -> 2).
    pub fn observe_token_band(&mut self, band: u8) {
        if band > self.vocab_band {
            self.set_vocab_band(band);
        }
    }

    /// v10.0 Pass #20/#25/#27: TP=2 Parallel Q4_0_SOA Draft LM Head (GPU 0 + GPU 1) + Exact Log-Sum-Exp Softmax Merge!
    fn eval_tp2_draft_head(&self, rt: &CudaRuntime, b: usize, h: usize) -> Result<Vec<(u32, f32, u32, f32)>> {
        rt.mirror_tp2_readonly_g0_to_g1(self.d_hidden, self.d_hidden_g1, b * h)?;
        let (act_v0, act_v1) = match self.vocab_band {
            0 if self.draft_head_v0_latin > 0 && self.draft_head_v1_latin > 0 => (self.draft_head_v0_latin, self.draft_head_v1_latin),
            1 if self.draft_head_v0_cjk > 0 && self.draft_head_v1_cjk > 0 => (self.draft_head_v0_cjk, self.draft_head_v1_cjk),
            _ => (self.draft_head_v0, self.draft_head_v1),
        };
        if act_v0 < self.draft_head_v0 || act_v1 < self.draft_head_v1 {
            rt.linear_q4_0_soa_strided(0, self.draft_head_ptr, self.draft_head_v0, act_v0, h, self.d_hidden, self.d_logits, b)?;
            rt.linear_q4_0_soa_strided(1, self.draft_head_ptr_g1, self.draft_head_v1, act_v1, h, self.d_hidden_g1, self.d_logits_g1, b)?;
        } else {
            rt.linear_forward(0, self.draft_head_ptr, self.draft_head_dtype, self.d_hidden, self.d_logits, b, self.draft_head_v0, h, false)?;
            rt.linear_forward(1, self.draft_head_ptr_g1, self.draft_head_dtype, self.d_hidden_g1, self.d_logits_g1, b, self.draft_head_v1, h, false)?;
        }
        rt.argmax_top2_lse_batch_launch(0, self.d_logits, b, act_v0)?;
        rt.argmax_top2_lse_batch_launch(1, self.d_logits_g1, b, act_v1)?;
        let mut i1_0 = [0u32; 2]; let mut v1_0 = [0.0f32; 2]; let mut i2_0 = [0u32; 2]; let mut v2_0 = [0.0f32; 2]; let mut se_0 = [0.0f32; 2];
        let mut i1_1 = [0u32; 2]; let mut v1_1 = [0.0f32; 2]; let mut i2_1 = [0u32; 2]; let mut v2_1 = [0.0f32; 2]; let mut se_1 = [0.0f32; 2];
        rt.argmax_top2_lse_batch_readback(0, b, &mut i1_0[..b], &mut v1_0[..b], &mut i2_0[..b], &mut v2_0[..b], &mut se_0[..b])?;
        rt.argmax_top2_lse_batch_readback(1, b, &mut i1_1[..b], &mut v1_1[..b], &mut i2_1[..b], &mut v2_1[..b], &mut se_1[..b])?;
        let mut out = Vec::with_capacity(b);
        let v0 = self.draft_head_v0 as u32;
        for bi in 0..b {
            let g_max = v1_0[bi].max(v1_1[bi]);
            let z = se_0[bi] * (v1_0[bi] - g_max).exp() + se_1[bi] * (v1_1[bi] - g_max).exp();
            let inv_z = if z > 0.0 { 1.0 / z } else { 0.0 };
            let mut cands = [
                (i1_0[bi], v1_0[bi]),
                (i2_0[bi], v2_0[bi]),
                (v0 + i1_1[bi], v1_1[bi]),
                (v0 + i2_1[bi], v2_1[bi]),
            ];
            cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let (bi1, bv1) = cands[0];
            let (bi2, bv2) = cands[1];
            let p1 = (bv1 - g_max).exp() * inv_z;
            let p2 = if bv2 > -1e20 { (bv2 - g_max).exp() * inv_z } else { 0.0 };
            out.push((bi1, p1, bi2, p2));
        }
        Ok(out)
    }

    /// v10.0 Pass #17: TreeWY Dynamic Confidence Speculative Tree Drafter (up to `max_nodes <= 8` nodes in <= 5 batched rounds!)
    /// Forks top-2 whenever MTP is uncertain (`p1 < fork_p1 && p2 >= fork_p2`), expanding 2 branches in ONE batched `B=2` MTP step!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree<F>(
        &mut self,
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        d_r_anchor: *const f32,
        anchor_tok: u32,
        anchor_pos: usize,
        max_nodes: usize,
        max_depth: usize,
        lookup_emb: F,
    ) -> Result<DraftTree>
    where
        F: FnMut(u32, &mut [f32]) -> Result<()>,
    {
        self.draft_tree_slot(rt, cfg, 0, d_r_anchor, anchor_tok, anchor_pos, max_nodes, max_depth, lookup_emb)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree_slot<F>(
        &mut self,
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        slot_id: usize,
        d_r_anchor: *const f32,
        anchor_tok: u32,
        anchor_pos: usize,
        max_nodes: usize,
        max_depth: usize,
        mut lookup_emb: F,
    ) -> Result<DraftTree>
    where
        F: FnMut(u32, &mut [f32]) -> Result<()>,
    {
        let max_nodes = max_nodes.clamp(1, 12);
        let mut tree = DraftTree {
            tokens: Vec::with_capacity(max_nodes),
            parents: [-1; 12],
            depths: [0; 12],
            anc_masks: [0; 12],
            cum_p: [0.0; 12],
        };
        tree.tokens.push(anchor_tok);
        tree.parents[0] = -1;
        tree.depths[0] = 0;
        tree.anc_masks[0] = 1;
        tree.cum_p[0] = 1.0;

        if max_nodes <= 1 || max_depth == 0 || slot_id >= self.max_slots || anchor_pos + 13 >= self.max_ctx {
            return Ok(tree);
        }

        // Empirically calibrated 12-Node TreeWY Renewal-Rate Parameters on Dual-V100 (+2.40ms/node, TVD = 0):
        let fork_p1: f32 = std::env::var("QD_TREE_FORK_P1").ok().and_then(|s| s.parse().ok()).unwrap_or(0.65);
        let fork_p2: f32 = std::env::var("QD_TREE_FORK_P2").ok().and_then(|s| s.parse().ok()).unwrap_or(0.26);
        let keep_p: f32  = std::env::var("QD_TREE_KEEP_P").ok().and_then(|s| s.parse().ok()).unwrap_or(0.32);
        let cont_p: f32  = std::env::var("QD_TREE_CONT_P").ok().and_then(|s| s.parse().ok()).unwrap_or(0.42);
        let max_rounds: usize = std::env::var("QD_TREE_MAX_ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(9);

        let mut band = self.tok_band_lut.get(anchor_tok as usize).copied().unwrap_or(2);
        let h = cfg.embedding_length;
        let mut emb_buf = vec![0.0f32; 2 * h];
        let mut cum_p = [0.0f32; 12];
        let mut expanded = [false; 12];
        cum_p[0] = 1.0;

        // Round 0: Expand root node 0 at `anchor_pos`
        lookup_emb(anchor_tok, &mut emb_buf[..h])?;
        let mut meta = QdTreeMeta::default();
        meta.anc_masks[0] = 1;
        meta.kv_slots[0]  = anchor_pos as i32;
        meta.rope_pos[0]  = anchor_pos as i32;
        let r0 = self.forward_tree_step(rt, cfg, slot_id, 1, &[None], d_r_anchor, &emb_buf[..h], anchor_pos, 1, &meta, &[0], band)?;
        expanded[0] = true;
        let (t1, p1, t2, p2) = r0[0];
        if p1 >= keep_p && tree.tokens.len() < max_nodes {
            let idx = tree.tokens.len();
            tree.tokens.push(t1);
            tree.parents[idx] = 0;
            tree.depths[idx] = 1;
            tree.anc_masks[idx] = tree.anc_masks[0] | (1 << idx);
            cum_p[idx] = p1;
            tree.cum_p[idx] = p1;
            if let Some(&tb) = self.tok_band_lut.get(t1 as usize) { if tb > band { band = tb; } }
        }
        if p1 < fork_p1 && p2 >= fork_p2 && t2 != t1 && p2 >= keep_p && tree.tokens.len() < max_nodes {
            let idx = tree.tokens.len();
            tree.tokens.push(t2);
            tree.parents[idx] = 0;
            tree.depths[idx] = 1;
            tree.anc_masks[idx] = tree.anc_masks[0] | (1 << idx);
            cum_p[idx] = p2;
            tree.cum_p[idx] = p2;
            if let Some(&tb) = self.tok_band_lut.get(t2 as usize) { if tb > band { band = tb; } }
        }

        // Dual-V100 Measured 12-Node TreeWY Renewal-Rate Cost Model (T(1)=15.2ms, +2.40ms/node -> 0.165, +0.48ms/round -> 0.032):
        let dual_conf_on = std::env::var("QD_DUAL_CONF").map(|v| v != "0").unwrap_or(true);
        let gate = DualConfTreeGate {
            node_cost: std::env::var("QD_TREE_NODE_COST").ok().and_then(|s| s.parse().ok()).unwrap_or(0.165),
            round_cost: std::env::var("QD_TREE_ROUND_COST").ok().and_then(|s| s.parse().ok()).unwrap_or(0.032),
            expected_child_p: 0.78,
        };
        let mut expected_toks = 1.0f32;
        for i in 1..tree.tokens.len() {
            expected_toks += cum_p[i];
        }
        let default_spine_p = if band == 0 { 0.48f32 } else { 0.60f32 };
        let spine_p: f32 = std::env::var("QD_TREE_SPINE_P").ok().and_then(|s| s.parse().ok()).unwrap_or(default_spine_p);
        let max_spine_rounds = max_rounds + 2;
        for round in 1..max_spine_rounds {
            if tree.tokens.len() >= max_nodes {
                break;
            }
            let mut frontier: Vec<(usize, f32)> = Vec::new();
            for i in 1..tree.tokens.len() {
                if !expanded[i] && (tree.depths[i] as usize) < max_depth && cum_p[i] >= cont_p {
                    frontier.push((i, cum_p[i]));
                }
            }
            if frontier.is_empty() {
                break;
            }
            frontier.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            if dual_conf_on && round >= 2 && !gate.should_expand_round(expected_toks, tree.tokens.len(), round, frontier[0].1) {
                break;
            }
            if round >= max_rounds && (frontier.len() > 1 || frontier[0].1 < spine_p || tree.tokens.len() >= max_nodes) {
                break;
            }
            let rem_slots = max_nodes - tree.tokens.len();
            let b = frontier.len().min(2).min(rem_slots);

            let mut r_srcs = [None; 2];
            let mut dsts = [0usize; 2];
            let mut meta_r = QdTreeMeta::default();
            let mut max_slot_idx = 0usize;
            for bi in 0..b {
                let nid = frontier[bi].0;
                expanded[nid] = true;
                r_srcs[bi] = Some(tree.parents[nid] as usize);
                dsts[bi] = nid;
                lookup_emb(tree.tokens[nid], &mut emb_buf[bi * h..(bi + 1) * h])?;
                meta_r.anc_masks[bi] = tree.anc_masks[nid];
                meta_r.kv_slots[bi]  = (anchor_pos + nid) as i32;
                meta_r.rope_pos[bi]  = (anchor_pos + tree.depths[nid] as usize) as i32;
                max_slot_idx = max_slot_idx.max(nid);
            }
            let tree_len = (max_slot_idx + 1).max(tree.tokens.len()).min(12);
            let res = self.forward_tree_step(
                rt, cfg, slot_id, b, &r_srcs[..b], d_r_anchor, &emb_buf[..b * h],
                anchor_pos, tree_len, &meta_r, &dsts[..b], band,
            )?;

            let mut cands: Vec<(usize, u32, f32)> = Vec::with_capacity(4);
            for bi in 0..b {
                let parent_id = dsts[bi];
                let p_cum = cum_p[parent_id];
                let (ct1, cp1, ct2, cp2) = res[bi];
                if p_cum * cp1 >= keep_p {
                    cands.push((parent_id, ct1, p_cum * cp1));
                }
                if cp1 < fork_p1 && cp2 >= fork_p2 && ct2 != ct1 && p_cum * cp2 >= keep_p {
                    cands.push((parent_id, ct2, p_cum * cp2));
                }
            }
            cands.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
            for (parent_id, tok, cp) in cands {
                if tree.tokens.len() >= max_nodes {
                    break;
                }
                if dual_conf_on && !gate.should_admit_node(expected_toks, tree.tokens.len(), round + 1, cp) {
                    continue;
                }
                let idx = tree.tokens.len();
                tree.tokens.push(tok);
                tree.parents[idx] = parent_id as i32;
                tree.depths[idx] = tree.depths[parent_id] + 1;
                tree.anc_masks[idx] = tree.anc_masks[parent_id] | (1 << idx);
                cum_p[idx] = cp;
                tree.cum_p[idx] = cp;
                expected_toks += cp;
                if let Some(&tb) = self.tok_band_lut.get(tok as usize) { if tb > band { band = tb; } }
            }
        }
        Ok(tree)
    }

    /// Zero-VRAM High-Confidence Cascade Extension (`K = 8..11`, `S = 9..12`, TVD = 0):
    /// Called ONLY when `draft_tree_slot` produced a pure linear 8-node spine (`depths[7] == 7`)
    /// with high cumulative confidence (`cum_p[7] >= 0.45`, e.g. JSON/Code boilerplate!).
    /// Reuses `self.d_r_tree[6]` & already-populated MTP KV at `anchor_pos..anchor_pos+6` directly!
    #[allow(clippy::too_many_arguments)]
    pub fn continue_linear_from_tree_leaf<F>(
        &mut self,
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        slot_id: usize,
        tree: &DraftTree,
        anchor_pos: usize,
        max_total_k: usize,
        min_keep_cum_p: f32,
        min_cont_cum_p: f32,
        mut lookup_emb: F,
    ) -> Result<(Vec<u32>, Vec<f32>)>
    where
        F: FnMut(u32, &mut [f32]) -> Result<()>,
    {
        let mut extra_toks: Vec<u32> = Vec::new();
        let mut extra_confs: Vec<f32> = Vec::new();
        if tree.tokens.len() != 8
            || tree.depths[7] != 7
            || max_total_k <= 7
            || slot_id >= self.max_slots
            || anchor_pos + max_total_k >= self.max_ctx
        {
            return Ok((extra_toks, extra_confs));
        }
        let hc_dim = cfg.hc_count * cfg.embedding_length;
        let h = cfg.embedding_length;
        let mut emb_buf = vec![0.0f32; h];
        let mut cur_tok = tree.tokens[7];
        let mut cur_cum_p = tree.cum_p[7];
        let mut band: u8 = 0;
        for &t in &tree.tokens {
            if let Some(&tb) = self.tok_band_lut.get(t as usize) {
                if tb > band { band = tb; }
            }
        }
        let extra_steps = (max_total_k - 7).min(4);
        for s in 0..extra_steps {
            lookup_emb(cur_tok, &mut emb_buf)?;
            let r_in = if s == 0 {
                unsafe { self.d_r_tree.add(6 * hc_dim) as *const f32 }
            } else {
                self.d_r as *const f32
            };
            let pos = anchor_pos + 7 + s;
            let res = self.forward_batch_slots(rt, cfg, &[slot_id], r_in, &emb_buf, &[pos], band)?;
            let (tok, prob) = res[0];
            cur_cum_p *= prob;
            if prob < 0.72 || cur_cum_p < min_keep_cum_p {
                break;
            }
            extra_toks.push(tok);
            extra_confs.push(prob);
            cur_tok = tok;
            if let Some(&tb) = self.tok_band_lut.get(tok as usize) {
                if tb > band { band = tb; }
            }
            if cur_cum_p < min_cont_cum_p {
                break;
            }
        }
        Ok((extra_toks, extra_confs))
    }

    /// Gather Target's accepted tree-path residuals `d_h4[path[0..cnt]]` and append to MTP KV at `start_pos..start_pos+cnt`.
    #[allow(clippy::too_many_arguments)]
    pub fn append_kv_from_nodes(
        &mut self,
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        d_h4_base: *const f32,
        node_indices: &[usize],
        emb_host: &[f32],
        start_pos: usize,
    ) -> Result<()> {
        self.append_kv_from_nodes_slot(rt, cfg, 0, d_h4_base, node_indices, emb_host, start_pos)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append_kv_from_nodes_slot(
        &mut self,
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        slot_id: usize,
        d_h4_base: *const f32,
        node_indices: &[usize],
        emb_host: &[f32],
        start_pos: usize,
    ) -> Result<()> {
        let cnt = node_indices.len();
        if cnt == 0 || cnt > 12 || slot_id >= self.max_slots {
            return Ok(());
        }
        let g = self.gpu_slot;
        let hc_dim = cfg.hc_count * cfg.embedding_length;
        for (j, &nid) in node_indices.iter().enumerate() {
            let src = unsafe { d_h4_base.add(nid * hc_dim) };
            let dst = unsafe { self.d_r.add(j * hc_dim) };
            rt.memcpy_d2d(g, dst as *mut c_void, src as *const c_void, hc_dim * 4)?;
        }
        let d_r_self = self.d_r as *const f32;
        self.forward_rows_slot(rt, cfg, slot_id, d_r_self, emb_host, cnt, start_pos, false)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gr_read(
        &self,
        rt: &CudaRuntime,
        cfg: &Qwen4ExpConfig,
        prev_sub_out: Option<*const f32>,
        w_norm: &MtpTensor,
        w_down: &MtpTensor,
        w_up: &MtpTensor,
        w_inject: Option<&MtpTensor>,
        t: usize,
    ) -> Result<()> {
        let g = self.gpu_slot;
        let h = cfg.embedding_length;
        let hc = cfg.hc_count;
        let hc_dim = hc * h;
        let lr = cfg.hc_low_rank;
        let eps = cfg.rms_norm_eps;

        if t <= 12 {
            let write_q8 = w_down.dtype == TensorDType::Q8_0Soa;
            rt.gr_inject_norm_q8_mt(
                g, self.d_r,
                prev_sub_out.unwrap_or(std::ptr::null()),
                if prev_sub_out.is_some() { self.d_gr_inj } else { std::ptr::null() },
                w_norm.ptr as *const f32, self.d_xn, t, hc, h, eps, write_q8,
            )?;
            rt.linear_forward_ex(g, w_down.ptr, w_down.dtype, self.d_xn, self.d_gr_lo, t, lr, hc_dim, 1.0, false, write_q8)?;
            if w_up.dtype == TensorDType::Q8_0Soa {
                rt.gr_up_gated_mean_mt_q8_soa(g, w_up.ptr, self.d_gr_lo, self.d_xn, self.d_hidden, t, hc, h, lr)?;
            } else {
                rt.silu_scale_inplace(g, self.d_gr_lo, 1.0 / (hc as f32), t * lr)?;
                rt.linear_forward(g, w_up.ptr, w_up.dtype, self.d_gr_lo, self.d_gr_up, t, hc_dim, lr, false)?;
                rt.gr_gated_mean(g, self.d_xn, self.d_gr_up, self.d_hidden, t, hc, h)?;
            }
            if let Some(wi) = w_inject {
                rt.linear_forward(g, wi.ptr, wi.dtype, self.d_xn, self.d_gr_inj, t, hc, hc_dim, false)?;
            }
            return Ok(());
        }

        if let Some(sub_ptr) = prev_sub_out {
            rt.gr_inject_add(g, self.d_r, sub_ptr, self.d_gr_inj, t, hc, h)?;
        }
        rt.per_stream_rmsnorm(g, self.d_r, w_norm.ptr as *const f32, self.d_xn, t, hc, h, eps)?;
        rt.linear_forward(g, w_down.ptr, w_down.dtype, self.d_xn, self.d_gr_lo, t, lr, hc_dim, false)?;
        rt.silu_scale_inplace(g, self.d_gr_lo, 1.0 / (hc as f32), t * lr)?;
        rt.linear_forward(g, w_up.ptr, w_up.dtype, self.d_gr_lo, self.d_gr_up, t, hc_dim, lr, false)?;
        rt.gr_gated_mean(g, self.d_xn, self.d_gr_up, self.d_hidden, t, hc, h)?;
        if let Some(wi) = w_inject {
            rt.linear_forward(g, wi.ptr, wi.dtype, self.d_xn, self.d_gr_inj, t, hc, hc_dim, false)?;
        }
        Ok(())
    }

    /// Export active MTP Q8_0 KV rows `[0..n_rows)` for `slot_id` into Host RAM (for multi-turn park cache!).
    pub fn export_slot_kv(&self, rt: &CudaRuntime, cfg: &Qwen4ExpConfig, slot_id: usize, n_rows: usize) -> Result<(Vec<u8>, Vec<u8>)> {
        if slot_id >= self.max_slots || n_rows == 0 || n_rows > self.max_ctx {
            return Ok((Vec::new(), Vec::new()));
        }
        let kv_row_b = cfg.head_count_kv * (cfg.key_length / 32) * 34;
        let bytes = n_rows * kv_row_b;
        let mut kb = vec![0u8; bytes];
        let mut vb = vec![0u8; bytes];
        rt.download_bytes(self.gpu_slot, &mut kb, self.d_k_caches[slot_id])?;
        rt.download_bytes(self.gpu_slot, &mut vb, self.d_v_caches[slot_id])?;
        Ok((kb, vb))
    }

    /// Restore previously exported MTP Q8_0 KV rows into `slot_id` on GPU (`< 0.5 ms`!).
    pub fn import_slot_kv(&self, rt: &CudaRuntime, slot_id: usize, k_bytes: &[u8], v_bytes: &[u8]) -> Result<()> {
        if slot_id >= self.max_slots || k_bytes.is_empty() || k_bytes.len() != v_bytes.len() {
            return Ok(());
        }
        rt.upload_bytes(self.gpu_slot, self.d_k_caches[slot_id], k_bytes, false)?;
        rt.upload_bytes(self.gpu_slot, self.d_v_caches[slot_id], v_bytes, false)?;
        Ok(())
    }

    pub fn free_gpu(&mut self, rt: &CudaRuntime) {
        let g = self.gpu_slot;
        for p in [
            self.pre_fc_norm_emb.ptr, self.pre_fc_norm_hid.ptr,
            self.hc_attn_norm.ptr, self.hc_mlp_norm.ptr, self.hc_out_norm.ptr,
            self.q_norm.ptr, self.k_norm.ptr,
            self.fc_embedding.ptr, self.fc_hidden.ptr,
            self.hc_attn_down.ptr, self.hc_attn_up.ptr, self.hc_attn_inject.ptr,
            self.q_proj.ptr, self.k_proj.ptr, self.v_proj.ptr, self.o_proj.ptr,
            self.hc_mlp_down.ptr, self.hc_mlp_up.ptr, self.hc_mlp_inject.ptr,
            self.hc_out_down.ptr, self.hc_out_up.ptr,
            self.router_gate.ptr, self.shexp_gate_inp.ptr,
            self.shexp_gate.ptr, self.shexp_up.ptr, self.shexp_down.ptr,
            self.exp_gate_up, self.exp_down,
            self.d_exp_gate_ptrs as *mut c_void, self.d_exp_up_ptrs as *mut c_void, self.d_exp_down_ptrs as *mut c_void,
            self.d_emb as *mut c_void, self.d_en as *mut c_void, self.d_e2 as *mut c_void,
            self.d_hn as *mut c_void, self.d_h2 as *mut c_void, self.d_r as *mut c_void,
            self.d_xn as *mut c_void, self.d_gr_lo as *mut c_void, self.d_gr_up as *mut c_void,
            self.d_gr_inj as *mut c_void, self.d_hidden as *mut c_void, self.d_q_full as *mut c_void,
            self.d_q_cur as *mut c_void, self.d_q_gate as *mut c_void, self.d_k as *mut c_void,
            self.d_v as *mut c_void, self.d_attn_out as *mut c_void, self.d_sub_out as *mut c_void,
            self.d_router as *mut c_void, self.d_topk_ids as *mut c_void, self.d_topk_w as *mut c_void,
            self.d_act as *mut c_void, self.d_accum as *mut c_void, self.d_pos as *mut c_void,
            self.d_logits as *mut c_void,
        ] {
            if !p.is_null() { rt.free_gpu(g, p); }
        }
        for (_, ge) in self.m1_graphs.drain() {
            rt.graph_destroy(g, ge);
        }
        for (_, ge) in self.batch_graphs.drain() {
            rt.graph_destroy(g, ge);
        }
        for (_, ge) in self.tree_graphs.drain() {
            rt.graph_destroy(g, ge);
        }
        for (_, ge) in self.kv_sync_graphs.drain() {
            rt.graph_destroy(g, ge);
        }
        if !self.d_k_table.is_null() { rt.free_gpu(g, self.d_k_table as *mut c_void); }
        if !self.d_v_table.is_null() { rt.free_gpu(g, self.d_v_table as *mut c_void); }
        if !self.d_step_meta.is_null() { rt.free_gpu(g, self.d_step_meta as *mut c_void); }
        if !self.d_tree_meta.is_null() { rt.free_gpu(g, self.d_tree_meta as *mut c_void); }
        if !self.d_r_tree.is_null() { rt.free_gpu(g, self.d_r_tree as *mut c_void); }
        for &p in &self.d_k_caches {
            if !p.is_null() { rt.free_gpu(g, p); }
        }
        for &p in &self.d_v_caches {
            if !p.is_null() { rt.free_gpu(g, p); }
        }
        if self.owns_draft_head && !self.draft_head_ptr.is_null() {
            rt.free_gpu(g, self.draft_head_ptr);
        }
        if !self.draft_head_ptr_g1.is_null() { rt.free_gpu(1, self.draft_head_ptr_g1); }
        if !self.d_hidden_g1.is_null() { rt.free_gpu(1, self.d_hidden_g1 as *mut c_void); }
        if !self.d_logits_g1.is_null() { rt.free_gpu(1, self.d_logits_g1 as *mut c_void); }
    }
}
