//! QiangDong v1.0.0 — Native Clean-Room Qwen3-VL Vision Encoder (`mmproj-Qwen3.8-Flash-Next-BF16.gguf`)
//!
//! Runs the full 27-layer ViT (`dim=1152`, `16` heads × `72`, `ffn=4304`, 2D Vision M-RoPE,
//! bilinear 48×48 position embedding, `qwen3vl_merger` 2×2 spatial MLP -> `2560`) natively on
//! Volta `sm_70` cuBLAS `HMMA.884` Tensor Cores (~15–30 ms per image, ~866 MiB VRAM)!

use crate::image::RgbImage;
use qd_core::{QdError, Qwen4ExpConfig, Result, TensorDType};
use qd_io::GgufArchive;
use qd_kernels::CudaRuntime;
use qd_tokenizer::BpeTokenizer;
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

pub const IMAGE_PLACEHOLDER: &str = "\u{0000}QD_IMG\u{0000}";

const MAX_VIT_PATCHES: usize = 2304; // 48 x 48 = 768x768 image -> 576 merged visual tokens!

struct VitBlock {
    ln1_w: *mut f32,
    ln1_b: *mut f32,
    qkv_w: *mut c_void, // FP16 [3456, 1152]
    qkv_b: *mut f32,
    out_w: *mut c_void, // FP16 [1152, 1152]
    out_b: *mut f32,
    ln2_w: *mut f32,
    ln2_b: *mut f32,
    up_w: *mut c_void,  // FP16 [4304, 1152]
    up_b: *mut f32,
    dn_w: *mut c_void,  // FP16 [1152, 4304]
    dn_b: *mut f32,
}

unsafe impl Send for VitBlock {}
unsafe impl Sync for VitBlock {}

pub struct Qwen3VlVisionEncoder {
    pub gpu_slot: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub image_size: usize,
    pub dim: usize,
    pub ffn: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub proj_dim: usize,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    // Host-side 48x48 bilinear position embedding table [2304 * 1152]
    pos_embd_host: Vec<f32>,
    pos_grid_side: usize,
    // GPU Weights (FP16 matrices + F32 biases/norms)
    patch_w_sum: *mut c_void, // FP16 [1152, 768] = W0 + W1 (temporal still-image sum!)
    patch_b: *mut f32,        // F32 [1152]
    blocks: Vec<VitBlock>,
    post_ln_w: *mut f32,
    post_ln_b: *mut f32,
    mm0_w: *mut c_void,       // FP16 [4608, 4608]
    mm0_b: *mut f32,
    mm2_w: *mut c_void,       // FP16 [2560, 4608]
    mm2_b: *mut f32,
    // Reusable GPU Scratch (supports up to 2304 patches = 768x768 image!)
    d_patch_in: *mut f32,     // [2304, 768]
    d_pos_emb: *mut f32,      // [2304, 1152]
    d_pos_yx: *mut i32,       // [2304, 2]
    d_x: *mut f32,            // [2304, 1152]
    d_ln: *mut f32,           // [2304, 1152]
    d_qkv: *mut f32,          // [2304, 3456]
    d_qkv_fp16: *mut c_void,  // [3 * 2304 * 1152] FP16 (~15.2 MiB)
    d_attn_out: *mut f32,     // [2304, 1152]
    d_ffn: *mut f32,          // [2304, 4304]
    d_mm_mid: *mut f32,       // [576, 4608]
    d_mm_out: *mut f32,       // [576, 2560]
}

unsafe impl Send for Qwen3VlVisionEncoder {}
unsafe impl Sync for Qwen3VlVisionEncoder {}

#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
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
}

#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1F;
    let mant = (h as u32) & 0x3FF;
    if exp == 0 {
        if mant == 0 { return f32::from_bits(sign); }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x400) == 0 { m <<= 1; e -= 1; }
        m &= 0x3FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn read_tensor_f32(arch: &GgufArchive, name: &str) -> Result<Vec<f32>> {
    let info = arch.tensor_info(name).ok_or_else(|| QdError::Format(format!("mmproj missing {}", name)))?;
    let raw = arch.tensor_bytes(name)?;
    match info.dtype {
        TensorDType::F32 => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        TensorDType::BF16 => Ok(raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()),
        TensorDType::F16 => Ok(raw.chunks_exact(2).map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()),
        dt => Err(QdError::Format(format!("Unsupported mmproj tensor {} dtype {:?}", name, dt))),
    }
}

/// Encode assistant/tool text preserving ONLY native Qwen3.8 `<think>`, `</think>`,
/// `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>` special tokens.
fn encode_qwen_specials_safe(tokenizer: &BpeTokenizer, text: &str, out: &mut Vec<u32>) {
    const SPECIALS: &[&str] = &[
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ];
    let mut rest = text;
    while !rest.is_empty() {
        let mut best: Option<(usize, &str, u32)> = None;
        for &sp in SPECIALS {
            if let Some(&id) = tokenizer.token_to_id.get(sp) {
                if let Some(pos) = rest.find(sp) {
                    if best.map(|(bp, _, _)| pos < bp).unwrap_or(true) {
                        best = Some((pos, sp, id));
                    }
                }
            }
        }
        match best {
            Some((pos, sp, id)) => {
                if pos > 0 {
                    out.extend(tokenizer.encode_literal(&rest[..pos]));
                }
                out.push(id);
                rest = &rest[pos + sp.len()..];
            }
            None => {
                out.extend(tokenizer.encode_literal(rest));
                break;
            }
        }
    }
}

/// Injection-safe multimodal ChatML encoder with exact Qwen3.8 `<think>` prefix control AND
/// exact Qwen3-VL 3D Interleaved M-RoPE (`[T, H, W]`) position coordinates!
/// Returns `(tokens, image_embeds, mrope_pos_thw, mrope_pos_delta)`.
pub fn encode_multimodal_chat_mrope(
    tokenizer: &BpeTokenizer,
    cfg: &Qwen4ExpConfig,
    rt: &CudaRuntime,
    vision: Option<&Qwen3VlVisionEncoder>,
    msgs: &[(String, String)],
    images: &[RgbImage],
    enable_thinking: bool,
) -> Result<(Vec<u32>, Option<Vec<f32>>, Option<Vec<[i32; 3]>>, i32)> {
    let has_images = !images.is_empty();
    let vis = if has_images {
        Some(vision.ok_or_else(|| QdError::Format("Vision encoder (mmproj) not loaded".into()))?)
    } else {
        None
    };
    let vis_start_id = tokenizer.token_to_id.get("<|vision_start|>").copied().unwrap_or(248053);
    let vis_end_id   = tokenizer.token_to_id.get("<|vision_end|>").copied().unwrap_or(248054);
    let img_pad_id   = tokenizer.token_to_id.get("<|image_pad|>").copied().unwrap_or(cfg.ple_image_token_id);
    let im_start_id  = tokenizer.im_start_id;
    let im_end_id    = tokenizer.im_end_id;

    let mut tokens: Vec<u32> = Vec::new();
    let mut pos_thw: Vec<[i32; 3]> = Vec::new();
    let mut cur_p: i32 = 0;
    let mut flat_embeds: Vec<f32> = Vec::new();
    let mut img_idx = 0usize;

    let push_text_toks = |toks: &mut Vec<u32>, pthw: &mut Vec<[i32; 3]>, cp: &mut i32, ids: &[u32]| {
        for &id in ids {
            toks.push(id);
            if has_images {
                pthw.push([*cp, *cp, *cp]);
            }
            *cp += 1;
        }
    };
    let push_one = |toks: &mut Vec<u32>, pthw: &mut Vec<[i32; 3]>, cp: &mut i32, id: u32| {
        toks.push(id);
        if has_images {
            pthw.push([*cp, *cp, *cp]);
        }
        *cp += 1;
    };

    let push_image = |toks: &mut Vec<u32>, pthw: &mut Vec<[i32; 3]>, cp: &mut i32, embeds: &mut Vec<f32>, img: &RgbImage| -> Result<()> {
        let v = vis.unwrap();
        let (emb, n_merged, mh, mw) = v.encode_image_grid(rt, img)?;
        push_one(toks, pthw, cp, vis_start_id);
        let base_p = *cp;
        for my in 0..mh {
            for mx in 0..mw {
                toks.push(img_pad_id);
                pthw.push([base_p, base_p + my as i32, base_p + mx as i32]);
            }
        }
        debug_assert_eq!(mh * mw, n_merged);
        *cp = base_p + (mh.max(mw) as i32);
        push_one(toks, pthw, cp, vis_end_id);
        embeds.extend_from_slice(&emb);
        Ok(())
    };

    let n_msgs = msgs.len();
    for (mi, (role, content)) in msgs.iter().enumerate() {
        if role == "tool" {
            let prev_is_tool = mi > 0 && msgs[mi - 1].0 == "tool";
            let next_is_tool = mi + 1 < n_msgs && msgs[mi + 1].0 == "tool";
            if !prev_is_tool {
                if let Some(id) = im_start_id {
                    push_one(&mut tokens, &mut pos_thw, &mut cur_p, id);
                } else {
                    let ids = tokenizer.encode("<|im_start|>");
                    push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &ids);
                }
                let r_ids = tokenizer.encode_literal("user");
                push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &r_ids);
            }
            let mut open_ids = Vec::new();
            encode_qwen_specials_safe(tokenizer, "\n<tool_response>\n", &mut open_ids);
            push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &open_ids);

            // Injection-safe & multimodal-aware tool_response body:
            // - Untrusted tool output is encoded literally (never injecting special tags like <tool_call> or </tool_response>)
            // - Embedded screenshots (Computer-Use / Browser-Use) get full 3D M-RoPE coordinates inside <tool_response>!
            let parts: Vec<&str> = content.split(IMAGE_PLACEHOLDER).collect();
            for (pi, seg) in parts.iter().enumerate() {
                if !seg.is_empty() {
                    let seg_ids = tokenizer.encode_literal(seg);
                    push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &seg_ids);
                }
                if pi + 1 < parts.len() && img_idx < images.len() {
                    push_image(&mut tokens, &mut pos_thw, &mut cur_p, &mut flat_embeds, &images[img_idx])?;
                    img_idx += 1;
                }
            }

            let mut close_ids = Vec::new();
            encode_qwen_specials_safe(tokenizer, "\n</tool_response>", &mut close_ids);
            push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &close_ids);
            if !next_is_tool {
                if let Some(id) = im_end_id {
                    push_one(&mut tokens, &mut pos_thw, &mut cur_p, id);
                } else {
                    let ids = tokenizer.encode("<|im_end|>");
                    push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &ids);
                }
                let nl_ids = tokenizer.encode_literal("\n");
                push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &nl_ids);
            }
            continue;
        }

        if let Some(id) = im_start_id {
            push_one(&mut tokens, &mut pos_thw, &mut cur_p, id);
        } else {
            let ids = tokenizer.encode("<|im_start|>");
            push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &ids);
        }
        let r_ids = tokenizer.encode_literal(role);
        push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &r_ids);
        let nl_ids = tokenizer.encode_literal("\n");
        push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &nl_ids);

        if role == "assistant" || role == "system" {
            let mut a_ids = Vec::new();
            encode_qwen_specials_safe(tokenizer, content, &mut a_ids);
            push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &a_ids);
        } else {
            let parts: Vec<&str> = content.split(IMAGE_PLACEHOLDER).collect();
            for (pi, seg) in parts.iter().enumerate() {
                if !seg.is_empty() {
                    let seg_ids = tokenizer.encode_literal(seg);
                    push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &seg_ids);
                }
                if pi + 1 < parts.len() && img_idx < images.len() {
                    push_image(&mut tokens, &mut pos_thw, &mut cur_p, &mut flat_embeds, &images[img_idx])?;
                    img_idx += 1;
                }
            }
        }
        if let Some(id) = im_end_id {
            push_one(&mut tokens, &mut pos_thw, &mut cur_p, id);
        } else {
            let ids = tokenizer.encode("<|im_end|>");
            push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &ids);
        }
        push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &nl_ids);
    }

    // If caller didn't put explicit placeholders in text, append any remaining images before assistant turn
    while img_idx < images.len() {
        push_image(&mut tokens, &mut pos_thw, &mut cur_p, &mut flat_embeds, &images[img_idx])?;
        img_idx += 1;
    }

    // Exact Swift-1.5-Qwen3.8-Flash-Next GGUF generation prompt:
    //   enable_thinking == true  -> `<|im_start|>assistant\n<think>\n`
    //   enable_thinking == false -> `<|im_start|>assistant\n<think>\n\n</think>\n\n`
    if let Some(id) = im_start_id {
        push_one(&mut tokens, &mut pos_thw, &mut cur_p, id);
    } else {
        let ids = tokenizer.encode("<|im_start|>");
        push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &ids);
    }
    let asst_ids = tokenizer.encode_literal("assistant\n");
    push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &asst_ids);
    if let (Some(ts), Some(te)) = (tokenizer.think_start_id, tokenizer.think_end_id) {
        if enable_thinking {
            push_one(&mut tokens, &mut pos_thw, &mut cur_p, ts);
            let nl = tokenizer.encode_literal("\n");
            push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &nl);
        } else {
            push_one(&mut tokens, &mut pos_thw, &mut cur_p, ts);
            let nl2 = tokenizer.encode_literal("\n\n");
            push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &nl2);
            push_one(&mut tokens, &mut pos_thw, &mut cur_p, te);
            push_text_toks(&mut tokens, &mut pos_thw, &mut cur_p, &nl2);
        }
    }

    if has_images {
        let delta = cur_p - (tokens.len() as i32);
        Ok((tokens, Some(flat_embeds), Some(pos_thw), delta))
    } else {
        Ok((tokens, None, None, 0))
    }
}

/// Backward-compatible wrapper (default `enable_thinking = true`, discards M-RoPE coordinates).
pub fn encode_multimodal_chat(
    tokenizer: &BpeTokenizer,
    cfg: &Qwen4ExpConfig,
    rt: &CudaRuntime,
    vision: Option<&Qwen3VlVisionEncoder>,
    msgs: &[(String, String)],
    images: &[RgbImage],
) -> Result<(Vec<u32>, Option<Vec<f32>>)> {
    let (toks, embeds, _, _) = encode_multimodal_chat_mrope(tokenizer, cfg, rt, vision, msgs, images, true)?;
    Ok((toks, embeds))
}

impl Qwen3VlVisionEncoder {
    pub fn auto_discover(model_path: &Path) -> Option<std::path::PathBuf> {
        if let Ok(p) = std::env::var("QD_MMPROJ") {
            let pb = std::path::PathBuf::from(p);
            if pb.is_file() { return Some(pb); }
        }
        let dir = if model_path.is_dir() { model_path } else { model_path.parent().unwrap_or(Path::new(".")) };
        let candidates = [
            dir.join("mmproj-Qwen3.8-Flash-Next-BF16.gguf"),
            dir.join("mmproj-Swift-1.5-Qwen3.8-Flash-Next-F16.gguf"),
            std::path::PathBuf::from("/data/models/qwen38-flash-next/mmproj-Qwen3.8-Flash-Next-BF16.gguf"),
        ];
        candidates.into_iter().find(|p| p.is_file())
    }

    pub fn load<P: AsRef<Path>>(rt: &CudaRuntime, gpu_slot: usize, mmproj_path: P) -> Result<Self> {
        let t0 = Instant::now();
        let arch = GgufArchive::open_paths(&[mmproj_path.as_ref().to_path_buf()], false)?;

        let get_u = |k: &str, def: usize| -> usize {
            arch.kv.get(k).and_then(|v| v.as_usize()).unwrap_or(def)
        };
        let get_f = |k: &str, def: f32| -> f32 {
            arch.kv.get(k).and_then(|v| v.as_f32()).unwrap_or(def)
        };

        let patch_size = get_u("clip.vision.patch_size", 16);
        let merge_size = get_u("clip.vision.spatial_merge_size", 2);
        let image_size = get_u("clip.vision.image_size", 768);
        let dim        = get_u("clip.vision.embedding_length", 1152);
        let ffn        = get_u("clip.vision.feed_forward_length", 4304);
        let n_blocks   = get_u("clip.vision.block_count", 27);
        let n_heads    = get_u("clip.vision.attention.head_count", 16);
        let proj_dim   = get_u("clip.vision.projection_dim", 2560);
        let eps        = get_f("clip.vision.attention.layer_norm_epsilon", 1e-6);
        let head_dim   = dim / n_heads;

        let upload_f32 = |name: &str| -> Result<*mut f32> {
            let info = arch.tensor_info(name).ok_or_else(|| QdError::Format(format!("mmproj missing {}", name)))?;
            let raw = arch.tensor_bytes(name)?;
            match info.dtype {
                TensorDType::F32 => {
                    let p = rt.malloc_gpu(gpu_slot, raw.len())?;
                    rt.upload_bytes(gpu_slot, p, raw, false)?;
                    Ok(p as *mut f32)
                }
                TensorDType::BF16 => {
                    let mut buf = Vec::with_capacity(raw.len() * 2);
                    for ch in raw.chunks_exact(2) {
                        let v = f32::from_bits((u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16);
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    let p = rt.malloc_gpu(gpu_slot, buf.len())?;
                    rt.upload_bytes(gpu_slot, p, &buf, false)?;
                    Ok(p as *mut f32)
                }
                dt => Err(QdError::Format(format!("Unsupported mmproj f32 tensor {} dtype {:?}", name, dt))),
            }
        };

        let upload_fp16 = |name: &str| -> Result<*mut c_void> {
            let info = arch.tensor_info(name).ok_or_else(|| QdError::Format(format!("mmproj missing {}", name)))?;
            let raw = arch.tensor_bytes(name)?;
            match info.dtype {
                TensorDType::F16 => {
                    let p = rt.malloc_gpu(gpu_slot, raw.len())?;
                    rt.upload_bytes(gpu_slot, p, raw, false)?;
                    Ok(p)
                }
                TensorDType::BF16 => {
                    let n_elems = raw.len() / 2;
                    let tmp = rt.malloc_gpu(gpu_slot, raw.len())?;
                    rt.upload_bytes(gpu_slot, tmp, raw, false)?;
                    let dst = rt.malloc_gpu(gpu_slot, raw.len())?;
                    rt.vit_bf16_to_fp16(gpu_slot, tmp, dst, n_elems)?;
                    rt.sync_gpu(gpu_slot)?;
                    rt.free_gpu(gpu_slot, tmp);
                    Ok(dst)
                }
                TensorDType::F32 => {
                    let n_elems = raw.len() / 4;
                    let mut f16_buf = vec![0u8; n_elems * 2];
                    for (i, ch) in raw.chunks_exact(4).enumerate() {
                        let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        let h = f32_to_f16_bits(v).to_le_bytes();
                        f16_buf[i * 2] = h[0];
                        f16_buf[i * 2 + 1] = h[1];
                    }
                    let p = rt.malloc_gpu(gpu_slot, f16_buf.len())?;
                    rt.upload_bytes(gpu_slot, p, &f16_buf, false)?;
                    Ok(p)
                }
                dt => Err(QdError::Format(format!("Unsupported mmproj weight {} dtype {:?}", name, dt))),
            }
        };

        // Precompute W_patch_sum = v.patch_embd.weight + v.patch_embd.weight.1 -> FP16 [1152, 768]!
        let pw0 = read_tensor_f32(&arch, "v.patch_embd.weight")?;
        let pw1 = read_tensor_f32(&arch, "v.patch_embd.weight.1").ok();
        let mut pw_f16 = vec![0u8; pw0.len() * 2];
        for i in 0..pw0.len() {
            let v0 = pw0[i];
            let v1 = pw1.as_ref().and_then(|v| v.get(i).copied()).unwrap_or(0.0);
            let h = f32_to_f16_bits(v0 + v1).to_le_bytes();
            pw_f16[i * 2] = h[0];
            pw_f16[i * 2 + 1] = h[1];
        }
        let patch_w_sum = rt.malloc_gpu(gpu_slot, pw_f16.len())?;
        rt.upload_bytes(gpu_slot, patch_w_sum, &pw_f16, false)?;
        let patch_b = upload_f32("v.patch_embd.bias")?;

        // Host copy of 48x48 position embeddings [2304 * 1152] for exact bilinear align_corners resize!
        let pos_embd_host = read_tensor_f32(&arch, "v.position_embd.weight")?;
        let n_pos_table = pos_embd_host.len() / dim;
        let pos_grid_side = (n_pos_table as f64).sqrt().round() as usize;

        let mut blocks = Vec::with_capacity(n_blocks);
        for l in 0..n_blocks {
            let p = format!("v.blk.{}", l);
            blocks.push(VitBlock {
                ln1_w: upload_f32(&format!("{}.ln1.weight", p))?,
                ln1_b: upload_f32(&format!("{}.ln1.bias", p))?,
                qkv_w: upload_fp16(&format!("{}.attn_qkv.weight", p))?,
                qkv_b: upload_f32(&format!("{}.attn_qkv.bias", p))?,
                out_w: upload_fp16(&format!("{}.attn_out.weight", p))?,
                out_b: upload_f32(&format!("{}.attn_out.bias", p))?,
                ln2_w: upload_f32(&format!("{}.ln2.weight", p))?,
                ln2_b: upload_f32(&format!("{}.ln2.bias", p))?,
                up_w:  upload_fp16(&format!("{}.ffn_up.weight", p))?,
                up_b:  upload_f32(&format!("{}.ffn_up.bias", p))?,
                dn_w:  upload_fp16(&format!("{}.ffn_down.weight", p))?,
                dn_b:  upload_f32(&format!("{}.ffn_down.bias", p))?,
            });
        }

        let post_ln_w = upload_f32("v.post_ln.weight")?;
        let post_ln_b = upload_f32("v.post_ln.bias")?;
        let mm0_w = upload_fp16("mm.0.weight")?;
        let mm0_b = upload_f32("mm.0.bias")?;
        let mm2_w = upload_fp16("mm.2.weight")?;
        let mm2_b = upload_f32("mm.2.bias")?;

        let patch_k = patch_size * patch_size * 3;
        let max_merged = MAX_VIT_PATCHES / (merge_size * merge_size);
        let merge_dim = dim * merge_size * merge_size;

        let d_patch_in = rt.malloc_gpu(gpu_slot, MAX_VIT_PATCHES * patch_k * 4)? as *mut f32;
        let d_pos_emb  = rt.malloc_gpu(gpu_slot, MAX_VIT_PATCHES * dim * 4)? as *mut f32;
        let d_pos_yx   = rt.malloc_gpu(gpu_slot, MAX_VIT_PATCHES * 2 * 4)? as *mut i32;
        let d_x        = rt.malloc_gpu(gpu_slot, MAX_VIT_PATCHES * dim * 4)? as *mut f32;
        let d_ln       = rt.malloc_gpu(gpu_slot, MAX_VIT_PATCHES * dim * 4)? as *mut f32;
        let d_qkv      = rt.malloc_gpu(gpu_slot, MAX_VIT_PATCHES * 3 * dim * 4)? as *mut f32;
        let d_qkv_fp16 = rt.malloc_gpu(gpu_slot, 3 * MAX_VIT_PATCHES * dim * 2)?;
        let d_attn_out = rt.malloc_gpu(gpu_slot, MAX_VIT_PATCHES * dim * 4)? as *mut f32;
        let d_ffn      = rt.malloc_gpu(gpu_slot, MAX_VIT_PATCHES * ffn * 4)? as *mut f32;
        let d_mm_mid   = rt.malloc_gpu(gpu_slot, max_merged * merge_dim * 4)? as *mut f32;
        let d_mm_out   = rt.malloc_gpu(gpu_slot, max_merged * proj_dim * 4)? as *mut f32;

        rt.sync_gpu(gpu_slot)?;
        eprintln!(
            "[QiangDong v1.0.0 Vision] Loaded Qwen3-VL ViT on GPU {} ({}L, dim={}, heads={}x{}, ffn={}, merger->{} | max {}px) in {:.2}s",
            gpu_slot, n_blocks, dim, n_heads, head_dim, ffn, proj_dim, image_size, t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            gpu_slot, patch_size, merge_size, image_size, dim, ffn, n_heads, head_dim, proj_dim, eps,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            pos_embd_host, pos_grid_side,
            patch_w_sum, patch_b, blocks, post_ln_w, post_ln_b, mm0_w, mm0_b, mm2_w, mm2_b,
            d_patch_in, d_pos_emb, d_pos_yx, d_x, d_ln, d_qkv, d_qkv_fp16, d_attn_out, d_ffn, d_mm_mid, d_mm_out,
        })
    }

    /// Encode an `RgbImage` into `(flat_embeddings [n_merged * 2560], n_merged_tokens)` on Volta HMMA.884!
    pub fn encode_image(&self, rt: &CudaRuntime, img: &RgbImage) -> Result<(Vec<f32>, usize)> {
        let (out, n_merged, _, _) = self.encode_image_grid(rt, img)?;
        Ok((out, n_merged))
    }

    /// Encode an `RgbImage` returning `(flat_embeddings [n_merged * 2560], n_merged_tokens, merged_h, merged_w)`
    /// for exact Qwen3-VL 3D Interleaved M-RoPE coordinate generation!
    pub fn encode_image_grid(&self, rt: &CudaRuntime, img: &RgbImage) -> Result<(Vec<f32>, usize, usize, usize)> {
        let t0 = Instant::now();
        let align = self.patch_size * self.merge_size; // 32
        let rs = img.resize_smart(align, self.image_size);
        let grid_w = rs.width / self.patch_size;
        let grid_h = rs.height / self.patch_size;
        let n_pos = grid_w * grid_h;
        let merge_sq = self.merge_size * self.merge_size;
        let n_merged = n_pos / merge_sq;
        if n_pos == 0 || n_pos > MAX_VIT_PATCHES {
            return Err(QdError::Format(format!("Image patch count {} out of range [1..{}]", n_pos, MAX_VIT_PATCHES)));
        }

        let ps = self.patch_size;
        let patch_k = ps * ps * 3;
        let mut patches = vec![0.0f32; n_pos * patch_k];
        let mut pos_emb = vec![0.0f32; n_pos * self.dim];
        let mut pos_yx = vec![0i32; n_pos * 2];

        let mw_cnt = grid_w / self.merge_size;
        let mh_cnt = grid_h / self.merge_size;
        let side = self.pos_grid_side;

        // Exact Qwen3-VL spatial-merge ordering: (my, mx, dy, dx)
        let mut p_idx = 0usize;
        for my in 0..mh_cnt {
            for mx in 0..mw_cnt {
                for dy in 0..self.merge_size {
                    for dx in 0..self.merge_size {
                        let gy = my * self.merge_size + dy;
                        let gx = mx * self.merge_size + dx;
                        pos_yx[p_idx * 2]     = gy as i32;
                        pos_yx[p_idx * 2 + 1] = gx as i32;

                        // Pack patch in GGML (px, py, c) layout: c * 256 + py * 16 + px
                        let p_base = p_idx * patch_k;
                        for py in 0..ps {
                            let iy = gy * ps + py;
                            for px in 0..ps {
                                let ix = gx * ps + px;
                                let src = (iy * rs.width + ix) * 3;
                                for c in 0..3 {
                                    let norm = (rs.data[src + c] as f32 / 255.0 - self.mean[c]) / self.std[c];
                                    patches[p_base + c * ps * ps + py * ps + px] = norm;
                                }
                            }
                        }

                        // Exact bilinear (align_corners=true) interpolation from 48x48 learned pos embeddings
                        let fy = if grid_h > 1 { (gy as f32) * ((side - 1) as f32) / ((grid_h - 1) as f32) } else { 0.0 };
                        let fx = if grid_w > 1 { (gx as f32) * ((side - 1) as f32) / ((grid_w - 1) as f32) } else { 0.0 };
                        let y0 = (fy.floor() as usize).min(side - 1);
                        let y1 = (y0 + 1).min(side - 1);
                        let wy = fy - (y0 as f32);
                        let x0 = (fx.floor() as usize).min(side - 1);
                        let x1 = (x0 + 1).min(side - 1);
                        let wx = fx - (x0 as f32);
                        let w00 = (1.0 - wy) * (1.0 - wx);
                        let w01 = (1.0 - wy) * wx;
                        let w10 = wy * (1.0 - wx);
                        let w11 = wy * wx;
                        let r00 = (y0 * side + x0) * self.dim;
                        let r01 = (y0 * side + x1) * self.dim;
                        let r10 = (y1 * side + x0) * self.dim;
                        let r11 = (y1 * side + x1) * self.dim;
                        let dst = &mut pos_emb[p_idx * self.dim..(p_idx + 1) * self.dim];
                        for d in 0..self.dim {
                            dst[d] = w00 * self.pos_embd_host[r00 + d]
                                   + w01 * self.pos_embd_host[r01 + d]
                                   + w10 * self.pos_embd_host[r10 + d]
                                   + w11 * self.pos_embd_host[r11 + d];
                        }
                        p_idx += 1;
                    }
                }
            }
        }

        let g = self.gpu_slot;
        rt.upload_bytes(g, self.d_patch_in as *mut c_void, unsafe {
            std::slice::from_raw_parts(patches.as_ptr() as *const u8, patches.len() * 4)
        }, false)?;
        rt.upload_bytes(g, self.d_pos_emb as *mut c_void, unsafe {
            std::slice::from_raw_parts(pos_emb.as_ptr() as *const u8, pos_emb.len() * 4)
        }, false)?;
        rt.upload_bytes(g, self.d_pos_yx as *mut c_void, unsafe {
            std::slice::from_raw_parts(pos_yx.as_ptr() as *const u8, pos_yx.len() * 4)
        }, false)?;

        // 1. Patch Embedding + Bias + Bilinear 2D Position Embedding
        rt.vit_linear_fp16_f32(g, self.patch_w_sum, self.patch_b, self.d_patch_in, self.d_x, n_pos, self.dim, patch_k)?;
        rt.vit_add_residual_f32(g, self.d_x, self.d_pos_emb, n_pos * self.dim)?;

        // 2. 27-Layer ViT Transformer with 2D Vision RoPE + v9.0 In-Place FP16 HMMA.884 Attention + Fused Epilogues!
        for blk in &self.blocks {
            rt.vit_layernorm_f32(g, self.d_x, blk.ln1_w, blk.ln1_b, self.d_ln, n_pos, self.dim, self.eps)?;
            rt.vit_linear_fp16_f32(g, blk.qkv_w, blk.qkv_b, self.d_ln, self.d_qkv, n_pos, 3 * self.dim, self.dim)?;
            rt.vit_mha_2d_rope(g, self.d_qkv, self.d_pos_yx, self.d_qkv_fp16, self.d_attn_out, n_pos, self.n_heads, self.head_dim)?;
            // Fused Out-Linear + Bias + Residual into d_x!
            rt.vit_linear_fused_fp16_f32(g, blk.out_w, blk.out_b, self.d_attn_out, self.d_ln, self.d_x, false, n_pos, self.dim, self.dim)?;

            rt.vit_layernorm_f32(g, self.d_x, blk.ln2_w, blk.ln2_b, self.d_ln, n_pos, self.dim, self.eps)?;
            // Fused FFN-Up + Bias + GELU!
            rt.vit_linear_fused_fp16_f32(g, blk.up_w, blk.up_b, self.d_ln, self.d_ffn, std::ptr::null_mut(), true, n_pos, self.ffn, self.dim)?;
            // Fused FFN-Down + Bias + Residual into d_x!
            rt.vit_linear_fused_fp16_f32(g, blk.dn_w, blk.dn_b, self.d_ffn, self.d_ln, self.d_x, false, n_pos, self.dim, self.ffn)?;
        }

        // 3. Post-LayerNorm + 2x2 Spatial Merger MLP (`mm.0` fused Bias+exact erf-GELU -> `mm.2` -> `[n_merged, 2560]`)
        rt.vit_layernorm_f32(g, self.d_x, self.post_ln_w, self.post_ln_b, self.d_ln, n_pos, self.dim, self.eps)?;
        let merge_dim = self.dim * merge_sq;
        rt.vit_linear_fused_erf_fp16_f32(g, self.mm0_w, self.mm0_b, self.d_ln, self.d_mm_mid, std::ptr::null_mut(), true, n_merged, merge_dim, merge_dim)?;
        rt.vit_linear_fp16_f32(g, self.mm2_w, self.mm2_b, self.d_mm_mid, self.d_mm_out, n_merged, self.proj_dim, merge_dim)?;

        let mut out = vec![0.0f32; n_merged * self.proj_dim];
        rt.download_f32(g, &mut out, self.d_mm_out)?;
        eprintln!(
            "[QiangDong v1.0.0 Vision] Encoded {}x{} -> {}x{} ({} patches -> {}x{}={} visual tokens) in {:.1} ms",
            img.width, img.height, rs.width, rs.height, n_pos, mh_cnt, mw_cnt, n_merged,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok((out, n_merged, mh_cnt, mw_cnt))
    }
}
