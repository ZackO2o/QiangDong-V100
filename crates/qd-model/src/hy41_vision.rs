//! QiangDong v1.0.0 — Native Clean-Room SigLIP2 27-Layer GPU Vision Encoder for `Hy4.1-flash` (`mmproj-Hy4.1-flash-Unbound-v1.0-BF16.gguf`)
//!
//! Full GGUF alignment: dynamic resolution `min_pixels=4096 .. max_pixels=4,194,304` (up to `2048×2048` = `16,384` patches -> `4,160` visual tokens!),
//! exact Catmull-Rom Bicubic resize, `128×128` bilinear pos-embd, `O(1)`-scratch (`~6 MiB`) Volta `HMMA.884` Tiled Flash-MHA,
//! RMS `mm.pre_norm`, `2×2` `mm.0`->GELU->`mm.2`->`3072` + `v.image_newline`, and exact 3D M-RoPE `[12, 10, 10]` `(t, h, w)` grid generation!

use crate::image::RgbImage;
use crate::vision::IMAGE_PLACEHOLDER;
use qd_core::{QdError, Result, TensorDType};
use qd_io::GgufArchive;
use qd_kernels::CudaRuntime;
use qd_tokenizer::{BpeTokenizer, Hy41ChatMessage};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::time::Instant;

const VIT_STRIPE_PATCHES: usize = 1024; // Fixed stripe for row-independent LN / QKV / FFN / Projector (~30 MiB!)
const MAX_HY41_PATCHES_CAP: usize = 16384; // Native GGUF 2048x2048 (128x128 patches -> 4096 merged + 64 newlines = 4160 tokens)

/// Multimodal prefill payload carrying flat visual embeddings + exact 3D M-RoPE `(t, h, w)` coordinates
/// (`hy_v4_flash.rope.dimension_sections = [12, 10, 10, 0]`) and post-prompt 1D `rope_delta`.
#[derive(Debug, Clone)]
pub struct Hy41MultimodalPayload {
    pub vis_embeds: Vec<f32>,
    /// Flat `[prompt_len * 3]` int32 `(t, h, w)` M-RoPE positions aligned 1-to-1 with `prompt_ids`.
    pub mrope_pos: Vec<i32>,
    /// Offset `next_text_pos - prompt_len` (<= 0) so decode tokens continue seamlessly from `pos + rope_delta`.
    pub rope_delta: i32,
}

struct SigLip2Block {
    ln1_w: *mut f32,
    ln1_b: *mut f32,
    q_w: *mut c_void, // FP16 [1152, 1152]
    q_b: *mut f32,
    k_w: *mut c_void,
    k_b: *mut f32,
    v_w: *mut c_void,
    v_b: *mut f32,
    out_w: *mut c_void,
    out_b: *mut f32,
    ln2_w: *mut f32,
    ln2_b: *mut f32,
    up_w: *mut c_void, // FP16 [4304, 1152]
    up_b: *mut f32,
    dn_w: *mut c_void, // FP16 [1152, 4304]
    dn_b: *mut f32,
}

unsafe impl Send for SigLip2Block {}
unsafe impl Sync for SigLip2Block {}

pub struct Hy41VisionEncoder {
    pub gpu_slot: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub dim: usize,
    pub ffn: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub proj_dim: usize,
    pub eps: f32,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pos_embd_host: Vec<f32>, // [16384 * 1152] (128x128 grid)
    pos_grid_side: usize,    // 128
    image_newline_host: Vec<f32>, // [3072]

    patch_w: *mut c_void, // FP16 [1152, 768]
    patch_b: *mut f32,    // F32 [1152]
    blocks: Vec<SigLip2Block>,
    mm_pre_norm_w: *mut f32, // F32 [1152] (RMSNorm!)
    mm0_w: *mut c_void,      // FP16 [4608, 4608]
    mm0_b: *mut f32,
    mm2_w: *mut c_void,      // FP16 [3072, 4608]
    mm2_b: *mut f32,

    // Fixed O(1) GPU Scratch (~36 MiB total, down from ~152 MiB! Supports ANY N up to 16,384 patches = 2048x2048!)
    d_patch_in: *mut f32,       // [VIT_STRIPE_PATCHES, 768]
    d_pos_emb: *mut f32,        // [VIT_STRIPE_PATCHES, 1152]
    d_ln: *mut f32,             // [VIT_STRIPE_PATCHES, 1152]
    d_mha_scratch: *mut c_void, // ~6 MiB fixed Tiled Flash-MHA scratch!
    d_ffn: *mut f32,            // [VIT_STRIPE_PATCHES, 4304]
    d_mm_in: *mut f32,          // [256, 4608]
    d_mm_mid: *mut f32,         // [256, 4608]
    d_mm_out: *mut f32,         // [256, 3072]
}

unsafe impl Send for Hy41VisionEncoder {}
unsafe impl Sync for Hy41VisionEncoder {}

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
    let mag = ((new_exp as u16) << 10).wrapping_add(round as u16);
    if mag >= 0x7C00 { sign | 0x7C00 } else { sign | mag }
}

fn read_tensor_f32(arch: &GgufArchive, name: &str) -> Result<Vec<f32>> {
    let info = arch.tensor_info(name).ok_or_else(|| QdError::Format(format!("Hy4.1 mmproj missing {}", name)))?;
    let raw = arch.tensor_bytes(name)?;
    match info.dtype {
        TensorDType::F32 => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        TensorDType::BF16 => Ok(raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()),
        dt => Err(QdError::Format(format!("Unsupported Hy4.1 mmproj tensor {} dtype {:?}", name, dt))),
    }
}

impl Hy41VisionEncoder {
    pub fn auto_discover(model_path: &Path) -> Option<PathBuf> {
        if let Ok(p) = std::env::var("QD_MMPROJ") {
            let pb = PathBuf::from(p);
            if pb.is_file() { return Some(pb); }
        }
        let dir = if model_path.is_dir() { model_path } else { model_path.parent().unwrap_or(Path::new(".")) };
        if let Ok(rd) = std::fs::read_dir(dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if let Some(nm) = p.file_name().and_then(|s| s.to_str()) {
                    let nl = nm.to_ascii_lowercase();
                    if nl.contains("mmproj") && nl.ends_with(".gguf") {
                        return Some(p);
                    }
                }
            }
        }
        None
    }

    pub fn load<P: AsRef<Path>>(rt: &CudaRuntime, gpu_slot: usize, mmproj_path: P) -> Result<Self> {
        let t0 = Instant::now();
        let arch = GgufArchive::open_paths(&[mmproj_path.as_ref().to_path_buf()], false)?;

        let get_u = |k: &str, def: usize| arch.kv.get(k).and_then(|v| v.as_usize()).unwrap_or(def);
        let get_f = |k: &str, def: f32| arch.kv.get(k).and_then(|v| v.as_f32()).unwrap_or(def);

        let patch_size = get_u("clip.vision.patch_size", 16);
        let merge_size = get_u("clip.vision.spatial_merge_size", 2);
        let dim = get_u("clip.vision.embedding_length", 1152);
        let ffn = get_u("clip.vision.feed_forward_length", 4304);
        let n_blocks = get_u("clip.vision.block_count", 27);
        let n_heads = get_u("clip.vision.attention.head_count", 16);
        let proj_dim = get_u("clip.vision.projection_dim", 3072);
        let eps = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5);
        let gguf_min_pixels = get_u("clip.vision.image_min_pixels", 4096).max(patch_size * merge_size * patch_size * merge_size);
        let min_pixels = std::env::var("QD_VISION_MIN_PIXELS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(gguf_min_pixels)
            .max(patch_size * merge_size * patch_size * merge_size);
        let gguf_max_pixels = get_u("clip.vision.image_max_pixels", 4_194_304);
        let max_pixels = std::env::var("QD_VISION_MAX_PIXELS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(gguf_max_pixels)
            .clamp(min_pixels, MAX_HY41_PATCHES_CAP * patch_size * patch_size);
        let head_dim = dim / n_heads;

        let upload_f32 = |name: &str| -> Result<*mut f32> {
            let v = read_tensor_f32(&arch, name)?;
            let p = rt.malloc_gpu(gpu_slot, v.len() * 4)?;
            rt.memcpy_h2d(gpu_slot, p, v.as_ptr() as *const c_void, v.len() * 4, false)?;
            Ok(p as *mut f32)
        };

        let upload_fp16 = |name: &str| -> Result<*mut c_void> {
            let info = arch.tensor_info(name).ok_or_else(|| QdError::Format(format!("mmproj missing {}", name)))?;
            let raw = arch.tensor_bytes(name)?;
            match info.dtype {
                TensorDType::BF16 => {
                    let n_el = raw.len() / 2;
                    let tmp = rt.malloc_gpu(gpu_slot, raw.len())?;
                    rt.memcpy_h2d(gpu_slot, tmp, raw.as_ptr() as *const c_void, raw.len(), false)?;
                    let dst = rt.malloc_gpu(gpu_slot, n_el * 2)?;
                    rt.vit_bf16_to_fp16(gpu_slot, tmp, dst, n_el)?;
                    rt.sync_gpu(gpu_slot)?;
                    rt.free_gpu(gpu_slot, tmp);
                    Ok(dst)
                }
                TensorDType::F32 => {
                    let mut h16 = Vec::with_capacity(raw.len() / 2);
                    for c in raw.chunks_exact(4) {
                        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        h16.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                    }
                    let dst = rt.malloc_gpu(gpu_slot, h16.len())?;
                    rt.memcpy_h2d(gpu_slot, dst, h16.as_ptr() as *const c_void, h16.len(), false)?;
                    Ok(dst)
                }
                TensorDType::F16 => {
                    let dst = rt.malloc_gpu(gpu_slot, raw.len())?;
                    rt.memcpy_h2d(gpu_slot, dst, raw.as_ptr() as *const c_void, raw.len(), false)?;
                    Ok(dst)
                }
                dt => Err(QdError::Format(format!("Unsupported mmproj weight {} dtype {:?}", name, dt))),
            }
        };

        let pos_embd_host = read_tensor_f32(&arch, "v.position_embd.weight")?;
        let n_pos = pos_embd_host.len() / dim;
        let pos_grid_side = (n_pos as f64).sqrt().round() as usize;
        let image_newline_host = read_tensor_f32(&arch, "v.image_newline")?;

        let patch_w = upload_fp16("v.patch_embd.weight")?;
        let patch_b = upload_f32("v.patch_embd.bias")?;
        let mm_pre_norm_w = upload_f32("mm.pre_norm.weight")?;
        let mm0_w = upload_fp16("mm.0.weight")?;
        let mm0_b = upload_f32("mm.0.bias")?;
        let mm2_w = upload_fp16("mm.2.weight")?;
        let mm2_b = upload_f32("mm.2.bias")?;

        let mut blocks = Vec::with_capacity(n_blocks);
        for l in 0..n_blocks {
            let p = format!("v.blk.{}", l);
            blocks.push(SigLip2Block {
                ln1_w: upload_f32(&format!("{}.ln1.weight", p))?,
                ln1_b: upload_f32(&format!("{}.ln1.bias", p))?,
                q_w: upload_fp16(&format!("{}.attn_q.weight", p))?,
                q_b: upload_f32(&format!("{}.attn_q.bias", p))?,
                k_w: upload_fp16(&format!("{}.attn_k.weight", p))?,
                k_b: upload_f32(&format!("{}.attn_k.bias", p))?,
                v_w: upload_fp16(&format!("{}.attn_v.weight", p))?,
                v_b: upload_f32(&format!("{}.attn_v.bias", p))?,
                out_w: upload_fp16(&format!("{}.attn_out.weight", p))?,
                out_b: upload_f32(&format!("{}.attn_out.bias", p))?,
                ln2_w: upload_f32(&format!("{}.ln2.weight", p))?,
                ln2_b: upload_f32(&format!("{}.ln2.bias", p))?,
                up_w: upload_fp16(&format!("{}.ffn_up.weight", p))?,
                up_b: upload_f32(&format!("{}.ffn_up.bias", p))?,
                dn_w: upload_fp16(&format!("{}.ffn_down.weight", p))?,
                dn_b: upload_f32(&format!("{}.ffn_down.bias", p))?,
            });
        }

        let alloc_f = |n: usize| -> Result<*mut f32> { Ok(rt.malloc_gpu(gpu_slot, n * 4)? as *mut f32) };
        // Fixed O(1) Tiled Flash-MHA scratch for BH=4, BQ=256, BK=512 (~4.5 MiB -> allocate 6 MiB safely!)
        let mha_bytes = 6 * 1024 * 1024usize;
        let d_mha_scratch = rt.malloc_gpu(gpu_slot, mha_bytes)?;
        let merged_stripe = VIT_STRIPE_PATCHES / (merge_size * merge_size);

        println!(
            "[QiangDong-Hy4.1] Loaded SigLIP2 Vision Encoder on GPU {} in {:.2}s ({}L, dim={}, merge={}x{}, proj={}, pos={}x{}, max_px={} Flash-MHA+Bicubic+3D-MRoPE)",
            gpu_slot, t0.elapsed().as_secs_f64(), n_blocks, dim, merge_size, merge_size, proj_dim, pos_grid_side, pos_grid_side, max_pixels
        );

        Ok(Self {
            gpu_slot,
            patch_size,
            merge_size,
            dim,
            ffn,
            n_heads,
            head_dim,
            proj_dim,
            eps,
            min_pixels,
            max_pixels,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            pos_embd_host,
            pos_grid_side,
            image_newline_host,
            patch_w,
            patch_b,
            blocks,
            mm_pre_norm_w,
            mm0_w,
            mm0_b,
            mm2_w,
            mm2_b,
            d_patch_in: alloc_f(VIT_STRIPE_PATCHES * 3 * patch_size * patch_size)?,
            d_pos_emb: alloc_f(VIT_STRIPE_PATCHES * dim)?,
            d_ln: alloc_f(VIT_STRIPE_PATCHES * dim)?,
            d_mha_scratch,
            d_ffn: alloc_f(VIT_STRIPE_PATCHES * ffn)?,
            d_mm_in: alloc_f(merged_stripe * dim * merge_size * merge_size)?,
            d_mm_mid: alloc_f(merged_stripe * dim * merge_size * merge_size)?,
            d_mm_out: alloc_f(merged_stripe * proj_dim)?,
        })
    }

    /// Encode an RGB image into `([n_vis_tokens, 3072], n_vis, mh, mw)` embeddings
    /// (including per-row `v.image_newline` and exact merged grid `(mh, mw)` for 3D M-RoPE!).
    pub fn encode_image_grid(&self, rt: &CudaRuntime, img: &RgbImage) -> Result<(Vec<f32>, usize, usize, usize)> {
        let g = self.gpu_slot;
        let ps = self.patch_size;
        let ms = self.merge_size;
        let align = ps * ms; // 32

        // Exact GGUF dynamic smart-resize within [min_pixels, max_pixels] aligned to 32px using Bicubic!
        let cur_px = (img.width.max(1) as f64) * (img.height.max(1) as f64);
        let mut scale = 1.0f64;
        if cur_px > self.max_pixels as f64 {
            scale = (self.max_pixels as f64 / cur_px).sqrt();
        } else if cur_px < self.min_pixels as f64 {
            scale = (self.min_pixels as f64 / cur_px).sqrt();
        }
        let max_patches = (self.max_pixels / (ps * ps)).min(MAX_HY41_PATCHES_CAP);
        let max_side = self.pos_grid_side * ps; // 2048
        let mut tw = (((img.width as f64 * scale) / align as f64).round() as usize).max(1) * align;
        let mut th = (((img.height as f64 * scale) / align as f64).round() as usize).max(1) * align;
        tw = tw.min(max_side);
        th = th.min(max_side);
        while (tw / ps) * (th / ps) > max_patches {
            if tw >= th && tw > align { tw -= align; } else if th > align { th -= align; } else { break; }
        }
        let resized = img.resize_bicubic(tw, th);
        let gw = tw / ps;
        let gh = th / ps;
        let n_patches = gh * gw;

        // 1. Extract patches in exact GGML conv2d order (c_rgb, dy, dx) for each patch (py, px)
        let pdim = 3 * ps * ps; // 768
        let mut patch_in = vec![0.0f32; n_patches * pdim];
        for py in 0..gh {
            for px in 0..gw {
                let dst = &mut patch_in[(py * gw + px) * pdim..(py * gw + px + 1) * pdim];
                for c in 0..3 {
                    let inv_s = 1.0f32 / (255.0 * self.std[c]);
                    let mu = self.mean[c] / self.std[c];
                    for dy in 0..ps {
                        let y = py * ps + dy;
                        for dx in 0..ps {
                            let x = px * ps + dx;
                            let pix = resized.data[(y * tw + x) * 3 + c] as f32;
                            dst[c * ps * ps + dy * ps + dx] = pix * inv_s - mu;
                        }
                    }
                }
            }
        }

        // 2. Exact Hy4.1-flash pixel-center bilinear interpolation of 128x128 position embeddings
        //    (`align_corners = False`, `sf = (target + 0.1) / n_grid`, `src = (pos + 0.5) / sf - 0.5`).
        let gs = self.pos_grid_side;
        let sx = (gw as f32 + 0.1f32) / (gs as f32);
        let sy = (gh as f32 + 0.1f32) / (gs as f32);
        let mut pos_emb = vec![0.0f32; n_patches * self.dim];
        for py in 0..gh {
            let fy = (py as f32 + 0.5f32) / sy - 0.5f32;
            let y0_i = fy.floor() as isize;
            let y0 = y0_i.clamp(0, (gs - 1) as isize) as usize;
            let y1 = (y0_i + 1).clamp(0, (gs - 1) as isize) as usize;
            let wy = (fy - y0 as f32).clamp(0.0, 1.0);
            for px in 0..gw {
                let fx = (px as f32 + 0.5f32) / sx - 0.5f32;
                let x0_i = fx.floor() as isize;
                let x0 = x0_i.clamp(0, (gs - 1) as isize) as usize;
                let x1 = (x0_i + 1).clamp(0, (gs - 1) as isize) as usize;
                let wx = (fx - x0 as f32).clamp(0.0, 1.0);
                let w00 = (1.0 - wy) * (1.0 - wx);
                let w01 = (1.0 - wy) * wx;
                let w10 = wy * (1.0 - wx);
                let w11 = wy * wx;
                let p00 = &self.pos_embd_host[(y0 * gs + x0) * self.dim..];
                let p01 = &self.pos_embd_host[(y0 * gs + x1) * self.dim..];
                let p10 = &self.pos_embd_host[(y1 * gs + x0) * self.dim..];
                let p11 = &self.pos_embd_host[(y1 * gs + x1) * self.dim..];
                let dst = &mut pos_emb[(py * gw + px) * self.dim..(py * gw + px + 1) * self.dim];
                for d in 0..self.dim {
                    dst[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
                }
            }
        }

        // Allocate transient per-image buffers sized exactly to `n_patches` (freed cleanly right after encoding!)
        let x_bytes = n_patches * self.dim * 4;
        let d_x = rt.malloc_gpu(g, x_bytes)? as *mut f32;
        let d_q = rt.malloc_gpu(g, x_bytes)? as *mut f32;
        let d_k = rt.malloc_gpu(g, x_bytes)? as *mut f32;
        let d_v = rt.malloc_gpu(g, x_bytes)? as *mut f32;
        let d_attn_out = rt.malloc_gpu(g, x_bytes)? as *mut f32;

        let run_res = (|| -> Result<(Vec<f32>, usize, usize, usize)> {
            // 3. Striped Patch Embedding + Position Embedding on GPU
            let mut off = 0usize;
            while off < n_patches {
                let s = (n_patches - off).min(VIT_STRIPE_PATCHES);
                let x_s = unsafe { d_x.add(off * self.dim) };
                rt.memcpy_h2d(g, self.d_patch_in as *mut c_void, patch_in[off * pdim..(off + s) * pdim].as_ptr() as *const c_void, s * pdim * 4, false)?;
                rt.memcpy_h2d(g, self.d_pos_emb as *mut c_void, pos_emb[off * self.dim..(off + s) * self.dim].as_ptr() as *const c_void, s * self.dim * 4, false)?;
                rt.vit_linear_fp16_f32(g, self.patch_w, self.patch_b, self.d_patch_in, x_s, s, self.dim, pdim)?;
                rt.vit_add_residual_f32(g, x_s, self.d_pos_emb, s * self.dim)?;
                off += s;
            }

            // 4. 27 SigLIP2 Transformer Blocks (Striped LN/QKV/Out/FFN + O(1)-Memory Volta Tiled Flash-MHA!)
            for blk in &self.blocks {
                let mut o = 0usize;
                while o < n_patches {
                    let s = (n_patches - o).min(VIT_STRIPE_PATCHES);
                    let x_s = unsafe { d_x.add(o * self.dim) };
                    let q_s = unsafe { d_q.add(o * self.dim) };
                    let k_s = unsafe { d_k.add(o * self.dim) };
                    let v_s = unsafe { d_v.add(o * self.dim) };
                    rt.vit_layernorm_f32(g, x_s, blk.ln1_w, blk.ln1_b, self.d_ln, s, self.dim, self.eps)?;
                    rt.vit_linear_fp16_f32(g, blk.q_w, blk.q_b, self.d_ln, q_s, s, self.dim, self.dim)?;
                    rt.vit_linear_fp16_f32(g, blk.k_w, blk.k_b, self.d_ln, k_s, s, self.dim, self.dim)?;
                    rt.vit_linear_fp16_f32(g, blk.v_w, blk.v_b, self.d_ln, v_s, s, self.dim, self.dim)?;
                    o += s;
                }
                rt.hy41_vit_mha_bidir(g, d_q, d_k, d_v, self.d_mha_scratch, d_attn_out, n_patches, self.n_heads, self.head_dim)?;
                let mut o2 = 0usize;
                while o2 < n_patches {
                    let s = (n_patches - o2).min(VIT_STRIPE_PATCHES);
                    let x_s = unsafe { d_x.add(o2 * self.dim) };
                    let ao_s = unsafe { d_attn_out.add(o2 * self.dim) };
                    rt.vit_linear_fused_erf_fp16_f32(g, blk.out_w, blk.out_b, ao_s, self.d_ln, x_s, false, s, self.dim, self.dim)?;
                    rt.vit_layernorm_f32(g, x_s, blk.ln2_w, blk.ln2_b, self.d_ln, s, self.dim, self.eps)?;
                    rt.vit_linear_fused_erf_fp16_f32(g, blk.up_w, blk.up_b, self.d_ln, self.d_ffn, std::ptr::null_mut(), true, s, self.ffn, self.dim)?;
                    rt.vit_linear_fused_erf_fp16_f32(g, blk.dn_w, blk.dn_b, self.d_ffn, self.d_ln, x_s, false, s, self.dim, self.ffn)?;
                    o2 += s;
                }
            }

            // 5. Striped RMSNorm `mm.pre_norm` -> host [n_patches, 1152]
            let mut h_norm = vec![0.0f32; n_patches * self.dim];
            let mut on = 0usize;
            while on < n_patches {
                let s = (n_patches - on).min(VIT_STRIPE_PATCHES);
                let x_s = unsafe { d_x.add(on * self.dim) };
                rt.hy41_rmsnorm(g, x_s, self.mm_pre_norm_w, self.d_ln, s, self.dim, self.eps)?;
                rt.memcpy_d2h(g, h_norm[on * self.dim..].as_mut_ptr() as *mut c_void, self.d_ln as *const c_void, s * self.dim * 4)?;
                on += s;
            }

            let mh = gh / ms;
            let mw = gw / ms;
            let n_merged = mh * mw;
            let merged_dim = self.dim * ms * ms; // 4608
            let mut h_merged = vec![0.0f32; n_merged * merged_dim];
            for my in 0..mh {
                for mx in 0..mw {
                    let dst = &mut h_merged[(my * mw + mx) * merged_dim..(my * mw + mx + 1) * merged_dim];
                    for c in 0..self.dim {
                        for dy in 0..ms {
                            let py = my * ms + dy;
                            for dx in 0..ms {
                                let px = mx * ms + dx;
                                dst[c * ms * ms + dy * ms + dx] = h_norm[(py * gw + px) * self.dim + c];
                            }
                        }
                    }
                }
            }

            // 6. Striped Projector MLP: `mm.0` (4608->4608) + GELU + `mm.2` (4608->3072)
            let merged_stripe = VIT_STRIPE_PATCHES / (ms * ms); // 256
            let mut proj_out = vec![0.0f32; n_merged * self.proj_dim];
            let mut om = 0usize;
            while om < n_merged {
                let s = (n_merged - om).min(merged_stripe);
                rt.memcpy_h2d(g, self.d_mm_in as *mut c_void, h_merged[om * merged_dim..(om + s) * merged_dim].as_ptr() as *const c_void, s * merged_dim * 4, false)?;
                rt.vit_linear_fused_erf_fp16_f32(g, self.mm0_w, self.mm0_b, self.d_mm_in, self.d_mm_mid, std::ptr::null_mut(), true, s, merged_dim, merged_dim)?;
                rt.vit_linear_fp16_f32(g, self.mm2_w, self.mm2_b, self.d_mm_mid, self.d_mm_out, s, self.proj_dim, merged_dim)?;
                rt.memcpy_d2h(g, proj_out[om * self.proj_dim..].as_mut_ptr() as *mut c_void, self.d_mm_out as *const c_void, s * self.proj_dim * 4)?;
                om += s;
            }

            // 7. Insert `v.image_newline` at the end of every merged row -> `mh * (mw + 1)` visual tokens!
            let n_vis = mh * (mw + 1);
            let mut final_emb = Vec::with_capacity(n_vis * self.proj_dim);
            for my in 0..mh {
                let row_start = my * mw * self.proj_dim;
                let row_end = (my + 1) * mw * self.proj_dim;
                final_emb.extend_from_slice(&proj_out[row_start..row_end]);
                final_emb.extend_from_slice(&self.image_newline_host);
            }
            Ok((final_emb, n_vis, mh, mw))
        })();

        let _ = rt.sync_gpu(g);
        rt.free_gpu(g, d_attn_out as *mut c_void);
        rt.free_gpu(g, d_v as *mut c_void);
        rt.free_gpu(g, d_k as *mut c_void);
        rt.free_gpu(g, d_q as *mut c_void);
        rt.free_gpu(g, d_x as *mut c_void);
        run_res
    }

    /// Encode an RGB image into `[n_vis_tokens, 3072]` embeddings (compat wrapper).
    pub fn encode_image(&self, rt: &CudaRuntime, img: &RgbImage) -> Result<(Vec<f32>, usize)> {
        let (emb, n_vis, _, _) = self.encode_image_grid(rt, img)?;
        Ok((emb, n_vis))
    }
}

/// Encode Hy4.1-flash multimodal chat messages (simple `(role, content)` wrapper).
pub fn encode_hy41_multimodal_chat(
    tokenizer: &BpeTokenizer,
    rt: &CudaRuntime,
    vision: Option<&Hy41VisionEncoder>,
    msgs: &[(String, String)],
    images: &[RgbImage],
    enable_thinking: bool,
) -> Result<(Vec<u32>, Option<Vec<f32>>)> {
    let rich: Vec<Hy41ChatMessage> = msgs
        .iter()
        .map(|(r, c)| Hy41ChatMessage {
            role: r.clone(),
            content: c.clone(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        })
        .collect();
    encode_hy41_multimodal_chat_rich(tokenizer, rt, vision, &rich, &[], images, enable_thinking)
}

/// Encode Hy4.1-flash rich multimodal + native tool-calling chat messages with exact 3D M-RoPE `(t, h, w)`
/// coordinates (`rope.dimension_sections = [12, 10, 10, 0]`) and flat visual embeddings `[total_vis_tokens * 3072]`.
pub fn encode_hy41_multimodal_chat_mrope(
    tokenizer: &BpeTokenizer,
    rt: &CudaRuntime,
    vision: Option<&Hy41VisionEncoder>,
    msgs: &[Hy41ChatMessage],
    tools_json: &[String],
    images: &[RgbImage],
    enable_thinking: bool,
) -> Result<(Vec<u32>, Option<Hy41MultimodalPayload>)> {
    if images.is_empty() {
        return Ok((tokenizer.encode_hy41_chat_rich(msgs, tools_json, true, enable_thinking), None));
    }
    let vis = vision.ok_or_else(|| QdError::Format("Hy4.1 SigLIP2 vision encoder (mmproj) not loaded".into()))?;
    let hy_start = tokenizer.token_to_id.get("<｜hy_start:opensource｜>").copied().unwrap_or(tokenizer.bos_id);
    let hy_mid = tokenizer.token_to_id.get("<｜hy_middle:opensource｜>").copied().unwrap_or(120_001);
    let hy_end = tokenizer.token_to_id.get("<｜hy_end:opensource｜>").copied().unwrap_or(tokenizer.eos_id);
    let think_open = tokenizer.token_to_id.get("<think:opensource>").copied().unwrap_or(120_029);
    let think_close = tokenizer.token_to_id.get("</think:opensource>").copied().unwrap_or(120_030);
    let reasoning_tok = tokenizer.token_to_id.get("<｜reasoning_mode:opensource｜>").copied();
    let img_start = tokenizer.token_to_id.get("<｜hy_image▁start:opensource｜>").copied().unwrap_or(120_118);
    let img_pad = tokenizer.token_to_id.get("<｜hy_image▁pad:opensource｜>").copied().unwrap_or(120_120);
    let img_end = tokenizer.token_to_id.get("<｜hy_image▁end:opensource｜>").copied().unwrap_or(120_119);
    let effort_str = if enable_thinking { "reasoning_effort:high" } else { "reasoning_effort:no_think" };
    let tools_block = BpeTokenizer::render_hy41_tools_block(tools_json);

    let mut out = Vec::new();
    let mut flat_embeds = Vec::new();
    let mut mrope_pos: Vec<i32> = Vec::new();
    let mut cur_t: i32 = 0;
    let mut img_idx = 0usize;

    let push_text_toks = |out: &mut Vec<u32>, mrope_pos: &mut Vec<i32>, cur_t: &mut i32, toks: &[u32]| {
        for &tk in toks {
            out.push(tk);
            mrope_pos.push(*cur_t);
            mrope_pos.push(*cur_t);
            mrope_pos.push(*cur_t);
            *cur_t += 1;
        }
    };

    let has_leading_sys = msgs.first().map(|m| m.role == "system").unwrap_or(false);
    if !has_leading_sys {
        let mut sys_toks = vec![hy_start];
        sys_toks.extend(tokenizer.encode_literal("system"));
        sys_toks.push(hy_mid);
        if !tools_block.is_empty() {
            tokenizer.encode_hy41_text_with_specials(&tools_block, &mut sys_toks);
        }
        if let Some(rtok) = reasoning_tok { sys_toks.push(rtok); }
        sys_toks.extend(tokenizer.encode_literal(effort_str));
        sys_toks.push(hy_end);
        push_text_toks(&mut out, &mut mrope_pos, &mut cur_t, &sys_toks);
    }

    let preserved_thinking = !tools_json.is_empty();
    let last_user_idx = msgs.iter().rposition(|m| m.role == "user").unwrap_or(0);
    let mut i = 0usize;
    while i < msgs.len() {
        let msg = &msgs[i];
        if msg.role == "tool" {
            let mut t_toks = vec![hy_start];
            t_toks.extend(tokenizer.encode_literal("tool"));
            t_toks.push(hy_mid);
            while i < msgs.len() && msgs[i].role == "tool" {
                let wrapped = format!("<tool_response:opensource>{}</tool_response:opensource>", msgs[i].content);
                tokenizer.encode_hy41_text_with_specials(&wrapped, &mut t_toks);
                i += 1;
            }
            t_toks.push(hy_end);
            push_text_toks(&mut out, &mut mrope_pos, &mut cur_t, &t_toks);
            continue;
        }
        let mut hdr = vec![hy_start];
        hdr.extend(tokenizer.encode_literal(&msg.role));
        hdr.push(hy_mid);
        push_text_toks(&mut out, &mut mrope_pos, &mut cur_t, &hdr);
        if msg.role == "system" {
            let mut s_toks = Vec::new();
            if i == 0 && !tools_block.is_empty() {
                tokenizer.encode_hy41_text_with_specials(&tools_block, &mut s_toks);
                if !msg.content.is_empty() {
                    s_toks.extend(tokenizer.encode_literal("\n\n"));
                }
            }
            s_toks.extend(tokenizer.encode_literal(&msg.content));
            if i == 0 {
                if let Some(rtok) = reasoning_tok { s_toks.push(rtok); }
                s_toks.extend(tokenizer.encode_literal(effort_str));
            }
            s_toks.push(hy_end);
            push_text_toks(&mut out, &mut mrope_pos, &mut cur_t, &s_toks);
        } else if msg.role == "assistant" {
            let mut a_toks = vec![think_open];
            if enable_thinking && (preserved_thinking || i > last_user_idx) {
                if let Some(ref r) = msg.reasoning {
                    if !r.is_empty() {
                        a_toks.extend(tokenizer.encode_literal(r));
                    }
                }
            }
            a_toks.push(think_close);
            if !msg.content.is_empty() {
                a_toks.extend(tokenizer.encode_literal(&msg.content));
            }
            if !msg.tool_calls.is_empty() {
                let tc_str = BpeTokenizer::format_hy41_tool_calls(&msg.tool_calls);
                tokenizer.encode_hy41_text_with_specials(&tc_str, &mut a_toks);
            }
            a_toks.push(hy_end);
            push_text_toks(&mut out, &mut mrope_pos, &mut cur_t, &a_toks);
        } else {
            let parts: Vec<&str> = msg.content.split(IMAGE_PLACEHOLDER).collect();
            for (pi, seg) in parts.iter().enumerate() {
                if !seg.is_empty() {
                    let st = tokenizer.encode_literal(seg);
                    push_text_toks(&mut out, &mut mrope_pos, &mut cur_t, &st);
                }
                if pi + 1 < parts.len() && img_idx < images.len() {
                    let (emb, n_vis, mh, mw) = vis.encode_image_grid(rt, &images[img_idx])?;
                    push_text_toks(&mut out, &mut mrope_pos, &mut cur_t, &[img_start]);
                    let base = cur_t;
                    for r in 0..mh {
                        for c in 0..(mw + 1) {
                            out.push(img_pad);
                            mrope_pos.push(base);
                            mrope_pos.push(base + r as i32);
                            mrope_pos.push(base + c as i32);
                        }
                    }
                    debug_assert_eq!(mh * (mw + 1), n_vis);
                    cur_t = base + (mh.max(mw + 1) as i32);
                    push_text_toks(&mut out, &mut mrope_pos, &mut cur_t, &[img_end]);
                    flat_embeds.extend_from_slice(&emb);
                    img_idx += 1;
                }
            }
            push_text_toks(&mut out, &mut mrope_pos, &mut cur_t, &[hy_end]);
        }
        i += 1;
    }

    while img_idx < images.len() {
        let (emb, n_vis, mh, mw) = vis.encode_image_grid(rt, &images[img_idx])?;
        let mut u_toks = vec![hy_start];
        u_toks.extend(tokenizer.encode_literal("user"));
        u_toks.push(hy_mid);
        u_toks.push(img_start);
        push_text_toks(&mut out, &mut mrope_pos, &mut cur_t, &u_toks);
        let base = cur_t;
        for r in 0..mh {
            for c in 0..(mw + 1) {
                out.push(img_pad);
                mrope_pos.push(base);
                mrope_pos.push(base + r as i32);
                mrope_pos.push(base + c as i32);
            }
        }
        debug_assert_eq!(mh * (mw + 1), n_vis);
        cur_t = base + (mh.max(mw + 1) as i32);
        push_text_toks(&mut out, &mut mrope_pos, &mut cur_t, &[img_end, hy_end]);
        flat_embeds.extend_from_slice(&emb);
        img_idx += 1;
    }

    let mut tail = vec![hy_start];
    tail.extend(tokenizer.encode_literal("assistant"));
    tail.push(hy_mid);
    tail.push(think_open);
    if !enable_thinking {
        tail.push(think_close);
    }
    push_text_toks(&mut out, &mut mrope_pos, &mut cur_t, &tail);
    let rope_delta = cur_t - (out.len() as i32);
    Ok((out, Some(Hy41MultimodalPayload { vis_embeds: flat_embeds, mrope_pos, rope_delta })))
}

/// Legacy compatibility wrapper returning flat embeddings only.
pub fn encode_hy41_multimodal_chat_rich(
    tokenizer: &BpeTokenizer,
    rt: &CudaRuntime,
    vision: Option<&Hy41VisionEncoder>,
    msgs: &[Hy41ChatMessage],
    tools_json: &[String],
    images: &[RgbImage],
    enable_thinking: bool,
) -> Result<(Vec<u32>, Option<Vec<f32>>)> {
    let (toks, mm) = encode_hy41_multimodal_chat_mrope(tokenizer, rt, vision, msgs, tools_json, images, enable_thinking)?;
    Ok((toks, mm.map(|p| p.vis_embeds)))
}
