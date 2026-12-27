//! QiangDong v1.0.0 — Zero-Copy RAM-Resident 4-Layer Engram N-Gram Table for `hy_v4_flash`.
//! Reads GGML `IQ4_NL` / `Q8_0` / `F16` / `F32` rows directly from the 33.2 GiB mmap'd Engram shard
//! (kept warm in our 256 GB Dual-NUMA DDR3 page cache -> 0 SSD latency, <15 us/token!).

use qd_core::{Hy41Config, TensorDType};
use qd_io::f16_to_f32;
use std::sync::Mutex;

const IQ4_NL_LUT: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
];

/// QiangDong v1.0.0: Per-Module Direct-Mapped FP32 Hot-Row Cache for RAM-IQ4_NL Engram Tables.
/// 32,768 slots x 4 modules = 131,072 cached 96-dim FP32 rows (~51.3 MiB in 256 GB Host RAM):
/// skips redundant `IQ4_NL` LUT dequantization on hot punctuation, Chinese n-grams, and code syntax!
const ENGRAM_CACHE_SLOTS: usize = 32_768;
const ENGRAM_CACHE_MASK: usize = ENGRAM_CACHE_SLOTS - 1;

pub struct EngramModuleCache {
    tags: Vec<u64>,   // 0 = empty, else row_idx + 1
    data: Vec<f32>,   // [ENGRAM_CACHE_SLOTS * 96]
}

impl EngramModuleCache {
    pub fn new(head_dim: usize) -> Self {
        Self {
            tags: vec![0u64; ENGRAM_CACHE_SLOTS],
            data: vec![0.0f32; ENGRAM_CACHE_SLOTS * head_dim],
        }
    }
}

pub struct EngramHotCache {
    pub modules: Vec<Mutex<EngramModuleCache>>,
    pub head_dim: usize,
}

impl EngramHotCache {
    pub fn new(n_modules: usize, head_dim: usize) -> Self {
        Self {
            modules: (0..n_modules).map(|_| Mutex::new(EngramModuleCache::new(head_dim))).collect(),
            head_dim,
        }
    }
}

pub struct Hy41EngramTable<'a> {
    pub raw: &'a [u8],
    pub dtype: TensorDType,
    pub head_dim: usize,            // 96
    pub total_rows: u64,            // 660,006,416
    pub row_bytes: usize,           // 54 bytes for 96-dim IQ4_NL (3 * 18)
    pub ngram_size: usize,          // 3 (2-gram + 3-gram)
    pub heads_per_ngram: usize,     // 8
    pub n_cols: usize,              // 16 (16 * 96 = 1536)
    pub n_modules: usize,           // 4 (layers [1, 11, 21, 31])
    pub multipliers: &'a [u64],     // 4 * 3 = 12 (zero-copy borrow!)
    pub head_offsets: &'a [u32],    // 4 * 16 = 64
    pub head_vocab_sizes: &'a [u32],// 4 * 16 = 64
    pub pad_mapped: i64,
    pub token_map: &'a [i32],       // 120,832 entries (zero-copy borrow -> 0 clone/step!)
}

impl<'a> Hy41EngramTable<'a> {
    pub fn new(raw: &'a [u8], dtype: TensorDType, total_rows: u64, cfg: &'a Hy41Config) -> Self {
        let head_dim = cfg.ple_head_dim;
        let row_bytes = dtype.row_bytes(head_dim);
        let n_cols = cfg.ple_n_cols();
        let pad_mapped = cfg
            .engram_token_map
            .get(cfg.engram_pad_id as usize)
            .copied()
            .unwrap_or(0) as i64;
        Self {
            raw,
            dtype,
            head_dim,
            total_rows,
            row_bytes,
            ngram_size: cfg.ple_ngram_size,
            heads_per_ngram: cfg.ple_heads_per_ngram,
            n_cols,
            n_modules: cfg.ple_layers.len(),
            multipliers: &cfg.ple_multipliers,
            head_offsets: &cfg.ple_head_offsets,
            head_vocab_sizes: &cfg.ple_head_vocab_sizes,
            pad_mapped,
            token_map: &cfg.engram_token_map,
        }
    }

    /// Gather `m` tokens into caller-provided `out_rows` & `out_valid` using the direct-mapped FP32 hot-row cache.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_batch_cached(
        &self,
        mod_idx: usize,
        seq_tokens: &[i32],
        start_pos: usize,
        m: usize,
        out_rows: &mut [f32],
        out_valid: &mut [f32],
        cache: Option<&EngramHotCache>,
    ) {
        if m >= 64 || cache.is_none() || mod_idx >= self.n_modules {
            self.gather_batch(mod_idx, seq_tokens, start_pos, m, out_rows, out_valid);
            return;
        }
        let Some(hc) = cache else {
            self.gather_batch(mod_idx, seq_tokens, start_pos, m, out_rows, out_valid);
            return;
        };
        let Ok(mut mc) = hc.modules[mod_idx].lock() else {
            self.gather_batch(mod_idx, seq_tokens, start_pos, m, out_rows, out_valid);
            return;
        };
        let n_cols = self.n_cols;
        let mult = &self.multipliers[mod_idx * self.ngram_size..(mod_idx + 1) * self.ngram_size];
        let primes = &self.head_vocab_sizes[mod_idx * self.n_cols..(mod_idx + 1) * self.n_cols];
        let offs = &self.head_offsets[mod_idx * self.n_cols..(mod_idx + 1) * self.n_cols];
        let mut toks = [0u64; 8];
        let ng = self.ngram_size.min(8);
        let hd = self.head_dim;

        for i in 0..m {
            let pos = start_pos + i;
            let raw_t0 = seq_tokens.get(pos).copied().unwrap_or(-1);
            let c0 = self.canonical_id(raw_t0);
            let dead = c0 < 0;
            toks[0] = (if dead { self.pad_mapped } else { c0 }) as u64;
            for s in 1..ng {
                let cs = if pos >= s {
                    let rt = seq_tokens.get(pos - s).copied().unwrap_or(-1);
                    self.canonical_id(rt)
                } else {
                    -1
                };
                toks[s] = (if cs < 0 { self.pad_mapped } else { cs }) as u64;
            }
            let mut rolling = toks[0].wrapping_mul(mult[0]);
            for o in 1..ng {
                rolling ^= toks[o].wrapping_mul(mult[o]);
                for h in 0..self.heads_per_ngram {
                    let col = (o - 1) * self.heads_per_ngram + h;
                    let prime = primes[col].max(1) as u64;
                    let row_idx = (rolling % prime) + (offs[col] as u64);
                    out_valid[i * n_cols + col] = if dead { 0.0 } else { 1.0 };
                    let dst_off = (i * n_cols + col) * hd;
                    let dst = &mut out_rows[dst_off..dst_off + hd];
                    if !dead && row_idx < self.total_rows {
                        let tag = row_idx + 1;
                        let slot = (row_idx.wrapping_mul(0x9e3779b97f4a7c15) >> 49) as usize & ENGRAM_CACHE_MASK;
                        let c_off = slot * hd;
                        if mc.tags[slot] == tag {
                            dst.copy_from_slice(&mc.data[c_off..c_off + hd]);
                        } else {
                            self.dequant_row(row_idx as usize, dst);
                            mc.tags[slot] = tag;
                            mc.data[c_off..c_off + hd].copy_from_slice(dst);
                        }
                    } else {
                        dst.fill(0.0);
                    }
                }
            }
        }
    }

    /// Gather a single Engram module `mod_idx` (`0..4`) with optional direct-mapped FP32 hot-row cache
    /// (for decode & small verify batches `m < 64`, avoids redundant IQ4_NL LUT decode on hot n-grams!).
    pub fn gather_single_module_cached(
        &self,
        mod_idx: usize,
        seq_tokens: &[i32],
        start_pos: usize,
        m: usize,
        cache: Option<&EngramHotCache>,
    ) -> (Vec<f32>, Vec<f32>) {
        if m >= 64 || cache.is_none() || mod_idx >= self.n_modules {
            return self.gather_single_module(mod_idx, seq_tokens, start_pos, m);
        }
        let n_cols = self.n_cols;
        let row_dim = n_cols * self.head_dim;
        let mut rows = vec![0.0f32; m * row_dim];
        let mut valid = vec![0.0f32; m * n_cols];
        self.gather_batch_cached(mod_idx, seq_tokens, start_pos, m, &mut rows, &mut valid, cache);
        (rows, valid)
    }

    /// Gather a single Engram module `mod_idx` (`0..4`), parallelizing across 4 threads when `m >= 64`.
    pub fn gather_single_module(
        &self,
        mod_idx: usize,
        seq_tokens: &[i32],
        start_pos: usize,
        m: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let n_cols = self.n_cols;
        let row_dim = n_cols * self.head_dim;
        let mut rows = vec![0.0f32; m * row_dim];
        let mut valid = vec![0.0f32; m * n_cols];
        if m < 64 {
            self.gather_batch(mod_idx, seq_tokens, start_pos, m, &mut rows, &mut valid);
            return (rows, valid);
        }
        let splits = 4usize;
        let chunk = (m + splits - 1) / splits;
        std::thread::scope(|s| {
            let mut r_rest = rows.as_mut_slice();
            let mut v_rest = valid.as_mut_slice();
            for k in 0..splits {
                let i0 = k * chunk;
                if i0 >= m { break; }
                let cm = (m - i0).min(chunk);
                let (r_slice, r_next) = r_rest.split_at_mut(cm * row_dim);
                let (v_slice, v_next) = v_rest.split_at_mut(cm * n_cols);
                r_rest = r_next;
                v_rest = v_next;
                s.spawn(move || {
                    self.gather_batch(mod_idx, seq_tokens, start_pos + i0, cm, r_slice, v_slice);
                });
            }
        });
        (rows, valid)
    }

    /// Parallel multi-module Engram gather using up to 16 CPU threads on Dual-Socket Xeon for large prefill chunks!
    pub fn gather_all_modules(
        &self,
        seq_tokens: &[i32],
        start_pos: usize,
        m: usize,
    ) -> Vec<(Vec<f32>, Vec<f32>)> {
        let n_cols = self.n_cols;
        let row_dim = n_cols * self.head_dim;
        let mut results: Vec<(Vec<f32>, Vec<f32>)> = (0..self.n_modules)
            .map(|_| (vec![0.0f32; m * row_dim], vec![0.0f32; m * n_cols]))
            .collect();

        if m < 16 {
            for (e, (rows, valid)) in results.iter_mut().enumerate() {
                self.gather_batch(e, seq_tokens, start_pos, m, rows, valid);
            }
            return results;
        }

        // Split each of the 4 modules into 4 token slices -> 16 parallel workers across Dual-Socket Xeon!
        let splits = if m >= 64 { 4usize } else { 1usize };
        std::thread::scope(|s| {
            for (e, (rows, valid)) in results.iter_mut().enumerate() {
                let chunk = (m + splits - 1) / splits;
                let mut r_rest = rows.as_mut_slice();
                let mut v_rest = valid.as_mut_slice();
                for k in 0..splits {
                    let i0 = k * chunk;
                    if i0 >= m { break; }
                    let cm = (m - i0).min(chunk);
                    let (r_slice, r_next) = r_rest.split_at_mut(cm * row_dim);
                    let (v_slice, v_next) = v_rest.split_at_mut(cm * n_cols);
                    r_rest = r_next;
                    v_rest = v_next;
                    s.spawn(move || {
                        self.gather_batch(e, seq_tokens, start_pos + i0, cm, r_slice, v_slice);
                    });
                }
            }
        });
        results
    }

    #[inline]
    fn canonical_id(&self, tok: i32) -> i64 {
        if tok < 0 || (tok as usize) >= self.token_map.len() {
            -1
        } else {
            self.token_map[tok as usize] as i64
        }
    }

    /// Gather all `n_cols * head_dim` (= 1536) floats + `n_cols` (= 16) validity flags
    /// for a batch of `M` tokens at Engram module `mod_idx` (`0..4` for layers `[1, 11, 21, 31]`).
    /// `history` contains all tokens of the sequence up to `start_pos + M`, or for image slots `-1`.
    pub fn gather_batch(
        &self,
        mod_idx: usize,
        seq_tokens: &[i32],
        start_pos: usize,
        m: usize,
        out_rows: &mut [f32],  // [M * n_cols * head_dim]
        out_valid: &mut [f32], // [M * n_cols]
    ) {
        if mod_idx >= self.n_modules || self.n_cols == 0 {
            out_rows.fill(0.0);
            out_valid.fill(0.0);
            return;
        }
        let mult = &self.multipliers[mod_idx * self.ngram_size..(mod_idx + 1) * self.ngram_size];
        let primes = &self.head_vocab_sizes[mod_idx * self.n_cols..(mod_idx + 1) * self.n_cols];
        let offs = &self.head_offsets[mod_idx * self.n_cols..(mod_idx + 1) * self.n_cols];

        let mut toks = [0u64; 8];
        let ng = self.ngram_size.min(8);

        for i in 0..m {
            let pos = start_pos + i;
            let raw_t0 = seq_tokens.get(pos).copied().unwrap_or(-1);
            let c0 = self.canonical_id(raw_t0);
            let dead = c0 < 0;
            toks[0] = (if dead { self.pad_mapped } else { c0 }) as u64;

            for s in 1..ng {
                let cs = if pos >= s {
                    let rt = seq_tokens.get(pos - s).copied().unwrap_or(-1);
                    self.canonical_id(rt)
                } else {
                    -1
                };
                toks[s] = (if cs < 0 { self.pad_mapped } else { cs }) as u64;
            }

            let mut rolling = toks[0].wrapping_mul(mult[0]);
            for o in 1..ng {
                rolling ^= toks[o].wrapping_mul(mult[o]);
                for h in 0..self.heads_per_ngram {
                    let col = (o - 1) * self.heads_per_ngram + h;
                    let prime = primes[col].max(1) as u64;
                    let row_idx = (rolling % prime) + (offs[col] as u64);
                    out_valid[i * self.n_cols + col] = if dead { 0.0 } else { 1.0 };
                    let dst_off = (i * self.n_cols + col) * self.head_dim;
                    let dst = &mut out_rows[dst_off..dst_off + self.head_dim];
                    if !dead && row_idx < self.total_rows {
                        self.dequant_row(row_idx as usize, dst);
                    } else {
                        dst.fill(0.0);
                    }
                }
            }
        }
    }

    #[inline]
    fn dequant_row(&self, row_idx: usize, dst: &mut [f32]) {
        let off = row_idx * self.row_bytes;
        if off + self.row_bytes > self.raw.len() {
            dst.fill(0.0);
            return;
        }
        let src = &self.raw[off..off + self.row_bytes];
        match self.dtype {
            TensorDType::IQ4NL => {
                for (b, blk) in src.chunks_exact(18).enumerate() {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let base = b * 32;
                    for i in 0..16 {
                        let q = blk[2 + i];
                        dst[base + i] = d * (IQ4_NL_LUT[(q & 0x0F) as usize] as f32);
                        dst[base + 16 + i] = d * (IQ4_NL_LUT[(q >> 4) as usize] as f32);
                    }
                }
            }
            TensorDType::Q8_0 => {
                for (b, blk) in src.chunks_exact(34).enumerate() {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let base = b * 32;
                    for i in 0..32 {
                        dst[base + i] = d * ((blk[2 + i] as i8) as f32);
                    }
                }
            }
            TensorDType::F16 => {
                for (i, ch) in src.chunks_exact(2).enumerate() {
                    dst[i] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                }
            }
            TensorDType::F32 => {
                for (i, ch) in src.chunks_exact(4).enumerate() {
                    dst[i] = f32::from_le_bytes(ch.try_into().unwrap());
                }
            }
            _ => dst.fill(0.0),
        }
    }
}
