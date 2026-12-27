//! Zero-Copy NUMA-Resident PLE (Per-Layer Embedding / N-Gram) Lookup Table for Layer 1.
//! Directly reads GGML `IQ4_NL` / `Q8_0` / `F16` rows from `ple.gguf` mmap without copying 48 GB!

use qd_core::{Qwen4ExpConfig, TensorDType};
use qd_io::f16_to_f32;

const IQ4_NL_LUT: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
];

pub struct PleNgramTable<'a> {
    pub raw: &'a [u8],
    pub dtype: TensorDType,
    pub dim: usize,              // 160 per head
    pub total_rows: u64,         // 320,001,536
    pub row_bytes: usize,        // 90 bytes for 160-dim IQ4_NL
    pub ngram_size: usize,       // 3 (2-gram + 3-gram)
    pub heads_per_ngram: usize,  // 8 (16 heads -> 16 * 160 = 2560)
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl<'a> PleNgramTable<'a> {
    pub fn new(raw: &'a [u8], dtype: TensorDType, total_rows: u64, cfg: &Qwen4ExpConfig) -> Self {
        let dim = cfg.ple_dim;
        let row_bytes = dtype.row_bytes(dim);
        Self {
            raw,
            dtype,
            dim,
            total_rows,
            row_bytes,
            ngram_size: cfg.ple_ngram_size,
            heads_per_ngram: cfg.ple_heads_per_ngram,
            multipliers: cfg.ple_multipliers.clone(),
            head_offsets: cfg.ple_head_offsets.clone(),
            head_vocab_sizes: cfg.ple_head_vocab_sizes.clone(),
        }
    }

    /// Gather the 16-head × 160-dim = 2560-dim FP32 N-Gram embedding for token history ending at `tokens`.
    pub fn lookup_token(&self, prev2: u32, prev1: u32, curr: u32, out_2560: &mut [f32]) {
        let total_heads = self.head_offsets.len().min(self.head_vocab_sizes.len());
        if total_heads == 0 || out_2560.len() < total_heads * self.dim {
            out_2560.fill(0.0);
            return;
        }
        let m0 = self.multipliers.first().copied().unwrap_or(23_703_573_157_769);
        let m1 = self.multipliers.get(1).copied().unwrap_or(20_109_073_645_365);
        let m2 = self.multipliers.get(2).copied().unwrap_or(8_052_911_324_071);

        let h2_base = (curr as u64).wrapping_mul(m0) ^ (prev1 as u64).wrapping_mul(m1);
        let h3_base = h2_base ^ (prev2 as u64).wrapping_mul(m2);

        for h in 0..total_heads {
            let is_3gram = h >= self.heads_per_ngram;
            let salt = (h as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15);
            let hash = (if is_3gram { h3_base } else { h2_base }).wrapping_add(salt);
            let mod_sz = self.head_vocab_sizes[h].max(1);
            let row_idx = self.head_offsets[h] + (hash % mod_sz);
            let dst = &mut out_2560[h * self.dim..(h + 1) * self.dim];
            if row_idx < self.total_rows {
                self.dequant_row(row_idx as usize, dst);
            } else {
                dst.fill(0.0);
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
                // 32 elems / 18 bytes per block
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
