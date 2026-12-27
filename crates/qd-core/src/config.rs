//! Exact architectural configuration for Qwen3.8-Flash-Next / Swift-1.5-Qwen3.8-Flash-Next (`qwen4exp`).

#[derive(Debug, Clone)]
pub struct Qwen4ExpConfig {
    pub name: String,
    pub architecture: String,
    pub block_count: usize,             // 48 (36 GDN + 12 QSA)
    pub context_length: usize,          // 262144 (524288 with YaRN 2x)
    pub embedding_length: usize,        // 2560
    pub head_count: usize,              // 24
    pub head_count_kv: usize,           // 2
    pub key_length: usize,              // 256
    pub value_length: usize,            // 256
    pub rope_dim: usize,                // 64
    pub rope_freq_base: f32,            // 10_000_000.0
    pub rope_sections: [u32; 4],        // [11, 11, 10, 0]
    pub rms_norm_eps: f32,              // 1e-6
    pub expert_count: usize,            // 512
    pub expert_used_count: usize,       // 10
    pub expert_ffn_len: usize,          // 640
    pub shared_ffn_len: usize,          // 640
    // Gated DeltaNet (GDN / SSM) parameters (36 layers)
    pub ssm_conv_kernel: usize,         // 4
    pub ssm_state_size: usize,          // 128
    pub ssm_group_count: usize,         // 16
    pub ssm_time_step_rank: usize,      // 48
    pub ssm_inner_size: usize,          // 6144
    pub full_attention_interval: usize, // 4 -> layers 3,7,11,...,47 are QSA
    // 4-stream Hyper-Connections (mHC)
    pub hc_count: usize,                // 4 (4 * 2560 = 10240)
    pub hc_low_rank: usize,             // 320
    // QSA Sparse Indexer (12 full attention layers)
    pub indexer_heads: usize,           // 4
    pub indexer_key_len: usize,         // 128
    pub indexer_top_k: usize,           // 2048
    // Per-Layer Embedding / N-Gram table (Layer 1)
    pub ple_layers: Vec<usize>,         // [1]
    pub ple_ngram_size: usize,          // 3 (2-gram + 3-gram)
    pub ple_heads_per_ngram: usize,     // 8 (16 heads total -> 16 * 160 = 2560)
    pub ple_conv_kernel: usize,         // 4
    pub ple_dim: usize,                 // 160
    pub ple_eos_token_id: u32,          // 248044
    pub ple_image_token_id: u32,        // 248056
    pub ple_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    // Tokenizer / Vocabulary
    pub vocab_size: usize,              // 248320
    pub bos_token_id: u32,              // 248044
    pub eos_token_id: u32,              // 248046
    pub pad_token_id: u32,              // 248044
}

impl Default for Qwen4ExpConfig {
    fn default() -> Self {
        Self {
            name: "Swift-1.5-Qwen3.8-Flash-Next".to_string(),
            architecture: "qwen4exp".to_string(),
            block_count: 48,
            context_length: 262_144,
            embedding_length: 2560,
            head_count: 24,
            head_count_kv: 2,
            key_length: 256,
            value_length: 256,
            rope_dim: 64,
            rope_freq_base: 10_000_000.0,
            rope_sections: [11, 11, 10, 0],
            rms_norm_eps: 1e-6,
            expert_count: 512,
            expert_used_count: 10,
            expert_ffn_len: 640,
            shared_ffn_len: 640,
            ssm_conv_kernel: 4,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_time_step_rank: 48,
            ssm_inner_size: 6144,
            full_attention_interval: 4,
            hc_count: 4,
            hc_low_rank: 320,
            indexer_heads: 4,
            indexer_key_len: 128,
            indexer_top_k: 2048,
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 8,
            ple_conv_kernel: 4,
            ple_dim: 160,
            ple_eos_token_id: 248_044,
            ple_image_token_id: 248_056,
            ple_multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            ple_head_offsets: Vec::new(),
            ple_head_vocab_sizes: Vec::new(),
            vocab_size: 248_320,
            bos_token_id: 248_044,
            eos_token_id: 248_046,
            pad_token_id: 248_044,
        }
    }
}

impl Qwen4ExpConfig {
    /// Returns true if layer `l` is a full/sparse QSA attention layer (layers 3, 7, 11, ..., 47).
    #[inline]
    pub fn is_qsa_layer(&self, l: usize) -> bool {
        self.full_attention_interval > 0 && (l + 1) % self.full_attention_interval == 0
    }

    /// Returns true if layer `l` is a Gated DeltaNet (GDN/SSM) linear attention layer.
    #[inline]
    pub fn is_gdn_layer(&self, l: usize) -> bool {
        !self.is_qsa_layer(l)
    }

    /// Returns true if layer `l` injects the Per-Layer Embedding (N-Gram PLE) signal.
    #[inline]
    pub fn has_ple(&self, l: usize) -> bool {
        self.ple_layers.contains(&l)
    }

    /// Index among the 12 QSA layers (0..11) for KV cache indexing.
    #[inline]
    pub fn qsa_index(&self, l: usize) -> Option<usize> {
        if self.is_qsa_layer(l) {
            Some((l + 1) / self.full_attention_interval - 1)
        } else {
            None
        }
    }

    /// Index among the 36 GDN layers (0..35) for SSM state indexing.
    #[inline]
    pub fn gdn_index(&self, l: usize) -> Option<usize> {
        if self.is_gdn_layer(l) {
            let full_before = l / self.full_attention_interval;
            Some(l - full_before)
        } else {
            None
        }
    }

    pub fn num_qsa_layers(&self) -> usize {
        (0..self.block_count).filter(|&l| self.is_qsa_layer(l)).count()
    }

    pub fn num_gdn_layers(&self) -> usize {
        self.block_count - self.num_qsa_layers()
    }

    /// Total width of the 4-stream hyper-connection hidden state (4 * 2560 = 10240).
    #[inline]
    pub fn hc_total_dim(&self) -> usize {
        self.hc_count * self.embedding_length
    }
}

#[derive(Debug, Clone)]
pub struct ControlVectorConfig {
    pub enabled: bool,
    pub path: Option<String>,
    pub scale: f32,
    pub start_layer: usize,   // default 4
    pub end_layer: usize,     // default 44 (inclusive)
    pub auto_shield: bool,    // O(1) zero-scale shield inside <tool_call> / strict JSON
}

impl Default for ControlVectorConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            path: None,
            scale: 1.0,
            start_layer: 4,
            end_layer: 44,
            auto_shield: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub max_tokens: usize,
    pub thinking_budget: usize,
    pub loop_guard_ngram: usize,
    pub stop_strings: Vec<String>,
    pub control_vector_scale: Option<f32>,
    pub ban_tool_tokens: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            seed: 42,
            max_tokens: 4096,
            thinking_budget: 1536,
            loop_guard_ngram: 24,
            stop_strings: Vec::new(),
            control_vector_scale: None,
            ban_tool_tokens: false,
        }
    }
}

/// Exact architectural configuration for Tencent Hy4.1-flash (`hy_v4_flash`):
/// 42 layers (12 DSA + 30 SWA Gated MLA, window=512), 4-stream iHC, 4-layer Engram,
/// Layer 0 Dense FFN + 41 LatentMoE layers (512 experts, Top-16, latent=1536, ffn=1536).
#[derive(Debug, Clone)]
pub struct Hy41Config {
    pub name: String,
    pub architecture: String,
    pub block_count: usize,               // 42
    pub leading_dense_blocks: usize,      // 1 (blk.0 is dense 13824)
    pub context_length: usize,            // 1_048_576
    pub embedding_length: usize,          // 3072
    pub feed_forward_length: usize,       // 13824 (dense L0)
    pub head_count_per_layer: Vec<usize>, // 32 on DSA, 64 on SWA
    pub q_lora_rank: usize,               // 1024
    pub kv_lora_rank: usize,              // 512
    pub key_length_mla: usize,            // 256 (192 nope + 64 rope)
    pub value_length_mla: usize,          // 256
    pub rope_dim: usize,                  // 64
    pub rope_freq_base: f32,              // 10_000_000.0 (DSA)
    pub rope_freq_base_swa: f32,          // 10_000.0 (SWA)
    pub rope_sections: [u32; 4],          // [12, 10, 10, 0]
    pub rms_norm_eps: f32,                // 1e-5
    pub sliding_window: usize,            // 512
    pub is_swa_layer: Vec<bool>,          // 30 true (SWA), 12 false (DSA)
    pub is_indexer_full: Vec<bool>,       // 12 true (DSA), 30 false (SWA)
    // 4-stream iHC
    pub hc_count: usize,                  // 4
    pub hc_eps: f32,                      // 1e-6
    pub hc_magnitude: f32,                // 2.0
    // DSA Compressed K-Pool Indexer
    pub indexer_heads: usize,             // 16
    pub indexer_key_len: usize,           // 128
    pub indexer_top_k: usize,             // 2048
    pub indexer_kpool: usize,             // 4
    pub indexer_kpool_select_tail: bool,  // true
    // LatentMoE (L1..L41)
    pub expert_count: usize,              // 512
    pub expert_used_count: usize,         // 16
    pub expert_ffn_len: usize,            // 1536
    pub expert_latent_len: usize,         // 1536
    pub expert_shared_count: usize,       // 1
    pub expert_weights_scale: f32,        // 3.998
    pub expert_weights_norm: bool,        // true
    pub swiglu_clamp_exp: f32,            // 10.0
    // 4-Layer Engram N-Gram Table (layers [1, 11, 21, 31])
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,            // 3
    pub ple_heads_per_ngram: usize,       // 8 (16 total heads/module)
    pub ple_head_dim: usize,              // 96 (16 * 96 = 1536)
    pub ple_multipliers: Vec<u64>,        // 4 * 3 = 12
    pub ple_head_offsets: Vec<u32>,       // 4 * 16 = 64
    pub ple_head_vocab_sizes: Vec<u32>,   // 4 * 16 = 64
    pub engram_pad_id: u32,               // 120002
    pub engram_token_map: Vec<i32>,       // len 120832
    // Vocabulary
    pub vocab_size: usize,                // 120832
    pub bos_token_id: u32,                // 120000
    pub eos_token_id: u32,                // 120025
    pub pad_token_id: u32,                // 120002
}

impl Default for Hy41Config {
    fn default() -> Self {
        let mut is_swa = vec![true; 42];
        let mut heads = vec![64usize; 42];
        for &dsa_l in &[0usize, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41] {
            is_swa[dsa_l] = false;
            heads[dsa_l] = 32;
        }
        let is_idx: Vec<bool> = is_swa.iter().map(|&s| !s).collect();
        Self {
            name: "Hy4.1-flash".to_string(),
            architecture: "hy_v4_flash".to_string(),
            block_count: 42,
            leading_dense_blocks: 1,
            context_length: 1_048_576,
            embedding_length: 3072,
            feed_forward_length: 13824,
            head_count_per_layer: heads,
            q_lora_rank: 1024,
            kv_lora_rank: 512,
            key_length_mla: 256,
            value_length_mla: 256,
            rope_dim: 64,
            rope_freq_base: 10_000_000.0,
            rope_freq_base_swa: 10_000.0,
            rope_sections: [12, 10, 10, 0],
            rms_norm_eps: 1e-5,
            sliding_window: 512,
            is_swa_layer: is_swa,
            is_indexer_full: is_idx,
            hc_count: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            indexer_heads: 16,
            indexer_key_len: 128,
            indexer_top_k: 2048,
            indexer_kpool: 4,
            indexer_kpool_select_tail: true,
            expert_count: 512,
            expert_used_count: 16,
            expert_ffn_len: 1536,
            expert_latent_len: 1536,
            expert_shared_count: 1,
            expert_weights_scale: 3.998,
            expert_weights_norm: true,
            swiglu_clamp_exp: 10.0,
            ple_layers: vec![1, 11, 21, 31],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 8,
            ple_head_dim: 96,
            ple_multipliers: Vec::new(),
            ple_head_offsets: Vec::new(),
            ple_head_vocab_sizes: Vec::new(),
            engram_pad_id: 120_002,
            engram_token_map: Vec::new(),
            vocab_size: 120_832,
            bos_token_id: 120_000,
            eos_token_id: 120_025,
            pad_token_id: 120_002,
        }
    }
}

impl Hy41Config {
    #[inline]
    pub fn is_swa(&self, l: usize) -> bool {
        self.is_swa_layer.get(l).copied().unwrap_or(false)
    }
    #[inline]
    pub fn is_dsa(&self, l: usize) -> bool {
        !self.is_swa(l)
    }
    #[inline]
    pub fn is_dense_layer(&self, l: usize) -> bool {
        l < self.leading_dense_blocks
    }
    #[inline]
    pub fn n_heads(&self, l: usize) -> usize {
        self.head_count_per_layer.get(l).copied().unwrap_or(32)
    }
    #[inline]
    pub fn rope_freq_base_for(&self, l: usize) -> f32 {
        if self.is_swa(l) { self.rope_freq_base_swa } else { self.rope_freq_base }
    }
    #[inline]
    pub fn nope_dim(&self) -> usize {
        self.key_length_mla - self.rope_dim
    }
    #[inline]
    pub fn kv_compressed_dim(&self) -> usize {
        self.kv_lora_rank + self.rope_dim
    }
    #[inline]
    pub fn hc_total_dim(&self) -> usize {
        self.hc_count * self.embedding_length
    }
    #[inline]
    pub fn engram_index(&self, l: usize) -> Option<usize> {
        self.ple_layers.iter().position(|&x| x == l)
    }
    #[inline]
    pub fn ple_n_cols(&self) -> usize {
        if self.ple_ngram_size >= 2 {
            (self.ple_ngram_size - 1) * self.ple_heads_per_ngram
        } else {
            0
        }
    }
    pub fn dsa_index(&self, l: usize) -> Option<usize> {
        if !self.is_dsa(l) { return None; }
        Some((0..l).filter(|&j| self.is_dsa(j)).count())
    }
    pub fn swa_index(&self, l: usize) -> Option<usize> {
        if !self.is_swa(l) { return None; }
        Some((0..l).filter(|&j| self.is_swa(j)).count())
    }
    pub fn num_dsa_layers(&self) -> usize {
        (0..self.block_count).filter(|&l| self.is_dsa(l)).count()
    }
    pub fn num_swa_layers(&self) -> usize {
        self.block_count - self.num_dsa_layers()
    }
}
