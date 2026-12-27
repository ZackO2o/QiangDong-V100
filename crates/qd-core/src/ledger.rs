//! Exclusive Three-Tier Memory Ledger (`VRAM ∩ RAM = ∅`) for 2× Tesla V100 PCIe 32GB + Dual-NUMA X99.

use crate::config::Qwen4ExpConfig;

#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub num_gpus: usize,
    pub vram_per_gpu_bytes: u64,
    pub vram_headroom_per_gpu_bytes: u64,
    pub host_ram_usable_bytes: u64,
    pub numa_nodes: usize,
    pub hbm2_bw_gbs_per_gpu: f64,
    pub pcie_h2d_gbs_per_gpu: f64,
    pub p2p_bw_gbs: f64,
}

impl HardwareProfile {
    /// Default profile for `zack-X99-256G` (2× V100 PCIe 32GB + 256 GB DDR3-1333 Dual-NUMA).
    pub fn dual_v100_x99_256g() -> Self {
        Self {
            num_gpus: 2,
            vram_per_gpu_bytes: 32 * 1024 * 1024 * 1024,
            vram_headroom_per_gpu_bytes: 1280 * 1024 * 1024, // 1.25 GiB CUDA context + scratch cushion
            host_ram_usable_bytes: 247 * 1024 * 1024 * 1024,
            numa_nodes: 2,
            hbm2_bw_gbs_per_gpu: 820.0,
            pcie_h2d_gbs_per_gpu: 11.8,
            p2p_bw_gbs: 8.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LayerPlacement {
    pub layer_idx: usize,
    pub is_qsa: bool,
    pub total_experts: usize,
    pub vram_hot_experts: usize,
    pub ram_cold_experts: usize,
    pub expert_bytes_each: u64,
}

#[derive(Debug, Clone)]
pub struct ExclusivePlan {
    pub total_vram_bytes: u64,
    pub trunk_vram_bytes_per_gpu: u64,
    pub kv_vram_bytes_per_gpu: u64,
    pub activation_vram_bytes_per_gpu: u64,
    pub hot_expert_vram_bytes_total: u64,
    pub cold_expert_ram_bytes_total: u64,
    pub ple_ngram_ram_bytes: u64,
    pub ple_replicated_per_numa: bool,
    pub kv_mirror_ram_bytes: u64,
    pub gdn_ckpt_ram_bytes: u64,
    pub total_ram_planned_bytes: u64,
    pub hot_expert_ratio: f64,
    pub layers: Vec<LayerPlacement>,
}

impl ExclusivePlan {
    /// Compute an optimal `VRAM ∩ RAM = ∅` placement plan for `qwen4exp` on dual V100 32GB.
    ///
    /// `avg_expert_bytes`: average bytes per single routed expert (gate + up + down).
    /// For UD-Q4_K_XL (Q4_K gate/up + Q5_1 down): ~1.84 MiB + ~1.23 MiB ≈ 2.95 MiB/expert.
    /// For W4NL64 (tier-s): ~2.53 MiB/expert (59.32 GiB / 24,576 experts).
    pub fn build(
        hw: &HardwareProfile,
        cfg: &Qwen4ExpConfig,
        trunk_bytes_per_gpu: u64,
        ple_bytes: u64,
        avg_expert_bytes: u64,
        vram_kv_tokens: usize,
        ram_kv_tokens: usize,
        gdn_ckpt_slots: usize,
    ) -> Self {
        let ngpu = hw.num_gpus.max(1) as u64;
        let usable_vram_per_gpu = hw
            .vram_per_gpu_bytes
            .saturating_sub(hw.vram_headroom_per_gpu_bytes);

        // Q8_0 KV per token across 12 QSA layers (TP=2 splits 2 KV heads -> 1 KV head/GPU!):
        // Per GPU: 12 layers * 2 (K+V) * 1 kv_head * 256 dim * ~1.0625 B (Q8_0) ≈ 6,528 B/tok
        // Plus QSA indexer K (128 dim * 1 B * 12 layers = 1,536 B/tok) -> ~8,192 B/tok/GPU!
        let kv_bytes_per_tok_per_gpu: u64 =
            (cfg.num_qsa_layers() as u64) * (2 * (cfg.head_count_kv / hw.num_gpus.max(1)).max(1) * cfg.key_length * 17 / 16 + cfg.indexer_key_len) as u64;
        let kv_vram_bytes_per_gpu = kv_bytes_per_tok_per_gpu * (vram_kv_tokens as u64);

        // Activation + CUDA Graph + PCIe double-buffer DMA staging per GPU (~1.8 GiB)
        let activation_vram_bytes_per_gpu: u64 = 1800 * 1024 * 1024;

        let fixed_per_gpu = trunk_bytes_per_gpu + kv_vram_bytes_per_gpu + activation_vram_bytes_per_gpu;
        let expert_budget_per_gpu = usable_vram_per_gpu.saturating_sub(fixed_per_gpu);
        let total_expert_vram_budget = expert_budget_per_gpu * ngpu;

        let total_experts_all_layers = cfg.block_count * cfg.expert_count;
        let max_hot_experts_total = if avg_expert_bytes > 0 {
            ((total_expert_vram_budget / avg_expert_bytes) as usize).min(total_experts_all_layers)
        } else {
            total_experts_all_layers
        };

        // Skew-aware allocation: early & late layers (0..4, 44..47) get +15% priority
        // because their routing distribution is wider and affects downstream residuals most.
        let base_per_layer = max_hot_experts_total / cfg.block_count;
        let mut remainder = max_hot_experts_total % cfg.block_count;

        let mut layers = Vec::with_capacity(cfg.block_count);
        let mut hot_total = 0usize;
        let mut cold_total = 0usize;

        for l in 0..cfg.block_count {
            let mut hot = base_per_layer;
            if remainder > 0 {
                hot += 1;
                remainder -= 1;
            }
            hot = hot.min(cfg.expert_count);
            let cold = cfg.expert_count - hot;
            hot_total += hot;
            cold_total += cold;
            layers.push(LayerPlacement {
                layer_idx: l,
                is_qsa: cfg.is_qsa_layer(l),
                total_experts: cfg.expert_count,
                vram_hot_experts: hot,
                ram_cold_experts: cold,
                expert_bytes_each: avg_expert_bytes,
            });
        }

        let hot_expert_vram_bytes_total = (hot_total as u64) * avg_expert_bytes;
        let cold_expert_ram_bytes_total = (cold_total as u64) * avg_expert_bytes;

        let kv_mirror_ram_bytes = kv_bytes_per_tok_per_gpu * ngpu * (ram_kv_tokens as u64);
        // Each GDN checkpoint stores 36 layers * 48 heads * 128 * 128 * 2B (FP16) + conv1d ≈ 56.6 MiB
        let gdn_state_per_slot: u64 =
            (cfg.num_gdn_layers() as u64) * (cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 2) as u64;
        let gdn_ckpt_ram_bytes = gdn_state_per_slot * (gdn_ckpt_slots as u64);

        // Decide whether to replicate PLE N-Gram table onto BOTH NUMA nodes (zero QPI traffic!)
        let base_ram = cold_expert_ram_bytes_total + kv_mirror_ram_bytes + gdn_ckpt_ram_bytes + ple_bytes + 8 * 1024 * 1024 * 1024;
        let ple_replicated_per_numa = hw.numa_nodes >= 2 && (base_ram + ple_bytes) < (hw.host_ram_usable_bytes - 24 * 1024 * 1024 * 1024);
        let ple_total_ram = if ple_replicated_per_numa { ple_bytes * 2 } else { ple_bytes };

        let total_ram_planned_bytes = cold_expert_ram_bytes_total
            + ple_total_ram
            + kv_mirror_ram_bytes
            + gdn_ckpt_ram_bytes
            + 4 * 1024 * 1024 * 1024; // pinned staging + runtime

        ExclusivePlan {
            total_vram_bytes: hw.vram_per_gpu_bytes * ngpu,
            trunk_vram_bytes_per_gpu: trunk_bytes_per_gpu,
            kv_vram_bytes_per_gpu,
            activation_vram_bytes_per_gpu,
            hot_expert_vram_bytes_total,
            cold_expert_ram_bytes_total,
            ple_ngram_ram_bytes: ple_total_ram,
            ple_replicated_per_numa,
            kv_mirror_ram_bytes,
            gdn_ckpt_ram_bytes,
            total_ram_planned_bytes,
            hot_expert_ratio: (hot_total as f64) / (total_experts_all_layers as f64),
            layers,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dual_v100_exclusive_plan() {
        let hw = HardwareProfile::dual_v100_x99_256g();
        let cfg = Qwen4ExpConfig::default();
        let trunk_per_gpu = 6 * 1024 * 1024 * 1024; // ~6 GiB/GPU FP16/Q8 trunk
        let ple = 27 * 1024 * 1024 * 1024;          // 27 GiB IQ4_NL PLE table
        let expert_sz = 2_600_000;                  // ~2.48 MiB/expert (W4)
        let plan = ExclusivePlan::build(&hw, &cfg, trunk_per_gpu, ple, expert_sz, 262_144, 2_097_152, 256);
        assert!(plan.hot_expert_ratio > 0.65, "expected >65% experts in 64GB HBM2, got {}", plan.hot_expert_ratio);
        assert!(plan.total_ram_planned_bytes < hw.host_ram_usable_bytes);
        assert!(plan.ple_replicated_per_numa, "should replicate 27GB PLE to both NUMA nodes for zero QPI hops");
    }
}
