//! Safe Pure-Rust FFI Wrapper over QiangDong v1.0.0 Native Volta (`sm_70`) CUDA Runtime & Kernels.

use qd_core::{QdError, Result, TensorDType};
use std::ffi::{c_char, c_int, c_void, CStr};

#[repr(C)]
#[derive(Debug, Clone)]
pub struct QdDeviceInfoRaw {
    pub device_id: c_int,
    pub major: c_int,
    pub minor: c_int,
    pub sm_count: c_int,
    pub pci_bus_id: c_int,
    pub total_mem_bytes: u64,
    pub free_mem_bytes: u64,
    pub name: [c_char; 128],
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub device_id: usize,
    pub compute_cap: (i32, i32),
    pub sm_count: i32,
    pub pci_bus_id: i32,
    pub total_mem_bytes: u64,
    pub free_mem_bytes: u64,
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct SiliconBenchReport {
    pub hbm2_gbs_gpu0: f64,
    pub hbm2_gbs_gpu1: f64,
    pub wmma_tflops_gpu0: f64,
    pub tp2_allreduce_us: f64,
    pub p2p_enabled: bool,
}

#[repr(C)]
pub struct QdRuntimeHandle {
    _private: [u8; 0],
}

#[repr(C)]
pub struct QdNumaColdPool {
    _private: [u8; 0],
}

#[repr(C)]
pub struct QdSocketColdPool {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QdSlotPtrs8 {
    pub p: [*mut c_void; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QdSlotLens8 {
    pub v: [i32; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QdSlotLens16 {
    pub v: [i32; 16],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QdSlotPtrs16 {
    pub p: [*mut c_void; 16],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QdBatchStepMeta {
    pub slot_ids: [i32; 8],
    pub start_pos: [i32; 8],
    pub pos_flat: [i32; 24],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QdSampleMeta {
    pub inv_temp: [f32; 24],
    pub top_p: [f32; 24],
    pub top_k: [i32; 24],
    pub seed: [u64; 24],
    pub abs_pos: [u64; 24],
}

impl Default for QdSampleMeta {
    fn default() -> Self {
        Self {
            inv_temp: [0.0; 24],
            top_p: [1.0; 24],
            top_k: [0; 24],
            seed: [0; 24],
            abs_pos: [0; 24],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QdColdGpuScratch {
    pub d_hidden: *const f32,
    pub d_gather_x: *mut f32,
    pub d_gate: *mut f32,
    pub d_up: *mut f32,
    pub d_act: *mut f32,
    pub d_down_out: *mut f32,
    pub d_accum: *mut f32,
    pub d_tok_idx: *const i32,
    pub d_tok_w: *const f32,
    pub d_cold_gate: [*mut c_void; 2],
    pub d_cold_up: [*mut c_void; 2],
    pub d_cold_down: [*mut c_void; 2],
    pub max_rows: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QdHotJob {
    pub gate_ptr: *const c_void,
    pub up_ptr: *const c_void,
    pub down_ptr: *const c_void,
    pub off: i32,
    pub cnt: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QdM1HotBatch {
    pub gate_ptrs: [*const c_void; 10],
    pub up_ptrs: [*const c_void; 10],
    pub down_ptrs: [*const c_void; 10],
    pub scales: [f32; 10],
    pub count: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QdGroupedMoEPlan {
    pub num_jobs: i32,
    pub num_entries: i32,
    pub m: i32,
    pub num_c1: i32,
    pub gate_ptrs: [*const c_void; 680],
    pub up_ptrs: [*const c_void; 680],
    pub down_ptrs: [*const c_void; 680],
    pub job_off: [i32; 680],
    pub job_cnt: [i32; 680],
    pub entry_tok: [i32; 680],
    pub entry_scale: [f32; 680],
    pub tok_cnt: [i32; 68],
    pub tok_down_ptrs: [[*const c_void; 10]; 68],
    pub tok_act_idx: [[i32; 10]; 68],
    pub tok_scales: [[f32; 10]; 68],
}

impl Default for QdGroupedMoEPlan {
    fn default() -> Self {
        Self {
            num_jobs: 0,
            num_entries: 0,
            m: 0,
            num_c1: 0,
            gate_ptrs: [std::ptr::null(); 680],
            up_ptrs: [std::ptr::null(); 680],
            down_ptrs: [std::ptr::null(); 680],
            job_off: [0; 680],
            job_cnt: [0; 680],
            entry_tok: [0; 680],
            entry_scale: [0.0; 680],
            tok_cnt: [0; 68],
            tok_down_ptrs: [[std::ptr::null(); 10]; 68],
            tok_act_idx: [[0; 10]; 68],
            tok_scales: [[0.0; 10]; 68],
        }
    }
}

impl QdGroupedMoEPlan {
    pub fn empty(m: usize) -> Self {
        let mut p = Self::default();
        p.m = m as i32;
        p
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QdPrefetchColdBuffers {
    pub d_gate: [*mut c_void; 2],
    pub d_up: [*mut c_void; 2],
    pub d_down: [*mut c_void; 2],
    pub max_slots_per_gpu: c_int,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct QdTreeMeta {
    pub parents: [i32; 12],
    pub anc_masks: [i32; 12],
    pub kv_slots: [i32; 12],
    pub rope_pos: [i32; 12],
    pub tree_base: i32,
    pub tree_len: i32,
    pub r_src: [i32; 2],
    pub r_dst: [i32; 2],
}

#[cfg(feature = "cuda_linked")]
extern "C" {
    fn qd_get_device_count(out_count: *mut c_int) -> c_int;
    fn qd_get_device_info(device_id: c_int, out_info: *mut QdDeviceInfoRaw) -> c_int;
    fn qd_get_mem_info(rt: *mut QdRuntimeHandle, gpu_slot: c_int, out_free: *mut u64, out_total: *mut u64) -> c_int;
    fn qd_runtime_init(num_gpus: c_int, gpu_ids: *const c_int) -> *mut QdRuntimeHandle;
    fn qd_runtime_destroy(rt: *mut QdRuntimeHandle);
    fn qd_runtime_sync_all(rt: *mut QdRuntimeHandle) -> c_int;
    fn qd_runtime_sync_gpu(rt: *mut QdRuntimeHandle, gpu_slot: c_int) -> c_int;
    fn qd_runtime_p2p_enabled(rt: *const QdRuntimeHandle) -> c_int;
    fn qd_malloc_gpu(rt: *mut QdRuntimeHandle, gpu_slot: c_int, bytes: usize) -> *mut c_void;
    fn qd_free_gpu(rt: *mut QdRuntimeHandle, gpu_slot: c_int, ptr: *mut c_void);
    fn qd_memcpy_h2d(rt: *mut QdRuntimeHandle, gpu_slot: c_int, dst_gpu: *mut c_void, src_host: *const c_void, bytes: usize, async_dma: c_int) -> c_int;
    fn qd_memcpy_h2d_nosync(rt: *mut QdRuntimeHandle, gpu_slot: c_int, dst_gpu: *mut c_void, src_host: *const c_void, bytes: usize) -> c_int;
    fn qd_memcpy_d2h(rt: *mut QdRuntimeHandle, gpu_slot: c_int, dst_host: *mut c_void, src_gpu: *const c_void, bytes: usize) -> c_int;
    fn qd_memcpy_d2h_nosync(rt: *mut QdRuntimeHandle, gpu_slot: c_int, dst_host: *mut c_void, src_gpu: *const c_void, bytes: usize) -> c_int;
    fn qd_memcpy_d2d(rt: *mut QdRuntimeHandle, gpu_slot: c_int, dst_gpu: *mut c_void, src_gpu: *const c_void, bytes: usize) -> c_int;
    fn qd_memset_gpu(rt: *mut QdRuntimeHandle, gpu_slot: c_int, dst_gpu: *mut c_void, value: c_int, bytes: usize) -> c_int;
    fn qd_linear_forward(rt: *mut QdRuntimeHandle, gpu_slot: c_int, weight_gpu: *const c_void, weight_dtype: c_int, x_gpu: *const f32, y_gpu: *mut f32, m: c_int, n: c_int, k: c_int, add_to_y: c_int) -> c_int;
    fn qd_linear_forward_ex(rt: *mut QdRuntimeHandle, gpu_slot: c_int, weight_gpu: *const c_void, weight_dtype: c_int, x_gpu: *const f32, y_gpu: *mut f32, m: c_int, n: c_int, k: c_int, scale: f32, add_to_y: c_int, reuse_x_fp16: c_int) -> c_int;
    fn qd_linear_forward_scaled(rt: *mut QdRuntimeHandle, gpu_slot: c_int, weight_gpu: *const c_void, weight_dtype: c_int, x_gpu: *const f32, y_gpu: *mut f32, m: c_int, n: c_int, k: c_int, scale: f32, add_to_y: c_int) -> c_int;
    fn qd_upload_cold_via_pinned(rt: *mut QdRuntimeHandle, gpu_slot: c_int, dst_gpu: *mut c_void, src_pageable: *const c_void, bytes: usize) -> c_int;
    fn qd_per_stream_rmsnorm_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, x: *const f32, w: *const f32, out: *mut f32, m: c_int, hc: c_int, h: c_int, eps: f32) -> c_int;
    fn qd_gr_norm_inject_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *const f32, w_norm: *const f32, w_inject: *const f32, xn_out: *mut f32, inj_out: *mut f32, m: c_int, hc: c_int, h: c_int, eps: f32, write_x_fp16: c_int) -> c_int;
    fn qd_gr_inject_and_next_norm_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *mut f32, sub_out: *const f32, prev_inj: *const f32, next_w_norm: *const f32, next_w_inj: *const f32, xn_out: *mut f32, next_inj_out: *mut f32, m: c_int, hc: c_int, h: c_int, eps: f32, write_x_fp16: c_int) -> c_int;
    fn qd_gr_inject_norm_q8_m1(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *mut f32, sub_out: *const f32, prev_inj: *const f32, w_norm: *const f32, xn_out: *mut f32, hc: c_int, h: c_int, eps: f32, write_q8: c_int) -> c_int;
    fn qd_graph_begin_capture(rt: *mut QdRuntimeHandle, gpu_slot: c_int) -> c_int;
    fn qd_graph_end_capture(rt: *mut QdRuntimeHandle, gpu_slot: c_int, out_exec: *mut *mut c_void) -> c_int;
    fn qd_graph_launch(rt: *mut QdRuntimeHandle, gpu_slot: c_int, graph_exec: *mut c_void) -> c_int;
    fn qd_graph_destroy(rt: *mut QdRuntimeHandle, gpu_slot: c_int, graph_exec: *mut c_void);
    fn qd_silu_scale_inplace_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, x: *mut f32, scale: f32, n: c_int) -> c_int;
    fn qd_gr_gated_mean_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, xn: *const f32, up_logits: *const f32, mixed_out: *mut f32, m: c_int, hc: c_int, h: c_int) -> c_int;
    fn qd_gr_inject_add_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *mut f32, sub_out: *const f32, inject_logits: *const f32, m: c_int, hc: c_int, h: c_int) -> c_int;
    fn qd_broadcast_emb_to_h4_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, emb: *const f32, h4_out: *mut f32, m: c_int, hc: c_int, h: c_int) -> c_int;
    fn qd_ple_inject(rt: *mut QdRuntimeHandle, gpu_slot: c_int, hidden: *mut f32, ple_emb: *const f32, gate_scale: *const f32, m: c_int, h: c_int) -> c_int;
    fn qd_gdn_conv1d_silu(rt: *mut QdRuntimeHandle, gpu_slot: c_int, qkv_in: *const f32, conv_w: *const f32, conv_state: *mut f32, qkv_out: *mut f32, m: c_int, c: c_int, k_conv: c_int) -> c_int;
    fn qd_gdn_recurrent_step(rt: *mut QdRuntimeHandle, gpu_slot: c_int, qkv: *const f32, alpha_raw: *const f32, beta_raw: *const f32, gate_in: *const f32, ssm_a: *const f32, ssm_dt_bias: *const f32, ssm_norm_w: *const f32, ssm_state: *mut f32, out: *mut f32, m: c_int, num_heads: c_int, head_dim: c_int, qk_groups: c_int, eps: f32) -> c_int;
    fn qd_qsa_split_q_gate(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q_full: *const f32, q_out: *mut f32, gate_out: *mut f32, m: c_int, n_heads: c_int, head_dim: c_int) -> c_int;
    fn qd_qsa_apply_sigmoid_gate(rt: *mut QdRuntimeHandle, gpu_slot: c_int, attn_out: *mut f32, gate: *const f32, n: c_int) -> c_int;
    fn qd_set_rope_yarn(scale: f32, orig_ctx: c_int);
    fn qd_qk_norm_rope(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q: *mut f32, k: *mut f32, q_norm_w: *const f32, k_norm_w: *const f32, pos: *const i32, m: c_int, n_heads: c_int, n_kv_heads: c_int, head_dim: c_int, rope_dim: c_int, freq_base: f32, eps: f32) -> c_int;
    fn qd_qsa_split_norm_rope(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q_full: *const f32, q_out: *mut f32, gate_out: *mut f32, k: *mut f32, q_norm_w: *const f32, k_norm_w: *const f32, pos: *const i32, m: c_int, n_heads: c_int, n_kv_heads: c_int, head_dim: c_int, rope_dim: c_int, freq_base: f32, eps: f32) -> c_int;
    fn qd_qk_norm_mrope(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q: *mut f32, k: *mut f32, q_norm_w: *const f32, k_norm_w: *const f32, pos_thw: *const i32, m: c_int, n_heads: c_int, n_kv_heads: c_int, head_dim: c_int, rope_dim: c_int, freq_base: f32, eps: f32) -> c_int;
    fn qd_q8_kv_append(rt: *mut QdRuntimeHandle, gpu_slot: c_int, k_in: *const f32, v_in: *const f32, k_cache_q8: *mut c_void, v_cache_q8: *mut c_void, pos: *const i32, m: c_int, n_kv_heads: c_int, head_dim: c_int) -> c_int;
    fn qd_qsa_causal_attn(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q: *const f32, k_cache_q8: *const c_void, v_cache_q8: *const c_void, out: *mut f32, m: c_int, start_pos: c_int, n_heads: c_int, n_kv_heads: c_int, head_dim: c_int) -> c_int;
    fn qd_moe_router_topk(rt: *mut QdRuntimeHandle, gpu_slot: c_int, router_logits: *const f32, topk_ids: *mut i32, topk_weights: *mut f32, m: c_int, e: c_int, k: c_int) -> c_int;
    fn qd_shared_expert_gate_scale(rt: *mut QdRuntimeHandle, gpu_slot: c_int, x: *const f32, w_gate_inp: *const f32, sh_out: *mut f32, m: c_int, h: c_int) -> c_int;
    fn qd_gather_rows_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src: *const f32, indices: *const i32, dst: *mut f32, count: c_int, d: c_int) -> c_int;
    fn qd_scatter_add_weighted_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src: *const f32, indices: *const i32, weights: *const f32, dst: *mut f32, count: c_int, d: c_int) -> c_int;
    fn qd_silu_mul_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, gate: *const f32, up: *const f32, out: *mut f32, n: c_int) -> c_int;
    fn qd_control_vector_steer(rt: *mut QdRuntimeHandle, gpu_slot: c_int, hidden: *mut f32, dir_vec: *const f32, alpha: f32, m: c_int, h: c_int) -> c_int;
    fn qd_tp2_allreduce_sum_f32(rt: *mut QdRuntimeHandle, buf_gpu0: *mut f32, buf_gpu1: *mut f32, count: c_int) -> c_int;
    fn qd_mirror_gpu0_to_gpu1_f32(rt: *mut QdRuntimeHandle, src_gpu0: *const f32, dst_gpu1: *mut f32, x_host_out: *mut f32, count: c_int) -> c_int;
    fn qd_mirror_gpu0_to_gpu1_async_start(rt: *mut QdRuntimeHandle, src_gpu0: *const f32, dst_gpu1: *mut f32, count: c_int) -> c_int;
    fn qd_mirror_gpu0_to_gpu1_async_wait(rt: *mut QdRuntimeHandle) -> c_int;
    fn qd_reduce_gpu1_into_gpu0_f32(rt: *mut QdRuntimeHandle, accum_gpu0: *mut f32, accum_gpu1: *const f32, cpu_cold_host: *const f32, count: c_int) -> c_int;
    fn qd_cpu_moe_cold_f32(
        x_host: *const f32, out_host: *mut f32,
        gate_raw: *const u8, up_raw: *const u8, down_raw: *const u8,
        gate_dtype: c_int, up_dtype: c_int, down_dtype: c_int,
        gate_exp_bytes: usize, up_exp_bytes: usize, down_exp_bytes: usize,
        job_eids: *const i32, job_offsets: *const i32, job_counts: *const i32,
        packed_tok_idx: *const i32, packed_tok_w: *const f32,
        num_jobs: c_int, m: c_int, h: c_int, ffn: c_int,
    ) -> c_int;
    fn qd_numa_cold_pool_create(num_layers: c_int, num_experts: c_int) -> *mut QdNumaColdPool;
    fn qd_numa_cold_pool_add_layer(
        pool: *mut QdNumaColdPool, layer: c_int,
        gate_raw: *const u8, up_raw: *const u8, down_raw: *const u8,
        gate_dtype: c_int, up_dtype: c_int, down_dtype: c_int,
        gate_exp_bytes: usize, up_exp_bytes: usize, down_exp_bytes: usize,
        cold_eids: *const i32, num_cold: c_int,
        h: c_int, ffn: c_int,
    ) -> c_int;
    fn qd_numa_cold_pool_destroy(pool: *mut QdNumaColdPool);
    fn qd_cpu_moe_cold_numa_f32(
        pool: *mut QdNumaColdPool, layer: c_int,
        x_host: *const f32, out_host: *mut f32,
        gate_raw: *const u8, up_raw: *const u8, down_raw: *const u8,
        gate_dtype: c_int, up_dtype: c_int, down_dtype: c_int,
        gate_exp_bytes: usize, up_exp_bytes: usize, down_exp_bytes: usize,
        job_eids: *const i32, job_offsets: *const i32, job_counts: *const i32,
        packed_tok_idx: *const i32, packed_tok_w: *const f32,
        num_jobs: c_int, m: c_int, h: c_int, ffn: c_int,
    ) -> c_int;
    fn qd_dispatch_cold_moe_dual_gpu(
        rt: *mut QdRuntimeHandle,
        sc0: *const QdColdGpuScratch, sc1: *const QdColdGpuScratch,
        gate_raw: *const u8, up_raw: *const u8, down_raw: *const u8,
        gate_dtype: c_int, up_dtype: c_int, down_dtype: c_int,
        gate_exp_bytes: usize, up_exp_bytes: usize, down_exp_bytes: usize,
        g0_eids: *const i32, g0_offs: *const i32, g0_cnts: *const i32, g0_num: c_int,
        g1_eids: *const i32, g1_offs: *const i32, g1_cnts: *const i32, g1_num: c_int,
        h: c_int, ffn: c_int,
    ) -> c_int;
    fn qd_dispatch_moe_interleaved_dual_gpu(
        rt: *mut QdRuntimeHandle,
        sc0: *const QdColdGpuScratch, sc1: *const QdColdGpuScratch,
        gate_raw: *const u8, up_raw: *const u8, down_raw: *const u8,
        gate_dtype: c_int, up_dtype: c_int, down_dtype: c_int,
        gate_exp_bytes: usize, up_exp_bytes: usize, down_exp_bytes: usize,
        g0_hot: *const QdHotJob, g0_hot_num: c_int,
        g0_ceids: *const i32, g0_coffs: *const i32, g0_ccnts: *const i32, g0_cold_num: c_int,
        g1_hot: *const QdHotJob, g1_hot_num: c_int,
        g1_ceids: *const i32, g1_coffs: *const i32, g1_ccnts: *const i32, g1_cold_num: c_int,
        cpu_x_host: *const f32, cpu_out_host: *mut f32,
        cpu_eids: *const i32, cpu_offs: *const i32, cpu_cnts: *const i32,
        cpu_tok_idx: *const i32, cpu_tok_w: *const f32, cpu_num: c_int, m: c_int,
        h: c_int, ffn: c_int,
    ) -> c_int;
    fn qd_moe_hot_m1_q4k_q51(
        rt: *mut QdRuntimeHandle, gpu_slot: c_int, batch: *const QdM1HotBatch,
        x_gpu: *const f32, act_gpu: *mut f32, accum_gpu: *mut f32, h: c_int, ffn: c_int,
    ) -> c_int;
    fn qd_gr_up_gated_mean_m1_q8_soa(
        rt: *mut QdRuntimeHandle, gpu_slot: c_int, w_up_q8_soa: *const c_void,
        gr_lo_in: *const f32, xn: *const f32, hidden_out: *mut f32,
        hc: c_int, h: c_int, k: c_int,
    ) -> c_int;
    fn qd_shexp_m1_gate_up_silu_q8_soa(
        rt: *mut QdRuntimeHandle, gpu_slot: c_int, w_gate_q8_soa: *const c_void,
        w_up_q8_soa: *const c_void, x_gpu: *const f32, act_out: *mut f32,
        h: c_int, ffn: c_int,
    ) -> c_int;
    fn qd_argmax_f32(
        rt: *mut QdRuntimeHandle, gpu_slot: c_int, logits_gpu: *const f32,
        n: c_int, out_idx: *mut u32,
    ) -> c_int;
    fn qd_argmax_batch_f32(
        rt: *mut QdRuntimeHandle, gpu_slot: c_int, logits_gpu: *const f32,
        m: c_int, v: c_int, out_idxs_host: *mut u32,
    ) -> c_int;
    fn qd_argmax_batch_launch(
        rt: *mut QdRuntimeHandle, gpu_slot: c_int, logits_gpu: *const f32,
        m: c_int, v: c_int,
    ) -> c_int;
    fn qd_argmax_batch_readback(
        rt: *mut QdRuntimeHandle, gpu_slot: c_int, m: c_int, out_idxs_host: *mut u32,
    ) -> c_int;
    fn qd_argmax_val_batch_readback(
        rt: *mut QdRuntimeHandle, gpu_slot: c_int, m: c_int,
        out_idxs_host: *mut u32, out_vals_host: *mut f32,
    ) -> c_int;
    fn qd_prefetch_cold_start(
        rt: *mut QdRuntimeHandle, bufs: *const QdPrefetchColdBuffers,
        gate_raw: *const u8, up_raw: *const u8, down_raw: *const u8,
        gate_exp_bytes: usize, up_exp_bytes: usize, down_exp_bytes: usize,
        g0_eids: *const i32, g0_num: c_int, g1_eids: *const i32, g1_num: c_int,
    ) -> c_int;
    fn qd_prefetch_cold_wait(rt: *mut QdRuntimeHandle) -> c_int;
    fn qd_mark_moe_done(rt: *mut QdRuntimeHandle) -> c_int;
    fn qd_self_bench(rt: *mut QdRuntimeHandle, h0: *mut f64, h1: *mut f64, tf0: *mut f64, tp2_us: *mut f64) -> c_int;
    fn qd_q8_kv_append_batch(rt: *mut QdRuntimeHandle, gpu_slot: c_int, k_in: *const f32, v_in: *const f32, k_caches: QdSlotPtrs8, v_caches: QdSlotPtrs8, positions: QdSlotLens8, b: c_int, n_kv_heads: c_int, head_dim: c_int) -> c_int;
    fn qd_qsa_batch_decode_attn(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q: *const f32, k_caches: QdSlotPtrs8, v_caches: QdSlotPtrs8, seq_lens: QdSlotLens8, out: *mut f32, b: c_int, n_heads: c_int, n_kv_heads: c_int, head_dim: c_int) -> c_int;
    fn qd_gdn_conv1d_silu_batch(rt: *mut QdRuntimeHandle, gpu_slot: c_int, qkv_in: *const f32, conv_w: *const f32, conv_states: QdSlotPtrs8, qkv_out: *mut f32, b: c_int, c: c_int) -> c_int;
    fn qd_gdn_recurrent_step_batch(rt: *mut QdRuntimeHandle, gpu_slot: c_int, qkv: *const f32, alpha_raw: *const f32, beta_raw: *const f32, gate_in: *const f32, ssm_a: *const f32, ssm_dt_bias: *const f32, ssm_norm_w: *const f32, ssm_states: QdSlotPtrs8, out: *mut f32, b: c_int, num_heads: c_int, head_dim: c_int, qk_groups: c_int, eps: f32) -> c_int;
    fn qd_gdn_conv1d_silu_snap(rt: *mut QdRuntimeHandle, gpu_slot: c_int, qkv_in: *const f32, conv_w: *const f32, conv_state: *mut f32, conv_snaps: QdSlotPtrs8, qkv_out: *mut f32, m: c_int, c: c_int) -> c_int;
    fn qd_gdn_recurrent_step_snap(rt: *mut QdRuntimeHandle, gpu_slot: c_int, qkv: *const f32, alpha_raw: *const f32, beta_raw: *const f32, gate_in: *const f32, ssm_a: *const f32, ssm_dt_bias: *const f32, ssm_norm_w: *const f32, ssm_state: *mut f32, ssm_snaps: QdSlotPtrs8, out: *mut f32, m: c_int, num_heads: c_int, head_dim: c_int, qk_groups: c_int, eps: f32) -> c_int;
    fn qd_q8_kv_append_batch_spec(rt: *mut QdRuntimeHandle, gpu_slot: c_int, k_in: *const f32, v_in: *const f32, k_caches: QdSlotPtrs8, v_caches: QdSlotPtrs8, start_positions: QdSlotLens8, b: c_int, s: c_int, n_kv_heads: c_int, head_dim: c_int) -> c_int;
    fn qd_qsa_batch_spec_attn(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q: *const f32, k_caches: QdSlotPtrs8, v_caches: QdSlotPtrs8, start_positions: QdSlotLens8, out: *mut f32, b: c_int, s: c_int, n_heads: c_int, n_kv_heads: c_int, head_dim: c_int) -> c_int;
    fn qd_gdn_conv1d_silu_batch_spec(rt: *mut QdRuntimeHandle, gpu_slot: c_int, qkv_in: *const f32, conv_w: *const f32, conv_states: QdSlotPtrs8, conv_snaps: QdSlotPtrs16, qkv_out: *mut f32, b: c_int, s: c_int, c: c_int) -> c_int;
    fn qd_gdn_recurrent_step_batch_spec(rt: *mut QdRuntimeHandle, gpu_slot: c_int, qkv: *const f32, alpha_raw: *const f32, beta_raw: *const f32, gate_in: *const f32, ssm_a: *const f32, ssm_dt_bias: *const f32, ssm_norm_w: *const f32, ssm_states: QdSlotPtrs8, ssm_snaps: QdSlotPtrs16, out: *mut f32, b: c_int, s: c_int, num_heads: c_int, head_dim: c_int, qk_groups: c_int, eps: f32) -> c_int;
    fn qd_gr_up_gated_mean_mt_q8_soa(rt: *mut QdRuntimeHandle, gpu_slot: c_int, w_up_q8_soa: *const c_void, gr_lo_in: *const f32, xn: *const f32, hidden_out: *mut f32, m: c_int, hc: c_int, h: c_int, k: c_int) -> c_int;
    fn qd_gr_inject_norm_q8_mt(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *mut f32, sub_out: *const f32, prev_inj: *const f32, w_norm: *const f32, xn_out: *mut f32, m: c_int, hc: c_int, h: c_int, eps: f32, write_q8: c_int) -> c_int;
    fn qd_mirror_small_start(rt: *mut QdRuntimeHandle, src_gpu0: *const f32, count: c_int) -> c_int;
    fn qd_mirror_small_finish(rt: *mut QdRuntimeHandle, dst_gpu1: *mut f32, x_host_out: *mut f32, count: c_int) -> c_int;
    fn qd_relay_topk_g0_to_g1(rt: *mut QdRuntimeHandle, ids_g0: *const i32, w_g0: *const f32, ids_g1: *mut i32, w_g1: *mut f32, count: c_int) -> c_int;
    fn qd_relay_hidden_and_topk_start(rt: *mut QdRuntimeHandle, hidden_g0: *const f32, hidden_count: c_int, ids_g0: *const i32, w_g0: *const f32, topk_count: c_int, hidden_already_started: c_int) -> c_int;
    fn qd_relay_hidden_and_topk_finish(rt: *mut QdRuntimeHandle, hidden_g1: *mut f32, hidden_count: c_int, ids_g1: *mut i32, w_g1: *mut f32, topk_count: c_int) -> c_int;
    fn qd_stage_handoff_gpu0_to_gpu1_f32(rt: *mut QdRuntimeHandle, src_gpu0: *const f32, dst_gpu1: *mut f32, count: c_int) -> c_int;
    fn qd_mirror_tp2_readonly_g0_to_g1(rt: *mut QdRuntimeHandle, src_gpu0: *const f32, dst_gpu1: *mut f32, count: c_int) -> c_int;
    fn qd_add_f32_inplace(rt: *mut QdRuntimeHandle, gpu_slot: c_int, dst_gpu: *mut f32, src_gpu: *const f32, count: c_int) -> c_int;
    fn qd_socket_cold_pool_create(socket_id: c_int, num_layers: c_int, num_experts: c_int) -> *mut QdSocketColdPool;
    fn qd_socket_cold_pool_add_layer(pool: *mut QdSocketColdPool, layer: c_int, gate_raw: *const u8, up_raw: *const u8, down_raw: *const u8, gate_dtype: c_int, up_dtype: c_int, down_dtype: c_int, gate_exp_bytes: usize, up_exp_bytes: usize, down_exp_bytes: usize, cold_eids: *const i32, num_cold: c_int, h: c_int, ffn: c_int) -> c_int;
    fn qd_socket_cold_pool_destroy(pool: *mut QdSocketColdPool);
    fn qd_cpu_moe_cold_socket_f32(pool: *mut QdSocketColdPool, layer: c_int, x_host: *const f32, out_host: *mut f32, gate_raw: *const u8, up_raw: *const u8, down_raw: *const u8, gate_dtype: c_int, up_dtype: c_int, down_dtype: c_int, gate_exp_bytes: usize, up_exp_bytes: usize, down_exp_bytes: usize, job_eids: *const i32, job_offsets: *const i32, job_counts: *const i32, packed_tok_idx: *const i32, packed_tok_w: *const f32, num_jobs: c_int, m: c_int, h: c_int, ffn: c_int) -> c_int;
    fn qd_moe_hot_m1_iq(rt: *mut QdRuntimeHandle, gpu_slot: c_int, batch: *const QdM1HotBatch, gate_dtype: c_int, down_dtype: c_int, x_gpu: *const f32, act_gpu: *mut f32, accum_gpu: *mut f32, h: c_int, ffn: c_int) -> c_int;
    fn qd_moe_hot_grouped(rt: *mut QdRuntimeHandle, gpu_slot: c_int, plan_host: *const QdGroupedMoEPlan, gate_dtype: c_int, down_dtype: c_int, x_gpu: *const f32, act_gpu: *mut f32, accum_gpu: *mut f32, h: c_int, ffn: c_int) -> c_int;
    fn qd_moe_hot_grouped_from_topk(rt: *mut QdRuntimeHandle, gpu_slot: c_int, topk_ids_gpu: *const i32, topk_w_gpu: *const f32, exp_gate_ptrs_gpu: *const *const c_void, exp_up_ptrs_gpu: *const *const c_void, exp_down_ptrs_gpu: *const *const c_void, exp_gpu_slot_gpu: *const u8, target_gpu: c_int, gate_dtype: c_int, down_dtype: c_int, x_gpu: *const f32, act_gpu: *mut f32, accum_gpu: *mut f32, m: c_int, e: c_int, k_used: c_int, h: c_int, ffn: c_int) -> c_int;
    fn qd_moe_prefill_hmma_from_topk(rt: *mut QdRuntimeHandle, gpu_slot: c_int, topk_ids_gpu: *const i32, topk_w_gpu: *const f32, exp_gate_ptrs_gpu: *const *const c_void, exp_up_ptrs_gpu: *const *const c_void, exp_down_ptrs_gpu: *const *const c_void, exp_gpu_slot_gpu: *const u8, target_gpu: c_int, gate_dtype: c_int, down_dtype: c_int, x_gpu: *const f32, accum_gpu: *mut f32, m: c_int, e: c_int, k_used: c_int, h: c_int, ffn: c_int) -> c_int;
    fn qd_mirror_topk_g0_to_g1(rt: *mut QdRuntimeHandle, ids_g0: *const i32, w_g0: *const f32, ids_g1: *mut i32, w_g1: *mut f32, topk_count: c_int) -> c_int;
    fn qd_gather_raw_rows(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src: *const c_void, row_ids_gpu: *const u32, dst: *mut c_void, num_rows: c_int, row_bytes: usize) -> c_int;
    fn qd_bf16_to_q8_0_soa(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src_bf16_gpu: *const c_void, dst_soa_gpu: *mut c_void, n: c_int, k: c_int) -> c_int;
    fn qd_mtp_add_streams_broadcast(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h2: *const f32, e2: *const f32, r_out: *mut f32, t: c_int, hc: c_int, h: c_int) -> c_int;
    fn qd_argmax_prob_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, logits_gpu: *const f32, v: c_int, out_idx_host: *mut u32, out_prob_host: *mut f32) -> c_int;
    fn qd_q6_k_rows_to_q4_0_soa(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src_q6k_gpu: *const c_void, row_ids_gpu: *const u32, dst_q4_0_soa_gpu: *mut c_void, num_rows: c_int, k: c_int) -> c_int;
    fn qd_q6_k_to_q6_k_soa(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src_q6k_gpu: *const c_void, dst_q6k_soa_gpu: *mut c_void, n: c_int, k: c_int) -> c_int;
    fn qd_q6_k_soa_rows_to_q4_0_soa(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src_q6k_soa_gpu: *const c_void, src_vocab_rows: c_int, row_ids_gpu: *const u32, dst_q4_0_soa_gpu: *mut c_void, num_rows: c_int, k: c_int) -> c_int;
    fn qd_repack_iq_experts_soa(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src_dtype: c_int, experts_gpu: *mut c_void, num_experts: c_int, ffn: c_int, h: c_int) -> c_int;
    fn qd_argmax_prob_batch_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, logits_gpu: *const f32, b: c_int, v: c_int, out_idx_host: *mut u32, out_prob_host: *mut f32) -> c_int;
    fn qd_argmax_prob_batch_launch(rt: *mut QdRuntimeHandle, gpu_slot: c_int, logits_gpu: *const f32, b: c_int, v: c_int) -> c_int;
    fn qd_argmax_prob_batch_readback(rt: *mut QdRuntimeHandle, gpu_slot: c_int, b: c_int, out_idx_host: *mut u32, out_prob_host: *mut f32) -> c_int;
    fn qd_argmax_top2_prob_batch_launch(rt: *mut QdRuntimeHandle, gpu_slot: c_int, logits_gpu: *const f32, b: c_int, v: c_int) -> c_int;
    fn qd_argmax_top2_prob_batch_readback(rt: *mut QdRuntimeHandle, gpu_slot: c_int, b: c_int, out_idx1: *mut u32, out_prob1: *mut f32, out_idx2: *mut u32, out_prob2: *mut f32) -> c_int;
    fn qd_gdn_conv1d_silu_tree(rt: *mut QdRuntimeHandle, gpu_slot: c_int, qkv_in: *const f32, conv_w: *const f32, conv_state: *mut f32, conv_snaps: QdSlotPtrs16, d_meta: *const QdTreeMeta, qkv_out: *mut f32, m: c_int, c: c_int) -> c_int;
    fn qd_gdn_recurrent_step_tree(rt: *mut QdRuntimeHandle, gpu_slot: c_int, qkv: *const f32, alpha_raw: *const f32, beta_raw: *const f32, gate_in: *const f32, ssm_a: *const f32, ssm_dt_bias: *const f32, ssm_norm_w: *const f32, ssm_state: *mut f32, ssm_snaps: QdSlotPtrs16, d_meta: *const QdTreeMeta, out: *mut f32, m: c_int, num_heads: c_int, head_dim: c_int, qk_groups: c_int, eps: f32) -> c_int;
    fn qd_qsa_tree_attn(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q: *const f32, k_cache_q8: *const c_void, v_cache_q8: *const c_void, d_meta: *const QdTreeMeta, out: *mut f32, m_q: c_int, tree_base: c_int, tree_len: c_int, n_heads: c_int, n_kv_heads: c_int, head_dim: c_int) -> c_int;
    fn qd_q8_kv_compact_rows(rt: *mut QdRuntimeHandle, gpu_slot: c_int, k_cache_q8: *mut c_void, v_cache_q8: *mut c_void, start_pos: c_int, src_offsets: QdSlotLens16, count: c_int, n_kv_heads: c_int, head_dim: c_int) -> c_int;
    fn qd_q8_kv_append_batch_graph(rt: *mut QdRuntimeHandle, gpu_slot: c_int, k_in: *const f32, v_in: *const f32, d_k_table: *const *mut c_void, d_v_table: *const *mut c_void, d_meta: *const QdBatchStepMeta, b: c_int, s: c_int, n_kv_heads: c_int, head_dim: c_int) -> c_int;
    fn qd_qsa_batch_attn_graph(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q: *const f32, d_k_table: *const *mut c_void, d_v_table: *const *mut c_void, d_meta: *const QdBatchStepMeta, out: *mut f32, b: c_int, s: c_int, n_heads: c_int, n_kv_heads: c_int, head_dim: c_int, split_k: c_int) -> c_int;
    fn qd_gdn_conv1d_silu_batch_graph(rt: *mut QdRuntimeHandle, gpu_slot: c_int, qkv_in: *const f32, conv_w: *const f32, d_conv_table: *const *mut c_void, d_conv_snap_table: *const *mut c_void, max_snaps: c_int, d_meta: *const QdBatchStepMeta, qkv_out: *mut f32, b: c_int, s: c_int, c: c_int) -> c_int;
    fn qd_gdn_recurrent_step_batch_graph(rt: *mut QdRuntimeHandle, gpu_slot: c_int, qkv: *const f32, alpha_raw: *const f32, beta_raw: *const f32, gate_in: *const f32, ssm_a: *const f32, ssm_dt_bias: *const f32, ssm_norm_w: *const f32, d_ssm_table: *const *mut c_void, d_ssm_snap_table: *const *mut c_void, max_snaps: c_int, d_meta: *const QdBatchStepMeta, out: *mut f32, b: c_int, s: c_int, num_heads: c_int, head_dim: c_int, qk_groups: c_int, eps: f32) -> c_int;
    fn qd_qsa_decode_m1_dpos(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q: *const f32, k_cache: *const c_void, v_cache: *const c_void, d_pos: *const i32, out: *mut f32, n_heads: c_int, n_kv_heads: c_int, head_dim: c_int, split_k: c_int) -> c_int;
    fn qd_vit_bf16_to_fp16(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src_bf16: *const c_void, dst_fp16: *mut c_void, n: usize) -> c_int;
    fn qd_vit_layernorm_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, x: *const f32, w: *const f32, b: *const f32, y: *mut f32, m: c_int, d: c_int, eps: f32) -> c_int;
    fn qd_vit_gelu_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, x: *mut f32, n: usize) -> c_int;
    fn qd_vit_add_residual_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, dst: *mut f32, src: *const f32, n: usize) -> c_int;
    fn qd_vit_linear_fp16_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, w_fp16: *const c_void, bias_f32: *const f32, x_f32: *const f32, y_f32: *mut f32, m: c_int, n: c_int, k: c_int) -> c_int;
    fn qd_vit_linear_fused_fp16_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, w_fp16: *const c_void, bias_f32: *const f32, x_f32: *const f32, y_f32: *mut f32, res_dst_f32: *mut f32, apply_gelu: c_int, m: c_int, n: c_int, k: c_int) -> c_int;
    fn qd_vit_mha_2d_rope(rt: *mut QdRuntimeHandle, gpu_slot: c_int, qkv_f32: *const f32, pos_yx: *const i32, qkv_fp16_buf: *mut c_void, out_f32: *mut f32, n: c_int, n_heads: c_int, head_dim: c_int) -> c_int;
    fn qd_shexp_mt_gate_up_silu_iq4_xs(rt: *mut QdRuntimeHandle, gpu_slot: c_int, w_gate: *const c_void, w_up: *const c_void, x_gpu: *const f32, act_out: *mut f32, m: c_int, h: c_int, ffn: c_int) -> c_int;
    fn qd_argmax_top2_lse_batch_launch(rt: *mut QdRuntimeHandle, gpu_slot: c_int, logits_gpu: *const f32, b: c_int, v: c_int) -> c_int;
    fn qd_argmax_top2_lse_batch_readback(rt: *mut QdRuntimeHandle, gpu_slot: c_int, b: c_int, out_idx1: *mut u32, out_val1: *mut f32, out_idx2: *mut u32, out_val2: *mut f32, out_sume: *mut f32) -> c_int;
    fn qd_bf16_to_q4_0_soa(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src_bf16_gpu: *const c_void, dst_q4_0_soa_gpu: *mut c_void, n: c_int, k: c_int) -> c_int;
    fn qd_q8_0_soa_to_q4_0_soa(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src_q8_0_soa_gpu: *const c_void, dst_q4_0_soa_gpu: *mut c_void, n: c_int, k: c_int) -> c_int;
    fn qd_gdn_recurrent_step_tree_f16s(rt: *mut QdRuntimeHandle, gpu_slot: c_int, qkv: *const f32, alpha_raw: *const f32, beta_raw: *const f32, gate_in: *const f32, ssm_a: *const f32, ssm_dt_bias: *const f32, ssm_norm_w: *const f32, ssm_state: *mut f32, ssm_snaps_f16: QdSlotPtrs16, d_meta: *const QdTreeMeta, out: *mut f32, m: c_int, num_heads: c_int, head_dim: c_int, qk_groups: c_int, eps: f32) -> c_int;
    fn qd_unpack_f16_to_f32_bulk(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src_f16: *const c_void, dst_f32: *mut f32, count: usize) -> c_int;
    fn qd_pack_f32_to_f16_bulk(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src_f32: *const f32, dst_f16: *mut c_void, count: usize) -> c_int;
    fn qd_mtp_tree_gather_r(rt: *mut QdRuntimeHandle, gpu_slot: c_int, d_r_root: *const f32, d_r_tree: *const f32, d_r_out: *mut f32, d_meta: *const QdTreeMeta, b: c_int, hc_dim: c_int) -> c_int;
    fn qd_mtp_tree_scatter_r(rt: *mut QdRuntimeHandle, gpu_slot: c_int, d_r_in: *const f32, d_r_tree: *mut f32, d_meta: *const QdTreeMeta, b: c_int, hc_dim: c_int) -> c_int;
    fn qd_qsa_tree_attn_dmeta(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q: *const f32, k_cache_q8: *const c_void, v_cache_q8: *const c_void, d_meta: *const QdTreeMeta, out: *mut f32, m_q: c_int, n_heads: c_int, n_kv_heads: c_int, head_dim: c_int, split_k: c_int) -> c_int;
    fn qd_moe_init_carveouts(rt: *mut QdRuntimeHandle, gpu_slot: c_int) -> c_int;
    fn qd_linear_q4_0_soa_strided(rt: *mut QdRuntimeHandle, gpu_slot: c_int, weight_gpu: *const c_void, total_rows: c_int, active_rows: c_int, k: c_int, x_gpu: *const f32, y_gpu: *mut f32, m: c_int) -> c_int;
    fn qd_build_cert_q4_from_q6k_soa(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src_q6k_soa_gpu: *const c_void, dst_q4_0_soa_gpu: *mut c_void, dst_r_norm_gpu: *mut f32, v: c_int, k: c_int) -> c_int;
    fn qd_cert_lmhead_argmax_q4_q6k_soa(rt: *mut QdRuntimeHandle, gpu_slot: c_int, w_q4_soa_gpu: *const c_void, row_r_norm_gpu: *const f32, w_q6k_soa_gpu: *const c_void, x_gpu: *const f32, m: c_int, v: c_int, k: c_int) -> c_int;
    fn qd_cert_lmhead_read_surv_counts(rt: *mut QdRuntimeHandle, gpu_slot: c_int, m: c_int, out_counts_host: *mut i32) -> c_int;
    // v13.0 Hy4.1-flash + DFly2.1 native Volta (sm_70) FFI
    fn qd_hy41_linear_forward(rt: *mut QdRuntimeHandle, gpu_slot: c_int, weight_gpu: *const c_void, weight_dtype: c_int, x_gpu: *const f32, y_gpu: *mut f32, m: c_int, n: c_int, k: c_int, scale: f32, add_to_y: c_int, reuse_x_fp16: c_int) -> c_int;
    fn qd_hy41_rmsnorm_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, x: *const f32, w: *const f32, out: *mut f32, m: c_int, d: c_int, eps: f32) -> c_int;
    fn qd_hy41_hc_init_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, embd: *const f32, h4: *mut f32, m: c_int, hc: c_int, h: c_int) -> c_int;
    fn qd_hy41_hc_pre_reduce_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *const f32, mixes: *const f32, hc_scale: *const f32, hc_base: *const f32, cur_out: *mut f32, post_out: *mut f32, m: c_int, hc: c_int, h: c_int, hc_eps: f32, hc_mag: f32) -> c_int;
    fn qd_hy41_hc_post_add_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *mut f32, sub_out: *const f32, post: *const f32, m: c_int, hc: c_int, h: c_int) -> c_int;
    fn qd_hy41_hc_head_reduce_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *const f32, mixes: *const f32, hc_scale: *const f32, hc_base: *const f32, cur_out: *mut f32, m: c_int, hc: c_int, h: c_int, hc_eps: f32) -> c_int;
    fn qd_hy41_engram_pre_norm_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, rows_in: *const f32, lookup_norm: *const f32, valid: *const f32, out: *mut f32, m: c_int, n_cols: c_int, head_dim: c_int) -> c_int;
    fn qd_hy41_engram_fuse_delta_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *mut f32, kv_proj: *const f32, kv_bias: *const f32, egate: *const f32, pre_gamma: *const f32, hc_scale: *const f32, valid: *const f32, m: c_int, hc: c_int, h: c_int, n_cols: c_int) -> c_int;
    fn qd_hy41_split_q_and_rope_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q_full: *const f32, q_nope_out: *mut f32, q_pe_out: *mut f32, pos_gpu: *const i32, m: c_int, n_head: c_int, nope: c_int, rot: c_int, freq_base: f32) -> c_int;
    fn qd_hy41_kv_norm_rope_write_fp16(rt: *mut QdRuntimeHandle, gpu_slot: c_int, kv_a: *const f32, kv_a_norm_w: *const f32, kv_cache_fp16: *mut c_void, pos_gpu: *const i32, m: c_int, kv_rank: c_int, rot: c_int, rms_eps: f32, freq_base: f32, is_swa: c_int, swa_window: c_int) -> c_int;
    fn qd_hy41_mla_absorb_q_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q_nope_hm: *const f32, q_pe: *const f32, wk_b_gpu: *const c_void, wk_b_dtype: c_int, q_cur_out: *mut f32, m: c_int, n_head: c_int, nope: c_int, kv_rank: c_int, rot: c_int) -> c_int;
    fn qd_hy41_mla_unabsorb_v_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, attn_latent: *const f32, wv_b_gpu: *const c_void, wv_b_dtype: c_int, attn_out: *mut f32, m: c_int, n_head: c_int, kv_rank: c_int, v_dim: c_int) -> c_int;
    fn qd_hy41_mla_attn_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q_cur: *const f32, kv_cache_fp16: *const c_void, attn_sinks: *const f32, pos_gpu: *const i32, sel_idx: *const i32, n_sel: c_int, out_latent: *mut f32, m: c_int, n_head: c_int, kv_rank: c_int, rot: c_int, kq_scale: f32, is_swa: c_int, swa_window: c_int) -> c_int;
    fn qd_hy41_sigmoid_mul_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, attn_io: *mut f32, gate: *const f32, n: usize) -> c_int;
    fn qd_hy41_indexer_write_fp16(rt: *mut QdRuntimeHandle, gpu_slot: c_int, iv: *const f32, ig: *const f32, lid_cache_fp16: *mut c_void, pos_gpu: *const i32, m: c_int, idx_dim: c_int) -> c_int;
    fn qd_hy41_indexer_select_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, iq_raw: *const f32, iweights: *const f32, lid_cache_fp16: *const c_void, kpool_ape: *const f32, comp_norm_w: *const f32, pos_gpu: *const i32, sel_out: *mut i32, m: c_int, total_kv: c_int, idx_heads: c_int, idx_dim: c_int, rot: c_int, kpool: c_int, top_k: c_int, rms_eps: f32, freq_base: f32) -> c_int;
    fn qd_hy41_moe_router_top16_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, logits: *const f32, exp_bias: *const f32, topk_ids: *mut i32, topk_w: *mut f32, m: c_int, e: c_int, k_used: c_int, weights_scale: f32, weights_norm: c_int) -> c_int;
    fn qd_hy41_silu_mul_clamp_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, gate: *const f32, up: *const f32, out: *mut f32, n: usize, clamp_limit: f32) -> c_int;
    fn qd_hy41_moe_ep_forward(rt: *mut QdRuntimeHandle, gpu_slot: c_int, topk_ids_host: *const i32, topk_w_host: *const f32, exp_gate_ptrs_host: *const *const c_void, exp_up_ptrs_host: *const *const c_void, exp_down_ptrs_host: *const *const c_void, gate_dtype: c_int, up_dtype: c_int, down_dtype: c_int, x_gpu: *const f32, accum_gpu: *mut f32, scratch_gpu: *mut f32, m: c_int, e: c_int, k_used: c_int, h_lat: c_int, ffn: c_int, clamp_limit: f32) -> c_int;
    fn qd_hy41_embed_lookup_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, embd_gpu: *const c_void, embd_dtype: c_int, token_ids_gpu: *const i32, out_gpu: *mut f32, m: c_int, h: c_int) -> c_int;
    fn qd_hy41_bcast_gpu0_to_gpu1_f32(rt: *mut QdRuntimeHandle, src_gpu0: *const f32, dst_gpu1: *mut f32, count: c_int) -> c_int;
    fn qd_hy41_reduce_gpu1_into_gpu0_f32(rt: *mut QdRuntimeHandle, dst_gpu0: *mut f32, src_gpu1: *const f32, count: c_int) -> c_int;
    fn qd_hy41_dfly2_fuse_anchor_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, emb_block: *const f32, fused_eh: *const f32, gate0: *const f32, gate1: *const f32, gate2: *const f32, out_block: *mut f32, width: c_int, h: c_int) -> c_int;
    fn qd_hy41_add_scaled_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, dst: *mut f32, src: *const f32, scale: f32, n: usize) -> c_int;
    // v13.1 High-Speed Hy4.1-flash Extensions
    fn qd_hy41_moe_decode_from_topk(rt: *mut QdRuntimeHandle, gpu_slot: c_int, topk_ids_gpu: *const i32, topk_w_gpu: *const f32, exp_gate_ptrs_gpu: *const *const c_void, exp_up_ptrs_gpu: *const *const c_void, exp_down_ptrs_gpu: *const *const c_void, exp_gpu_slot_gpu: *const u8, target_gpu: c_int, gate_dtype: c_int, up_dtype: c_int, down_dtype: c_int, x_gpu: *const f32, accum_gpu: *mut f32, scratch_gpu: *mut f32, m: c_int, e: c_int, k_used: c_int, h_lat: c_int, ffn: c_int, clamp_limit: f32) -> c_int;
    fn qd_moe_prefill_hmma_hy41(rt: *mut QdRuntimeHandle, gpu_slot: c_int, topk_ids_gpu: *const i32, topk_w_gpu: *const f32, exp_gate_ptrs_gpu: *const *const c_void, exp_up_ptrs_gpu: *const *const c_void, exp_down_ptrs_gpu: *const *const c_void, exp_gpu_slot_gpu: *const u8, target_gpu: c_int, gate_dtype: c_int, down_dtype: c_int, x_gpu: *const f32, accum_gpu: *mut f32, m: c_int, e: c_int, k_used: c_int, h_lat: c_int, ffn: c_int, clamp_limit: f32) -> c_int;
    fn qd_hy41_kv_norm_rope_write_batch_fp16(rt: *mut QdRuntimeHandle, gpu_slot: c_int, kv_a: *const f32, kv_a_norm_w: *const f32, kv_caches_fp16: QdSlotPtrs8, pos_gpu: *const i32, b: c_int, kv_rank: c_int, rot: c_int, rms_eps: f32, freq_base: f32, is_swa: c_int, swa_window: c_int) -> c_int;
    fn qd_hy41_mla_attn_batch_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q_cur: *const f32, kv_caches_fp16: QdSlotPtrs8, attn_sinks: *const f32, pos_gpu: *const i32, out_latent: *mut f32, b: c_int, n_head: c_int, kv_rank: c_int, rot: c_int, kq_scale: f32, is_swa: c_int, swa_window: c_int) -> c_int;
    fn qd_hy41_indexer_write_batch_fp16(rt: *mut QdRuntimeHandle, gpu_slot: c_int, iv: *const f32, ig: *const f32, lid_caches_fp16: QdSlotPtrs8, pos_gpu: *const i32, b: c_int, idx_dim: c_int) -> c_int;
    fn qd_hy41_vit_mha_bidir(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q_f32: *const f32, k_f32: *const f32, v_f32: *const f32, scratch_fp16: *mut c_void, out_f32: *mut f32, n: c_int, n_heads: c_int, head_dim: c_int) -> c_int;
    fn qd_hy41_dequant_to_q8_0_soa(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src_gpu: *const c_void, src_dtype: c_int, dst_q8_0_soa_gpu: *mut c_void, n: c_int, k: c_int) -> c_int;
    fn qd_hy41_relay_f32_g0_to_g1(rt: *mut QdRuntimeHandle, src_g0: *const f32, dst_g1: *mut f32, count: c_int) -> c_int;
    fn qd_hy41_reduce_f32_g1_to_g0(rt: *mut QdRuntimeHandle, dst_g0: *mut f32, src_g1: *const f32, count: c_int) -> c_int;
    fn qd_hy41_relay_i32_g0_to_g1(rt: *mut QdRuntimeHandle, src_g0: *const i32, dst_g1: *mut i32, count: c_int) -> c_int;
    fn qd_hy41_hc_pre_reduce_rmsnorm_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *const f32, mixes: *const f32, hc_scale: *const f32, hc_base: *const f32, norm_w: *const f32, cur_out: *mut f32, post_out: *mut f32, m: c_int, hc: c_int, h: c_int, hc_eps: f32, hc_mag: f32, rms_eps: f32) -> c_int;
    fn qd_hy41_rmsnorm_hc_post_add_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *mut f32, sub_out: *const f32, norm_w: *const f32, post: *const f32, m: c_int, hc: c_int, h: c_int, rms_eps: f32) -> c_int;
    fn qd_hy41_dfly2_fuse_anchor_batch_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, emb_block: *const f32, fused_eh: *const f32, gate0: *const f32, gate1: *const f32, gate2: *const f32, out_block: *mut f32, b: c_int, s: c_int, h: c_int) -> c_int;
    fn qd_hy41_kv_norm_rope_write_batch_spec_fp16(rt: *mut QdRuntimeHandle, gpu_slot: c_int, kv_a: *const f32, kv_a_norm_w: *const f32, kv_caches_fp16: QdSlotPtrs8, pos_gpu: *const i32, b: c_int, s: c_int, kv_rank: c_int, rot: c_int, rms_eps: f32, freq_base: f32, is_swa: c_int, swa_window: c_int) -> c_int;
    fn qd_hy41_mla_attn_batch_spec_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q_cur: *const f32, kv_caches_fp16: QdSlotPtrs8, attn_sinks: *const f32, pos_gpu: *const i32, out_latent: *mut f32, b: c_int, s: c_int, n_head: c_int, kv_rank: c_int, rot: c_int, kq_scale: f32, is_swa: c_int, swa_window: c_int) -> c_int;
    fn qd_hy41_indexer_write_batch_spec_fp16(rt: *mut QdRuntimeHandle, gpu_slot: c_int, iv: *const f32, ig: *const f32, lid_caches_fp16: QdSlotPtrs8, pos_gpu: *const i32, b: c_int, s: c_int, idx_dim: c_int) -> c_int;
    fn qd_hy41_dfly2_add_argmax_to_i32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, base_logits: *mut f32, corr_logits: *const f32, step_ids_out: *mut i32, all_drafts_out: *mut i32, all_probs_out: *mut f32, all_conf_out: *mut f32, temps_gpu: *const f32, seeds_gpu: *const u64, b: c_int, k: c_int, j_slot: c_int, vocab_size: c_int) -> c_int;
    fn qd_hy41_rmsnorm_hc_post_add_to_q8_1_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *mut f32, sub_out: *const f32, norm_w: *const f32, post: *const f32, m: c_int, hc: c_int, h: c_int, rms_eps: f32) -> c_int;
    fn qd_hy41_shexp_mt_gate_up_silu_q8_soa(rt: *mut QdRuntimeHandle, gpu_slot: c_int, w_gate_soa: *const c_void, w_up_soa: *const c_void, x_gpu: *const f32, act_out: *mut f32, m: c_int, h: c_int, ffn: c_int, reuse_x_q8: c_int) -> c_int;
    fn qd_hy41_rmsnorm_to_q8_1_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, x: *const f32, w: *const f32, out: *mut f32, m: c_int, d: c_int, eps: f32) -> c_int;
    fn qd_hy41_sigmoid_mul_to_q8_1_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, attn_in: *const f32, gate: *const f32, n: usize) -> c_int;
    fn qd_hy41_hc_pre_reduce_rmsnorm_to_q8_1_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *const f32, mixes: *const f32, hc_scale: *const f32, hc_base: *const f32, norm_w: *const f32, cur_out: *mut f32, post_out: *mut f32, m: c_int, hc: c_int, h: c_int, hc_eps: f32, hc_mag: f32, rms_eps: f32) -> c_int;
    fn qd_hy41_relay_q8_1_g0_to_g1(rt: *mut QdRuntimeHandle, elems: c_int) -> c_int;
    fn qd_hy41_wait_dma0_on_compute0(rt: *mut QdRuntimeHandle) -> c_int;
    fn qd_pin_current_thread_to_gpu(rt: *mut QdRuntimeHandle, gpu_slot: c_int) -> c_int;
    fn qd_hy41_split_q_and_mrope_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q_full: *const f32, q_nope_hm: *mut f32, q_pe_out: *mut f32, pos_gpu: *const i32, mrope_pos3_gpu: *const i32, m: c_int, n_head: c_int, nope: c_int, rot: c_int, freq_base: f32) -> c_int;
    fn qd_hy41_kv_norm_mrope_write_fp16(rt: *mut QdRuntimeHandle, gpu_slot: c_int, kv_a: *const f32, kv_a_norm_w: *const f32, kv_cache_fp16: *mut c_void, pos_gpu: *const i32, mrope_pos3_gpu: *const i32, m: c_int, kv_rank: c_int, rot: c_int, rms_eps: f32, freq_base: f32, is_swa: c_int, swa_window: c_int) -> c_int;
    fn qd_hy41_kv_norm_mrope_write_batch_fp16(rt: *mut QdRuntimeHandle, gpu_slot: c_int, kv_a: *const f32, kv_a_norm_w: *const f32, kv_caches_fp16: QdSlotPtrs8, pos_gpu: *const i32, mrope_pos3_gpu: *const i32, b: c_int, kv_rank: c_int, rot: c_int, rms_eps: f32, freq_base: f32, is_swa: c_int, swa_window: c_int) -> c_int;
    fn qd_hy41_mla_attn_batch_sel_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q_cur: *const f32, kv_caches_fp16: QdSlotPtrs8, attn_sinks: *const f32, pos_gpu: *const i32, sel_idx: *const i32, n_sel: c_int, out_latent: *mut f32, b: c_int, n_head: c_int, kv_rank: c_int, rot: c_int, kq_scale: f32, is_swa: c_int, swa_window: c_int) -> c_int;
    fn qd_hy41_mla_attn_batch_spec_sel_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, q_cur: *const f32, kv_caches_fp16: QdSlotPtrs8, attn_sinks: *const f32, pos_gpu: *const i32, sel_idx: *const i32, n_sel: c_int, out_latent: *mut f32, b: c_int, s: c_int, n_head: c_int, kv_rank: c_int, rot: c_int, kq_scale: f32, is_swa: c_int, swa_window: c_int) -> c_int;
    fn qd_hy41_indexer_pool_write_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, iv: *const f32, ig: *const f32, tail_buf_q8: *mut c_void, pool_cache_q8: *mut c_void, kpool_ape: *const f32, comp_norm_w: *const f32, pos_gpu: *const i32, m: c_int, idx_dim: c_int, rot: c_int, kpool: c_int, rms_eps: f32, freq_base: f32) -> c_int;
    fn qd_hy41_indexer_pool_write_batch_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, iv: *const f32, ig: *const f32, tail_bufs_q8: QdSlotPtrs8, pool_caches_q8: QdSlotPtrs8, kpool_ape: *const f32, comp_norm_w: *const f32, pos_gpu: *const i32, b: c_int, s: c_int, idx_dim: c_int, rot: c_int, kpool: c_int, rms_eps: f32, freq_base: f32) -> c_int;
    fn qd_hy41_indexer_select_pooled_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, iq_raw: *const f32, iweights: *const f32, pool_cache_q8: *const c_void, pos_gpu: *const i32, sel_out_gpu: *mut i32, h_sel_out_opt: *mut i32, m: c_int, total_kv: c_int, idx_heads: c_int, idx_dim: c_int, rot: c_int, kpool: c_int, top_k: c_int, freq_base: f32) -> c_int;
    fn qd_malloc_pinned_host(bytes: usize, out_ptr: *mut *mut c_void) -> c_int;
    fn qd_free_pinned_host(ptr: *mut c_void);
    fn qd_hy41_host_kv_gather_pack(rt: *mut QdRuntimeHandle, host_kv_q8: *const c_void, host_stage_q8: *mut c_void, gpu0_stage_q8: *mut c_void, gpu1_stage_q8: *mut c_void, h_sel_in: *const i32, sel_out_g0: *mut i32, sel_out_g1: *mut i32, m: c_int, top_k: c_int, max_staged_rows: c_int, out_n_unique: *mut c_int) -> c_int;
    fn qd_hy41_mask_tool_logits_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, logits: *mut f32, n_rows: c_int, vocab_size: c_int) -> c_int;
    fn qd_shexp_mt_gate_up_silu_iq4xs_q4k(rt: *mut QdRuntimeHandle, gpu_slot: c_int, w_gate_iq4xs: *const c_void, w_up_q4k: *const c_void, x_gpu: *const f32, act_out: *mut f32, m: c_int, h: c_int, ffn: c_int) -> c_int;
    fn qd_f32_to_q8_0_soa(rt: *mut QdRuntimeHandle, gpu_slot: c_int, src_f32_gpu: *const f32, dst_soa_gpu: *mut c_void, n: c_int, k: c_int) -> c_int;
    fn qd_sample_batch_gumbel_launch(rt: *mut QdRuntimeHandle, gpu_slot: c_int, logits_gpu: *const f32, d_sample_meta: *const QdSampleMeta, m: c_int, v: c_int) -> c_int;
    fn qd_sample_batch_gumbel_readback(rt: *mut QdRuntimeHandle, gpu_slot: c_int, m: c_int, out_idxs_host: *mut u32) -> c_int;
    fn qd_gr_inject_norm_q8_inj_mt(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *mut f32, sub_out: *const f32, prev_inj: *const f32, w_norm: *const f32, next_w_inj: *const f32, xn_out: *mut f32, next_inj_part_out: *mut f32, m: c_int, hc: c_int, h: c_int, eps: f32, write_q8: c_int, prev_inj_is_part: c_int) -> c_int;
    fn qd_gr_inject_add_part_f32(rt: *mut QdRuntimeHandle, gpu_slot: c_int, h4: *mut f32, sub_out: *const f32, inject_part: *const f32, m: c_int, hc: c_int, h: c_int) -> c_int;
    fn qd_qsa_apply_sigmoid_gate_q8(rt: *mut QdRuntimeHandle, gpu_slot: c_int, attn_out: *mut f32, gate: *const f32, n: c_int) -> c_int;
    fn qd_gr_up_gated_mean_mt_q8_soa_ex(rt: *mut QdRuntimeHandle, gpu_slot: c_int, w_up_q8_soa: *const c_void, gr_lo_in: *const f32, xn: *const f32, hidden_out: *mut f32, m: c_int, hc: c_int, h: c_int, k: c_int, write_q8: c_int) -> c_int;
    fn qd_moe_hot_grouped_from_router(rt: *mut QdRuntimeHandle, gpu_slot: c_int, router_logits_gpu: *const f32, exp_gate_ptrs_gpu: *const *const c_void, exp_up_ptrs_gpu: *const *const c_void, exp_down_ptrs_gpu: *const *const c_void, exp_gpu_slot_gpu: *const u8, target_gpu: c_int, gate_dtype: c_int, down_dtype: c_int, x_gpu: *const f32, act_gpu: *mut f32, accum_gpu: *mut f32, m: c_int, e: c_int, k_used: c_int, h: c_int, ffn: c_int) -> c_int;
}


#[cfg(feature = "cuda_linked")]
#[inline]
fn ck(rc: c_int, msg: &str) -> Result<()> {
    if rc != 0 {
        return Err(QdError::Cuda(rc, msg.to_string()));
    }
    Ok(())
}

pub fn probe_devices() -> Result<Vec<DeviceInfo>> {
    
#[cfg(feature = "cuda_linked")]
    {
        let mut count: c_int = 0;
        ck(unsafe { qd_get_device_count(&mut count) }, "cudaGetDeviceCount")?;
        let mut out = Vec::with_capacity(count as usize);
        for d in 0..count {
            let mut raw = QdDeviceInfoRaw {
                device_id: d, major: 0, minor: 0, sm_count: 0, pci_bus_id: 0,
                total_mem_bytes: 0, free_mem_bytes: 0, name: [0; 128],
            };
            ck(unsafe { qd_get_device_info(d, &mut raw) }, "cudaGetDeviceProperties")?;
            let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) }.to_string_lossy().into_owned();
            out.push(DeviceInfo {
                device_id: raw.device_id as usize,
                compute_cap: (raw.major, raw.minor),
                sm_count: raw.sm_count,
                pci_bus_id: raw.pci_bus_id,
                total_mem_bytes: raw.total_mem_bytes,
                free_mem_bytes: raw.free_mem_bytes,
                name,
            });
        }
        Ok(out)
    }
    #[cfg(not(feature = "cuda_linked"))]
    { Ok(Vec::new()) }
}

pub struct CudaRuntime {
    handle: *mut QdRuntimeHandle,
    pub gpu_ids: Vec<i32>,
}

unsafe impl Send for CudaRuntime {}
unsafe impl Sync for CudaRuntime {}

impl CudaRuntime {
    pub fn new(gpu_ids: &[i32]) -> Result<Self> {
        
#[cfg(feature = "cuda_linked")]
        {
            let h = unsafe { qd_runtime_init(gpu_ids.len() as c_int, gpu_ids.as_ptr()) };
            if h.is_null() { return Err(QdError::Cuda(-1, "qd_runtime_init failed".into())); }
            Ok(Self { handle: h, gpu_ids: gpu_ids.to_vec() })
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = gpu_ids; Err(QdError::Cuda(-1, "Built without CUDA".into())) }
    }

    pub fn mem_info(&self, gpu_slot: usize) -> Result<(u64, u64)> {
        
#[cfg(feature = "cuda_linked")]
        {
            let (mut f, mut t) = (0u64, 0u64);
            ck(unsafe { qd_get_mem_info(self.handle, gpu_slot as c_int, &mut f, &mut t) }, "qd_get_mem_info")?;
            Ok((f, t))
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = gpu_slot; Ok((0, 0)) }
    }

    pub fn p2p_enabled(&self) -> bool {
        
#[cfg(feature = "cuda_linked")]
        { unsafe { qd_runtime_p2p_enabled(self.handle) != 0 } }
        #[cfg(not(feature = "cuda_linked"))]
        { false }
    }

    pub fn sync_all(&self) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_runtime_sync_all(self.handle) }, "qd_runtime_sync_all") }
        #[cfg(not(feature = "cuda_linked"))]
        { Ok(()) }
    }

    pub fn sync_gpu(&self, gpu_slot: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_runtime_sync_gpu(self.handle, gpu_slot as c_int) }, "qd_runtime_sync_gpu") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = gpu_slot; Ok(()) }
    }

    pub fn self_bench(&self) -> Result<SiliconBenchReport> {
        
#[cfg(feature = "cuda_linked")]
        {
            let (mut h0, mut h1, mut tf0, mut tp2_us) = (0.0, 0.0, 0.0, 0.0);
            ck(unsafe { qd_self_bench(self.handle, &mut h0, &mut h1, &mut tf0, &mut tp2_us) }, "qd_self_bench")?;
            Ok(SiliconBenchReport {
                hbm2_gbs_gpu0: h0, hbm2_gbs_gpu1: h1, wmma_tflops_gpu0: tf0,
                tp2_allreduce_us: tp2_us, p2p_enabled: self.p2p_enabled(),
            })
        }
        #[cfg(not(feature = "cuda_linked"))]
        { Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn malloc_gpu(&self, gpu_slot: usize, bytes: usize) -> Result<*mut c_void> {
        
#[cfg(feature = "cuda_linked")]
        {
            let p = unsafe { qd_malloc_gpu(self.handle, gpu_slot as c_int, bytes) };
            if p.is_null() { return Err(QdError::Cuda(-2, format!("cudaMalloc({}B, gpu={}) failed", bytes, gpu_slot))); }
            Ok(p)
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, bytes); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn free_gpu(&self, gpu_slot: usize, ptr: *mut c_void) {
        
#[cfg(feature = "cuda_linked")]
        { unsafe { qd_free_gpu(self.handle, gpu_slot as c_int, ptr); } }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, ptr); }
    }

    pub fn upload_bytes(&self, gpu_slot: usize, dst_gpu: *mut c_void, src: &[u8], async_dma: bool) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_memcpy_h2d(self.handle, gpu_slot as c_int, dst_gpu, src.as_ptr() as *const c_void, src.len(), if async_dma { 1 } else { 0 }) }, "qd_memcpy_h2d") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, dst_gpu, src, async_dma); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn upload_bytes_nosync(&self, gpu_slot: usize, dst_gpu: *mut c_void, src: &[u8]) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_memcpy_h2d_nosync(self.handle, gpu_slot as c_int, dst_gpu, src.as_ptr() as *const c_void, src.len()) }, "qd_memcpy_h2d_nosync") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, dst_gpu, src); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn download_bytes(&self, gpu_slot: usize, dst: &mut [u8], src_gpu: *const c_void) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_memcpy_d2h(self.handle, gpu_slot as c_int, dst.as_mut_ptr() as *mut c_void, src_gpu, dst.len()) }, "qd_memcpy_d2h") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, dst, src_gpu); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn download_bytes_nosync(&self, gpu_slot: usize, dst: &mut [u8], src_gpu: *const c_void) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_memcpy_d2h_nosync(self.handle, gpu_slot as c_int, dst.as_mut_ptr() as *mut c_void, src_gpu, dst.len()) }, "qd_memcpy_d2h_nosync") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, dst, src_gpu); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn download_f32(&self, gpu_slot: usize, dst: &mut [f32], src_gpu: *const f32) -> Result<()> {
        let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len() * 4) };
        self.download_bytes(gpu_slot, bytes, src_gpu as *const c_void)
    }

    pub fn memcpy_d2d(&self, gpu_slot: usize, dst_gpu: *mut c_void, src_gpu: *const c_void, bytes: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_memcpy_d2d(self.handle, gpu_slot as c_int, dst_gpu, src_gpu, bytes) }, "qd_memcpy_d2d") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, dst_gpu, src_gpu, bytes); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn memset_zero(&self, gpu_slot: usize, dst_gpu: *mut c_void, bytes: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_memset_gpu(self.handle, gpu_slot as c_int, dst_gpu, 0, bytes) }, "qd_memset_gpu") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, dst_gpu, bytes); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn memcpy_h2d(&self, gpu_slot: usize, dst_gpu: *mut c_void, src_host: *const c_void, bytes: usize, async_dma: bool) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_memcpy_h2d(self.handle, gpu_slot as c_int, dst_gpu, src_host, bytes, if async_dma { 1 } else { 0 }) }, "qd_memcpy_h2d") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, dst_gpu, src_host, bytes, async_dma); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn memcpy_d2h(&self, gpu_slot: usize, dst_host: *mut c_void, src_gpu: *const c_void, bytes: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_memcpy_d2h(self.handle, gpu_slot as c_int, dst_host, src_gpu, bytes) }, "qd_memcpy_d2h") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, dst_host, src_gpu, bytes); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn memset_gpu(&self, gpu_slot: usize, dst_gpu: *mut c_void, value: i32, bytes: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_memset_gpu(self.handle, gpu_slot as c_int, dst_gpu, value as c_int, bytes) }, "qd_memset_gpu") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, dst_gpu, value, bytes); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_hot_m1_q4k_q51(&self, gpu_slot: usize, batch: &QdM1HotBatch, x: *const f32, act: *mut f32, accum: *mut f32, h: usize, ffn: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_moe_hot_m1_q4k_q51(self.handle, gpu_slot as c_int, batch as *const QdM1HotBatch, x, act, accum, h as c_int, ffn as c_int) }, "qd_moe_hot_m1_q4k_q51") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, batch, x, act, accum, h, ffn); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gr_up_gated_mean_m1_q8_soa(&self, gpu_slot: usize, w_up: *const c_void, gr_lo: *const f32, xn: *const f32, hidden_out: *mut f32, hc: usize, h: usize, k: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gr_up_gated_mean_m1_q8_soa(self.handle, gpu_slot as c_int, w_up, gr_lo, xn, hidden_out, hc as c_int, h as c_int, k as c_int) }, "qd_gr_up_gated_mean_m1_q8_soa") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w_up, gr_lo, xn, hidden_out, hc, h, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shexp_m1_gate_up_silu_q8_soa(&self, gpu_slot: usize, w_gate: *const c_void, w_up: *const c_void, x: *const f32, act_out: *mut f32, h: usize, ffn: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_shexp_m1_gate_up_silu_q8_soa(self.handle, gpu_slot as c_int, w_gate, w_up, x, act_out, h as c_int, ffn as c_int) }, "qd_shexp_m1_gate_up_silu_q8_soa") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w_gate, w_up, x, act_out, h, ffn); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn argmax_f32(&self, gpu_slot: usize, logits: *const f32, n: usize) -> Result<u32> {
        #[cfg(feature = "cuda_linked")]
        {
            let mut idx: u32 = 0;
            ck(unsafe { qd_argmax_f32(self.handle, gpu_slot as c_int, logits, n as c_int, &mut idx) }, "qd_argmax_f32")?;
            Ok(idx)
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, logits, n); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn argmax_batch_f32(&self, gpu_slot: usize, logits: *const f32, m: usize, v: usize, out_idxs: &mut [u32]) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_argmax_batch_f32(self.handle, gpu_slot as c_int, logits, m as c_int, v as c_int, out_idxs.as_mut_ptr()) }, "qd_argmax_batch_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, logits, m, v, out_idxs); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefetch_cold_start(
        &self,
        bufs: &QdPrefetchColdBuffers,
        gate_raw: &[u8], up_raw: &[u8], down_raw: &[u8],
        gate_eb: usize, up_eb: usize, down_eb: usize,
        g0_eids: &[i32], g1_eids: &[i32],
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_prefetch_cold_start(
                    self.handle, bufs as *const QdPrefetchColdBuffers,
                    gate_raw.as_ptr(), up_raw.as_ptr(), down_raw.as_ptr(),
                    gate_eb, up_eb, down_eb,
                    g0_eids.as_ptr(), g0_eids.len() as c_int,
                    g1_eids.as_ptr(), g1_eids.len() as c_int,
                )
            }, "qd_prefetch_cold_start")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (bufs, gate_raw, up_raw, down_raw, gate_eb, up_eb, down_eb, g0_eids, g1_eids); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn prefetch_cold_wait(&self) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_prefetch_cold_wait(self.handle) }, "qd_prefetch_cold_wait") }
        #[cfg(not(feature = "cuda_linked"))]
        { Ok(()) }
    }

    pub fn mark_moe_done(&self) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_mark_moe_done(self.handle) }, "qd_mark_moe_done") }
        #[cfg(not(feature = "cuda_linked"))]
        { Ok(()) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_forward(&self, gpu_slot: usize, w: *const c_void, dt: TensorDType, x: *const f32, y: *mut f32, m: usize, n: usize, k: usize, add: bool) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_linear_forward(self.handle, gpu_slot as c_int, w, dt as c_int, x, y, m as c_int, n as c_int, k as c_int, if add { 1 } else { 0 }) }, "qd_linear_forward") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w, dt, x, y, m, n, k, add); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_forward_ex(&self, gpu_slot: usize, w: *const c_void, dt: TensorDType, x: *const f32, y: *mut f32, m: usize, n: usize, k: usize, scale: f32, add: bool, reuse_x: bool) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_linear_forward_ex(self.handle, gpu_slot as c_int, w, dt as c_int, x, y, m as c_int, n as c_int, k as c_int, scale, if add { 1 } else { 0 }, if reuse_x { 1 } else { 0 }) }, "qd_linear_forward_ex") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w, dt, x, y, m, n, k, scale, add, reuse_x); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_forward_scaled(&self, gpu_slot: usize, w: *const c_void, dt: TensorDType, x: *const f32, y: *mut f32, m: usize, n: usize, k: usize, scale: f32, add: bool) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_linear_forward_scaled(self.handle, gpu_slot as c_int, w, dt as c_int, x, y, m as c_int, n as c_int, k as c_int, scale, if add { 1 } else { 0 }) }, "qd_linear_forward_scaled") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w, dt, x, y, m, n, k, scale, add); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn upload_cold_via_pinned(&self, gpu_slot: usize, dst_gpu: *mut c_void, src: &[u8]) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_upload_cold_via_pinned(self.handle, gpu_slot as c_int, dst_gpu, src.as_ptr() as *const c_void, src.len()) }, "qd_upload_cold_via_pinned") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, dst_gpu, src); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn per_stream_rmsnorm(&self, gpu_slot: usize, x: *const f32, w: *const f32, out: *mut f32, m: usize, hc: usize, h: usize, eps: f32) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_per_stream_rmsnorm_f32(self.handle, gpu_slot as c_int, x, w, out, m as c_int, hc as c_int, h as c_int, eps) }, "qd_per_stream_rmsnorm") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, x, w, out, m, hc, h, eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gr_norm_inject(&self, gpu_slot: usize, h4: *const f32, w_norm: *const f32, w_inject: *const f32, xn_out: *mut f32, inj_out: *mut f32, m: usize, hc: usize, h: usize, eps: f32, write_x_fp16: bool) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gr_norm_inject_f32(self.handle, gpu_slot as c_int, h4, w_norm, w_inject, xn_out, inj_out, m as c_int, hc as c_int, h as c_int, eps, if write_x_fp16 { 1 } else { 0 }) }, "qd_gr_norm_inject") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, w_norm, w_inject, xn_out, inj_out, m, hc, h, eps, write_x_fp16); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gr_inject_and_next_norm(
        &self, gpu_slot: usize,
        h4: *mut f32, sub_out: *const f32, prev_inj: *const f32,
        next_w_norm: *const f32, next_w_inj: *const f32,
        xn_out: *mut f32, next_inj_out: *mut f32,
        m: usize, hc: usize, h: usize, eps: f32, write_x_fp16: bool,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gr_inject_and_next_norm_f32(self.handle, gpu_slot as c_int, h4, sub_out, prev_inj, next_w_norm, next_w_inj, xn_out, next_inj_out, m as c_int, hc as c_int, h as c_int, eps, if write_x_fp16 { 1 } else { 0 }) }, "qd_gr_inject_and_next_norm") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, sub_out, prev_inj, next_w_norm, next_w_inj, xn_out, next_inj_out, m, hc, h, eps, write_x_fp16); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gr_inject_norm_q8_m1(
        &self, gpu_slot: usize,
        h4: *mut f32, sub_out: *const f32, prev_inj: *const f32,
        w_norm: *const f32, xn_out: *mut f32,
        hc: usize, h: usize, eps: f32, write_q8: bool,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gr_inject_norm_q8_m1(self.handle, gpu_slot as c_int, h4, sub_out, prev_inj, w_norm, xn_out, hc as c_int, h as c_int, eps, if write_q8 { 1 } else { 0 }) }, "qd_gr_inject_norm_q8_m1") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, sub_out, prev_inj, w_norm, xn_out, hc, h, eps, write_q8); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn graph_begin_capture(&self, gpu_slot: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_graph_begin_capture(self.handle, gpu_slot as c_int) }, "qd_graph_begin_capture") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = gpu_slot; Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn graph_end_capture(&self, gpu_slot: usize) -> Result<*mut c_void> {
        #[cfg(feature = "cuda_linked")]
        {
            let mut exec: *mut c_void = std::ptr::null_mut();
            ck(unsafe { qd_graph_end_capture(self.handle, gpu_slot as c_int, &mut exec) }, "qd_graph_end_capture")?;
            Ok(exec)
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = gpu_slot; Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn graph_launch(&self, gpu_slot: usize, graph_exec: *mut c_void) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_graph_launch(self.handle, gpu_slot as c_int, graph_exec) }, "qd_graph_launch") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, graph_exec); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn graph_destroy(&self, gpu_slot: usize, graph_exec: *mut c_void) {
        #[cfg(feature = "cuda_linked")]
        { unsafe { qd_graph_destroy(self.handle, gpu_slot as c_int, graph_exec); } }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, graph_exec); }
    }

    pub fn silu_scale_inplace(&self, gpu_slot: usize, x: *mut f32, scale: f32, n: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_silu_scale_inplace_f32(self.handle, gpu_slot as c_int, x, scale, n as c_int) }, "qd_silu_scale_inplace") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, x, scale, n); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn gr_gated_mean(&self, gpu_slot: usize, xn: *const f32, up_logits: *const f32, mixed: *mut f32, m: usize, hc: usize, h: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gr_gated_mean_f32(self.handle, gpu_slot as c_int, xn, up_logits, mixed, m as c_int, hc as c_int, h as c_int) }, "qd_gr_gated_mean") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, xn, up_logits, mixed, m, hc, h); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn gr_inject_add(&self, gpu_slot: usize, h4: *mut f32, sub_out: *const f32, inject_logits: *const f32, m: usize, hc: usize, h: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gr_inject_add_f32(self.handle, gpu_slot as c_int, h4, sub_out, inject_logits, m as c_int, hc as c_int, h as c_int) }, "qd_gr_inject_add") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, sub_out, inject_logits, m, hc, h); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn broadcast_emb_to_h4(&self, gpu_slot: usize, emb: *const f32, h4_out: *mut f32, m: usize, hc: usize, h: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_broadcast_emb_to_h4_f32(self.handle, gpu_slot as c_int, emb, h4_out, m as c_int, hc as c_int, h as c_int) }, "qd_broadcast_emb_to_h4") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, emb, h4_out, m, hc, h); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn ple_inject(&self, gpu_slot: usize, hidden: *mut f32, ple_emb: *const f32, gate_scale: *const f32, m: usize, h: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_ple_inject(self.handle, gpu_slot as c_int, hidden, ple_emb, gate_scale, m as c_int, h as c_int) }, "qd_ple_inject") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, hidden, ple_emb, gate_scale, m, h); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv1d_silu(&self, gpu_slot: usize, qkv_in: *const f32, conv_w: *const f32, conv_state: *mut f32, qkv_out: *mut f32, m: usize, c: usize, k_conv: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gdn_conv1d_silu(self.handle, gpu_slot as c_int, qkv_in, conv_w, conv_state, qkv_out, m as c_int, c as c_int, k_conv as c_int) }, "qd_gdn_conv1d_silu") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, qkv_in, conv_w, conv_state, qkv_out, m, c, k_conv); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrent_step(&self, gpu_slot: usize, qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32, ssm_a: *const f32, ssm_dt: *const f32, ssm_norm: *const f32, state: *mut f32, out: *mut f32, m: usize, nh: usize, hd: usize, qkg: usize, eps: f32) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gdn_recurrent_step(self.handle, gpu_slot as c_int, qkv, alpha, beta, gate, ssm_a, ssm_dt, ssm_norm, state, out, m as c_int, nh as c_int, hd as c_int, qkg as c_int, eps) }, "qd_gdn_recurrent_step") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, qkv, alpha, beta, gate, ssm_a, ssm_dt, ssm_norm, state, out, m, nh, hd, qkg, eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn qsa_split_q_gate(&self, gpu_slot: usize, q_full: *const f32, q_out: *mut f32, gate_out: *mut f32, m: usize, nh: usize, hd: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_qsa_split_q_gate(self.handle, gpu_slot as c_int, q_full, q_out, gate_out, m as c_int, nh as c_int, hd as c_int) }, "qd_qsa_split_q_gate") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q_full, q_out, gate_out, m, nh, hd); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn qsa_apply_sigmoid_gate(&self, gpu_slot: usize, attn_out: *mut f32, gate: *const f32, n: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_qsa_apply_sigmoid_gate(self.handle, gpu_slot as c_int, attn_out, gate, n as c_int) }, "qd_qsa_apply_sigmoid_gate") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, attn_out, gate, n); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_rope_yarn(&self, scale: f32, orig_ctx: usize) {
        #[cfg(feature = "cuda_linked")]
        unsafe { qd_set_rope_yarn(scale, orig_ctx as c_int); }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (scale, orig_ctx); }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(&self, gpu_slot: usize, q: *mut f32, k: *mut f32, qnw: *const f32, knw: *const f32, pos: *const i32, m: usize, nh: usize, nkv: usize, hd: usize, rd: usize, freq_base: f32, eps: f32) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_qk_norm_rope(self.handle, gpu_slot as c_int, q, k, qnw, knw, pos, m as c_int, nh as c_int, nkv as c_int, hd as c_int, rd as c_int, freq_base, eps) }, "qd_qk_norm_rope") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q, k, qnw, knw, pos, m, nh, nkv, hd, rd, freq_base, eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_mrope(&self, gpu_slot: usize, q: *mut f32, k: *mut f32, qnw: *const f32, knw: *const f32, pos_thw: *const i32, m: usize, nh: usize, nkv: usize, hd: usize, rd: usize, freq_base: f32, eps: f32) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_qk_norm_mrope(self.handle, gpu_slot as c_int, q, k, qnw, knw, pos_thw, m as c_int, nh as c_int, nkv as c_int, hd as c_int, rd as c_int, freq_base, eps) }, "qd_qk_norm_mrope") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q, k, qnw, knw, pos_thw, m, nh, nkv, hd, rd, freq_base, eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q8_kv_append(&self, gpu_slot: usize, k_in: *const f32, v_in: *const f32, kc: *mut c_void, vc: *mut c_void, pos: *const i32, m: usize, nkv: usize, hd: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_q8_kv_append(self.handle, gpu_slot as c_int, k_in, v_in, kc, vc, pos, m as c_int, nkv as c_int, hd as c_int) }, "qd_q8_kv_append") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, k_in, v_in, kc, vc, pos, m, nkv, hd); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_causal_attn(&self, gpu_slot: usize, q: *const f32, kc: *const c_void, vc: *const c_void, out: *mut f32, m: usize, start_pos: usize, nh: usize, nkv: usize, hd: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_qsa_causal_attn(self.handle, gpu_slot as c_int, q, kc, vc, out, m as c_int, start_pos as c_int, nh as c_int, nkv as c_int, hd as c_int) }, "qd_qsa_causal_attn") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q, kc, vc, out, m, start_pos, nh, nkv, hd); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn moe_router_topk(&self, gpu_slot: usize, logits: *const f32, ids: *mut i32, weights: *mut f32, m: usize, e: usize, k: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_moe_router_topk(self.handle, gpu_slot as c_int, logits, ids, weights, m as c_int, e as c_int, k as c_int) }, "qd_moe_router_topk") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, logits, ids, weights, m, e, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn shared_expert_gate_scale(&self, gpu_slot: usize, x: *const f32, w_gate_inp: *const f32, sh_out: *mut f32, m: usize, h: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_shared_expert_gate_scale(self.handle, gpu_slot as c_int, x, w_gate_inp, sh_out, m as c_int, h as c_int) }, "qd_shared_expert_gate_scale") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, x, w_gate_inp, sh_out, m, h); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn gather_rows(&self, gpu_slot: usize, src: *const f32, indices: *const i32, dst: *mut f32, count: usize, d: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gather_rows_f32(self.handle, gpu_slot as c_int, src, indices, dst, count as c_int, d as c_int) }, "qd_gather_rows") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src, indices, dst, count, d); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn scatter_add_weighted(&self, gpu_slot: usize, src: *const f32, indices: *const i32, weights: *const f32, dst: *mut f32, count: usize, d: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_scatter_add_weighted_f32(self.handle, gpu_slot as c_int, src, indices, weights, dst, count as c_int, d as c_int) }, "qd_scatter_add_weighted") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src, indices, weights, dst, count, d); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn silu_mul(&self, gpu_slot: usize, gate: *const f32, up: *const f32, out: *mut f32, n: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_silu_mul_f32(self.handle, gpu_slot as c_int, gate, up, out, n as c_int) }, "qd_silu_mul") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, gate, up, out, n); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn control_vector_steer(&self, gpu_slot: usize, hidden: *mut f32, dir_vec: *const f32, alpha: f32, m: usize, h: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_control_vector_steer(self.handle, gpu_slot as c_int, hidden, dir_vec, alpha, m as c_int, h as c_int) }, "qd_control_vector_steer") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, hidden, dir_vec, alpha, m, h); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn tp2_allreduce_sum_f32(&self, buf0: *mut f32, buf1: *mut f32, count: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_tp2_allreduce_sum_f32(self.handle, buf0, buf1, count as c_int) }, "qd_tp2_allreduce_sum_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (buf0, buf1, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn mirror_gpu0_to_gpu1_f32(&self, src_gpu0: *const f32, dst_gpu1: *mut f32, x_host_out: Option<&mut [f32]>, count: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        {
            let hp = x_host_out.map(|s| s.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
            ck(unsafe { qd_mirror_gpu0_to_gpu1_f32(self.handle, src_gpu0, dst_gpu1, hp, count as c_int) }, "qd_mirror_gpu0_to_gpu1_f32")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (src_gpu0, dst_gpu1, x_host_out, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn mirror_gpu0_to_gpu1_async_start(&self, src_gpu0: *const f32, dst_gpu1: *mut f32, count: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_mirror_gpu0_to_gpu1_async_start(self.handle, src_gpu0, dst_gpu1, count as c_int) }, "qd_mirror_gpu0_to_gpu1_async_start") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (src_gpu0, dst_gpu1, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn mirror_gpu0_to_gpu1_async_wait(&self) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_mirror_gpu0_to_gpu1_async_wait(self.handle) }, "qd_mirror_gpu0_to_gpu1_async_wait") }
        #[cfg(not(feature = "cuda_linked"))]
        { Ok(()) }
    }

    pub fn reduce_gpu1_into_gpu0_f32(&self, accum_gpu0: *mut f32, accum_gpu1: *const f32, cpu_cold_host: Option<&[f32]>, count: usize) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        {
            let cp = cpu_cold_host.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
            ck(unsafe { qd_reduce_gpu1_into_gpu0_f32(self.handle, accum_gpu0, accum_gpu1, cp, count as c_int) }, "qd_reduce_gpu1_into_gpu0_f32")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (accum_gpu0, accum_gpu1, cpu_cold_host, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cpu_moe_cold_f32(
        &self,
        x_host: &[f32], out_host: &mut [f32],
        gate_raw: &[u8], up_raw: &[u8], down_raw: &[u8],
        gate_dt: TensorDType, up_dt: TensorDType, down_dt: TensorDType,
        gate_eb: usize, up_eb: usize, down_eb: usize,
        job_eids: &[i32], job_offs: &[i32], job_cnts: &[i32],
        packed_idx: &[i32], packed_w: &[f32],
        m: usize, h: usize, ffn: usize,
    ) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_cpu_moe_cold_f32(
                    x_host.as_ptr(), out_host.as_mut_ptr(),
                    gate_raw.as_ptr(), up_raw.as_ptr(), down_raw.as_ptr(),
                    gate_dt as c_int, up_dt as c_int, down_dt as c_int,
                    gate_eb, up_eb, down_eb,
                    job_eids.as_ptr(), job_offs.as_ptr(), job_cnts.as_ptr(),
                    packed_idx.as_ptr(), packed_w.as_ptr(),
                    job_eids.len() as c_int, m as c_int, h as c_int, ffn as c_int,
                )
            }, "qd_cpu_moe_cold_f32")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (x_host, out_host, gate_raw, up_raw, down_raw, gate_dt, up_dt, down_dt, gate_eb, up_eb, down_eb, job_eids, job_offs, job_cnts, packed_idx, packed_w, m, h, ffn); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_cold_moe_dual_gpu(
        &self,
        sc0: &QdColdGpuScratch,
        sc1: Option<&QdColdGpuScratch>,
        gate_raw: &[u8], up_raw: &[u8], down_raw: &[u8],
        gate_dt: TensorDType, up_dt: TensorDType, down_dt: TensorDType,
        gate_eb: usize, up_eb: usize, down_eb: usize,
        g0_eids: &[i32], g0_offs: &[i32], g0_cnts: &[i32],
        g1_eids: &[i32], g1_offs: &[i32], g1_cnts: &[i32],
        h: usize, ffn: usize,
    ) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        {
            let p1 = sc1.map(|s| s as *const QdColdGpuScratch).unwrap_or(std::ptr::null());
            ck(unsafe {
                qd_dispatch_cold_moe_dual_gpu(
                    self.handle, sc0 as *const QdColdGpuScratch, p1,
                    gate_raw.as_ptr(), up_raw.as_ptr(), down_raw.as_ptr(),
                    gate_dt as c_int, up_dt as c_int, down_dt as c_int,
                    gate_eb, up_eb, down_eb,
                    g0_eids.as_ptr(), g0_offs.as_ptr(), g0_cnts.as_ptr(), g0_eids.len() as c_int,
                    g1_eids.as_ptr(), g1_offs.as_ptr(), g1_cnts.as_ptr(), g1_eids.len() as c_int,
                    h as c_int, ffn as c_int,
                )
            }, "qd_dispatch_cold_moe_dual_gpu")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (sc0, sc1, gate_raw, up_raw, down_raw, gate_dt, up_dt, down_dt, gate_eb, up_eb, down_eb, g0_eids, g0_offs, g0_cnts, g1_eids, g1_offs, g1_cnts, h, ffn); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_moe_interleaved_dual_gpu(
        &self,
        sc0: &QdColdGpuScratch,
        sc1: Option<&QdColdGpuScratch>,
        gate_raw: &[u8], up_raw: &[u8], down_raw: &[u8],
        gate_dt: TensorDType, up_dt: TensorDType, down_dt: TensorDType,
        gate_eb: usize, up_eb: usize, down_eb: usize,
        g0_hot: &[QdHotJob], g0_ceids: &[i32], g0_coffs: &[i32], g0_ccnts: &[i32],
        g1_hot: &[QdHotJob], g1_ceids: &[i32], g1_coffs: &[i32], g1_ccnts: &[i32],
        cpu_x_host: Option<&[f32]>, cpu_out_host: Option<&mut [f32]>,
        cpu_eids: &[i32], cpu_offs: &[i32], cpu_cnts: &[i32],
        cpu_tok_idx: &[i32], cpu_tok_w: &[f32], m: usize,
        h: usize, ffn: usize,
    ) -> Result<()> {
        
#[cfg(feature = "cuda_linked")]
        {
            let p1 = sc1.map(|s| s as *const QdColdGpuScratch).unwrap_or(std::ptr::null());
            let cx = cpu_x_host.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
            let co = cpu_out_host.map(|s| s.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
            ck(unsafe {
                qd_dispatch_moe_interleaved_dual_gpu(
                    self.handle, sc0 as *const QdColdGpuScratch, p1,
                    gate_raw.as_ptr(), up_raw.as_ptr(), down_raw.as_ptr(),
                    gate_dt as c_int, up_dt as c_int, down_dt as c_int,
                    gate_eb, up_eb, down_eb,
                    g0_hot.as_ptr(), g0_hot.len() as c_int,
                    g0_ceids.as_ptr(), g0_coffs.as_ptr(), g0_ccnts.as_ptr(), g0_ceids.len() as c_int,
                    g1_hot.as_ptr(), g1_hot.len() as c_int,
                    g1_ceids.as_ptr(), g1_coffs.as_ptr(), g1_ccnts.as_ptr(), g1_ceids.len() as c_int,
                    cx, co,
                    cpu_eids.as_ptr(), cpu_offs.as_ptr(), cpu_cnts.as_ptr(),
                    cpu_tok_idx.as_ptr(), cpu_tok_w.as_ptr(), cpu_eids.len() as c_int, m as c_int,
                    h as c_int, ffn as c_int,
                )
            }, "qd_dispatch_moe_interleaved_dual_gpu")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (sc0, sc1, gate_raw, up_raw, down_raw, gate_dt, up_dt, down_dt, gate_eb, up_eb, down_eb, g0_hot, g0_ceids, g0_coffs, g0_ccnts, g1_hot, g1_ceids, g1_coffs, g1_ccnts, cpu_x_host, cpu_out_host, cpu_eids, cpu_offs, cpu_cnts, cpu_tok_idx, cpu_tok_w, m, h, ffn); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }
    pub fn stage_handoff_gpu0_to_gpu1(&self, src_gpu0: *const f32, dst_gpu1: *mut f32, count: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_stage_handoff_gpu0_to_gpu1_f32(self.handle, src_gpu0, dst_gpu1, count as c_int) }, "qd_stage_handoff_gpu0_to_gpu1_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (src_gpu0, dst_gpu1, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn mirror_tp2_readonly_g0_to_g1(&self, src_gpu0: *const f32, dst_gpu1: *mut f32, count: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_mirror_tp2_readonly_g0_to_g1(self.handle, src_gpu0, dst_gpu1, count as c_int) }, "qd_mirror_tp2_readonly_g0_to_g1") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (src_gpu0, dst_gpu1, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn add_f32_inplace(&self, gpu_slot: usize, dst_gpu: *mut f32, src_gpu: *const f32, count: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_add_f32_inplace(self.handle, gpu_slot as c_int, dst_gpu, src_gpu, count as c_int) }, "qd_add_f32_inplace") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, dst_gpu, src_gpu, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q8_kv_append_batch(
        &self, gpu_slot: usize,
        k_in: *const f32, v_in: *const f32,
        k_caches: QdSlotPtrs8, v_caches: QdSlotPtrs8, positions: QdSlotLens8,
        b: usize, n_kv_heads: usize, head_dim: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_q8_kv_append_batch(self.handle, gpu_slot as c_int, k_in, v_in, k_caches, v_caches, positions, b as c_int, n_kv_heads as c_int, head_dim as c_int) }, "qd_q8_kv_append_batch") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, k_in, v_in, k_caches, v_caches, positions, b, n_kv_heads, head_dim); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_batch_decode_attn(
        &self, gpu_slot: usize,
        q: *const f32, k_caches: QdSlotPtrs8, v_caches: QdSlotPtrs8, seq_lens: QdSlotLens8,
        out: *mut f32, b: usize, n_heads: usize, n_kv_heads: usize, head_dim: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_qsa_batch_decode_attn(self.handle, gpu_slot as c_int, q, k_caches, v_caches, seq_lens, out, b as c_int, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int) }, "qd_qsa_batch_decode_attn") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q, k_caches, v_caches, seq_lens, out, b, n_heads, n_kv_heads, head_dim); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv1d_silu_batch(
        &self, gpu_slot: usize,
        qkv_in: *const f32, conv_w: *const f32, conv_states: QdSlotPtrs8, qkv_out: *mut f32,
        b: usize, c: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gdn_conv1d_silu_batch(self.handle, gpu_slot as c_int, qkv_in, conv_w, conv_states, qkv_out, b as c_int, c as c_int) }, "qd_gdn_conv1d_silu_batch") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, qkv_in, conv_w, conv_states, qkv_out, b, c); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrent_step_batch(
        &self, gpu_slot: usize,
        qkv: *const f32, alpha_raw: *const f32, beta_raw: *const f32, gate_in: *const f32,
        ssm_a: *const f32, ssm_dt_bias: *const f32, ssm_norm_w: *const f32,
        ssm_states: QdSlotPtrs8, out: *mut f32,
        b: usize, num_heads: usize, head_dim: usize, qk_groups: usize, eps: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gdn_recurrent_step_batch(self.handle, gpu_slot as c_int, qkv, alpha_raw, beta_raw, gate_in, ssm_a, ssm_dt_bias, ssm_norm_w, ssm_states, out, b as c_int, num_heads as c_int, head_dim as c_int, qk_groups as c_int, eps) }, "qd_gdn_recurrent_step_batch") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, qkv, alpha_raw, beta_raw, gate_in, ssm_a, ssm_dt_bias, ssm_norm_w, ssm_states, out, b, num_heads, head_dim, qk_groups, eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv1d_silu_snap(
        &self, gpu_slot: usize,
        qkv_in: *const f32, conv_w: *const f32, conv_state: *mut f32, conv_snaps: QdSlotPtrs8,
        qkv_out: *mut f32, m: usize, c: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gdn_conv1d_silu_snap(self.handle, gpu_slot as c_int, qkv_in, conv_w, conv_state, conv_snaps, qkv_out, m as c_int, c as c_int) }, "qd_gdn_conv1d_silu_snap") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, qkv_in, conv_w, conv_state, conv_snaps, qkv_out, m, c); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrent_step_snap(
        &self, gpu_slot: usize,
        qkv: *const f32, alpha_raw: *const f32, beta_raw: *const f32, gate_in: *const f32,
        ssm_a: *const f32, ssm_dt_bias: *const f32, ssm_norm_w: *const f32,
        ssm_state: *mut f32, ssm_snaps: QdSlotPtrs8, out: *mut f32,
        m: usize, num_heads: usize, head_dim: usize, qk_groups: usize, eps: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gdn_recurrent_step_snap(self.handle, gpu_slot as c_int, qkv, alpha_raw, beta_raw, gate_in, ssm_a, ssm_dt_bias, ssm_norm_w, ssm_state, ssm_snaps, out, m as c_int, num_heads as c_int, head_dim as c_int, qk_groups as c_int, eps) }, "qd_gdn_recurrent_step_snap") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, qkv, alpha_raw, beta_raw, gate_in, ssm_a, ssm_dt_bias, ssm_norm_w, ssm_state, ssm_snaps, out, m, num_heads, head_dim, qk_groups, eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q8_kv_append_batch_spec(
        &self, gpu_slot: usize,
        k_in: *const f32, v_in: *const f32,
        k_caches: QdSlotPtrs8, v_caches: QdSlotPtrs8, start_positions: QdSlotLens8,
        b: usize, s: usize, n_kv_heads: usize, head_dim: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_q8_kv_append_batch_spec(self.handle, gpu_slot as c_int, k_in, v_in, k_caches, v_caches, start_positions, b as c_int, s as c_int, n_kv_heads as c_int, head_dim as c_int) }, "qd_q8_kv_append_batch_spec") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, k_in, v_in, k_caches, v_caches, start_positions, b, s, n_kv_heads, head_dim); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_batch_spec_attn(
        &self, gpu_slot: usize,
        q: *const f32, k_caches: QdSlotPtrs8, v_caches: QdSlotPtrs8, start_positions: QdSlotLens8,
        out: *mut f32, b: usize, s: usize, n_heads: usize, n_kv_heads: usize, head_dim: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_qsa_batch_spec_attn(self.handle, gpu_slot as c_int, q, k_caches, v_caches, start_positions, out, b as c_int, s as c_int, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int) }, "qd_qsa_batch_spec_attn") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q, k_caches, v_caches, start_positions, out, b, s, n_heads, n_kv_heads, head_dim); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv1d_silu_batch_spec(
        &self, gpu_slot: usize,
        qkv_in: *const f32, conv_w: *const f32,
        conv_states: QdSlotPtrs8, conv_snaps: QdSlotPtrs16,
        qkv_out: *mut f32, b: usize, s: usize, c: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gdn_conv1d_silu_batch_spec(self.handle, gpu_slot as c_int, qkv_in, conv_w, conv_states, conv_snaps, qkv_out, b as c_int, s as c_int, c as c_int) }, "qd_gdn_conv1d_silu_batch_spec") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, qkv_in, conv_w, conv_states, conv_snaps, qkv_out, b, s, c); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrent_step_batch_spec(
        &self, gpu_slot: usize,
        qkv: *const f32, alpha_raw: *const f32, beta_raw: *const f32, gate_in: *const f32,
        ssm_a: *const f32, ssm_dt_bias: *const f32, ssm_norm_w: *const f32,
        ssm_states: QdSlotPtrs8, ssm_snaps: QdSlotPtrs16, out: *mut f32,
        b: usize, s: usize, num_heads: usize, head_dim: usize, qk_groups: usize, eps: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gdn_recurrent_step_batch_spec(self.handle, gpu_slot as c_int, qkv, alpha_raw, beta_raw, gate_in, ssm_a, ssm_dt_bias, ssm_norm_w, ssm_states, ssm_snaps, out, b as c_int, s as c_int, num_heads as c_int, head_dim as c_int, qk_groups as c_int, eps) }, "qd_gdn_recurrent_step_batch_spec") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, qkv, alpha_raw, beta_raw, gate_in, ssm_a, ssm_dt_bias, ssm_norm_w, ssm_states, ssm_snaps, out, b, s, num_heads, head_dim, qk_groups, eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gr_up_gated_mean_mt_q8_soa(
        &self, gpu_slot: usize,
        w_up_q8_soa: *const c_void, gr_lo_in: *const f32, xn: *const f32, hidden_out: *mut f32,
        m: usize, hc: usize, h: usize, k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gr_up_gated_mean_mt_q8_soa(self.handle, gpu_slot as c_int, w_up_q8_soa, gr_lo_in, xn, hidden_out, m as c_int, hc as c_int, h as c_int, k as c_int) }, "qd_gr_up_gated_mean_mt_q8_soa") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w_up_q8_soa, gr_lo_in, xn, hidden_out, m, hc, h, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gr_inject_norm_q8_mt(
        &self, gpu_slot: usize,
        h4: *mut f32, sub_out: *const f32, prev_inj: *const f32,
        w_norm: *const f32, xn_out: *mut f32,
        m: usize, hc: usize, h: usize, eps: f32, write_q8: bool,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gr_inject_norm_q8_mt(self.handle, gpu_slot as c_int, h4, sub_out, prev_inj, w_norm, xn_out, m as c_int, hc as c_int, h as c_int, eps, if write_q8 { 1 } else { 0 }) }, "qd_gr_inject_norm_q8_mt") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, sub_out, prev_inj, w_norm, xn_out, m, hc, h, eps, write_q8); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn mirror_small_start(&self, src_gpu0: *const f32, count: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_mirror_small_start(self.handle, src_gpu0, count as c_int) }, "qd_mirror_small_start") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (src_gpu0, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn mirror_small_finish(&self, dst_gpu1: *mut f32, x_host_out: Option<&mut [f32]>, count: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            let xptr = x_host_out.map(|s| s.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
            ck(unsafe { qd_mirror_small_finish(self.handle, dst_gpu1, xptr, count as c_int) }, "qd_mirror_small_finish")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (dst_gpu1, x_host_out, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn relay_topk_g0_to_g1(
        &self, ids_g0: *const i32, w_g0: *const f32, ids_g1: *mut i32, w_g1: *mut f32, count: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_relay_topk_g0_to_g1(self.handle, ids_g0, w_g0, ids_g1, w_g1, count as c_int) }, "qd_relay_topk_g0_to_g1") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (ids_g0, w_g0, ids_g1, w_g1, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn relay_hidden_and_topk_start(
        &self, hidden_g0: *const f32, hidden_count: usize,
        ids_g0: *const i32, w_g0: *const f32, topk_count: usize,
        hidden_already_started: bool,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_relay_hidden_and_topk_start(
                    self.handle, hidden_g0, hidden_count as c_int,
                    ids_g0, w_g0, topk_count as c_int,
                    if hidden_already_started { 1 } else { 0 },
                )
            }, "qd_relay_hidden_and_topk_start")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (hidden_g0, hidden_count, ids_g0, w_g0, topk_count, hidden_already_started); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn relay_hidden_and_topk_finish(
        &self, hidden_g1: *mut f32, hidden_count: usize,
        ids_g1: *mut i32, w_g1: *mut f32, topk_count: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_relay_hidden_and_topk_finish(
                    self.handle, hidden_g1, hidden_count as c_int,
                    ids_g1, w_g1, topk_count as c_int,
                )
            }, "qd_relay_hidden_and_topk_finish")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (hidden_g1, hidden_count, ids_g1, w_g1, topk_count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_hot_m1_iq(
        &self, gpu_slot: usize, batch: &QdM1HotBatch,
        gate_dt: TensorDType, down_dt: TensorDType,
        x_gpu: *const f32, act_gpu: *mut f32, accum_gpu: *mut f32,
        h: usize, ffn: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_moe_hot_m1_iq(self.handle, gpu_slot as c_int, batch, gate_dt as c_int, down_dt as c_int, x_gpu, act_gpu, accum_gpu, h as c_int, ffn as c_int) }, "qd_moe_hot_m1_iq") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, batch, gate_dt, down_dt, x_gpu, act_gpu, accum_gpu, h, ffn); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_hot_grouped(
        &self, gpu_slot: usize, plan: &QdGroupedMoEPlan,
        gate_dt: TensorDType, down_dt: TensorDType,
        x_gpu: *const f32, act_gpu: *mut f32, accum_gpu: *mut f32,
        h: usize, ffn: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_moe_hot_grouped(self.handle, gpu_slot as c_int, plan, gate_dt as c_int, down_dt as c_int, x_gpu, act_gpu, accum_gpu, h as c_int, ffn as c_int) }, "qd_moe_hot_grouped") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, plan, gate_dt, down_dt, x_gpu, act_gpu, accum_gpu, h, ffn); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_hot_grouped_from_topk(
        &self, gpu_slot: usize,
        topk_ids_gpu: *const i32, topk_w_gpu: *const f32,
        exp_gate_ptrs_gpu: *const *const c_void, exp_up_ptrs_gpu: *const *const c_void,
        exp_down_ptrs_gpu: *const *const c_void, exp_gpu_slot_gpu: *const u8,
        target_gpu: i32,
        gate_dt: TensorDType, down_dt: TensorDType,
        x_gpu: *const f32, act_gpu: *mut f32, accum_gpu: *mut f32,
        m: usize, e: usize, k_used: usize, h: usize, ffn: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_moe_hot_grouped_from_topk(
                    self.handle, gpu_slot as c_int,
                    topk_ids_gpu, topk_w_gpu,
                    exp_gate_ptrs_gpu, exp_up_ptrs_gpu, exp_down_ptrs_gpu, exp_gpu_slot_gpu,
                    target_gpu as c_int, gate_dt as c_int, down_dt as c_int,
                    x_gpu, act_gpu, accum_gpu,
                    m as c_int, e as c_int, k_used as c_int, h as c_int, ffn as c_int,
                )
            }, "qd_moe_hot_grouped_from_topk")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, topk_ids_gpu, topk_w_gpu, exp_gate_ptrs_gpu, exp_up_ptrs_gpu, exp_down_ptrs_gpu, exp_gpu_slot_gpu, target_gpu, gate_dt, down_dt, x_gpu, act_gpu, accum_gpu, m, e, k_used, h, ffn); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn gather_raw_rows(
        &self, gpu_slot: usize, src: *const c_void, row_ids_gpu: *const u32, dst: *mut c_void,
        num_rows: usize, row_bytes: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gather_raw_rows(self.handle, gpu_slot as c_int, src, row_ids_gpu, dst, num_rows as c_int, row_bytes) }, "qd_gather_raw_rows") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src, row_ids_gpu, dst, num_rows, row_bytes); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn bf16_to_q8_0_soa(
        &self, gpu_slot: usize, src_bf16_gpu: *const c_void, dst_soa_gpu: *mut c_void, n: usize, k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_bf16_to_q8_0_soa(self.handle, gpu_slot as c_int, src_bf16_gpu, dst_soa_gpu, n as c_int, k as c_int) }, "qd_bf16_to_q8_0_soa") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src_bf16_gpu, dst_soa_gpu, n, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn mtp_add_streams_broadcast(
        &self, gpu_slot: usize, h2: *const f32, e2: *const f32, r_out: *mut f32,
        t: usize, hc: usize, h: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_mtp_add_streams_broadcast(self.handle, gpu_slot as c_int, h2, e2, r_out, t as c_int, hc as c_int, h as c_int) }, "qd_mtp_add_streams_broadcast") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h2, e2, r_out, t, hc, h); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn argmax_prob_f32(&self, gpu_slot: usize, logits_gpu: *const f32, v: usize) -> Result<(u32, f32)> {
        #[cfg(feature = "cuda_linked")]
        {
            let mut idx: u32 = 0;
            let mut prob: f32 = 0.0;
            ck(unsafe { qd_argmax_prob_f32(self.handle, gpu_slot as c_int, logits_gpu, v as c_int, &mut idx, &mut prob) }, "qd_argmax_prob_f32")?;
            Ok((idx, prob))
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, logits_gpu, v); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn q6_k_rows_to_q4_0_soa(
        &self, gpu_slot: usize, src_q6k_gpu: *const c_void, row_ids_gpu: *const u32,
        dst_q4_0_soa_gpu: *mut c_void, num_rows: usize, k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_q6_k_rows_to_q4_0_soa(self.handle, gpu_slot as c_int, src_q6k_gpu, row_ids_gpu, dst_q4_0_soa_gpu, num_rows as c_int, k as c_int) }, "qd_q6_k_rows_to_q4_0_soa") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src_q6k_gpu, row_ids_gpu, dst_q4_0_soa_gpu, num_rows, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn q6_k_to_q6_k_soa(
        &self, gpu_slot: usize, src_q6k_gpu: *const c_void, dst_q6k_soa_gpu: *mut c_void, n: usize, k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_q6_k_to_q6_k_soa(self.handle, gpu_slot as c_int, src_q6k_gpu, dst_q6k_soa_gpu, n as c_int, k as c_int) }, "qd_q6_k_to_q6_k_soa") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src_q6k_gpu, dst_q6k_soa_gpu, n, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q6_k_soa_rows_to_q4_0_soa(
        &self, gpu_slot: usize, src_q6k_soa_gpu: *const c_void, src_vocab_rows: usize, row_ids_gpu: *const u32,
        dst_q4_0_soa_gpu: *mut c_void, num_rows: usize, k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_q6_k_soa_rows_to_q4_0_soa(self.handle, gpu_slot as c_int, src_q6k_soa_gpu, src_vocab_rows as c_int, row_ids_gpu, dst_q4_0_soa_gpu, num_rows as c_int, k as c_int) }, "qd_q6_k_soa_rows_to_q4_0_soa") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src_q6k_soa_gpu, src_vocab_rows, row_ids_gpu, dst_q4_0_soa_gpu, num_rows, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn argmax_prob_batch_f32(
        &self, gpu_slot: usize, logits_gpu: *const f32, b: usize, v: usize,
        out_idxs: &mut [u32], out_probs: &mut [f32],
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_argmax_prob_batch_f32(
                    self.handle, gpu_slot as c_int, logits_gpu, b as c_int, v as c_int,
                    out_idxs.as_mut_ptr(), out_probs.as_mut_ptr(),
                )
            }, "qd_argmax_prob_batch_f32")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, logits_gpu, b, v, out_idxs, out_probs); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn argmax_batch_launch(&self, gpu_slot: usize, logits_gpu: *const f32, m: usize, v: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_argmax_batch_launch(self.handle, gpu_slot as c_int, logits_gpu, m as c_int, v as c_int) }, "qd_argmax_batch_launch") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, logits_gpu, m, v); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn argmax_batch_readback(&self, gpu_slot: usize, m: usize, out_idxs: &mut [u32]) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_argmax_batch_readback(self.handle, gpu_slot as c_int, m as c_int, out_idxs.as_mut_ptr()) }, "qd_argmax_batch_readback") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, m, out_idxs); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn argmax_val_batch_readback(&self, gpu_slot: usize, m: usize, out_idxs: &mut [u32], out_vals: &mut [f32]) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_argmax_val_batch_readback(self.handle, gpu_slot as c_int, m as c_int, out_idxs.as_mut_ptr(), out_vals.as_mut_ptr()) }, "qd_argmax_val_batch_readback") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, m, out_idxs, out_vals); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn argmax_prob_batch_launch(&self, gpu_slot: usize, logits_gpu: *const f32, b: usize, v: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_argmax_prob_batch_launch(self.handle, gpu_slot as c_int, logits_gpu, b as c_int, v as c_int) }, "qd_argmax_prob_batch_launch") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, logits_gpu, b, v); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn argmax_prob_batch_readback(&self, gpu_slot: usize, b: usize, out_idxs: &mut [u32], out_probs: &mut [f32]) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_argmax_prob_batch_readback(self.handle, gpu_slot as c_int, b as c_int, out_idxs.as_mut_ptr(), out_probs.as_mut_ptr()) }, "qd_argmax_prob_batch_readback") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, b, out_idxs, out_probs); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn repack_iq_experts_soa(&self, gpu_slot: usize, src_dtype: TensorDType, experts_gpu: *mut c_void, num_experts: usize, ffn: usize, h: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_repack_iq_experts_soa(self.handle, gpu_slot as c_int, src_dtype as c_int, experts_gpu, num_experts as c_int, ffn as c_int, h as c_int) }, "qd_repack_iq_experts_soa") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src_dtype, experts_gpu, num_experts, ffn, h); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_split_norm_rope(
        &self, gpu_slot: usize, q_full: *const f32, q_out: *mut f32, gate_out: *mut f32, k: *mut f32,
        q_norm_w: *const f32, k_norm_w: *const f32, pos: *const i32,
        m: usize, n_heads: usize, n_kv_heads: usize, head_dim: usize, rope_dim: usize, freq_base: f32, eps: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_qsa_split_norm_rope(self.handle, gpu_slot as c_int, q_full, q_out, gate_out, k, q_norm_w, k_norm_w, pos, m as c_int, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int, rope_dim as c_int, freq_base, eps) }, "qd_qsa_split_norm_rope") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q_full, q_out, gate_out, k, q_norm_w, k_norm_w, pos, m, n_heads, n_kv_heads, head_dim, rope_dim, freq_base, eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q8_kv_append_batch_graph(
        &self, gpu_slot: usize, k_in: *const f32, v_in: *const f32,
        d_k_table: *const *mut c_void, d_v_table: *const *mut c_void,
        d_meta: *const QdBatchStepMeta, b: usize, s: usize, n_kv_heads: usize, head_dim: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_q8_kv_append_batch_graph(self.handle, gpu_slot as c_int, k_in, v_in, d_k_table, d_v_table, d_meta, b as c_int, s as c_int, n_kv_heads as c_int, head_dim as c_int) }, "qd_q8_kv_append_batch_graph") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, k_in, v_in, d_k_table, d_v_table, d_meta, b, s, n_kv_heads, head_dim); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_batch_attn_graph(
        &self, gpu_slot: usize, q: *const f32,
        d_k_table: *const *mut c_void, d_v_table: *const *mut c_void,
        d_meta: *const QdBatchStepMeta, out: *mut f32,
        b: usize, s: usize, n_heads: usize, n_kv_heads: usize, head_dim: usize, split_k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_qsa_batch_attn_graph(self.handle, gpu_slot as c_int, q, d_k_table, d_v_table, d_meta, out, b as c_int, s as c_int, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int, split_k as c_int) }, "qd_qsa_batch_attn_graph") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q, d_k_table, d_v_table, d_meta, out, b, s, n_heads, n_kv_heads, head_dim, split_k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv1d_silu_batch_graph(
        &self, gpu_slot: usize, qkv_in: *const f32, conv_w: *const f32,
        d_conv_table: *const *mut c_void, d_conv_snap_table: *const *mut c_void, max_snaps: usize,
        d_meta: *const QdBatchStepMeta, qkv_out: *mut f32, b: usize, s: usize, c: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gdn_conv1d_silu_batch_graph(self.handle, gpu_slot as c_int, qkv_in, conv_w, d_conv_table, d_conv_snap_table, max_snaps as c_int, d_meta, qkv_out, b as c_int, s as c_int, c as c_int) }, "qd_gdn_conv1d_silu_batch_graph") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, qkv_in, conv_w, d_conv_table, d_conv_snap_table, max_snaps, d_meta, qkv_out, b, s, c); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrent_step_batch_graph(
        &self, gpu_slot: usize, qkv: *const f32, alpha_raw: *const f32, beta_raw: *const f32, gate_in: *const f32,
        ssm_a: *const f32, ssm_dt_bias: *const f32, ssm_norm_w: *const f32,
        d_ssm_table: *const *mut c_void, d_ssm_snap_table: *const *mut c_void, max_snaps: usize,
        d_meta: *const QdBatchStepMeta, out: *mut f32,
        b: usize, s: usize, num_heads: usize, head_dim: usize, qk_groups: usize, eps: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gdn_recurrent_step_batch_graph(self.handle, gpu_slot as c_int, qkv, alpha_raw, beta_raw, gate_in, ssm_a, ssm_dt_bias, ssm_norm_w, d_ssm_table, d_ssm_snap_table, max_snaps as c_int, d_meta, out, b as c_int, s as c_int, num_heads as c_int, head_dim as c_int, qk_groups as c_int, eps) }, "qd_gdn_recurrent_step_batch_graph") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, qkv, alpha_raw, beta_raw, gate_in, ssm_a, ssm_dt_bias, ssm_norm_w, d_ssm_table, d_ssm_snap_table, max_snaps, d_meta, out, b, s, num_heads, head_dim, qk_groups, eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_decode_m1_dpos(
        &self, gpu_slot: usize, q: *const f32, k_cache: *const c_void, v_cache: *const c_void,
        d_pos: *const i32, out: *mut f32, n_heads: usize, n_kv_heads: usize, head_dim: usize, split_k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_qsa_decode_m1_dpos(self.handle, gpu_slot as c_int, q, k_cache, v_cache, d_pos, out, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int, split_k as c_int) }, "qd_qsa_decode_m1_dpos") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q, k_cache, v_cache, d_pos, out, n_heads, n_kv_heads, head_dim, split_k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn vit_bf16_to_fp16(&self, gpu_slot: usize, src_bf16: *const c_void, dst_fp16: *mut c_void, n: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_vit_bf16_to_fp16(self.handle, gpu_slot as c_int, src_bf16, dst_fp16, n) }, "qd_vit_bf16_to_fp16") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src_bf16, dst_fp16, n); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vit_layernorm_f32(&self, gpu_slot: usize, x: *const f32, w: *const f32, b: *const f32, y: *mut f32, m: usize, d: usize, eps: f32) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_vit_layernorm_f32(self.handle, gpu_slot as c_int, x, w, b, y, m as c_int, d as c_int, eps) }, "qd_vit_layernorm_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, x, w, b, y, m, d, eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn vit_gelu_f32(&self, gpu_slot: usize, x: *mut f32, n: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_vit_gelu_f32(self.handle, gpu_slot as c_int, x, n) }, "qd_vit_gelu_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, x, n); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn vit_add_residual_f32(&self, gpu_slot: usize, dst: *mut f32, src: *const f32, n: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_vit_add_residual_f32(self.handle, gpu_slot as c_int, dst, src, n) }, "qd_vit_add_residual_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, dst, src, n); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vit_linear_fp16_f32(&self, gpu_slot: usize, w_fp16: *const c_void, bias_f32: *const f32, x_f32: *const f32, y_f32: *mut f32, m: usize, n: usize, k: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_vit_linear_fp16_f32(self.handle, gpu_slot as c_int, w_fp16, bias_f32, x_f32, y_f32, m as c_int, n as c_int, k as c_int) }, "qd_vit_linear_fp16_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w_fp16, bias_f32, x_f32, y_f32, m, n, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vit_linear_fused_fp16_f32(
        &self, gpu_slot: usize, w_fp16: *const c_void, bias_f32: *const f32,
        x_f32: *const f32, y_f32: *mut f32, res_dst_f32: *mut f32, apply_gelu: bool,
        m: usize, n: usize, k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_vit_linear_fused_fp16_f32(
                    self.handle, gpu_slot as c_int, w_fp16, bias_f32, x_f32, y_f32,
                    res_dst_f32, if apply_gelu { 1 } else { 0 }, m as c_int, n as c_int, k as c_int,
                )
            }, "qd_vit_linear_fused_fp16_f32")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w_fp16, bias_f32, x_f32, y_f32, res_dst_f32, apply_gelu, m, n, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vit_linear_fused_erf_fp16_f32(
        &self, gpu_slot: usize, w_fp16: *const c_void, bias_f32: *const f32,
        x_f32: *const f32, y_f32: *mut f32, res_dst_f32: *mut f32, apply_gelu_erf: bool,
        m: usize, n: usize, k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_vit_linear_fused_fp16_f32(
                    self.handle, gpu_slot as c_int, w_fp16, bias_f32, x_f32, y_f32,
                    res_dst_f32, if apply_gelu_erf { 2 } else { 0 }, m as c_int, n as c_int, k as c_int,
                )
            }, "qd_vit_linear_fused_erf_fp16_f32")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w_fp16, bias_f32, x_f32, y_f32, res_dst_f32, apply_gelu_erf, m, n, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vit_mha_2d_rope(&self, gpu_slot: usize, qkv_f32: *const f32, pos_yx: *const i32, qkv_fp16_buf: *mut c_void, out_f32: *mut f32, n: usize, n_heads: usize, head_dim: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_vit_mha_2d_rope(self.handle, gpu_slot as c_int, qkv_f32, pos_yx, qkv_fp16_buf, out_f32, n as c_int, n_heads as c_int, head_dim as c_int) }, "qd_vit_mha_2d_rope") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, qkv_f32, pos_yx, qkv_fp16_buf, out_f32, n, n_heads, head_dim); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shexp_mt_gate_up_silu_iq4_xs(&self, gpu_slot: usize, w_gate: *const c_void, w_up: *const c_void, x_gpu: *const f32, act_out: *mut f32, m: usize, h: usize, ffn: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_shexp_mt_gate_up_silu_iq4_xs(self.handle, gpu_slot as c_int, w_gate, w_up, x_gpu, act_out, m as c_int, h as c_int, ffn as c_int) }, "qd_shexp_mt_gate_up_silu_iq4_xs") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w_gate, w_up, x_gpu, act_out, m, h, ffn); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn argmax_top2_lse_batch_launch(&self, gpu_slot: usize, logits_gpu: *const f32, b: usize, v: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_argmax_top2_lse_batch_launch(self.handle, gpu_slot as c_int, logits_gpu, b as c_int, v as c_int) }, "qd_argmax_top2_lse_batch_launch") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, logits_gpu, b, v); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn argmax_top2_lse_batch_readback(&self, gpu_slot: usize, b: usize, out_idx1: &mut [u32], out_val1: &mut [f32], out_idx2: &mut [u32], out_val2: &mut [f32], out_sume: &mut [f32]) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_argmax_top2_lse_batch_readback(self.handle, gpu_slot as c_int, b as c_int, out_idx1.as_mut_ptr(), out_val1.as_mut_ptr(), out_idx2.as_mut_ptr(), out_val2.as_mut_ptr(), out_sume.as_mut_ptr()) }, "qd_argmax_top2_lse_batch_readback") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, b, out_idx1, out_val1, out_idx2, out_val2, out_sume); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn argmax_top2_prob_batch_launch(&self, gpu_slot: usize, logits_gpu: *const f32, b: usize, v: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_argmax_top2_prob_batch_launch(self.handle, gpu_slot as c_int, logits_gpu, b as c_int, v as c_int) }, "qd_argmax_top2_prob_batch_launch") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, logits_gpu, b, v); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn argmax_top2_prob_batch_readback(
        &self, gpu_slot: usize, b: usize,
        out_idx1: &mut [u32], out_prob1: &mut [f32],
        out_idx2: &mut [u32], out_prob2: &mut [f32],
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_argmax_top2_prob_batch_readback(
                    self.handle, gpu_slot as c_int, b as c_int,
                    out_idx1.as_mut_ptr(), out_prob1.as_mut_ptr(),
                    out_idx2.as_mut_ptr(), out_prob2.as_mut_ptr(),
                )
            }, "qd_argmax_top2_prob_batch_readback")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, b, out_idx1, out_prob1, out_idx2, out_prob2); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv1d_silu_tree(
        &self, gpu_slot: usize,
        qkv_in: *const f32, conv_w: *const f32,
        conv_state: *mut f32, conv_snaps: QdSlotPtrs16,
        d_meta: *const QdTreeMeta,
        qkv_out: *mut f32, m: usize, c: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_gdn_conv1d_silu_tree(
                    self.handle, gpu_slot as c_int,
                    qkv_in, conv_w, conv_state, conv_snaps, d_meta, qkv_out, m as c_int, c as c_int,
                )
            }, "qd_gdn_conv1d_silu_tree")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, qkv_in, conv_w, conv_state, conv_snaps, d_meta, qkv_out, m, c); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrent_step_tree(
        &self, gpu_slot: usize,
        qkv: *const f32, alpha_raw: *const f32, beta_raw: *const f32, gate_in: *const f32,
        ssm_a: *const f32, ssm_dt_bias: *const f32, ssm_norm_w: *const f32,
        ssm_state: *mut f32, ssm_snaps: QdSlotPtrs16,
        d_meta: *const QdTreeMeta,
        out: *mut f32, m: usize, num_heads: usize, head_dim: usize, qk_groups: usize, eps: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_gdn_recurrent_step_tree(
                    self.handle, gpu_slot as c_int,
                    qkv, alpha_raw, beta_raw, gate_in, ssm_a, ssm_dt_bias, ssm_norm_w,
                    ssm_state, ssm_snaps, d_meta, out,
                    m as c_int, num_heads as c_int, head_dim as c_int, qk_groups as c_int, eps,
                )
            }, "qd_gdn_recurrent_step_tree")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, qkv, alpha_raw, beta_raw, gate_in, ssm_a, ssm_dt_bias, ssm_norm_w, ssm_state, ssm_snaps, d_meta, out, m, num_heads, head_dim, qk_groups, eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_tree_attn(
        &self, gpu_slot: usize,
        q: *const f32, k_cache_q8: *const c_void, v_cache_q8: *const c_void,
        d_meta: *const QdTreeMeta,
        out: *mut f32, m_q: usize, tree_base: usize, tree_len: usize,
        n_heads: usize, n_kv_heads: usize, head_dim: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_qsa_tree_attn(
                    self.handle, gpu_slot as c_int,
                    q, k_cache_q8, v_cache_q8, d_meta, out,
                    m_q as c_int, tree_base as c_int, tree_len as c_int,
                    n_heads as c_int, n_kv_heads as c_int, head_dim as c_int,
                )
            }, "qd_qsa_tree_attn")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q, k_cache_q8, v_cache_q8, d_meta, out, m_q, tree_base, tree_len, n_heads, n_kv_heads, head_dim); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q8_kv_compact_rows(
        &self, gpu_slot: usize,
        k_cache_q8: *mut c_void, v_cache_q8: *mut c_void,
        start_pos: usize, src_offsets: QdSlotLens16, count: usize,
        n_kv_heads: usize, head_dim: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_q8_kv_compact_rows(
                    self.handle, gpu_slot as c_int,
                    k_cache_q8, v_cache_q8, start_pos as c_int, src_offsets, count as c_int,
                    n_kv_heads as c_int, head_dim as c_int,
                )
            }, "qd_q8_kv_compact_rows")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, k_cache_q8, v_cache_q8, start_pos, src_offsets, count, n_kv_heads, head_dim); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn bf16_to_q4_0_soa(
        &self, gpu_slot: usize, src_bf16_gpu: *const c_void, dst_q4_0_soa_gpu: *mut c_void, n: usize, k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_bf16_to_q4_0_soa(self.handle, gpu_slot as c_int, src_bf16_gpu, dst_q4_0_soa_gpu, n as c_int, k as c_int) }, "qd_bf16_to_q4_0_soa") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src_bf16_gpu, dst_q4_0_soa_gpu, n, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn q8_0_soa_to_q4_0_soa(
        &self, gpu_slot: usize, src_q8_0_soa_gpu: *const c_void, dst_q4_0_soa_gpu: *mut c_void, n: usize, k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_q8_0_soa_to_q4_0_soa(self.handle, gpu_slot as c_int, src_q8_0_soa_gpu, dst_q4_0_soa_gpu, n as c_int, k as c_int) }, "qd_q8_0_soa_to_q4_0_soa") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src_q8_0_soa_gpu, dst_q4_0_soa_gpu, n, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrent_step_tree_f16s(
        &self, gpu_slot: usize,
        qkv: *const f32, alpha_raw: *const f32, beta_raw: *const f32, gate_in: *const f32,
        ssm_a: *const f32, ssm_dt_bias: *const f32, ssm_norm_w: *const f32,
        ssm_state: *mut f32, ssm_snaps_f16: QdSlotPtrs16, d_meta: *const QdTreeMeta,
        out: *mut f32, m: usize, num_heads: usize, head_dim: usize, qk_groups: usize, eps: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_gdn_recurrent_step_tree_f16s(
                    self.handle, gpu_slot as c_int,
                    qkv, alpha_raw, beta_raw, gate_in, ssm_a, ssm_dt_bias, ssm_norm_w,
                    ssm_state, ssm_snaps_f16, d_meta, out,
                    m as c_int, num_heads as c_int, head_dim as c_int, qk_groups as c_int, eps,
                )
            }, "qd_gdn_recurrent_step_tree_f16s")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, qkv, alpha_raw, beta_raw, gate_in, ssm_a, ssm_dt_bias, ssm_norm_w, ssm_state, ssm_snaps_f16, d_meta, out, m, num_heads, head_dim, qk_groups, eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn unpack_f16_to_f32_bulk(
        &self, gpu_slot: usize, src_f16: *const c_void, dst_f32: *mut f32, count: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_unpack_f16_to_f32_bulk(self.handle, gpu_slot as c_int, src_f16, dst_f32, count) }, "qd_unpack_f16_to_f32_bulk") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src_f16, dst_f32, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn pack_f32_to_f16_bulk(
        &self, gpu_slot: usize, src_f32: *const f32, dst_f16: *mut c_void, count: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_pack_f32_to_f16_bulk(self.handle, gpu_slot as c_int, src_f32, dst_f16, count) }, "qd_pack_f32_to_f16_bulk") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src_f32, dst_f16, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mtp_tree_gather_r(
        &self, gpu_slot: usize,
        d_r_root: *const f32, d_r_tree: *const f32, d_r_out: *mut f32,
        d_meta: *const QdTreeMeta, b: usize, hc_dim: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_mtp_tree_gather_r(self.handle, gpu_slot as c_int, d_r_root, d_r_tree, d_r_out, d_meta, b as c_int, hc_dim as c_int) }, "qd_mtp_tree_gather_r") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, d_r_root, d_r_tree, d_r_out, d_meta, b, hc_dim); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn mtp_tree_scatter_r(
        &self, gpu_slot: usize,
        d_r_in: *const f32, d_r_tree: *mut f32,
        d_meta: *const QdTreeMeta, b: usize, hc_dim: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_mtp_tree_scatter_r(self.handle, gpu_slot as c_int, d_r_in, d_r_tree, d_meta, b as c_int, hc_dim as c_int) }, "qd_mtp_tree_scatter_r") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, d_r_in, d_r_tree, d_meta, b, hc_dim); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_tree_attn_dmeta(
        &self, gpu_slot: usize,
        q: *const f32, k_cache_q8: *const c_void, v_cache_q8: *const c_void,
        d_meta: *const QdTreeMeta,
        out: *mut f32, m_q: usize, n_heads: usize, n_kv_heads: usize, head_dim: usize, split_k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_qsa_tree_attn_dmeta(
                    self.handle, gpu_slot as c_int,
                    q, k_cache_q8, v_cache_q8, d_meta, out,
                    m_q as c_int, n_heads as c_int, n_kv_heads as c_int, head_dim as c_int, split_k as c_int,
                )
            }, "qd_qsa_tree_attn_dmeta")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q, k_cache_q8, v_cache_q8, d_meta, out, m_q, n_heads, n_kv_heads, head_dim, split_k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn moe_init_carveouts(&self, gpu_slot: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_moe_init_carveouts(self.handle, gpu_slot as c_int) }, "qd_moe_init_carveouts") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = gpu_slot; Ok(()) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_q4_0_soa_strided(
        &self, gpu_slot: usize,
        weight_gpu: *const c_void, total_rows: usize, active_rows: usize, k: usize,
        x_gpu: *const f32, y_gpu: *mut f32, m: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_linear_q4_0_soa_strided(
                    self.handle, gpu_slot as c_int,
                    weight_gpu, total_rows as c_int, active_rows as c_int, k as c_int,
                    x_gpu, y_gpu, m as c_int,
                )
            }, "qd_linear_q4_0_soa_strided")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, weight_gpu, total_rows, active_rows, k, x_gpu, y_gpu, m); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_prefill_hmma_from_topk(
        &self, gpu_slot: usize,
        topk_ids_gpu: *const i32, topk_w_gpu: *const f32,
        exp_gate_ptrs_gpu: *const *const c_void,
        exp_up_ptrs_gpu: *const *const c_void,
        exp_down_ptrs_gpu: *const *const c_void,
        exp_gpu_slot_gpu: *const u8, target_gpu: i32,
        gate_dtype: TensorDType, down_dtype: TensorDType,
        x_gpu: *const f32, accum_gpu: *mut f32,
        m: usize, e: usize, k_used: usize, h: usize, ffn: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_moe_prefill_hmma_from_topk(
                    self.handle, gpu_slot as c_int,
                    topk_ids_gpu, topk_w_gpu,
                    exp_gate_ptrs_gpu, exp_up_ptrs_gpu, exp_down_ptrs_gpu,
                    exp_gpu_slot_gpu, target_gpu as c_int,
                    gate_dtype as c_int, down_dtype as c_int,
                    x_gpu, accum_gpu,
                    m as c_int, e as c_int, k_used as c_int, h as c_int, ffn as c_int,
                )
            }, "qd_moe_prefill_hmma_from_topk")
        }
        #[cfg(not(feature = "cuda_linked"))]
        {
            let _ = (gpu_slot, topk_ids_gpu, topk_w_gpu, exp_gate_ptrs_gpu, exp_up_ptrs_gpu, exp_down_ptrs_gpu, exp_gpu_slot_gpu, target_gpu, gate_dtype, down_dtype, x_gpu, accum_gpu, m, e, k_used, h, ffn);
            Err(QdError::Cuda(-1, "No CUDA".into()))
        }
    }

    pub fn mirror_topk_g0_to_g1(
        &self,
        ids_g0: *const i32, w_g0: *const f32,
        ids_g1: *mut i32, w_g1: *mut f32,
        topk_count: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_mirror_topk_g0_to_g1(self.handle, ids_g0, w_g0, ids_g1, w_g1, topk_count as c_int) }, "qd_mirror_topk_g0_to_g1") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (ids_g0, w_g0, ids_g1, w_g1, topk_count); Ok(()) }
    }

    pub fn build_cert_q4_from_q6k_soa(
        &self,
        gpu_slot: usize,
        src_q6k_soa_gpu: *const c_void,
        dst_q4_0_soa_gpu: *mut c_void,
        dst_r_norm_gpu: *mut f32,
        v: usize, k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_build_cert_q4_from_q6k_soa(
                    self.handle, gpu_slot as c_int,
                    src_q6k_soa_gpu, dst_q4_0_soa_gpu, dst_r_norm_gpu,
                    v as c_int, k as c_int,
                )
            }, "qd_build_cert_q4_from_q6k_soa")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src_q6k_soa_gpu, dst_q4_0_soa_gpu, dst_r_norm_gpu, v, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cert_lmhead_argmax_q4_q6k_soa(
        &self,
        gpu_slot: usize,
        w_q4_soa_gpu: *const c_void,
        row_r_norm_gpu: *const f32,
        w_q6k_soa_gpu: *const c_void,
        x_gpu: *const f32,
        m: usize, v: usize, k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_cert_lmhead_argmax_q4_q6k_soa(
                    self.handle, gpu_slot as c_int,
                    w_q4_soa_gpu, row_r_norm_gpu, w_q6k_soa_gpu, x_gpu,
                    m as c_int, v as c_int, k as c_int,
                )
            }, "qd_cert_lmhead_argmax_q4_q6k_soa")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w_q4_soa_gpu, row_r_norm_gpu, w_q6k_soa_gpu, x_gpu, m, v, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn cert_lmhead_read_surv_counts(&self, gpu_slot: usize, out_counts: &mut [i32]) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_cert_lmhead_read_surv_counts(
                    self.handle, gpu_slot as c_int,
                    out_counts.len() as c_int, out_counts.as_mut_ptr(),
                )
            }, "qd_cert_lmhead_read_surv_counts")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, out_counts); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    // =========================================================================
    // v13.0 Hy4.1-flash (`hy_v4_flash`) + DFly2.1 Native Volta (sm_70) Wrappers
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_linear(&self, gpu_slot: usize, w: *const c_void, dt: TensorDType, x: *const f32, y: *mut f32, m: usize, n: usize, k: usize, scale: f32, add_to_y: bool, reuse_x_fp16: bool) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_linear_forward(self.handle, gpu_slot as c_int, w, dt as c_int, x, y, m as c_int, n as c_int, k as c_int, scale, add_to_y as c_int, reuse_x_fp16 as c_int) }, "qd_hy41_linear_forward") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w, dt, x, y, m, n, k, scale, add_to_y, reuse_x_fp16); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_rmsnorm(&self, gpu_slot: usize, x: *const f32, w: *const f32, out: *mut f32, m: usize, d: usize, eps: f32) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_rmsnorm_f32(self.handle, gpu_slot as c_int, x, w, out, m as c_int, d as c_int, eps) }, "qd_hy41_rmsnorm_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, x, w, out, m, d, eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_hc_init(&self, gpu_slot: usize, embd: *const f32, h4: *mut f32, m: usize, hc: usize, h: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_hc_init_f32(self.handle, gpu_slot as c_int, embd, h4, m as c_int, hc as c_int, h as c_int) }, "qd_hy41_hc_init_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, embd, h4, m, hc, h); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_hc_pre_reduce(&self, gpu_slot: usize, h4: *const f32, mixes: *const f32, hc_scale: *const f32, hc_base: *const f32, cur_out: *mut f32, post_out: *mut f32, m: usize, hc: usize, h: usize, hc_eps: f32, hc_mag: f32) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_hc_pre_reduce_f32(self.handle, gpu_slot as c_int, h4, mixes, hc_scale, hc_base, cur_out, post_out, m as c_int, hc as c_int, h as c_int, hc_eps, hc_mag) }, "qd_hy41_hc_pre_reduce_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, mixes, hc_scale, hc_base, cur_out, post_out, m, hc, h, hc_eps, hc_mag); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_hc_post_add(&self, gpu_slot: usize, h4: *mut f32, sub_out: *const f32, post: *const f32, m: usize, hc: usize, h: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_hc_post_add_f32(self.handle, gpu_slot as c_int, h4, sub_out, post, m as c_int, hc as c_int, h as c_int) }, "qd_hy41_hc_post_add_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, sub_out, post, m, hc, h); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_hc_head_reduce(&self, gpu_slot: usize, h4: *const f32, mixes: *const f32, hc_scale: *const f32, hc_base: *const f32, cur_out: *mut f32, m: usize, hc: usize, h: usize, hc_eps: f32) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_hc_head_reduce_f32(self.handle, gpu_slot as c_int, h4, mixes, hc_scale, hc_base, cur_out, m as c_int, hc as c_int, h as c_int, hc_eps) }, "qd_hy41_hc_head_reduce_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, mixes, hc_scale, hc_base, cur_out, m, hc, h, hc_eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_engram_pre_norm(&self, gpu_slot: usize, rows_in: *const f32, lookup_norm: *const f32, valid: *const f32, out: *mut f32, m: usize, n_cols: usize, head_dim: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_engram_pre_norm_f32(self.handle, gpu_slot as c_int, rows_in, lookup_norm, valid, out, m as c_int, n_cols as c_int, head_dim as c_int) }, "qd_hy41_engram_pre_norm_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, rows_in, lookup_norm, valid, out, m, n_cols, head_dim); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_engram_fuse_delta(&self, gpu_slot: usize, h4: *mut f32, kv_proj: *const f32, kv_bias: *const f32, egate: *const f32, pre_gamma: *const f32, hc_scale: *const f32, valid: *const f32, m: usize, hc: usize, h: usize, n_cols: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_engram_fuse_delta_f32(self.handle, gpu_slot as c_int, h4, kv_proj, kv_bias, egate, pre_gamma, hc_scale, valid, m as c_int, hc as c_int, h as c_int, n_cols as c_int) }, "qd_hy41_engram_fuse_delta_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, kv_proj, kv_bias, egate, pre_gamma, hc_scale, valid, m, hc, h, n_cols); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_split_q_and_rope(&self, gpu_slot: usize, q_full: *const f32, q_nope_out: *mut f32, q_pe_out: *mut f32, pos_gpu: *const i32, m: usize, n_head: usize, nope: usize, rot: usize, freq_base: f32) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_split_q_and_rope_f32(self.handle, gpu_slot as c_int, q_full, q_nope_out, q_pe_out, pos_gpu, m as c_int, n_head as c_int, nope as c_int, rot as c_int, freq_base) }, "qd_hy41_split_q_and_rope_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q_full, q_nope_out, q_pe_out, pos_gpu, m, n_head, nope, rot, freq_base); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_kv_norm_rope_write_fp16(&self, gpu_slot: usize, kv_a: *const f32, kv_a_norm_w: *const f32, kv_cache_fp16: *mut c_void, pos_gpu: *const i32, m: usize, kv_rank: usize, rot: usize, rms_eps: f32, freq_base: f32, kv_mode: i32, swa_window: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_kv_norm_rope_write_fp16(self.handle, gpu_slot as c_int, kv_a, kv_a_norm_w, kv_cache_fp16, pos_gpu, m as c_int, kv_rank as c_int, rot as c_int, rms_eps, freq_base, kv_mode as c_int, swa_window as c_int) }, "qd_hy41_kv_norm_rope_write_fp16") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, kv_a, kv_a_norm_w, kv_cache_fp16, pos_gpu, m, kv_rank, rot, rms_eps, freq_base, kv_mode, swa_window); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_mla_absorb_q(&self, gpu_slot: usize, q_nope_hm: *const f32, q_pe: *const f32, wk_b_gpu: *const c_void, wk_b_dt: TensorDType, q_cur_out: *mut f32, m: usize, n_head: usize, nope: usize, kv_rank: usize, rot: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_mla_absorb_q_f32(self.handle, gpu_slot as c_int, q_nope_hm, q_pe, wk_b_gpu, wk_b_dt as c_int, q_cur_out, m as c_int, n_head as c_int, nope as c_int, kv_rank as c_int, rot as c_int) }, "qd_hy41_mla_absorb_q_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q_nope_hm, q_pe, wk_b_gpu, wk_b_dt, q_cur_out, m, n_head, nope, kv_rank, rot); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_mla_unabsorb_v(&self, gpu_slot: usize, attn_latent: *const f32, wv_b_gpu: *const c_void, wv_b_dt: TensorDType, attn_out: *mut f32, m: usize, n_head: usize, kv_rank: usize, v_dim: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_mla_unabsorb_v_f32(self.handle, gpu_slot as c_int, attn_latent, wv_b_gpu, wv_b_dt as c_int, attn_out, m as c_int, n_head as c_int, kv_rank as c_int, v_dim as c_int) }, "qd_hy41_mla_unabsorb_v_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, attn_latent, wv_b_gpu, wv_b_dt, attn_out, m, n_head, kv_rank, v_dim); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_mla_attn(&self, gpu_slot: usize, q_cur: *const f32, kv_cache_fp16: *const c_void, attn_sinks: *const f32, pos_gpu: *const i32, sel_idx: *const i32, n_sel: usize, out_latent: *mut f32, m: usize, n_head: usize, kv_rank: usize, rot: usize, kq_scale: f32, is_swa: bool, swa_window: usize) -> Result<()> {
        self.hy41_mla_attn_ex(gpu_slot, q_cur, kv_cache_fp16, attn_sinks, pos_gpu, sel_idx, n_sel as i32, out_latent, m, n_head, kv_rank, rot, kq_scale, if is_swa { 1 } else { 0 }, swa_window)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_mla_attn_ex(&self, gpu_slot: usize, q_cur: *const f32, kv_cache_fp16: *const c_void, attn_sinks: *const f32, pos_gpu: *const i32, sel_idx: *const i32, n_sel: i32, out_latent: *mut f32, m: usize, n_head: usize, kv_rank: usize, rot: usize, kq_scale: f32, swa_mode: i32, swa_window: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_mla_attn_f32(self.handle, gpu_slot as c_int, q_cur, kv_cache_fp16, attn_sinks, pos_gpu, sel_idx, n_sel as c_int, out_latent, m as c_int, n_head as c_int, kv_rank as c_int, rot as c_int, kq_scale, swa_mode as c_int, swa_window as c_int) }, "qd_hy41_mla_attn_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q_cur, kv_cache_fp16, attn_sinks, pos_gpu, sel_idx, n_sel, out_latent, m, n_head, kv_rank, rot, kq_scale, swa_mode, swa_window); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_sigmoid_mul(&self, gpu_slot: usize, attn_io: *mut f32, gate: *const f32, n: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_sigmoid_mul_f32(self.handle, gpu_slot as c_int, attn_io, gate, n) }, "qd_hy41_sigmoid_mul_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, attn_io, gate, n); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_indexer_write_fp16(&self, gpu_slot: usize, iv: *const f32, ig: *const f32, lid_cache_fp16: *mut c_void, pos_gpu: *const i32, m: usize, idx_dim: usize, q8_lid: bool) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            let dim_arg = if q8_lid { -(idx_dim as c_int) } else { idx_dim as c_int };
            ck(unsafe { qd_hy41_indexer_write_fp16(self.handle, gpu_slot as c_int, iv, ig, lid_cache_fp16, pos_gpu, m as c_int, dim_arg) }, "qd_hy41_indexer_write_fp16")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, iv, ig, lid_cache_fp16, pos_gpu, m, idx_dim, q8_lid); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_indexer_select(&self, gpu_slot: usize, iq_raw: *const f32, iweights: *const f32, lid_cache_fp16: *const c_void, kpool_ape: *const f32, comp_norm_w: *const f32, pos_gpu: *const i32, sel_out: *mut i32, m: usize, total_kv: usize, idx_heads: usize, idx_dim: usize, rot: usize, kpool: usize, top_k: usize, rms_eps: f32, freq_base: f32, q8_lid: bool) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            let dim_arg = if q8_lid { -(idx_dim as c_int) } else { idx_dim as c_int };
            ck(unsafe { qd_hy41_indexer_select_f32(self.handle, gpu_slot as c_int, iq_raw, iweights, lid_cache_fp16, kpool_ape, comp_norm_w, pos_gpu, sel_out, m as c_int, total_kv as c_int, idx_heads as c_int, dim_arg, rot as c_int, kpool as c_int, top_k as c_int, rms_eps, freq_base) }, "qd_hy41_indexer_select_f32")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, iq_raw, iweights, lid_cache_fp16, kpool_ape, comp_norm_w, pos_gpu, sel_out, m, total_kv, idx_heads, idx_dim, rot, kpool, top_k, rms_eps, freq_base, q8_lid); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_moe_router_top16(&self, gpu_slot: usize, logits: *const f32, exp_bias: *const f32, topk_ids: *mut i32, topk_w: *mut f32, m: usize, e: usize, k_used: usize, weights_scale: f32, weights_norm: bool) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_moe_router_top16_f32(self.handle, gpu_slot as c_int, logits, exp_bias, topk_ids, topk_w, m as c_int, e as c_int, k_used as c_int, weights_scale, weights_norm as c_int) }, "qd_hy41_moe_router_top16_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, logits, exp_bias, topk_ids, topk_w, m, e, k_used, weights_scale, weights_norm); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_silu_mul_clamp(&self, gpu_slot: usize, gate: *const f32, up: *const f32, out: *mut f32, n: usize, clamp_limit: f32) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_silu_mul_clamp_f32(self.handle, gpu_slot as c_int, gate, up, out, n, clamp_limit) }, "qd_hy41_silu_mul_clamp_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, gate, up, out, n, clamp_limit); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_moe_ep_forward(&self, gpu_slot: usize, topk_ids_host: &[i32], topk_w_host: &[f32], exp_gate_ptrs: &[*const c_void], exp_up_ptrs: &[*const c_void], exp_down_ptrs: &[*const c_void], gate_dt: TensorDType, up_dt: TensorDType, down_dt: TensorDType, x_gpu: *const f32, accum_gpu: *mut f32, scratch_gpu: *mut f32, m: usize, e: usize, k_used: usize, h_lat: usize, ffn: usize, clamp_limit: f32) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_moe_ep_forward(self.handle, gpu_slot as c_int, topk_ids_host.as_ptr(), topk_w_host.as_ptr(), exp_gate_ptrs.as_ptr(), exp_up_ptrs.as_ptr(), exp_down_ptrs.as_ptr(), gate_dt as c_int, up_dt as c_int, down_dt as c_int, x_gpu, accum_gpu, scratch_gpu, m as c_int, e as c_int, k_used as c_int, h_lat as c_int, ffn as c_int, clamp_limit) }, "qd_hy41_moe_ep_forward") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, topk_ids_host, topk_w_host, exp_gate_ptrs, exp_up_ptrs, exp_down_ptrs, gate_dt, up_dt, down_dt, x_gpu, accum_gpu, scratch_gpu, m, e, k_used, h_lat, ffn, clamp_limit); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_embed_lookup(&self, gpu_slot: usize, embd_gpu: *const c_void, embd_dt: TensorDType, token_ids_gpu: *const i32, out_gpu: *mut f32, m: usize, h: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_embed_lookup_f32(self.handle, gpu_slot as c_int, embd_gpu, embd_dt as c_int, token_ids_gpu, out_gpu, m as c_int, h as c_int) }, "qd_hy41_embed_lookup_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, embd_gpu, embd_dt, token_ids_gpu, out_gpu, m, h); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_bcast_gpu0_to_gpu1(&self, src_gpu0: *const f32, dst_gpu1: *mut f32, count: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_bcast_gpu0_to_gpu1_f32(self.handle, src_gpu0, dst_gpu1, count as c_int) }, "qd_hy41_bcast_gpu0_to_gpu1_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (src_gpu0, dst_gpu1, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_reduce_gpu1_into_gpu0(&self, dst_gpu0: *mut f32, src_gpu1: *const f32, count: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_reduce_gpu1_into_gpu0_f32(self.handle, dst_gpu0, src_gpu1, count as c_int) }, "qd_hy41_reduce_gpu1_into_gpu0_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (dst_gpu0, src_gpu1, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_dfly2_fuse_anchor(&self, gpu_slot: usize, emb_block: *const f32, fused_eh: *const f32, gate0: *const f32, gate1: *const f32, gate2: *const f32, out_block: *mut f32, width: usize, h: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_dfly2_fuse_anchor_f32(self.handle, gpu_slot as c_int, emb_block, fused_eh, gate0, gate1, gate2, out_block, width as c_int, h as c_int) }, "qd_hy41_dfly2_fuse_anchor_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, emb_block, fused_eh, gate0, gate1, gate2, out_block, width, h); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_add_scaled(&self, gpu_slot: usize, dst: *mut f32, src: *const f32, scale: f32, n: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_add_scaled_f32(self.handle, gpu_slot as c_int, dst, src, scale, n) }, "qd_hy41_add_scaled_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, dst, src, scale, n); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_moe_decode_from_topk(
        &self, gpu_slot: usize,
        topk_ids_gpu: *const i32, topk_w_gpu: *const f32,
        exp_gate_ptrs_gpu: *const *const c_void,
        exp_up_ptrs_gpu: *const *const c_void,
        exp_down_ptrs_gpu: *const *const c_void,
        exp_gpu_slot_gpu: *const u8, target_gpu: i32,
        gate_dt: TensorDType, up_dt: TensorDType, down_dt: TensorDType,
        x_gpu: *const f32, accum_gpu: *mut f32, scratch_gpu: *mut f32,
        m: usize, e: usize, k_used: usize, h_lat: usize, ffn: usize, clamp_limit: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_hy41_moe_decode_from_topk(
                    self.handle, gpu_slot as c_int,
                    topk_ids_gpu, topk_w_gpu,
                    exp_gate_ptrs_gpu, exp_up_ptrs_gpu, exp_down_ptrs_gpu,
                    exp_gpu_slot_gpu, target_gpu as c_int,
                    gate_dt as c_int, up_dt as c_int, down_dt as c_int,
                    x_gpu, accum_gpu, scratch_gpu,
                    m as c_int, e as c_int, k_used as c_int, h_lat as c_int, ffn as c_int, clamp_limit,
                )
            }, "qd_hy41_moe_decode_from_topk")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, topk_ids_gpu, topk_w_gpu, exp_gate_ptrs_gpu, exp_up_ptrs_gpu, exp_down_ptrs_gpu, exp_gpu_slot_gpu, target_gpu, gate_dt, up_dt, down_dt, x_gpu, accum_gpu, scratch_gpu, m, e, k_used, h_lat, ffn, clamp_limit); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_prefill_hmma_hy41(
        &self, gpu_slot: usize,
        topk_ids_gpu: *const i32, topk_w_gpu: *const f32,
        exp_gate_ptrs_gpu: *const *const c_void,
        exp_up_ptrs_gpu: *const *const c_void,
        exp_down_ptrs_gpu: *const *const c_void,
        exp_gpu_slot_gpu: *const u8, target_gpu: i32,
        gate_dt: TensorDType, down_dt: TensorDType,
        x_gpu: *const f32, accum_gpu: *mut f32,
        m: usize, e: usize, k_used: usize, h_lat: usize, ffn: usize, clamp_limit: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_moe_prefill_hmma_hy41(
                    self.handle, gpu_slot as c_int,
                    topk_ids_gpu, topk_w_gpu,
                    exp_gate_ptrs_gpu, exp_up_ptrs_gpu, exp_down_ptrs_gpu,
                    exp_gpu_slot_gpu, target_gpu as c_int,
                    gate_dt as c_int, down_dt as c_int,
                    x_gpu, accum_gpu,
                    m as c_int, e as c_int, k_used as c_int, h_lat as c_int, ffn as c_int, clamp_limit,
                )
            }, "qd_moe_prefill_hmma_hy41")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, topk_ids_gpu, topk_w_gpu, exp_gate_ptrs_gpu, exp_up_ptrs_gpu, exp_down_ptrs_gpu, exp_gpu_slot_gpu, target_gpu, gate_dt, down_dt, x_gpu, accum_gpu, m, e, k_used, h_lat, ffn, clamp_limit); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_kv_norm_rope_write_batch_fp16(
        &self, gpu_slot: usize,
        kv_a: *const f32, kv_a_norm_w: *const f32, kv_caches_fp16: QdSlotPtrs8,
        pos_gpu: *const i32, b: usize, kv_rank: usize, rot: usize, rms_eps: f32, freq_base: f32,
        kv_mode: i32, swa_window: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_kv_norm_rope_write_batch_fp16(self.handle, gpu_slot as c_int, kv_a, kv_a_norm_w, kv_caches_fp16, pos_gpu, b as c_int, kv_rank as c_int, rot as c_int, rms_eps, freq_base, kv_mode as c_int, swa_window as c_int) }, "qd_hy41_kv_norm_rope_write_batch_fp16") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, kv_a, kv_a_norm_w, kv_caches_fp16, pos_gpu, b, kv_rank, rot, rms_eps, freq_base, kv_mode, swa_window); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_mla_attn_batch(
        &self, gpu_slot: usize,
        q_cur: *const f32, kv_caches_fp16: QdSlotPtrs8, attn_sinks: *const f32,
        pos_gpu: *const i32, out_latent: *mut f32,
        b: usize, n_head: usize, kv_rank: usize, rot: usize, kq_scale: f32,
        kv_mode: i32, swa_window: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_mla_attn_batch_f32(self.handle, gpu_slot as c_int, q_cur, kv_caches_fp16, attn_sinks, pos_gpu, out_latent, b as c_int, n_head as c_int, kv_rank as c_int, rot as c_int, kq_scale, kv_mode as c_int, swa_window as c_int) }, "qd_hy41_mla_attn_batch_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q_cur, kv_caches_fp16, attn_sinks, pos_gpu, out_latent, b, n_head, kv_rank, rot, kq_scale, kv_mode, swa_window); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_indexer_write_batch_fp16(
        &self, gpu_slot: usize,
        iv: *const f32, ig: *const f32, lid_caches_fp16: QdSlotPtrs8,
        pos_gpu: *const i32, b: usize, idx_dim: usize, q8_lid: bool,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            let dim_arg = if q8_lid { -(idx_dim as c_int) } else { idx_dim as c_int };
            ck(unsafe { qd_hy41_indexer_write_batch_fp16(self.handle, gpu_slot as c_int, iv, ig, lid_caches_fp16, pos_gpu, b as c_int, dim_arg) }, "qd_hy41_indexer_write_batch_fp16")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, iv, ig, lid_caches_fp16, pos_gpu, b, idx_dim, q8_lid); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_vit_mha_bidir(
        &self, gpu_slot: usize,
        q_f32: *const f32, k_f32: *const f32, v_f32: *const f32,
        scratch_fp16: *mut c_void, out_f32: *mut f32,
        n: usize, n_heads: usize, head_dim: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_vit_mha_bidir(self.handle, gpu_slot as c_int, q_f32, k_f32, v_f32, scratch_fp16, out_f32, n as c_int, n_heads as c_int, head_dim as c_int) }, "qd_hy41_vit_mha_bidir") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q_f32, k_f32, v_f32, scratch_fp16, out_f32, n, n_heads, head_dim); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_dequant_to_q8_0_soa(
        &self, gpu_slot: usize,
        src_gpu: *const c_void, src_dtype: TensorDType,
        dst_q8_0_soa_gpu: *mut c_void, n: usize, k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_dequant_to_q8_0_soa(self.handle, gpu_slot as c_int, src_gpu, src_dtype as c_int, dst_q8_0_soa_gpu, n as c_int, k as c_int) }, "qd_hy41_dequant_to_q8_0_soa") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src_gpu, src_dtype, dst_q8_0_soa_gpu, n, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_relay_f32_g0_to_g1(&self, src_g0: *const f32, dst_g1: *mut f32, count: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_relay_f32_g0_to_g1(self.handle, src_g0, dst_g1, count as c_int) }, "qd_hy41_relay_f32_g0_to_g1") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (src_g0, dst_g1, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_reduce_f32_g1_to_g0(&self, dst_g0: *mut f32, src_g1: *const f32, count: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_reduce_f32_g1_to_g0(self.handle, dst_g0, src_g1, count as c_int) }, "qd_hy41_reduce_f32_g1_to_g0") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (dst_g0, src_g1, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_relay_i32_g0_to_g1(&self, src_g0: *const i32, dst_g1: *mut i32, count: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_relay_i32_g0_to_g1(self.handle, src_g0, dst_g1, count as c_int) }, "qd_hy41_relay_i32_g0_to_g1") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (src_g0, dst_g1, count); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_hc_pre_reduce_rmsnorm(
        &self, gpu_slot: usize,
        h4: *const f32, mixes: *const f32, hc_scale: *const f32, hc_base: *const f32, norm_w: *const f32,
        cur_out: *mut f32, post_out: *mut f32, m: usize, hc: usize, h: usize, hc_eps: f32, hc_mag: f32, rms_eps: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_hc_pre_reduce_rmsnorm_f32(self.handle, gpu_slot as c_int, h4, mixes, hc_scale, hc_base, norm_w, cur_out, post_out, m as c_int, hc as c_int, h as c_int, hc_eps, hc_mag, rms_eps) }, "qd_hy41_hc_pre_reduce_rmsnorm_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, mixes, hc_scale, hc_base, norm_w, cur_out, post_out, m, hc, h, hc_eps, hc_mag, rms_eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_rmsnorm_hc_post_add(
        &self, gpu_slot: usize,
        h4: *mut f32, sub_out: *const f32, norm_w: *const f32, post: *const f32,
        m: usize, hc: usize, h: usize, rms_eps: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_rmsnorm_hc_post_add_f32(self.handle, gpu_slot as c_int, h4, sub_out, norm_w, post, m as c_int, hc as c_int, h as c_int, rms_eps) }, "qd_hy41_rmsnorm_hc_post_add_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, sub_out, norm_w, post, m, hc, h, rms_eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_dfly2_fuse_anchor_batch(
        &self, gpu_slot: usize,
        emb_block: *const f32, fused_eh: *const f32,
        gate0: *const f32, gate1: *const f32, gate2: *const f32,
        out_block: *mut f32, b: usize, s: usize, h: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_dfly2_fuse_anchor_batch_f32(self.handle, gpu_slot as c_int, emb_block, fused_eh, gate0, gate1, gate2, out_block, b as c_int, s as c_int, h as c_int) }, "qd_hy41_dfly2_fuse_anchor_batch_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, emb_block, fused_eh, gate0, gate1, gate2, out_block, b, s, h); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_kv_norm_rope_write_batch_spec_fp16(
        &self, gpu_slot: usize,
        kv_a: *const f32, kv_a_norm_w: *const f32, kv_caches_fp16: QdSlotPtrs8,
        pos_gpu: *const i32, b: usize, s_or_packed: i32, kv_rank: usize, rot: usize, rms_eps: f32, freq_base: f32,
        kv_mode: i32, swa_window: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_kv_norm_rope_write_batch_spec_fp16(self.handle, gpu_slot as c_int, kv_a, kv_a_norm_w, kv_caches_fp16, pos_gpu, b as c_int, s_or_packed as c_int, kv_rank as c_int, rot as c_int, rms_eps, freq_base, kv_mode as c_int, swa_window as c_int) }, "qd_hy41_kv_norm_rope_write_batch_spec_fp16") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, kv_a, kv_a_norm_w, kv_caches_fp16, pos_gpu, b, s_or_packed, kv_rank, rot, rms_eps, freq_base, kv_mode, swa_window); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_mla_attn_batch_spec(
        &self, gpu_slot: usize,
        q_cur: *const f32, kv_caches_fp16: QdSlotPtrs8, attn_sinks: *const f32,
        pos_gpu: *const i32, out_latent: *mut f32, b: usize, s_or_packed: i32, n_head: usize, kv_rank: usize, rot: usize, kq_scale: f32,
        swa_mode: i32, swa_window: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_mla_attn_batch_spec_f32(self.handle, gpu_slot as c_int, q_cur, kv_caches_fp16, attn_sinks, pos_gpu, out_latent, b as c_int, s_or_packed as c_int, n_head as c_int, kv_rank as c_int, rot as c_int, kq_scale, swa_mode as c_int, swa_window as c_int) }, "qd_hy41_mla_attn_batch_spec_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q_cur, kv_caches_fp16, attn_sinks, pos_gpu, out_latent, b, s_or_packed, n_head, kv_rank, rot, kq_scale, swa_mode, swa_window); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_indexer_write_batch_spec_fp16(
        &self, gpu_slot: usize,
        iv: *const f32, ig: *const f32, lid_caches_fp16: QdSlotPtrs8,
        pos_gpu: *const i32, b: usize, s_or_packed: i32, idx_dim: usize, q8_lid: bool,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            let dim_arg = if q8_lid { -(idx_dim as c_int) } else { idx_dim as c_int };
            ck(unsafe { qd_hy41_indexer_write_batch_spec_fp16(self.handle, gpu_slot as c_int, iv, ig, lid_caches_fp16, pos_gpu, b as c_int, s_or_packed as c_int, dim_arg) }, "qd_hy41_indexer_write_batch_spec_fp16")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, iv, ig, lid_caches_fp16, pos_gpu, b, s_or_packed, idx_dim, q8_lid); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_dfly2_add_argmax_to_i32(
        &self, gpu_slot: usize,
        base_logits: *mut f32, corr_logits: *const f32,
        step_ids_out: *mut i32, all_drafts_out: *mut i32,
        all_probs_out: *mut f32, all_conf_out: *mut f32,
        temps_gpu: *const f32, seeds_gpu: *const u64,
        b: usize, k: usize, j_slot: usize, vocab_size: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_hy41_dfly2_add_argmax_to_i32(
                    self.handle, gpu_slot as c_int, base_logits, corr_logits,
                    step_ids_out, all_drafts_out, all_probs_out, all_conf_out,
                    temps_gpu, seeds_gpu, b as c_int, k as c_int, j_slot as c_int, vocab_size as c_int,
                )
            }, "qd_hy41_dfly2_add_argmax_to_i32")
        }
        #[cfg(not(feature = "cuda_linked"))]
        {
            let _ = (gpu_slot, base_logits, corr_logits, step_ids_out, all_drafts_out, all_probs_out, all_conf_out, temps_gpu, seeds_gpu, b, k, j_slot, vocab_size);
            Err(QdError::Cuda(-1, "No CUDA".into()))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_rmsnorm_hc_post_add_to_q8_1(
        &self, gpu_slot: usize,
        h4: *mut f32, sub_out: *const f32, norm_w: *const f32, post: *const f32,
        m: usize, hc: usize, h: usize, rms_eps: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_rmsnorm_hc_post_add_to_q8_1_f32(self.handle, gpu_slot as c_int, h4, sub_out, norm_w, post, m as c_int, hc as c_int, h as c_int, rms_eps) }, "qd_hy41_rmsnorm_hc_post_add_to_q8_1_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, sub_out, norm_w, post, m, hc, h, rms_eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_shexp_mt_gate_up_silu_q8_soa(
        &self, gpu_slot: usize,
        w_gate_soa: *const c_void, w_up_soa: *const c_void,
        x_gpu: *const f32, act_out: *mut f32,
        m: usize, h: usize, ffn: usize, reuse_x_q8: bool,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_shexp_mt_gate_up_silu_q8_soa(self.handle, gpu_slot as c_int, w_gate_soa, w_up_soa, x_gpu, act_out, m as c_int, h as c_int, ffn as c_int, if reuse_x_q8 { 1 } else { 0 }) }, "qd_hy41_shexp_mt_gate_up_silu_q8_soa") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w_gate_soa, w_up_soa, x_gpu, act_out, m, h, ffn, reuse_x_q8); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_rmsnorm_to_q8_1(
        &self, gpu_slot: usize,
        x: *const f32, w: *const f32, out: *mut f32,
        m: usize, d: usize, eps: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_rmsnorm_to_q8_1_f32(self.handle, gpu_slot as c_int, x, w, out, m as c_int, d as c_int, eps) }, "qd_hy41_rmsnorm_to_q8_1_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, x, w, out, m, d, eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_sigmoid_mul_to_q8_1(
        &self, gpu_slot: usize,
        attn_in: *const f32, gate: *const f32, n: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_sigmoid_mul_to_q8_1_f32(self.handle, gpu_slot as c_int, attn_in, gate, n) }, "qd_hy41_sigmoid_mul_to_q8_1_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, attn_in, gate, n); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_hc_pre_reduce_rmsnorm_to_q8_1(
        &self, gpu_slot: usize,
        h4: *const f32, mixes: *const f32, hc_scale: *const f32, hc_base: *const f32, norm_w: *const f32,
        cur_out: *mut f32, post_out: *mut f32, m: usize, hc: usize, h: usize, hc_eps: f32, hc_mag: f32, rms_eps: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_hc_pre_reduce_rmsnorm_to_q8_1_f32(self.handle, gpu_slot as c_int, h4, mixes, hc_scale, hc_base, norm_w, cur_out, post_out, m as c_int, hc as c_int, h as c_int, hc_eps, hc_mag, rms_eps) }, "qd_hy41_hc_pre_reduce_rmsnorm_to_q8_1_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, mixes, hc_scale, hc_base, norm_w, cur_out, post_out, m, hc, h, hc_eps, hc_mag, rms_eps); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_relay_q8_1_g0_to_g1(&self, elems: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_relay_q8_1_g0_to_g1(self.handle, elems as c_int) }, "qd_hy41_relay_q8_1_g0_to_g1") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = elems; Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_wait_dma0_on_compute0(&self) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_wait_dma0_on_compute0(self.handle) }, "qd_hy41_wait_dma0_on_compute0") }
        #[cfg(not(feature = "cuda_linked"))]
        { Ok(()) }
    }

    pub fn pin_current_thread_to_gpu(&self, gpu_slot: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_pin_current_thread_to_gpu(self.handle, gpu_slot as c_int) }, "qd_pin_current_thread_to_gpu") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = gpu_slot; Ok(()) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_split_q_and_mrope(
        &self, gpu_slot: usize,
        q_full: *const f32, q_nope_hm: *mut f32, q_pe_out: *mut f32,
        pos_gpu: *const i32, mrope_pos3_gpu: *const i32,
        m: usize, n_head: usize, nope: usize, rot: usize, freq_base: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_split_q_and_mrope_f32(self.handle, gpu_slot as c_int, q_full, q_nope_hm, q_pe_out, pos_gpu, mrope_pos3_gpu, m as c_int, n_head as c_int, nope as c_int, rot as c_int, freq_base) }, "qd_hy41_split_q_and_mrope_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q_full, q_nope_hm, q_pe_out, pos_gpu, mrope_pos3_gpu, m, n_head, nope, rot, freq_base); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_kv_norm_mrope_write_fp16(
        &self, gpu_slot: usize,
        kv_a: *const f32, kv_a_norm_w: *const f32, kv_cache_fp16: *mut c_void,
        pos_gpu: *const i32, mrope_pos3_gpu: *const i32,
        m: usize, kv_rank: usize, rot: usize, rms_eps: f32, freq_base: f32,
        kv_mode: i32, swa_window: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_kv_norm_mrope_write_fp16(self.handle, gpu_slot as c_int, kv_a, kv_a_norm_w, kv_cache_fp16, pos_gpu, mrope_pos3_gpu, m as c_int, kv_rank as c_int, rot as c_int, rms_eps, freq_base, kv_mode as c_int, swa_window as c_int) }, "qd_hy41_kv_norm_mrope_write_fp16") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, kv_a, kv_a_norm_w, kv_cache_fp16, pos_gpu, mrope_pos3_gpu, m, kv_rank, rot, rms_eps, freq_base, kv_mode, swa_window); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_kv_norm_mrope_write_batch_fp16(
        &self, gpu_slot: usize,
        kv_a: *const f32, kv_a_norm_w: *const f32, kv_caches_fp16: QdSlotPtrs8,
        pos_gpu: *const i32, mrope_pos3_gpu: *const i32,
        b: usize, kv_rank: usize, rot: usize, rms_eps: f32, freq_base: f32,
        kv_mode: i32, swa_window: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_kv_norm_mrope_write_batch_fp16(self.handle, gpu_slot as c_int, kv_a, kv_a_norm_w, kv_caches_fp16, pos_gpu, mrope_pos3_gpu, b as c_int, kv_rank as c_int, rot as c_int, rms_eps, freq_base, kv_mode as c_int, swa_window as c_int) }, "qd_hy41_kv_norm_mrope_write_batch_fp16") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, kv_a, kv_a_norm_w, kv_caches_fp16, pos_gpu, mrope_pos3_gpu, b, kv_rank, rot, rms_eps, freq_base, kv_mode, swa_window); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_mla_attn_batch_sel(
        &self, gpu_slot: usize,
        q_cur: *const f32, kv_caches_fp16: QdSlotPtrs8, attn_sinks: *const f32,
        pos_gpu: *const i32, sel_idx: *const i32, n_sel: usize, out_latent: *mut f32,
        b: usize, n_head: usize, kv_rank: usize, rot: usize, kq_scale: f32,
        kv_mode: i32, swa_window: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_mla_attn_batch_sel_f32(self.handle, gpu_slot as c_int, q_cur, kv_caches_fp16, attn_sinks, pos_gpu, sel_idx, n_sel as c_int, out_latent, b as c_int, n_head as c_int, kv_rank as c_int, rot as c_int, kq_scale, kv_mode as c_int, swa_window as c_int) }, "qd_hy41_mla_attn_batch_sel_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q_cur, kv_caches_fp16, attn_sinks, pos_gpu, sel_idx, n_sel, out_latent, b, n_head, kv_rank, rot, kq_scale, kv_mode, swa_window); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_mla_attn_batch_spec_sel(
        &self, gpu_slot: usize,
        q_cur: *const f32, kv_caches_fp16: QdSlotPtrs8, attn_sinks: *const f32,
        pos_gpu: *const i32, sel_idx: *const i32, n_sel: usize, out_latent: *mut f32,
        b: usize, s_or_packed: i32, n_head: usize, kv_rank: usize, rot: usize, kq_scale: f32,
        swa_mode: i32, swa_window: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_mla_attn_batch_spec_sel_f32(self.handle, gpu_slot as c_int, q_cur, kv_caches_fp16, attn_sinks, pos_gpu, sel_idx, n_sel as c_int, out_latent, b as c_int, s_or_packed as c_int, n_head as c_int, kv_rank as c_int, rot as c_int, kq_scale, swa_mode as c_int, swa_window as c_int) }, "qd_hy41_mla_attn_batch_spec_sel_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, q_cur, kv_caches_fp16, attn_sinks, pos_gpu, sel_idx, n_sel, out_latent, b, s_or_packed, n_head, kv_rank, rot, kq_scale, swa_mode, swa_window); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_indexer_pool_write(
        &self, gpu_slot: usize,
        iv: *const f32, ig: *const f32, tail_buf_q8: *mut c_void, pool_cache_q8: *mut c_void,
        kpool_ape: *const f32, comp_norm_w: *const f32, pos_gpu: *const i32,
        m: usize, idx_dim: usize, rot: usize, kpool: usize, rms_eps: f32, freq_base: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_indexer_pool_write_f32(self.handle, gpu_slot as c_int, iv, ig, tail_buf_q8, pool_cache_q8, kpool_ape, comp_norm_w, pos_gpu, m as c_int, idx_dim as c_int, rot as c_int, kpool as c_int, rms_eps, freq_base) }, "qd_hy41_indexer_pool_write_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, iv, ig, tail_buf_q8, pool_cache_q8, kpool_ape, comp_norm_w, pos_gpu, m, idx_dim, rot, kpool, rms_eps, freq_base); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_indexer_pool_write_batch(
        &self, gpu_slot: usize,
        iv: *const f32, ig: *const f32, tail_bufs_q8: QdSlotPtrs8, pool_caches_q8: QdSlotPtrs8,
        kpool_ape: *const f32, comp_norm_w: *const f32, pos_gpu: *const i32,
        b: usize, s_or_packed: i32, idx_dim: usize, rot: usize, kpool: usize, rms_eps: f32, freq_base: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_indexer_pool_write_batch_f32(self.handle, gpu_slot as c_int, iv, ig, tail_bufs_q8, pool_caches_q8, kpool_ape, comp_norm_w, pos_gpu, b as c_int, s_or_packed as c_int, idx_dim as c_int, rot as c_int, kpool as c_int, rms_eps, freq_base) }, "qd_hy41_indexer_pool_write_batch_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, iv, ig, tail_bufs_q8, pool_caches_q8, kpool_ape, comp_norm_w, pos_gpu, b, s_or_packed, idx_dim, rot, kpool, rms_eps, freq_base); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_indexer_select_pooled(
        &self, gpu_slot: usize,
        iq_raw: *const f32, iweights: *const f32, pool_cache_q8: *const c_void,
        pos_gpu: *const i32, sel_out_gpu: *mut i32, h_sel_out_opt: *mut i32,
        m: usize, total_kv: usize, idx_heads: usize, idx_dim: usize, rot: usize, kpool: usize, top_k: usize,
        freq_base: f32,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_hy41_indexer_select_pooled_f32(self.handle, gpu_slot as c_int, iq_raw, iweights, pool_cache_q8, pos_gpu, sel_out_gpu, h_sel_out_opt, m as c_int, total_kv as c_int, idx_heads as c_int, idx_dim as c_int, rot as c_int, kpool as c_int, top_k as c_int, freq_base) }, "qd_hy41_indexer_select_pooled_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, iq_raw, iweights, pool_cache_q8, pos_gpu, sel_out_gpu, h_sel_out_opt, m, total_kv, idx_heads, idx_dim, rot, kpool, top_k, freq_base); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn malloc_pinned_host(&self, bytes: usize) -> Result<*mut c_void> {
        #[cfg(feature = "cuda_linked")]
        {
            let mut p: *mut c_void = std::ptr::null_mut();
            ck(unsafe { qd_malloc_pinned_host(bytes, &mut p) }, "qd_malloc_pinned_host")?;
            Ok(p)
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = bytes; Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn free_pinned_host(&self, ptr: *mut c_void) {
        #[cfg(feature = "cuda_linked")]
        unsafe { qd_free_pinned_host(ptr); }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = ptr; }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hy41_host_kv_gather_pack(
        &self,
        host_kv_q8: *const c_void, host_stage_q8: *mut c_void,
        gpu0_stage_q8: *mut c_void, gpu1_stage_q8: *mut c_void,
        h_sel_in: *const i32, sel_out_g0: *mut i32, sel_out_g1: *mut i32,
        m: usize, top_k: usize, max_staged_rows: usize,
    ) -> Result<usize> {
        #[cfg(feature = "cuda_linked")]
        {
            let mut n_u: c_int = 0;
            ck(unsafe {
                qd_hy41_host_kv_gather_pack(
                    self.handle, host_kv_q8, host_stage_q8, gpu0_stage_q8, gpu1_stage_q8,
                    h_sel_in, sel_out_g0, sel_out_g1, m as c_int, top_k as c_int, max_staged_rows as c_int, &mut n_u,
                )
            }, "qd_hy41_host_kv_gather_pack")?;
            Ok(n_u as usize)
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (host_kv_q8, host_stage_q8, gpu0_stage_q8, gpu1_stage_q8, h_sel_in, sel_out_g0, sel_out_g1, m, top_k, max_staged_rows); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn hy41_mask_tool_logits(&self, gpu_slot: usize, logits: *mut f32, n_rows: usize, vocab_size: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_hy41_mask_tool_logits_f32(self.handle, gpu_slot as c_int, logits, n_rows as c_int, vocab_size as c_int)
            }, "qd_hy41_mask_tool_logits_f32")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, logits, n_rows, vocab_size); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shexp_mt_gate_up_silu_iq4xs_q4k(
        &self, gpu_slot: usize, w_gate_iq4xs: *const c_void, w_up_q4k: *const c_void,
        x_gpu: *const f32, act_out: *mut f32, m: usize, h: usize, ffn: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_shexp_mt_gate_up_silu_iq4xs_q4k(
                    self.handle, gpu_slot as c_int, w_gate_iq4xs, w_up_q4k,
                    x_gpu, act_out, m as c_int, h as c_int, ffn as c_int,
                )
            }, "qd_shexp_mt_gate_up_silu_iq4xs_q4k")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w_gate_iq4xs, w_up_q4k, x_gpu, act_out, m, h, ffn); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn f32_to_q8_0_soa(
        &self, gpu_slot: usize, src_f32_gpu: *const f32, dst_soa_gpu: *mut c_void, n: usize, k: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_f32_to_q8_0_soa(self.handle, gpu_slot as c_int, src_f32_gpu, dst_soa_gpu, n as c_int, k as c_int)
            }, "qd_f32_to_q8_0_soa")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, src_f32_gpu, dst_soa_gpu, n, k); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn sample_batch_gumbel_launch(
        &self, gpu_slot: usize, logits_gpu: *const f32, d_sample_meta: *const QdSampleMeta, m: usize, v: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_sample_batch_gumbel_launch(
                    self.handle, gpu_slot as c_int, logits_gpu, d_sample_meta, m as c_int, v as c_int,
                )
            }, "qd_sample_batch_gumbel_launch")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, logits_gpu, d_sample_meta, m, v); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn sample_batch_gumbel_readback(
        &self, gpu_slot: usize, m: usize, out_idxs_host: &mut [u32],
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_sample_batch_gumbel_readback(self.handle, gpu_slot as c_int, m as c_int, out_idxs_host.as_mut_ptr())
            }, "qd_sample_batch_gumbel_readback")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, m, out_idxs_host); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gr_inject_norm_q8_inj_mt(
        &self, gpu_slot: usize,
        h4: *mut f32, sub_out: *const f32, prev_inj: *const f32,
        w_norm: *const f32, next_w_inj: *const f32,
        xn_out: *mut f32, next_inj_part_out: *mut f32,
        m: usize, hc: usize, h: usize, eps: f32, write_q8: bool, prev_inj_is_part: bool,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_gr_inject_norm_q8_inj_mt(
                    self.handle, gpu_slot as c_int, h4, sub_out, prev_inj, w_norm, next_w_inj,
                    xn_out, next_inj_part_out, m as c_int, hc as c_int, h as c_int, eps,
                    if write_q8 { 1 } else { 0 }, if prev_inj_is_part { 1 } else { 0 },
                )
            }, "qd_gr_inject_norm_q8_inj_mt")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, sub_out, prev_inj, w_norm, next_w_inj, xn_out, next_inj_part_out, m, hc, h, eps, write_q8, prev_inj_is_part); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn gr_inject_add_part(
        &self, gpu_slot: usize, h4: *mut f32, sub_out: *const f32, inject_part: *const f32, m: usize, hc: usize, h: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_gr_inject_add_part_f32(self.handle, gpu_slot as c_int, h4, sub_out, inject_part, m as c_int, hc as c_int, h as c_int) }, "qd_gr_inject_add_part_f32") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, h4, sub_out, inject_part, m, hc, h); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    pub fn qsa_apply_sigmoid_gate_q8(&self, gpu_slot: usize, attn_out: *mut f32, gate: *const f32, n: usize) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        { ck(unsafe { qd_qsa_apply_sigmoid_gate_q8(self.handle, gpu_slot as c_int, attn_out, gate, n as c_int) }, "qd_qsa_apply_sigmoid_gate_q8") }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, attn_out, gate, n); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gr_up_gated_mean_mt_q8_soa_ex(
        &self, gpu_slot: usize, w_up: *const c_void, gr_lo: *const f32, xn: *const f32, hidden_out: *mut f32,
        m: usize, hc: usize, h: usize, k: usize, write_q8: bool,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_gr_up_gated_mean_mt_q8_soa_ex(
                    self.handle, gpu_slot as c_int, w_up, gr_lo, xn, hidden_out,
                    m as c_int, hc as c_int, h as c_int, k as c_int, if write_q8 { 1 } else { 0 },
                )
            }, "qd_gr_up_gated_mean_mt_q8_soa_ex")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, w_up, gr_lo, xn, hidden_out, m, hc, h, k, write_q8); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_hot_grouped_from_router(
        &self, gpu_slot: usize, router_logits_gpu: *const f32,
        exp_gate_ptrs_gpu: *const *const c_void, exp_up_ptrs_gpu: *const *const c_void, exp_down_ptrs_gpu: *const *const c_void,
        exp_gpu_slot_gpu: *const u8, target_gpu: i32,
        gate_dt: TensorDType, down_dt: TensorDType,
        x_gpu: *const f32, act_gpu: *mut f32, accum_gpu: *mut f32,
        m: usize, e: usize, k_used: usize, h: usize, ffn: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_moe_hot_grouped_from_router(
                    self.handle, gpu_slot as c_int, router_logits_gpu,
                    exp_gate_ptrs_gpu, exp_up_ptrs_gpu, exp_down_ptrs_gpu, exp_gpu_slot_gpu, target_gpu as c_int,
                    gate_dt as c_int, down_dt as c_int, x_gpu, act_gpu, accum_gpu,
                    m as c_int, e as c_int, k_used as c_int, h as c_int, ffn as c_int,
                )
            }, "qd_moe_hot_grouped_from_router")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (gpu_slot, router_logits_gpu, exp_gate_ptrs_gpu, exp_up_ptrs_gpu, exp_down_ptrs_gpu, exp_gpu_slot_gpu, target_gpu, gate_dt, down_dt, x_gpu, act_gpu, accum_gpu, m, e, k_used, h, ffn); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }
}

impl Drop for CudaRuntime {
    fn drop(&mut self) {
        
#[cfg(feature = "cuda_linked")]
        if !self.handle.is_null() {
            unsafe { qd_runtime_destroy(self.handle); }
        }
    }
}

/// Safe Pure-Rust wrapper around Dual-Socket NUMA 50/50 Row-Split Cold Expert Pool + 24C Physical Worker Pool
pub struct NumaColdPool {
    handle: *mut QdNumaColdPool,
}

unsafe impl Send for NumaColdPool {}
unsafe impl Sync for NumaColdPool {}

impl NumaColdPool {
    pub fn new(num_layers: usize, num_experts: usize) -> Option<Self> {
        #[cfg(feature = "cuda_linked")]
        {
            let h = unsafe { qd_numa_cold_pool_create(num_layers as c_int, num_experts as c_int) };
            if h.is_null() { None } else { Some(Self { handle: h }) }
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (num_layers, num_experts); None }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_layer(
        &self,
        layer: usize,
        gate_raw: &[u8], up_raw: &[u8], down_raw: &[u8],
        gate_dt: TensorDType, up_dt: TensorDType, down_dt: TensorDType,
        gate_eb: usize, up_eb: usize, down_eb: usize,
        cold_eids: &[i32], h: usize, ffn: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_numa_cold_pool_add_layer(
                    self.handle, layer as c_int,
                    gate_raw.as_ptr(), up_raw.as_ptr(), down_raw.as_ptr(),
                    gate_dt as c_int, up_dt as c_int, down_dt as c_int,
                    gate_eb, up_eb, down_eb,
                    cold_eids.as_ptr(), cold_eids.len() as c_int,
                    h as c_int, ffn as c_int,
                )
            }, "qd_numa_cold_pool_add_layer")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (layer, gate_raw, up_raw, down_raw, gate_dt, up_dt, down_dt, gate_eb, up_eb, down_eb, cold_eids, h, ffn); Ok(()) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_cold_layer(
        &self,
        layer: usize,
        x_host: &[f32], out_host: &mut [f32],
        gate_raw: &[u8], up_raw: &[u8], down_raw: &[u8],
        gate_dt: TensorDType, up_dt: TensorDType, down_dt: TensorDType,
        gate_eb: usize, up_eb: usize, down_eb: usize,
        job_eids: &[i32], job_offs: &[i32], job_cnts: &[i32],
        packed_idx: &[i32], packed_w: &[f32],
        m: usize, h: usize, ffn: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_cpu_moe_cold_numa_f32(
                    self.handle, layer as c_int,
                    x_host.as_ptr(), out_host.as_mut_ptr(),
                    gate_raw.as_ptr(), up_raw.as_ptr(), down_raw.as_ptr(),
                    gate_dt as c_int, up_dt as c_int, down_dt as c_int,
                    gate_eb, up_eb, down_eb,
                    job_eids.as_ptr(), job_offs.as_ptr(), job_cnts.as_ptr(),
                    packed_idx.as_ptr(), packed_w.as_ptr(),
                    job_eids.len() as c_int, m as c_int, h as c_int, ffn as c_int,
                )
            }, "qd_cpu_moe_cold_numa_f32")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (layer, x_host, out_host, gate_raw, up_raw, down_raw, gate_dt, up_dt, down_dt, gate_eb, up_eb, down_eb, job_eids, job_offs, job_cnts, packed_idx, packed_w, m, h, ffn); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }
}

impl Drop for NumaColdPool {
    fn drop(&mut self) {
        #[cfg(feature = "cuda_linked")]
        if !self.handle.is_null() {
            unsafe { qd_numa_cold_pool_destroy(self.handle); }
        }
    }
}

/// Lock-free Per-Socket 12-Core NUMA-Local Cold Expert Pool (Socket 0 <-> GPU 0, Socket 1 <-> GPU 1!)
pub struct SocketColdPool {
    handle: *mut QdSocketColdPool,
}

unsafe impl Send for SocketColdPool {}
unsafe impl Sync for SocketColdPool {}

impl SocketColdPool {
    pub fn new(socket_id: usize, num_layers: usize, num_experts: usize) -> Option<Self> {
        #[cfg(feature = "cuda_linked")]
        {
            let h = unsafe { qd_socket_cold_pool_create(socket_id as c_int, num_layers as c_int, num_experts as c_int) };
            if h.is_null() { None } else { Some(Self { handle: h }) }
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (socket_id, num_layers, num_experts); None }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_layer(
        &self, layer: usize,
        gate_raw: &[u8], up_raw: &[u8], down_raw: &[u8],
        gate_dt: TensorDType, up_dt: TensorDType, down_dt: TensorDType,
        gate_eb: usize, up_eb: usize, down_eb: usize,
        cold_eids: &[i32], h: usize, ffn: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_socket_cold_pool_add_layer(
                    self.handle, layer as c_int,
                    gate_raw.as_ptr(), up_raw.as_ptr(), down_raw.as_ptr(),
                    gate_dt as c_int, up_dt as c_int, down_dt as c_int,
                    gate_eb, up_eb, down_eb,
                    cold_eids.as_ptr(), cold_eids.len() as c_int,
                    h as c_int, ffn as c_int,
                )
            }, "qd_socket_cold_pool_add_layer")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (layer, gate_raw, up_raw, down_raw, gate_dt, up_dt, down_dt, gate_eb, up_eb, down_eb, cold_eids, h, ffn); Ok(()) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_cold_layer(
        &self, layer: usize,
        x_host: &[f32], out_host: &mut [f32],
        gate_raw: &[u8], up_raw: &[u8], down_raw: &[u8],
        gate_dt: TensorDType, up_dt: TensorDType, down_dt: TensorDType,
        gate_eb: usize, up_eb: usize, down_eb: usize,
        job_eids: &[i32], job_offs: &[i32], job_cnts: &[i32],
        packed_idx: &[i32], packed_w: &[f32],
        m: usize, h: usize, ffn: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda_linked")]
        {
            ck(unsafe {
                qd_cpu_moe_cold_socket_f32(
                    self.handle, layer as c_int,
                    x_host.as_ptr(), out_host.as_mut_ptr(),
                    gate_raw.as_ptr(), up_raw.as_ptr(), down_raw.as_ptr(),
                    gate_dt as c_int, up_dt as c_int, down_dt as c_int,
                    gate_eb, up_eb, down_eb,
                    job_eids.as_ptr(), job_offs.as_ptr(), job_cnts.as_ptr(),
                    packed_idx.as_ptr(), packed_w.as_ptr(),
                    job_eids.len() as c_int, m as c_int, h as c_int, ffn as c_int,
                )
            }, "qd_cpu_moe_cold_socket_f32")
        }
        #[cfg(not(feature = "cuda_linked"))]
        { let _ = (layer, x_host, out_host, gate_raw, up_raw, down_raw, gate_dt, up_dt, down_dt, gate_eb, up_eb, down_eb, job_eids, job_offs, job_cnts, packed_idx, packed_w, m, h, ffn); Err(QdError::Cuda(-1, "No CUDA".into())) }
    }
}

impl Drop for SocketColdPool {
    fn drop(&mut self) {
        #[cfg(feature = "cuda_linked")]
        if !self.handle.is_null() {
            unsafe { qd_socket_cold_pool_destroy(self.handle); }
        }
    }
}

/// RAII Page-Locked (Pinned) Host Buffer for True 24 GB/s Dual-Socket PCIe DMA!
/// Falls back to a standard `Vec<u8>` if built without CUDA or if pinned allocation fails.
pub struct PinnedHostBuf {
    ptr: *mut u8,
    len: usize,
    is_pinned: bool,
    fallback: Vec<u8>,
}

unsafe impl Send for PinnedHostBuf {}
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    pub fn alloc_zeroed(len: usize) -> Self {
        if len == 0 {
            return Self { ptr: std::ptr::null_mut(), len: 0, is_pinned: false, fallback: Vec::new() };
        }
        #[cfg(feature = "cuda_linked")]
        {
            let mut p: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { qd_malloc_pinned_host(len, &mut p) };
            if rc == 0 && !p.is_null() {
                return Self { ptr: p as *mut u8, len, is_pinned: true, fallback: Vec::new() };
            }
        }
        let mut fallback = vec![0u8; len];
        let ptr = fallback.as_mut_ptr();
        Self { ptr, len, is_pinned: false, fallback }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else if self.is_pinned {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        } else {
            &self.fallback
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else if self.is_pinned {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        } else {
            &mut self.fallback
        }
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        #[cfg(feature = "cuda_linked")]
        if self.is_pinned && !self.ptr.is_null() {
            unsafe { qd_free_pinned_host(self.ptr as *mut c_void); }
            self.ptr = std::ptr::null_mut();
        }
    }
}
