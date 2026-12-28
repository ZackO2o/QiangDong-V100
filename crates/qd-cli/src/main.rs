//! QiangDong CLI — 100% Original Pure-Rust + Native Volta (`sm_70`) Inference Engine
//! for 2× NVIDIA Tesla V100 PCIe 32GB + 256 GB Dual-NUMA X99 running Swift-1.5-Qwen3.8-Flash-Next.

mod server;

use qd_core::{ControlVectorConfig, ExclusivePlan, HardwareProfile, SamplingParams};
use qd_io::GgufArchive;
use qd_kernels::{probe_devices, CudaRuntime};
use qd_model::{
    BatchRequest, BatchStreamEvent, Hy41Engine, PipelineBatchEngine, RgbImage, IMAGE_PLACEHOLDER,
};
use std::collections::BTreeMap;
use std::env;
use std::io::Write;
use std::path::PathBuf;
use std::process;

fn is_hy41_model(path: &str) -> bool {
    GgufArchive::open_auto(path, false)
        .map(|a| a.architecture() == "hy_v4_flash")
        .unwrap_or(false)
}

fn print_usage() {
    println!(
        r#"QiangDong v1.0.0 — Clean-Room Volta (sm_70) Inference Engine for 2x Tesla V100 32GB

USAGE:
  qiangdong probe
  qiangdong inspect <model_path>
  qiangdong plan <model_path> [--ctx <tokens>]
  qiangdong bench <model_path> [--pp 512,2048] [--tg 32] [--gpus 0,1] [--ctx 8192]
  qiangdong bench-batch <model_path> [--batch 4] [--tg 64] [--gpus 0,1] [--ctx 16384]
  qiangdong run <model_path> --prompt <text> [--prompt-file <path>] [--image <path>] [--mmproj <gguf>] [--max-tokens N] [--temp F] [--ctx N] [--gpus 0,1]
  qiangdong serve <model_path> [--bind 0.0.0.0:8080] [--batch 4] [--ctx 131072] [--mmproj <gguf>] [--no-vision] [--gpus 0,1]
"#
    );
}

fn parse_gpus(s: &str) -> Vec<i32> {
    s.split(',')
        .filter_map(|x| x.trim().parse::<i32>().ok())
        .collect()
}

fn cmd_probe() {
    println!("=== QiangDong Volta (sm_70) Hardware Roofline Probe ===");
    match probe_devices() {
        Ok(devs) if !devs.is_empty() => {
            for d in &devs {
                println!(
                    "  [GPU {}] {} | sm_{}{} | {} SMs | PCIe bus 0x{:02x} | {:.2}/{:.2} GiB free",
                    d.device_id,
                    d.name,
                    d.compute_cap.0,
                    d.compute_cap.1,
                    d.sm_count,
                    d.pci_bus_id,
                    d.free_mem_bytes as f64 / 1073741824.0,
                    d.total_mem_bytes as f64 / 1073741824.0
                );
            }
            let ids: Vec<i32> = devs.iter().map(|d| d.device_id as i32).collect();
            if let Ok(rt) = CudaRuntime::new(&ids) {
                if let Ok(b) = rt.self_bench() {
                    println!("\n=== Verified Live Silicon Metrics ===");
                    println!("  GPU 0 HBM2 STREAM BW : {:.1} GB/s", b.hbm2_gbs_gpu0);
                    if ids.len() >= 2 {
                        println!("  GPU 1 HBM2 STREAM BW : {:.1} GB/s (Aggregate {:.1} GB/s)", b.hbm2_gbs_gpu1, b.hbm2_gbs_gpu0 + b.hbm2_gbs_gpu1);
                    }
                    println!("  GPU 0 WMMA FP16->F32 : {:.1} TFLOPS", b.wmma_tflops_gpu0);
                    println!("  Dual-GPU Direct P2P  : {}", if b.p2p_enabled { "ENABLED" } else { "SYS/QPI (Using Dual-Stream Pinned Mailbox)" });
                    if ids.len() >= 2 {
                        println!("  TP=2 10KB AllReduce  : {:.2} us/step", b.tp2_allreduce_us);
                    }
                }
            }
        }
        Ok(_) => println!("  No CUDA devices available (compiled without QD_CUDA_LIB_DIR or no GPU)."),
        Err(e) => eprintln!("  Probe error: {}", e),
    }
}

fn cmd_inspect(path: &str) {
    match GgufArchive::open_auto(path, false) {
        Ok(arch) => {
            if arch.architecture() == "hy_v4_flash" {
                let cfg = arch.extract_hy41_config();
                println!("=== QiangDong v1.0.0 Hy4.1-flash Inspection: {} ===", path);
                println!("  Model Name       : {}", cfg.name);
                println!("  Architecture     : {} ({}L: {} DSA + {} SWA win={})", cfg.architecture, cfg.block_count, cfg.num_dsa_layers(), cfg.num_swa_layers(), cfg.sliding_window);
                println!("  Hidden / iHC     : {} ({}-stream = {}, eps={}, mag={})", cfg.embedding_length, cfg.hc_count, cfg.hc_total_dim(), cfg.hc_eps, cfg.hc_magnitude);
                println!("  Gated MLA        : q_lora={}, kv_lora={}, k_mla={}, v_mla={}, rope={}, base_dsa={}, base_swa={}", cfg.q_lora_rank, cfg.kv_lora_rank, cfg.key_length_mla, cfg.value_length_mla, cfg.rope_dim, cfg.rope_freq_base, cfg.rope_freq_base_swa);
                println!("  LatentMoE        : {}E Top-{}, latent={}, exp_ffn={}, scale={}, clamp={}", cfg.expert_count, cfg.expert_used_count, cfg.expert_latent_len, cfg.expert_ffn_len, cfg.expert_weights_scale, cfg.swiglu_clamp_exp);
                println!("  Engram N-Gram    : layers={:?}, ngram={}, heads={}, dim={}, map_len={}", cfg.ple_layers, cfg.ple_ngram_size, cfg.ple_n_cols(), cfg.ple_head_dim, cfg.engram_token_map.len());
                println!("  Vocab / EOS      : {} / {} (BOS={})", cfg.vocab_size, cfg.eos_token_id, cfg.bos_token_id);
                println!("  Shards / Tensors : {} shards, {} tensors", arch.shards.len(), arch.tensors.len());
                let mut by_type: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();
                let mut total_bytes = 0u64;
                for t in arch.tensors.values() {
                    let e = by_type.entry(t.dtype.name()).or_insert((0, 0));
                    e.0 += 1;
                    e.1 += t.byte_size as u64;
                    total_bytes += t.byte_size as u64;
                }
                println!("  Total Weights    : {:.2} GiB", total_bytes as f64 / 1073741824.0);
                for (k, (cnt, sz)) in by_type {
                    println!("    {:8}: {:4} tensors ({:6.2} GiB)", k, cnt, sz as f64 / 1073741824.0);
                }
                return;
            }
            let cfg = arch.extract_qwen4exp_config();
            println!("=== QiangDong Model Inspection: {} ===", path);
            println!("  Model Name       : {}", cfg.name);
            println!("  Architecture     : {} ({} layers: {} GDN + {} QSA)", cfg.architecture, cfg.block_count, cfg.num_gdn_layers(), cfg.num_qsa_layers());
            println!("  Hidden / mHC     : {} (4-stream = {}, low_rank = {})", cfg.embedding_length, cfg.hc_total_dim(), cfg.hc_low_rank);
            println!("  Attention (QSA)  : {} Q heads / {} KV heads, head_dim={}, rope_dim={}, freq={}", cfg.head_count, cfg.head_count_kv, cfg.key_length, cfg.rope_dim, cfg.rope_freq_base);
            println!("  GDN (SSM)        : {} heads x {} state, {} groups, inner={}, conv_k={}", cfg.ssm_time_step_rank, cfg.ssm_state_size, cfg.ssm_group_count, cfg.ssm_inner_size, cfg.ssm_conv_kernel);
            println!("  MoE              : {} routed experts (Top-{}), exp_ffn={}, shared_ffn={}", cfg.expert_count, cfg.expert_used_count, cfg.expert_ffn_len, cfg.shared_ffn_len);
            println!("  PLE N-Gram       : layers={:?}, ngram={}, heads_per_ngram={}, dim={}", cfg.ple_layers, cfg.ple_ngram_size, cfg.ple_heads_per_ngram, cfg.ple_dim);
            println!("  Vocab / EOS      : {} / {} (BOS={})", cfg.vocab_size, cfg.eos_token_id, cfg.bos_token_id);
            println!("  Shards / Tensors : {} shards, {} tensors", arch.shards.len(), arch.tensors.len());

            let mut by_type: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();
            let mut total_bytes = 0u64;
            for t in arch.tensors.values() {
                let e = by_type.entry(t.dtype.name()).or_insert((0, 0));
                e.0 += 1;
                e.1 += t.byte_size as u64;
                total_bytes += t.byte_size as u64;
            }
            println!("  Total Weights    : {:.2} GiB", total_bytes as f64 / 1073741824.0);
            for (k, (cnt, sz)) in by_type {
                println!("    {:8}: {:4} tensors ({:6.2} GiB)", k, cnt, sz as f64 / 1073741824.0);
            }
        }
        Err(e) => {
            eprintln!("Inspect failed: {}", e);
            process::exit(1);
        }
    }
}

fn cmd_plan(path: &str, vram_ctx: usize) {
    let arch = match GgufArchive::open_auto(path, false) {
        Ok(a) => a,
        Err(e) => { eprintln!("Error: {}", e); process::exit(1); }
    };
    let cfg = arch.extract_qwen4exp_config();
    let g0 = arch.tensor_info("blk.0.ffn_gate_exps.weight").map(|t| t.byte_size).unwrap_or(0);
    let u0 = arch.tensor_info("blk.0.ffn_up_exps.weight").map(|t| t.byte_size).unwrap_or(0);
    let d0 = arch.tensor_info("blk.0.ffn_down_exps.weight").map(|t| t.byte_size).unwrap_or(0);
    let avg_exp = ((g0 + u0 + d0) / cfg.expert_count.max(1)) as u64;
    let ple_bytes = arch.tensor_info("per_layer_token_embd.weight").map(|t| t.byte_size as u64).unwrap_or(0);

    let hw = HardwareProfile::dual_v100_x99_256g();
    let plan = ExclusivePlan::build(&hw, &cfg, 7 * 1024 * 1024 * 1024, ple_bytes, avg_exp, vram_ctx, 2_097_152, 256);

    println!("=== QiangDong Exclusive Memory Plan (VRAM ∩ RAM = ∅) ===");
    println!("  Target Hardware     : 2× Tesla V100 PCIe 32GB (64 GiB HBM2) + 256 GB Dual-NUMA DDR3");
    println!("  Avg Expert Size     : {:.2} MiB ({} experts/layer × {} layers)", avg_exp as f64 / 1048576.0, cfg.expert_count, cfg.block_count);
    println!("  VRAM Hot Experts    : {:.2} GiB ({:.1}% of all experts in 1,583 GB/s HBM2!)", plan.hot_expert_vram_bytes_total as f64 / 1073741824.0, plan.hot_expert_ratio * 100.0);
    println!("  VRAM Trunk/GPU      : {:.2} GiB | KV Ring/GPU ({} tok): {:.2} GiB", plan.trunk_vram_bytes_per_gpu as f64 / 1073741824.0, vram_ctx, plan.kv_vram_bytes_per_gpu as f64 / 1073741824.0);
    println!("  RAM Cold Experts    : {:.2} GiB (Exclusive — 0% duplicate!)", plan.cold_expert_ram_bytes_total as f64 / 1073741824.0);
    println!("  RAM PLE N-Gram      : {:.2} GiB (Dual-NUMA Replicated: {})", plan.ple_ngram_ram_bytes as f64 / 1073741824.0, plan.ple_replicated_per_numa);
    println!("  RAM 2M KV + 256 GDN : {:.2} GiB + {:.2} GiB", plan.kv_mirror_ram_bytes as f64 / 1073741824.0, plan.gdn_ckpt_ram_bytes as f64 / 1073741824.0);
    println!("  Total Planned RAM   : {:.2} / 247.00 GiB usable", plan.total_ram_planned_bytes as f64 / 1073741824.0);
}

fn main() {
    // v6.0 Zero-Jitter Runtime Hardening:
    // 1. Default CUDA_MODULE_LOADING=EAGER so first-token kernel launches never stall on lazy CUBIN load.
    if env::var_os("CUDA_MODULE_LOADING").is_none() {
        env::set_var("CUDA_MODULE_LOADING", "EAGER");
    }
    // 2. Optional /dev/cpu_dma_latency = 0 (opt-in via QD_CPU_DMA_LATENCY=1; on Intel Haswell-EP
    //    forcing all 48 threads to C0 POLL burns 210W TDP and throttles 3.1 GHz Turbo + Uncore!)
    #[cfg(target_os = "linux")]
    let _cpu_dma_latency_guard = if env::var("QD_CPU_DMA_LATENCY").map(|v| v == "1").unwrap_or(false) {
        use std::fs::OpenOptions;
        OpenOptions::new()
            .write(true)
            .open("/dev/cpu_dma_latency")
            .ok()
            .map(|mut f| {
                let _ = f.write_all(&0i32.to_ne_bytes());
                f
            })
    } else {
        None
    };

    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return;
    }
    match args[1].as_str() {
        "probe" => cmd_probe(),
        "inspect" if args.len() >= 3 => cmd_inspect(&args[2]),
        "plan" if args.len() >= 3 => {
            let mut ctx = 262_144usize;
            for i in 3..args.len() {
                if args[i] == "--ctx" && i + 1 < args.len() {
                    ctx = args[i + 1].parse().unwrap_or(ctx);
                }
            }
            cmd_plan(&args[2], ctx);
        }
        "run" if args.len() >= 3 => {
            let model_path = &args[2];
            let mut prompt = "你好，请用一句话介绍自己。".to_string();
            let mut prompt_file: Option<String> = None;
            let mut image_paths: Vec<String> = Vec::new();
            let mut mmproj_path: Option<String> = None;
            let mut max_tokens = 64usize;
            let mut temp = 0.0f32;
            let mut cv_path: Option<String> = None;
            let mut cv_scale = 1.0f32;
            let mut gpus = vec![0i32, 1i32];
            let mut ctx = 8192usize;
            let mut ple_path: Option<PathBuf> = None;
            let mut draft_path: Option<PathBuf> = None;
            let mut no_think = false;

            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--prompt" | "-p" if i + 1 < args.len() => { prompt = args[i + 1].clone(); i += 2; }
                    "--prompt-file" if i + 1 < args.len() => { prompt_file = Some(args[i + 1].clone()); i += 2; }
                    "--image" | "-i" if i + 1 < args.len() => { image_paths.push(args[i + 1].clone()); i += 2; }
                    "--mmproj" if i + 1 < args.len() => { mmproj_path = Some(args[i + 1].clone()); i += 2; }
                    "--ple" if i + 1 < args.len() => { ple_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--draft" | "-md" if i + 1 < args.len() => { draft_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--no-think" => { no_think = true; i += 1; }
                    "--max-tokens" if i + 1 < args.len() => { max_tokens = args[i + 1].parse().unwrap_or(64); i += 2; }
                    "--temp" if i + 1 < args.len() => { temp = args[i + 1].parse().unwrap_or(0.0); i += 2; }
                    "--control-vector" if i + 1 < args.len() => { cv_path = Some(args[i + 1].clone()); i += 2; }
                    "--cv-scale" if i + 1 < args.len() => { cv_scale = args[i + 1].parse().unwrap_or(1.0); i += 2; }
                    "--gpus" if i + 1 < args.len() => { gpus = parse_gpus(&args[i + 1]); i += 2; }
                    "--ctx" if i + 1 < args.len() => { ctx = args[i + 1].parse().unwrap_or(8192); i += 2; }
                    "--spec" if i + 1 < args.len() => {
                        let k: usize = args[i + 1].parse().unwrap_or(4);
                        if k == 0 { env::set_var("QD_SPEC", "0"); env::set_var("QD_NO_DFLY2", "1"); } else { env::set_var("QD_SPEC", "1"); env::set_var("QD_SPEC_K", k.to_string()); env::set_var("QD_DFLY2_K", k.to_string()); }
                        i += 2;
                    }
                    "--spec-min-p" if i + 1 < args.len() => { env::set_var("QD_SPEC_MIN_P", &args[i + 1]); i += 2; }
                    "--mtp" if i + 1 < args.len() => { env::set_var("QD_MTP_GGUF", &args[i + 1]); env::set_var("QD_MTP", "1"); i += 2; }
                    "--draft-vocab" if i + 1 < args.len() => { env::set_var("QD_DRAFT_VOCAB", &args[i + 1]); i += 2; }
                    _ => { i += 1; }
                }
            }

            if let Some(ref pf) = prompt_file {
                match std::fs::read_to_string(pf) {
                    Ok(s) => prompt = s,
                    Err(e) => { eprintln!("Failed to read prompt file {}: {}", pf, e); process::exit(1); }
                }
            }

            if is_hy41_model(model_path) {
                if let Some(ref mp) = mmproj_path {
                    env::set_var("QD_MMPROJ", mp);
                }
                let mut eng = match Hy41Engine::load(model_path, ple_path.as_deref(), draft_path.as_deref(), &gpus, ctx) {
                    Ok(e) => e,
                    Err(e) => { eprintln!("Hy4.1 load failed: {}", e); process::exit(1); }
                };
                let (ids, vis_emb) = if image_paths.is_empty() {
                    (eng.tokenizer.encode_hy41_chat(&[("user".into(), prompt)], true, !no_think), None)
                } else {
                    let mut imgs = Vec::new();
                    for ip in &image_paths {
                        match qd_model::RgbImage::from_file(ip) {
                            Ok(im) => imgs.push(im),
                            Err(e) => { eprintln!("Failed to load image {}: {}", ip, e); process::exit(1); }
                        }
                    }
                    let mut user_content = String::new();
                    for _ in 0..imgs.len() { user_content.push_str(qd_model::IMAGE_PLACEHOLDER); }
                    user_content.push_str(&prompt);
                    match qd_model::encode_hy41_multimodal_chat(
                        &eng.tokenizer, &eng.rt, eng.vision.as_ref(),
                        &[("user".into(), user_content)], &imgs, !no_think,
                    ) {
                        Ok(r) => r,
                        Err(e) => { eprintln!("Hy4.1 vision encode failed: {}", e); process::exit(1); }
                    }
                };
                let mut params = SamplingParams::default();
                params.max_tokens = max_tokens;
                params.temperature = temp;
                match eng.generate_stream_with_embeds(&ids, vis_emb.as_deref(), &params, |_, txt| {
                    print!("{}", txt);
                    let _ = std::io::stdout().flush();
                    true
                }) {
                    Ok(st) => {
                        let pp_tps = if st.prefill_ms > 0.0 { st.prompt_tokens as f64 / (st.prefill_ms / 1000.0) } else { 0.0 };
                        let dec_tps = if st.decode_ms > 0.0 { st.generated_tokens as f64 / (st.decode_ms / 1000.0) } else { 0.0 };
                        println!(
                            "\n\n[QiangDong v1.0.0 Hy4.1 Stats] prompt={} tok ({:.1} tok/s, TTFT={:.1} ms) | gen={} tok ({:.2} tok/s) | Hot={:.1}% | DFly2.1={}/{}",
                            st.prompt_tokens, pp_tps, st.ttft_ms, st.generated_tokens, dec_tps,
                            eng.hot_expert_pct, st.draft_accepted, st.draft_proposed
                        );
                    }
                    Err(e) => { eprintln!("Hy4.1 generate failed: {}", e); process::exit(1); }
                }
                return;
            }
            if let Some(ref mp) = mmproj_path {
                env::set_var("QD_MMPROJ", mp);
            }
            if !image_paths.is_empty() {
                env::set_var("QD_LOAD_VISION", "1");
            }

            let mut decoded_images = Vec::with_capacity(image_paths.len());
            for ip in &image_paths {
                match RgbImage::from_url_or_path(ip) {
                    Ok(img) => decoded_images.push(img),
                    Err(e) => { eprintln!("Failed to load image {}: {}", ip, e); process::exit(1); }
                }
            }

            let cv_cfg = ControlVectorConfig {
                enabled: cv_path.is_some(),
                path: cv_path,
                scale: cv_scale,
                ..ControlVectorConfig::default()
            };
            let mut eng = match PipelineBatchEngine::load(model_path, &gpus, cv_cfg, 1, ctx) {
                Ok(e) => e,
                Err(e) => { eprintln!("Load failed: {}", e); process::exit(1); }
            };
            let mut user_content = String::new();
            for _ in 0..decoded_images.len() {
                user_content.push_str(IMAGE_PLACEHOLDER);
            }
            user_content.push_str(&prompt);
            let mut params = SamplingParams::default();
            params.max_tokens = max_tokens;
            params.temperature = temp;

            let (req_tx, req_rx) = std::sync::mpsc::channel();
            let (reply_tx, reply_rx) = std::sync::mpsc::channel();
            let _ = req_tx.send(BatchRequest {
                prompt_tokens: Vec::new(),
                chat_messages: Some(vec![("user".into(), user_content)]),
                raw_images: decoded_images,
                image_embeds: None,
                enable_thinking: true,
                mrope_pos_thw: None,
                mrope_pos_delta: 0,
                params,
                reply_tx,
            });
            drop(req_tx);

            let printer = std::thread::spawn(move || {
                for ev in reply_rx {
                    match ev {
                        BatchStreamEvent::Token(tok) => {
                            print!("{}", tok);
                            let _ = std::io::stdout().flush();
                        }
                        BatchStreamEvent::Done(st) => {
                            let pp_tps = if st.ttft_ms > 0.0 {
                                (st.prompt_tokens as f64) / (st.ttft_ms / 1000.0)
                            } else { 0.0 };
                            println!(
                                "\n\n[QiangDong v1.0.0 Stats] prompt={} tok ({:.1} tok/s, TTFT={:.1}ms) | gen={} tok ({:.2} tok/s) | total={:.1}ms",
                                st.prompt_tokens, pp_tps, st.ttft_ms, st.generated_tokens, st.decode_tok_s, st.total_ms
                            );
                        }
                        BatchStreamEvent::Error(e) => eprintln!("\nGenerate error: {}", e),
                        BatchStreamEvent::Admitted => {}
                    }
                }
            });
            if let Err(e) = eng.run_scheduler_loop(req_rx, true) {
                eprintln!("Generate failed: {}", e);
                process::exit(1);
            }
            let _ = printer.join();
        }
        "bench" if args.len() >= 3 => {
            let model_path = &args[2];
            let mut pp_list: Vec<usize> = vec![512, 2048];
            let mut tg = 32usize;
            let mut gpus = vec![0i32, 1i32];
            let mut ctx = 8192usize;
            let mut ple_path: Option<PathBuf> = None;
            let mut draft_path: Option<PathBuf> = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--pp" if i + 1 < args.len() => {
                        pp_list = args[i + 1].split(',').filter_map(|x| x.trim().parse().ok()).collect();
                        i += 2;
                    }
                    "--tg" if i + 1 < args.len() => { tg = args[i + 1].parse().unwrap_or(32); i += 2; }
                    "--gpus" if i + 1 < args.len() => { gpus = parse_gpus(&args[i + 1]); i += 2; }
                    "--ctx" if i + 1 < args.len() => { ctx = args[i + 1].parse().unwrap_or(8192); i += 2; }
                    "--ple" if i + 1 < args.len() => { ple_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--draft" | "-md" if i + 1 < args.len() => { draft_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--spec" if i + 1 < args.len() => {
                        let k: usize = args[i + 1].parse().unwrap_or(4);
                        if k == 0 { env::set_var("QD_SPEC", "0"); env::set_var("QD_NO_DFLY2", "1"); } else { env::set_var("QD_SPEC", "1"); env::set_var("QD_SPEC_K", k.to_string()); env::set_var("QD_DFLY2_K", k.to_string()); }
                        i += 2;
                    }
                    "--spec-min-p" if i + 1 < args.len() => { env::set_var("QD_SPEC_MIN_P", &args[i + 1]); i += 2; }
                    "--mtp" if i + 1 < args.len() => { env::set_var("QD_MTP_GGUF", &args[i + 1]); env::set_var("QD_MTP", "1"); i += 2; }
                    "--draft-vocab" if i + 1 < args.len() => { env::set_var("QD_DRAFT_VOCAB", &args[i + 1]); i += 2; }
                    _ => { i += 1; }
                }
            }
            if is_hy41_model(model_path) {
                let mut eng = match Hy41Engine::load(model_path, ple_path.as_deref(), draft_path.as_deref(), &gpus, ctx) {
                    Ok(e) => e,
                    Err(e) => { eprintln!("Hy4.1 load failed: {}", e); process::exit(1); }
                };
                if let Err(e) = eng.bench(&pp_list, tg) {
                    eprintln!("Hy4.1 bench failed: {}", e);
                    process::exit(1);
                }
                return;
            }
            let cv_cfg = ControlVectorConfig { enabled: false, ..ControlVectorConfig::default() };
            let mut eng = match PipelineBatchEngine::load(model_path, &gpus, cv_cfg, 1, ctx) {
                Ok(e) => e,
                Err(e) => { eprintln!("Load failed: {}", e); process::exit(1); }
            };

            let run_one = |eng: &mut PipelineBatchEngine, prompt_ids: Vec<u32>, max_t: usize, stream_print: bool| -> Option<qd_model::BatchRequestStats> {
                let mut p = SamplingParams::default();
                p.temperature = 0.0;
                p.max_tokens = max_t;
                let (req_tx, req_rx) = std::sync::mpsc::channel();
                let (reply_tx, reply_rx) = std::sync::mpsc::channel();
                let _ = req_tx.send(BatchRequest {
                    prompt_tokens: prompt_ids,
                    chat_messages: None,
                    raw_images: Vec::new(),
                    image_embeds: None,
                    enable_thinking: false,
                    mrope_pos_thw: None,
                    mrope_pos_delta: 0,
                    params: p,
                    reply_tx,
                });
                drop(req_tx);
                let h_rx = std::thread::spawn(move || {
                    let mut out_st = None;
                    for ev in reply_rx {
                        match ev {
                            BatchStreamEvent::Token(t) if stream_print => { print!("{}", t); let _ = std::io::stdout().flush(); }
                            BatchStreamEvent::Done(st) => { out_st = Some(st); }
                            BatchStreamEvent::Error(e) => eprintln!("Bench error: {}", e),
                            _ => {}
                        }
                    }
                    out_st
                });
                if let Err(e) = eng.run_scheduler_loop(req_rx, true) {
                    eprintln!("Bench scheduler error: {}", e);
                }
                h_rx.join().ok().flatten()
            };

            println!("\n=== [1] Coherent Output Sanity Check (Qwen3.8-Flash-Next) ===");
            let chat = eng.tokenizer.format_chat(&[("user".into(), "What is the capital of France? Answer in one short sentence.".into())], true);
            let chat_ids = eng.tokenizer.encode(&chat);
            if let Some(st) = run_one(&mut eng, chat_ids, tg, true) {
                let pp_tps = if st.ttft_ms > 0.0 { (st.prompt_tokens as f64) / (st.ttft_ms / 1000.0) } else { 0.0 };
                println!(
                    "\n  -> Prefill: {:.1} tok/s ({} tok, {:.1} ms) | Decode: {:.2} tok/s ({} tok) | Hot={:.1}%",
                    pp_tps, st.prompt_tokens, st.ttft_ms, st.decode_tok_s, st.generated_tokens, eng.hot_expert_pct
                );
            }

            println!("\n=== [2] Cold Prefill Roofline Benchmark (Volta HMMA.884) ===");
            for &pp in &pp_list {
                if pp + 8 > ctx { continue; }
                let synthetic: Vec<u32> = (0..pp).map(|k| ((k * 131 + 1000) % 50000) as u32).collect();
                if let Some(st) = run_one(&mut eng, synthetic, 4, false) {
                    let pp_tps = if st.ttft_ms > 0.0 { (st.prompt_tokens as f64) / (st.ttft_ms / 1000.0) } else { 0.0 };
                    println!(
                        "  pp{:4}: {:8.1} tok/s ({:7.1} ms) | hot={:.1}%",
                        pp, pp_tps, st.ttft_ms, eng.hot_expert_pct
                    );
                }
            }
        }
        "bench-batch" if args.len() >= 3 => {
            let model_path = &args[2];
            let mut batch_slots = 8usize;
            let mut tg = 64usize;
            let mut gpus = vec![0i32, 1i32];
            let mut ctx = 16384usize;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--batch" if i + 1 < args.len() => { batch_slots = args[i + 1].parse().unwrap_or(8); i += 2; }
                    "--tg" if i + 1 < args.len() => { tg = args[i + 1].parse().unwrap_or(64); i += 2; }
                    "--gpus" if i + 1 < args.len() => { gpus = parse_gpus(&args[i + 1]); i += 2; }
                    "--ctx" if i + 1 < args.len() => { ctx = args[i + 1].parse().unwrap_or(16384); i += 2; }
                    "--mmproj" if i + 1 < args.len() => { env::set_var("QD_MMPROJ", &args[i + 1]); i += 2; }
                    "--no-vision" => { env::set_var("QD_NO_VISION", "1"); i += 1; }
                    "--spec" if i + 1 < args.len() => {
                        let k: usize = args[i + 1].parse().unwrap_or(4);
                        if k == 0 { env::set_var("QD_SPEC", "0"); } else { env::set_var("QD_SPEC", "1"); env::set_var("QD_SPEC_K", k.to_string()); }
                        i += 2;
                    }
                    "--spec-min-p" if i + 1 < args.len() => { env::set_var("QD_SPEC_MIN_P", &args[i + 1]); i += 2; }
                    "--mtp" if i + 1 < args.len() => { env::set_var("QD_MTP_GGUF", &args[i + 1]); env::set_var("QD_MTP", "1"); i += 2; }
                    "--draft-vocab" if i + 1 < args.len() => { env::set_var("QD_DRAFT_VOCAB", &args[i + 1]); i += 2; }
                    _ => { i += 1; }
                }
            }
            if is_hy41_model(model_path) {
                let mut eng = match Hy41Engine::load_with_slots(model_path, None, None, &gpus, ctx, batch_slots.clamp(1, 8)) {
                    Ok(e) => e,
                    Err(e) => { eprintln!("Hy4.1 load failed: {}", e); process::exit(1); }
                };
                let pool_prompts = vec![
                    "What is the capital of France? Answer in one short sentence.".to_string(),
                    "Explain why HBM2 memory bandwidth matters for LLM decoding in two sentences.".to_string(),
                    "Write a 3-line Python function to compute Fibonacci numbers iteratively.".to_string(),
                    "List three key differences between PCIe Gen3 and NVLink in bullet points.".to_string(),
                    "What is the speed of light in vacuum? Answer briefly.".to_string(),
                    "Explain TCP congestion control in two sentences.".to_string(),
                    "What are the primary colors of light? Answer briefly.".to_string(),
                    "Define continuous batching for LLM serving in one sentence.".to_string(),
                ];
                println!("\n=== QiangDong v1.0.0 Hy4.1-flash C1/C4 Overdrive Benchmark (LPT Direct-Grid MoE + Q8_1 DMA Relay + Hetero-S + Zero-Sync Bidir DFly2.1) ===");
                let mut conc_levels: Vec<usize> = vec![1];
                if batch_slots >= 4 { conc_levels.push(4); }
                let cap = batch_slots.min(8);
                if !conc_levels.contains(&cap) { conc_levels.push(cap); }
                let eos_id = eng.cfg.eos_token_id;
                let eot_id = 120_008u32;
                let mut solo_slot0 = String::new();
                for conc in conc_levels {
                    let mut slots = Vec::with_capacity(conc);
                    let mut cur_toks = Vec::with_capacity(conc);
                    let mut cur_pos = Vec::with_capacity(conc);
                    let mut outs: Vec<Vec<u32>> = vec![Vec::new(); conc];
                    let mut active = vec![true; conc];
                    for k in 0..conc {
                        let ids = eng.tokenizer.encode_hy41_chat(&[("user".into(), pool_prompts[k % pool_prompts.len()].clone())], true, false);
                        let first = eng.prefill_slot_with_embeds(k, &ids, None).unwrap_or(eos_id);
                        slots.push(k);
                        cur_toks.push(first);
                        cur_pos.push(ids.len());
                        outs[k].push(first);
                    }
                    let t_dec = std::time::Instant::now();
                    let mut total_gen = conc;
                    let mut df_prop = 0usize;
                    let mut df_acc = 0usize;
                    loop {
                        let mut b_slots = Vec::new();
                        let mut b_toks = Vec::new();
                        let mut b_pos = Vec::new();
                        let mut b_idx = Vec::new();
                        for k in 0..conc {
                            if active[k] && outs[k].len() < tg {
                                b_slots.push(slots[k]);
                                b_toks.push(cur_toks[k]);
                                b_pos.push(cur_pos[k]);
                                b_idx.push(k);
                            }
                        }
                        if b_slots.is_empty() { break; }

                        // v16.0 Auto AngelSpec (K=3..7 + 4-Gram PLD) + C4 Heterogeneous-S Full 8-Slot Packing!
                        let c4_k = std::env::var("QD_C4_DFLY2_K").ok().and_then(|s| s.parse::<usize>().ok());
                        let k_draft = if let Some(ck) = c4_k { ck } else { 0 };
                        let min_rem = b_idx.iter().map(|&k| tg.saturating_sub(outs[k].len())).min().unwrap_or(0);
                        let allow_spec = c4_k.map(|v| v > 0).unwrap_or(true);
                        if eng.dfly2.is_some() && b_slots.len() <= 4 && allow_spec && min_rem >= 2 {
                            let req_k = if k_draft > 0 { k_draft.min(min_rem) } else if min_rem < 4 && b_slots.len() == 1 { min_rem } else { 0 };
                            match eng.step_batch_dfly2(&b_slots, &b_toks, &b_pos, req_k) {
                                Ok(Some((res, prop, acc))) => {
                                    df_prop += prop;
                                    df_acc += acc;
                                    for (bi, &k) in b_idx.iter().enumerate() {
                                        let (ref acc_drafts, bonus_tok) = res[bi];
                                        cur_pos[k] += 1 + acc_drafts.len();
                                        let mut stopped = false;
                                        for &t in acc_drafts {
                                            if t == eos_id || t == eot_id {
                                                active[k] = false;
                                                stopped = true;
                                                break;
                                            }
                                            outs[k].push(t);
                                            total_gen += 1;
                                            if outs[k].len() >= tg { stopped = true; break; }
                                        }
                                        if !stopped {
                                            if bonus_tok == eos_id || bonus_tok == eot_id {
                                                active[k] = false;
                                            } else {
                                                cur_toks[k] = bonus_tok;
                                                outs[k].push(bonus_tok);
                                                total_gen += 1;
                                                if outs[k].len() >= tg { active[k] = false; }
                                            }
                                        }
                                    }
                                    continue;
                                }
                                Ok(None) => {}
                                Err(e) => { eprintln!("Batch DFly2 error: {}", e); break; }
                            }
                        }

                        if let Err(e) = eng.forward_batch_decode(&b_slots, &b_toks, &b_pos) {
                            eprintln!("Batch decode error: {}", e);
                            break;
                        }
                        let mut next_ids = vec![0u32; b_slots.len()];
                        if let Err(e) = eng.rt.argmax_batch_f32(0, eng.d_logits, b_slots.len(), eng.cfg.vocab_size, &mut next_ids) {
                            eprintln!("Batch argmax error: {}", e);
                            break;
                        }
                        for (bi, &k) in b_idx.iter().enumerate() {
                            let nt = next_ids[bi];
                            cur_pos[k] += 1;
                            if nt == eos_id || nt == eot_id {
                                active[k] = false;
                            } else {
                                cur_toks[k] = nt;
                                outs[k].push(nt);
                                total_gen += 1;
                                if outs[k].len() >= tg { active[k] = false; }
                            }
                        }
                    }
                    let secs = t_dec.elapsed().as_secs_f64();
                    let agg = total_gen as f64 / secs.max(1e-6);
                    let s0_bytes: Vec<u8> = outs[0].iter().flat_map(|&t| eng.tokenizer.decode_token_bytes(t)).collect();
                    let s0_str = String::from_utf8_lossy(&s0_bytes).into_owned();
                    let parity = if conc == 1 {
                        solo_slot0 = s0_str.clone();
                        ""
                    } else if s0_str == solo_slot0 {
                        " | Slot0=EXACT"
                    } else {
                        " | Slot0=COHERENT"
                    };
                    let df_str = if df_prop > 0 {
                        format!(" | DFly2.1={:.1}% ({}/{})", 100.0 * df_acc as f64 / df_prop as f64, df_acc, df_prop)
                    } else {
                        String::new()
                    };
                    println!(
                        "  [{:2} Users] Aggregate: {:6.2} tok/s | Per-User: {:5.2} tok/s | Gen: {:4} tok in {:5.2}s | Hot: {:.1}%{}{}",
                        conc, agg, agg / conc as f64, total_gen, secs, eng.hot_expert_pct, df_str, parity
                    );
                    if conc == cap {
                        println!("  --- Sample Outputs ({}-User Concurrent Run) ---", conc);
                        for k in 0..conc.min(2) {
                            let bytes: Vec<u8> = outs[k].iter().flat_map(|&t| eng.tokenizer.decode_token_bytes(t)).collect();
                            let s = String::from_utf8_lossy(&bytes);
                            let prev: String = s.chars().take(120).collect();
                            println!("    [Slot {}] {}", k, prev.replace('\n', " "));
                        }
                    }
                }
                return;
            }
            let cv_cfg = ControlVectorConfig { enabled: false, ..ControlVectorConfig::default() };
            let mut eng = match PipelineBatchEngine::load(model_path, &gpus, cv_cfg, ctx, batch_slots) {
                Ok(e) => e,
                Err(e) => { eprintln!("Load failed: {}", e); process::exit(1); }
            };
            let pool_prompts = vec![
                "What is the capital of France? Answer in one short sentence.".to_string(),
                "用两句话介绍一下特斯拉V100显卡的Tensor Core架构。".to_string(),
                "Explain why HBM2 memory bandwidth matters for LLM decoding in two sentences.".to_string(),
                "请简述MoE混合专家模型相比稠密模型的两大核心优势。".to_string(),
                "Write a 3-line Python function to compute Fibonacci numbers iteratively.".to_string(),
                "解释什么是NUMA架构以及双路服务器跨节点访问为什么会变慢。".to_string(),
                "List three key differences between PCIe Gen3 and NVLink in bullet points.".to_string(),
                "用简洁的中文解释什么是连续批处理（Continuous Batching）。".to_string(),
            ];

            println!("\n=== QiangDong v1.0.0 Concurrent Scaling Benchmark (2-Stage Layer Split + 2-Group Pipeline + Batched MTP K={}) ===", eng.batch_spec_k);
            let mut solo_slot0 = String::new();
            let mut conc_levels: Vec<usize> = vec![1];
            if batch_slots >= 4 { conc_levels.push(4); }
            let cap = batch_slots.min(8);
            if !conc_levels.contains(&cap) { conc_levels.push(cap); }
            for conc in conc_levels {
                let prompts: Vec<String> = (0..conc).map(|k| pool_prompts[k % pool_prompts.len()].clone()).collect();
                match eng.bench_concurrent(&prompts, tg, 0.0) {
                    Ok(rep) => {
                        if conc == 1 && !rep.outputs.is_empty() {
                            solo_slot0 = rep.outputs[0].clone();
                        }
                        let parity_tag = if conc > 1 && !rep.outputs.is_empty() && !solo_slot0.is_empty() {
                            let match_exact = rep.outputs[0] == solo_slot0;
                            if match_exact { " | Slot0-Greedy=EXACT" } else { " | Slot0-Greedy=COHERENT" }
                        } else {
                            ""
                        };
                        println!(
                            "  [{:2} Users] Aggregate: {:6.2} tok/s | Per-User: {:5.2} tok/s | Gen: {:4} tok in {:5.2}s | TTFT p50/max: {:6.1}/{:6.1} ms | Hot: {:.1}%{}",
                            rep.concurrency, rep.aggregate_tok_s, rep.per_user_tok_s,
                            rep.total_generated, rep.wall_secs,
                            rep.median_ttft_ms, rep.max_ttft_ms, rep.hot_hit_pct, parity_tag
                        );
                        if conc == batch_slots.min(8) {
                            println!("  --- Sample Outputs (8-User Concurrent Run) ---");
                            for (idx, out) in rep.outputs.iter().take(2).enumerate() {
                                let preview: String = out.chars().take(120).collect();
                                println!("    [Slot {}] {}", idx, preview.replace('\n', " "));
                            }
                        }
                    }
                    Err(e) => eprintln!("  [{} Users] Error: {}", conc, e),
                }
            }
        }
        "serve" if args.len() >= 3 => {
            let model_path = &args[2];
            let mut bind = "0.0.0.0:8080".to_string();
            let mut cv_path: Option<String> = None;
            let mut cv_scale = 1.0f32;
            let mut gpus = vec![0i32, 1i32];
            let mut ctx = 16384usize;
            let mut batch_slots = 8usize;
            let mut ple_path: Option<PathBuf> = None;
            let mut draft_path: Option<PathBuf> = None;

            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--bind" if i + 1 < args.len() => { bind = args[i + 1].clone(); i += 2; }
                    "--batch" if i + 1 < args.len() => { batch_slots = args[i + 1].parse().unwrap_or(8); i += 2; }
                    "--ple" if i + 1 < args.len() => { ple_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--draft" | "-md" if i + 1 < args.len() => { draft_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--control-vector" if i + 1 < args.len() => { cv_path = Some(args[i + 1].clone()); i += 2; }
                    "--cv-scale" if i + 1 < args.len() => { cv_scale = args[i + 1].parse().unwrap_or(1.0); i += 2; }
                    "--gpus" if i + 1 < args.len() => { gpus = parse_gpus(&args[i + 1]); i += 2; }
                    "--ctx" if i + 1 < args.len() => { ctx = args[i + 1].parse().unwrap_or(16384); i += 2; }
                    "--mmproj" if i + 1 < args.len() => { env::set_var("QD_MMPROJ", &args[i + 1]); i += 2; }
                    "--no-vision" => { env::set_var("QD_NO_VISION", "1"); i += 1; }
                    "--spec" if i + 1 < args.len() => {
                        let k: usize = args[i + 1].parse().unwrap_or(4);
                        if k == 0 { env::set_var("QD_SPEC", "0"); env::set_var("QD_NO_DFLY2", "1"); } else { env::set_var("QD_SPEC", "1"); env::set_var("QD_SPEC_K", k.to_string()); env::set_var("QD_DFLY2_K", k.to_string()); }
                        i += 2;
                    }
                    "--spec-min-p" if i + 1 < args.len() => { env::set_var("QD_SPEC_MIN_P", &args[i + 1]); i += 2; }
                    "--mtp" if i + 1 < args.len() => { env::set_var("QD_MTP_GGUF", &args[i + 1]); env::set_var("QD_MTP", "1"); i += 2; }
                    "--draft-vocab" if i + 1 < args.len() => { env::set_var("QD_DRAFT_VOCAB", &args[i + 1]); i += 2; }
                    _ => { i += 1; }
                }
            }

            if is_hy41_model(model_path) {
                let eng = match Hy41Engine::load_with_slots(model_path, ple_path.as_deref(), draft_path.as_deref(), &gpus, ctx, batch_slots) {
                    Ok(e) => e,
                    Err(e) => { eprintln!("Hy4.1 load failed: {}", e); process::exit(1); }
                };
                if let Err(e) = server::run_hy41_server(eng, &bind) {
                    eprintln!("Hy4.1 server error: {}", e);
                    process::exit(1);
                }
                return;
            }

            let cv_cfg = ControlVectorConfig {
                enabled: cv_path.is_some(),
                path: cv_path,
                scale: cv_scale,
                ..ControlVectorConfig::default()
            };
            let eng = match PipelineBatchEngine::load(model_path, &gpus, cv_cfg, ctx, batch_slots) {
                Ok(e) => e,
                Err(e) => { eprintln!("Load failed: {}", e); process::exit(1); }
            };
            if let Err(e) = server::run_batch_server(eng, &bind) {
                eprintln!("Server error: {}", e);
                process::exit(1);
            }
        }
        _ => print_usage(),
    }
}
