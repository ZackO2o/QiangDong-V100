//! Zero-Crate RFC 9112 Hardened HTTP/1.1 + SSE Continuous-Batching Server for QiangDong v1.0.0
//! Supports 8+ simultaneous concurrent users via 2-Stage Layer Split + 2-Group Dual-V100 Pipelining!
//! Endpoints:
//! - POST /v1/chat/completions   (OpenAI SSE + non-stream, stop, include_usage, thinking_budget/enable_thinking, Vision)
//! - POST /v1/messages           (Anthropic Messages API SSE + non-stream, array system, stop_sequences, Vision)
//! - GET  /v1/models
//! - GET  /health
//! - GET  /metrics               (Prometheus text metrics: prompt/generation tokens, active requests, slots, MTP)
//! - POST /v1/control-vector     (Hot-toggle 47-dim Uncensored Control Vector scale at runtime!)

use qd_core::{JsonValue, SamplingParams};
use qd_model::{
    compute_vis_hash, decode_base64, encode_hy41_multimodal_chat_mrope, BatchRequest,
    BatchStreamEvent, Hy41Engine, PipelineBatchEngine, RgbImage, IMAGE_PLACEHOLDER,
};
use qd_tokenizer::{BpeTokenizer, Hy41ChatMessage, Hy41ChatToolCall, StreamUtf8Decoder};
use qd_spec::{resolve_hy41_thinking_budget_ex, GuardAction, ThinkingGuard};
use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 128 * 1024 * 1024;

struct ServerMetrics {
    prompt_tokens_total: AtomicU64,
    generation_tokens_total: AtomicU64,
    requests_total: AtomicU64,
    requests_error_total: AtomicU64,
    active_requests: AtomicU64,
}

impl ServerMetrics {
    fn new() -> Self {
        Self {
            prompt_tokens_total: AtomicU64::new(0),
            generation_tokens_total: AtomicU64::new(0),
            requests_total: AtomicU64::new(0),
            requests_error_total: AtomicU64::new(0),
            active_requests: AtomicU64::new(0),
        }
    }
}

struct ActiveReqGuard<'a>(&'a ServerMetrics);
impl<'a> ActiveReqGuard<'a> {
    fn enter(m: &'a ServerMetrics) -> Self {
        m.requests_total.fetch_add(1, Ordering::Relaxed);
        m.active_requests.fetch_add(1, Ordering::Relaxed);
        Self(m)
    }
}
impl Drop for ActiveReqGuard<'_> {
    fn drop(&mut self) {
        self.0.active_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Zero-Fork 5-State Host RAM Pressure Monitor (reads `/proc/meminfo` with 1s cache & hysteresis).
/// Only rejects new requests (`503 Retry-After: 2`) in `Emergency` (< 4 GiB available, recovers >= 6 GiB).
struct PressureMonitor {
    last_check_ms: AtomicU64,
    avail_mb: AtomicU64,
    level: AtomicU32, // 0=Nominal, 1=Elevated, 2=High, 3=Critical, 4=Emergency
}

impl PressureMonitor {
    fn new() -> Self {
        let pm = Self {
            last_check_ms: AtomicU64::new(0),
            avail_mb: AtomicU64::new(0),
            level: AtomicU32::new(0),
        };
        pm.refresh(true);
        pm
    }

    fn parse_proc_meminfo_avail_mb(content: &str) -> Option<u64> {
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<u64>() {
                        return Some(kb / 1024);
                    }
                }
            }
        }
        None
    }

    fn next_level_with_hysteresis(prev: u32, avail_mb: u64) -> u32 {
        // Hysteresis thresholds (MiB):
        // Enter: Emergency < 4096, Critical < 8192, High < 16384, Elevated < 32768
        // Exit:  Emergency >= 6144, Critical >= 10240, High >= 20480, Elevated >= 36864
        if avail_mb < 4096 || (prev >= 4 && avail_mb < 6144) {
            4
        } else if avail_mb < 8192 || (prev >= 3 && avail_mb < 10240) {
            3
        } else if avail_mb < 16384 || (prev >= 2 && avail_mb < 20480) {
            2
        } else if avail_mb < 32768 || (prev >= 1 && avail_mb < 36864) {
            1
        } else {
            0
        }
    }

    fn level_name(lv: u32) -> &'static str {
        match lv {
            0 => "nominal",
            1 => "elevated",
            2 => "high",
            3 => "critical",
            _ => "emergency",
        }
    }

    fn refresh(&self, force: bool) -> (u32, u64) {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let prev_ms = self.last_check_ms.load(Ordering::Relaxed);
        if !force && now_ms.saturating_sub(prev_ms) < 1000 {
            return (
                self.level.load(Ordering::Relaxed),
                self.avail_mb.load(Ordering::Relaxed),
            );
        }
        self.last_check_ms.store(now_ms, Ordering::Relaxed);
        #[cfg(target_os = "linux")]
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            if let Some(mb) = Self::parse_proc_meminfo_avail_mb(&text) {
                self.avail_mb.store(mb, Ordering::Relaxed);
                let prev = self.level.load(Ordering::Relaxed);
                let next = Self::next_level_with_hysteresis(prev, mb);
                self.level.store(next, Ordering::Relaxed);
                return (next, mb);
            }
        }
        (
            self.level.load(Ordering::Relaxed),
            self.avail_mb.load(Ordering::Relaxed),
        )
    }

    fn is_emergency(&self) -> bool {
        let (lv, _) = self.refresh(false);
        lv >= 4
    }
}

struct ServerHandle {
    model_name: String,
    hot_expert_pct: f64,
    max_slots: usize,
    max_ctx: usize,
    slot_concurrent_limit: usize,
    vision_enabled: bool,
    split_layer: usize,
    batch_spec_k: usize,
    cv_scale_bits: Arc<AtomicU32>,
    metrics: Arc<ServerMetrics>,
    pressure: Arc<PressureMonitor>,
    tokenizer: Arc<BpeTokenizer>,
    req_tx: Sender<BatchRequest>,
}

pub fn run_batch_server(mut engine: PipelineBatchEngine, bind_addr: &str) -> std::io::Result<()> {
    let listener = TcpListener::bind(bind_addr)?;
    let (req_tx, req_rx) = mpsc::channel::<BatchRequest>();

    let cv_bits = Arc::new(AtomicU32::new(engine.control_vector_scale().to_bits()));
    let handle = Arc::new(ServerHandle {
        model_name: engine.cfg.name.clone(),
        hot_expert_pct: engine.hot_expert_pct,
        max_slots: engine.max_slots,
        max_ctx: engine.max_seq_len,
        slot_concurrent_limit: engine.slot_concurrent_limit,
        vision_enabled: engine.vision.is_some(),
        split_layer: engine.split_layer,
        batch_spec_k: engine.batch_spec_k,
        cv_scale_bits: Arc::clone(&cv_bits),
        metrics: Arc::new(ServerMetrics::new()),
        pressure: Arc::new(PressureMonitor::new()),
        tokenizer: Arc::new(engine.tokenizer.clone()),
        req_tx,
    });

    println!(
        "[QiangDong v1.0.0] Listening on http://{} | 2-Stage Split (L0..{}/L{}..47) | {} Slots @ {} ctx (concurrent/slot={}) | MTP=K{} | Vision={} | Hot={:.1}%",
        bind_addr,
        handle.split_layer.saturating_sub(1),
        handle.split_layer,
        handle.max_slots,
        handle.max_ctx,
        handle.slot_concurrent_limit,
        handle.batch_spec_k,
        handle.vision_enabled,
        handle.hot_expert_pct
    );
    println!("[QiangDong v1.0.0] Endpoints: /v1/chat/completions | /v1/messages | /v1/messages/count_tokens | /v1/models | /tokenize | /detokenize | /v1/control-vector | /health | /metrics");

    // Dedicated Continuous Batching Scheduler Thread (owns PipelineBatchEngine -> ZERO mutex blocking!)
    let sched_cv = Arc::clone(&cv_bits);
    std::thread::spawn(move || {
        let (fwd_tx, fwd_rx) = mpsc::channel::<BatchRequest>();
        std::thread::spawn(move || {
            for mut req in req_rx {
                if req.params.control_vector_scale.is_none() {
                    let s = f32::from_bits(sched_cv.load(Ordering::Relaxed));
                    req.params.control_vector_scale = Some(s);
                }
                if fwd_tx.send(req).is_err() {
                    break;
                }
            }
        });
        if let Err(e) = engine.run_scheduler_loop(fwd_rx, false) {
            eprintln!("[QiangDong v1.0.0] Scheduler error: {}", e);
        }
    });

    // Silent 1-call startup warmup so downstream Request #1 hits warm CUDA Graphs & allocator (0 cold-start tax!)
    {
        let (w_tx, w_rx) = mpsc::channel();
        let mut wp = SamplingParams::default();
        wp.max_tokens = 12;
        if handle.req_tx.send(BatchRequest {
            prompt_tokens: Vec::new(),
            chat_messages: Some(vec![("user".into(), "Hello".into())]),
            raw_images: Vec::new(),
            image_embeds: None,
            enable_thinking: false,
            mrope_pos_thw: None,
            mrope_pos_delta: 0,
            params: wp,
            reply_tx: w_tx,
        }).is_ok() {
            for ev in w_rx {
                if matches!(ev, BatchStreamEvent::Done(_) | BatchStreamEvent::Error(_)) {
                    break;
                }
            }
        }
    }

    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let _ = s.set_nodelay(true);
                let h = Arc::clone(&handle);
                std::thread::spawn(move || {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _ = handle_conn(s, h);
                    }));
                });
            }
            Err(e) => eprintln!("[QiangDong] Accept error: {}", e),
        }
    }
    Ok(())
}

static SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

fn next_request_seed() -> u64 {
    let c = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    let ns = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos() as u64;
    let mut x = ns ^ c.wrapping_mul(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    (x ^ (x >> 31)) | 1
}

fn json_err(msg: &str) -> String {
    let mut obj = BTreeMap::new();
    obj.insert("error".into(), JsonValue::String(msg.to_string()));
    JsonValue::Object(obj).to_json_string()
}

/// RFC 9112 §5.1 token character validation (rejects whitespace before `:`, control chars, obs-fold).
fn is_http_token_byte(b: u8) -> bool {
    matches!(
        b,
        b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.' | b'^' | b'_' | b'`' | b'|' | b'~'
            | b'0'..=b'9'
            | b'A'..=b'Z'
            | b'a'..=b'z'
    )
}

#[derive(Debug, PartialEq, Eq)]
struct ParsedHeaders {
    content_len: Option<usize>,
    is_chunked: bool,
    expect_continue: bool,
}

/// Strict RFC 9112 header parser (WenFeng PR #11 #26):
/// - Rejects obs-fold (leading SP/HTAB)
/// - Rejects whitespace before `:` and non-token field-names
/// - Rejects duplicate `Content-Length`, invalid numeric `Content-Length`, and `CL + TE` smuggling
/// - Caps header count at 128 and total header bytes at 64 KiB
fn parse_headers_rfc9112<R: BufRead>(reader: &mut R) -> Result<ParsedHeaders, (u16, &'static str)> {
    let mut content_len: Option<usize> = None;
    let mut has_te = false;
    let mut is_chunked = false;
    let mut expect_continue = false;
    let mut header_count = 0usize;
    let mut header_bytes = 0usize;

    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|_| (400, "Failed reading HTTP headers"))?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        header_bytes = header_bytes.saturating_add(n);
        if header_bytes > MAX_HEADER_BYTES {
            return Err((431, "Header section too large"));
        }
        header_count += 1;
        if header_count > 128 {
            return Err((431, "Too many headers"));
        }
        let trimmed_eol = line.trim_end_matches(['\r', '\n']);
        // Reject obs-fold (leading SP or HTAB)
        if trimmed_eol.starts_with(' ') || trimmed_eol.starts_with('\t') {
            return Err((400, "Obsolete header folding rejected"));
        }
        let Some((raw_name, raw_val)) = trimmed_eol.split_once(':') else {
            return Err((400, "Malformed header line (missing colon)"));
        };
        if raw_name.is_empty() || !raw_name.bytes().all(is_http_token_byte) {
            return Err((400, "Invalid HTTP header field-name"));
        }
        let kl = raw_name.to_ascii_lowercase();
        let vt = raw_val.trim_matches([' ', '\t']);
        if kl == "content-length" {
            if content_len.is_some() {
                return Err((400, "Duplicate Content-Length header"));
            }
            if vt.is_empty() || !vt.bytes().all(|b| b.is_ascii_digit()) {
                return Err((400, "Invalid Content-Length value"));
            }
            let parsed = vt.parse::<usize>().map_err(|_| (400, "Invalid Content-Length value"))?;
            if parsed > MAX_BODY_BYTES {
                return Err((413, "Payload too large"));
            }
            content_len = Some(parsed);
        } else if kl == "transfer-encoding" {
            if has_te {
                return Err((400, "Duplicate Transfer-Encoding header"));
            }
            has_te = true;
            if vt.eq_ignore_ascii_case("chunked") {
                is_chunked = true;
            } else {
                return Err((400, "Unsupported Transfer-Encoding"));
            }
        } else if kl == "expect" && vt.eq_ignore_ascii_case("100-continue") {
            expect_continue = true;
        }
    }

    if content_len.is_some() && has_te {
        return Err((400, "Conflicting Content-Length and Transfer-Encoding"));
    }
    Ok(ParsedHeaders { content_len, is_chunked, expect_continue })
}

/// Strict RFC 9112 §7.1 chunked body decoder with trailer syntax validation.
fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, (u16, &'static str)> {
    let mut out = Vec::new();
    loop {
        let mut sz_line = String::new();
        let n = reader.read_line(&mut sz_line).map_err(|_| (400, "Truncated chunk header"))?;
        if n == 0 {
            return Err((400, "Unexpected EOF in chunked body"));
        }
        let sz_part = sz_line.trim_end_matches(['\r', '\n']).split(';').next().unwrap_or("").trim();
        if sz_part.is_empty() || !sz_part.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err((400, "Invalid chunk size"));
        }
        let chunk_len = usize::from_str_radix(sz_part, 16).map_err(|_| (400, "Chunk size overflow"))?;
        if chunk_len == 0 {
            // Validate optional trailer headers until empty line
            let mut trailer_count = 0usize;
            loop {
                let mut tline = String::new();
                let tn = reader.read_line(&mut tline).map_err(|_| (400, "Truncated chunk trailer"))?;
                if tn == 0 || tline == "\r\n" || tline == "\n" {
                    break;
                }
                trailer_count += 1;
                if trailer_count > 64 {
                    return Err((431, "Too many chunk trailers"));
                }
                let teol = tline.trim_end_matches(['\r', '\n']);
                if teol.starts_with(' ') || teol.starts_with('\t') {
                    return Err((400, "Malformed chunk trailer (obs-fold)"));
                }
                let Some((tname, _)) = teol.split_once(':') else {
                    return Err((400, "Malformed chunk trailer"));
                };
                if tname.is_empty() || !tname.bytes().all(is_http_token_byte) {
                    return Err((400, "Invalid chunk trailer name"));
                }
            }
            return Ok(out);
        }
        if out.len().saturating_add(chunk_len) > MAX_BODY_BYTES {
            return Err((413, "Payload too large"));
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader.read_exact(&mut out[start..]).map_err(|_| (400, "Truncated chunk payload"))?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|_| (400, "Missing chunk CRLF"))?;
        if crlf != *b"\r\n" {
            return Err((400, "Invalid chunk terminator"));
        }
    }
}

fn handle_conn(mut stream: TcpStream, h: Arc<ServerHandle>) -> std::io::Result<()> {
    // Slowloris guard: cap HTTP header + body read at 30s, then lift before long-context inference.
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    if req_line.len() > 8192 {
        return write_json(&mut stream, 414, &json_err("Request-URI too long"));
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_json(&mut stream, 400, &json_err("Malformed HTTP request"));
    }
    let method = parts[0];
    let raw_path = parts[1].split('?').next().unwrap_or(parts[1]);
    let path = if raw_path.len() > 1 { raw_path.trim_end_matches('/') } else { raw_path };

    let hdrs = match parse_headers_rfc9112(&mut reader) {
        Ok(ph) => ph,
        Err((code, msg)) => return write_json(&mut stream, code, &json_err(msg)),
    };

    // Eliminate 1000ms `curl` Expect: 100-continue stall on >1 KiB POST payloads
    if hdrs.expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let body = if hdrs.is_chunked {
        match read_chunked_body(&mut reader) {
            Ok(b) => b,
            Err((code, msg)) => return write_json(&mut stream, code, &json_err(msg)),
        }
    } else if let Some(cl) = hdrs.content_len {
        let mut b = vec![0u8; cl];
        if cl > 0 && reader.read_exact(&mut b).is_err() {
            return write_json(&mut stream, 400, &json_err("Truncated request body"));
        }
        b
    } else {
        Vec::new()
    };
    let _ = stream.set_read_timeout(None);
    let body_str = String::from_utf8_lossy(&body);

    match (method, path) {
        ("GET", "/") | ("GET", "/health") => {
            let cv = f32::from_bits(h.cv_scale_bits.load(Ordering::Relaxed));
            let (p_lv, avail_mb) = h.pressure.refresh(false);
            let resp = format!(
                r#"{{"status":"ok","engine":"QiangDong-v1.0.0","version":"1.0.0","model":{},"max_slots":{},"max_ctx":{},"slot_concurrent_limit":{},"vision_enabled":{},"split_layer":{},"mtp_k":{},"hot_expert_pct":{:.1},"control_vector_scale":{:.2},"host_mem_avail_mb":{},"mem_pressure":"{}"}}"#,
                JsonValue::String(h.model_name.clone()).to_json_string(),
                h.max_slots, h.max_ctx, h.slot_concurrent_limit,
                h.vision_enabled, h.split_layer, h.batch_spec_k, h.hot_expert_pct, cv,
                avail_mb, PressureMonitor::level_name(p_lv)
            );
            write_json(&mut stream, 200, &resp)
        }
        ("GET", "/metrics") => {
            let body = format_prometheus_metrics(&h);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes())?;
            stream.flush()
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let cv = f32::from_bits(h.cv_scale_bits.load(Ordering::Relaxed));
            let base_id = JsonValue::String(h.model_name.clone()).to_json_string();
            let resp = if cv != 0.0 {
                let stock_id = JsonValue::String(format!("{}-stock", h.model_name)).to_json_string();
                format!(
                    r#"{{"object":"list","data":[{{"id":{},"object":"model","owned_by":"qiangdong-sm70"}},{{"id":{},"object":"model","owned_by":"qiangdong-sm70"}}]}}"#,
                    base_id, stock_id
                )
            } else {
                format!(
                    r#"{{"object":"list","data":[{{"id":{},"object":"model","owned_by":"qiangdong-sm70"}}]}}"#,
                    base_id
                )
            };
            write_json(&mut stream, 200, &resp)
        }
        ("POST", "/v1/control-vector") => {
            let Ok(v) = JsonValue::parse(&body_str) else {
                return write_json(&mut stream, 400, &json_err("Invalid JSON"));
            };
            let scale = v.get("scale").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
            h.cv_scale_bits.store(scale.to_bits(), Ordering::Relaxed);
            write_json(&mut stream, 200, &format!(r#"{{"ok":true,"control_vector_scale":{:.3}}}"#, scale))
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => handle_openai_chat(&mut stream, &body_str, &h),
        ("POST", "/v1/messages") | ("POST", "/messages") => handle_anthropic_messages(&mut stream, &body_str, &h),
        ("POST", "/v1/messages/count_tokens") | ("POST", "/messages/count_tokens") => {
            let Ok(req) = JsonValue::parse(&body_str) else {
                return write_json(&mut stream, 400, &json_err("Invalid JSON body"));
            };
            let mut raw_imgs = Vec::new();
            let mut msgs = parse_anthropic_qwen_messages(&req, &mut raw_imgs).unwrap_or_default();
            let (tools_json, _) = extract_anthropic_tools_json(&req);
            if !tools_json.is_empty() {
                let tb = qwen_render_tools_block(&tools_json);
                if msgs.first().map(|(r, _)| r.as_str()) == Some("system") {
                    msgs[0].1 = format!("{}\n\n{}", tb, msgs[0].1);
                } else {
                    msgs.insert(0, ("system".into(), tb));
                }
            }
            let exact = if !msgs.is_empty() {
                h.tokenizer.encode_chat(&msgs, true).len() + raw_imgs.len() * 256
            } else {
                (body_str.len() / 4).max(1)
            };
            write_json(&mut stream, 200, &format!(r#"{{"input_tokens":{}}}"#, exact))
        }
        ("POST", "/tokenize") | ("POST", "/v1/tokenize") => {
            let Ok(v) = JsonValue::parse(&body_str) else {
                return write_json(&mut stream, 400, &json_err("Invalid JSON body"));
            };
            let text = v
                .get("content")
                .or_else(|| v.get("text"))
                .or_else(|| v.get("prompt"))
                .and_then(|x| x.as_str())
                .unwrap_or("");
            let add_special = v.get("add_special").and_then(|x| x.as_bool()).unwrap_or(false);
            let ids = if add_special {
                h.tokenizer.encode(text)
            } else {
                let mut out = Vec::with_capacity(text.len() / 3 + 8);
                h.tokenizer.encode_plain(text, &mut out);
                out
            };
            let arr: Vec<JsonValue> = ids.iter().map(|&id| JsonValue::Number(id as f64)).collect();
            let mut root = BTreeMap::new();
            root.insert("tokens".into(), JsonValue::Array(arr));
            root.insert("count".into(), JsonValue::Number(ids.len() as f64));
            write_json(&mut stream, 200, &JsonValue::Object(root).to_json_string())
        }
        ("POST", "/detokenize") | ("POST", "/v1/detokenize") => {
            let Ok(v) = JsonValue::parse(&body_str) else {
                return write_json(&mut stream, 400, &json_err("Invalid JSON body"));
            };
            let arr = v
                .get("tokens")
                .or_else(|| v.get("ids"))
                .and_then(|x| x.as_array());
            let Some(arr) = arr else {
                return write_json(&mut stream, 400, &json_err("tokens must be an array of integers"));
            };
            let ids: Vec<u32> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect();
            let text = h.tokenizer.decode(&ids);
            let mut root = BTreeMap::new();
            root.insert("content".into(), JsonValue::String(text));
            write_json(&mut stream, 200, &JsonValue::Object(root).to_json_string())
        }
        ("OPTIONS", _) => {
            let hdr = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n";
            stream.write_all(hdr.as_bytes())
        }
        _ => write_json(&mut stream, 404, &json_err("Not found")),
    }
}

fn format_prometheus_metrics(h: &ServerHandle) -> String {
    let pt = h.metrics.prompt_tokens_total.load(Ordering::Relaxed);
    let gt = h.metrics.generation_tokens_total.load(Ordering::Relaxed);
    let rt = h.metrics.requests_total.load(Ordering::Relaxed);
    let et = h.metrics.requests_error_total.load(Ordering::Relaxed);
    let ar = h.metrics.active_requests.load(Ordering::Relaxed);
    let (p_lv, avail_mb) = h.pressure.refresh(false);
    format!(
        "# HELP qiangdong_prompt_tokens_total Total prompt tokens processed\n\
         # TYPE qiangdong_prompt_tokens_total counter\n\
         qiangdong_prompt_tokens_total {}\n\
         # HELP qiangdong_generation_tokens_total Total completion tokens generated\n\
         # TYPE qiangdong_generation_tokens_total counter\n\
         qiangdong_generation_tokens_total {}\n\
         # HELP qiangdong_requests_total Total inference requests received\n\
         # TYPE qiangdong_requests_total counter\n\
         qiangdong_requests_total {}\n\
         # HELP qiangdong_requests_error_total Total failed inference requests\n\
         # TYPE qiangdong_requests_error_total counter\n\
         qiangdong_requests_error_total {}\n\
         # HELP qiangdong_active_requests In-flight inference requests\n\
         # TYPE qiangdong_active_requests gauge\n\
         qiangdong_active_requests {}\n\
         # HELP qiangdong_max_slots Configured concurrent batch slots\n\
         # TYPE qiangdong_max_slots gauge\n\
         qiangdong_max_slots {}\n\
         # HELP qiangdong_max_ctx Configured maximum context length\n\
         # TYPE qiangdong_max_ctx gauge\n\
         qiangdong_max_ctx {}\n\
         # HELP qiangdong_mtp_k Active batched MTP speculative draft depth\n\
         # TYPE qiangdong_mtp_k gauge\n\
         qiangdong_mtp_k {}\n\
         # HELP qiangdong_hot_expert_pct Percentage of MoE experts resident in HBM2 VRAM\n\
         # TYPE qiangdong_hot_expert_pct gauge\n\
         qiangdong_hot_expert_pct {:.2}\n\
         # HELP qiangdong_host_mem_available_bytes Host RAM MemAvailable in bytes\n\
         # TYPE qiangdong_host_mem_available_bytes gauge\n\
         qiangdong_host_mem_available_bytes {}\n\
         # HELP qiangdong_mem_pressure_level Host RAM pressure state (0=nominal..4=emergency)\n\
         # TYPE qiangdong_mem_pressure_level gauge\n\
         qiangdong_mem_pressure_level {}\n",
        pt, gt, rt, et, ar, h.max_slots, h.max_ctx, h.batch_spec_k, h.hot_expert_pct,
        avail_mb.saturating_mul(1024 * 1024), p_lv
    )
}

fn parse_stop_strings(val: Option<&JsonValue>) -> Vec<String> {
    let mut stops = Vec::new();
    let Some(v) = val else { return stops; };
    if let Some(s) = v.as_str() {
        if !s.is_empty() { stops.push(s.to_string()); }
    } else if let Some(arr) = v.as_array() {
        for item in arr {
            if let Some(s) = item.as_str() {
                if !s.is_empty() { stops.push(s.to_string()); }
            }
        }
    }
    stops
}

fn extract_optional_max_tokens(req: &JsonValue) -> Result<Option<usize>, &'static str> {
    // WenFeng PR #20 fix: skip JSON `null` aliases so `{"max_completion_tokens": null, "max_tokens": 128}` uses 128!
    let chosen = req
        .get("max_completion_tokens")
        .and_then(|x| x.as_u64())
        .or_else(|| req.get("max_tokens").and_then(|x| x.as_u64()));
    if let Some(m) = chosen {
        if m == 0 {
            return Err("max_tokens must be >= 1");
        }
        return Ok(Some(m as usize));
    }
    Ok(None)
}

fn parse_content_multimodal(val: Option<&JsonValue>, raw_images: &mut Vec<RgbImage>) -> Result<String, String> {
    let Some(v) = val else { return Ok(String::new()); };
    if let Some(s) = v.as_str() {
        return Ok(s.replace(IMAGE_PLACEHOLDER, ""));
    }
    if let Some(arr) = v.as_array() {
        let mut out = String::new();
        for part in arr {
            let ptype = part.get("type").and_then(|x| x.as_str()).unwrap_or("");
            match ptype {
                "text" | "input_text" => {
                    if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
                        out.push_str(&t.replace(IMAGE_PLACEHOLDER, ""));
                    }
                }
                "image_url" | "input_image" => {
                    let url_opt = part
                        .get("image_url")
                        .and_then(|iu| iu.get("url").and_then(|u| u.as_str()).or_else(|| iu.as_str()))
                        .or_else(|| part.get("url").and_then(|u| u.as_str()));
                    if let Some(url) = url_opt {
                        let img = RgbImage::from_url_or_path(url).map_err(|e| format!("Image decode failed: {}", e))?;
                        raw_images.push(img);
                        out.push_str(IMAGE_PLACEHOLDER);
                    }
                }
                "image" => {
                    if let Some(src) = part.get("source") {
                        if let Some(data) = src.get("data").and_then(|x| x.as_str()) {
                            let bytes = decode_base64(data).map_err(|e| format!("Base64 decode failed: {}", e))?;
                            let img = RgbImage::from_bytes(&bytes).map_err(|e| format!("Image decode failed: {}", e))?;
                            raw_images.push(img);
                            out.push_str(IMAGE_PLACEHOLDER);
                        } else if let Some(url) = src.get("url").and_then(|x| x.as_str()) {
                            let img = RgbImage::from_url_or_path(url).map_err(|e| format!("Image decode failed: {}", e))?;
                            raw_images.push(img);
                            out.push_str(IMAGE_PLACEHOLDER);
                        }
                    }
                }
                _ => {}
            }
        }
        return Ok(out);
    }
    Ok(String::new())
}

/// Zero-VRAM Dual-Model Routing: maps `<model>-stock` / `"stock"` to `cv=0.0` (isolated prefix cache ns=0)
/// and `<model>-steered` / `"steered"` to active ControlVector scale, with 0 extra VRAM!
fn resolve_dual_model_cv(req_model: Option<&str>, base_model: &str, live_cv: f32) -> (String, Option<f32>) {
    let Some(m) = req_model else {
        return (base_model.to_string(), None);
    };
    if m == "stock" || m.ends_with("-stock") {
        (m.to_string(), Some(0.0))
    } else if m == "steered" || m.ends_with("-steered") {
        let eff = if live_cv != 0.0 { live_cv } else { 1.0 };
        (m.to_string(), Some(eff))
    } else {
        (base_model.to_string(), None)
    }
}

/// Render exact Swift-1.5-Qwen3.8-Flash-Next GGUF `# Tools` system prompt block.
fn qwen_render_tools_block(tools_json: &[String]) -> String {
    if tools_json.is_empty() {
        return String::new();
    }
    let mut s = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for t in tools_json {
        s.push('\n');
        s.push_str(t);
    }
    s.push_str(
        "\n</tools>\n\n\
         If you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
         <tool_call>\n\
         <function=example_function_name>\n\
         <parameter=example_parameter_1>\n\
         value_1\n\
         </parameter>\n\
         <parameter=example_parameter_2>\n\
         This is the value for the second parameter\n\
         that can span\n\
         multiple lines\n\
         </parameter>\n\
         </function>\n\
         </tool_call>\n\n\
         <IMPORTANT>\n\
         Reminder:\n\
         - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
         - Required parameters MUST be specified\n\
         - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
         - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
         </IMPORTANT>",
    );
    s
}

/// Separate Qwen3.8 `<think>...</think>` reasoning from final answer content.
/// When `starts_in_think == true`, the prompt already appended `<think>\n`, so output begins inside reasoning!
fn qwen_split_thinking(raw: &str, starts_in_think: bool) -> (Option<String>, String) {
    if starts_in_think {
        let stripped = raw.strip_prefix("<think>").unwrap_or(raw);
        if let Some(end_idx) = stripped.find("</think>") {
            let r = stripped[..end_idx].trim().to_string();
            let c = stripped[end_idx + 8..].trim_start_matches(['\r', '\n']).to_string();
            return (if r.is_empty() { None } else { Some(r) }, c);
        }
        let r = stripped.trim().to_string();
        return (if r.is_empty() { None } else { Some(r) }, String::new());
    }
    if let Some(start_idx) = raw.find("<think>") {
        let after = &raw[start_idx + 7..];
        if let Some(end_idx) = after.find("</think>") {
            let r = after[..end_idx].trim().to_string();
            let mut c = String::new();
            c.push_str(raw[..start_idx].trim_end());
            let tail = after[end_idx + 8..].trim_start_matches(['\r', '\n']);
            if !c.is_empty() && !tail.is_empty() { c.push('\n'); }
            c.push_str(tail);
            return (if r.is_empty() { None } else { Some(r) }, c);
        }
    }
    (None, raw.to_string())
}

/// Extract `tool_name -> (param_name -> json_schema_type)` from OpenAI/Anthropic normalized tool JSON.
/// Ensures strict schema fidelity: `"string"` parameters are NEVER coerced into numbers/booleans/objects!
fn extract_tool_param_schemas(tools_json: &[String]) -> BTreeMap<String, BTreeMap<String, String>> {
    let mut out = BTreeMap::new();
    for tj in tools_json {
        let Ok(v) = JsonValue::parse(tj) else { continue; };
        let Some(name) = v.get("name").and_then(|x| x.as_str()) else { continue; };
        let mut pmap = BTreeMap::new();
        if let Some(props) = v
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        {
            for (k, prop) in props {
                if let Some(t) = prop.get("type").and_then(|x| x.as_str()) {
                    pmap.insert(k.clone(), t.to_ascii_lowercase());
                } else if let Some(arr) = prop.get("type").and_then(|x| x.as_array()) {
                    for item in arr {
                        if let Some(t) = item.as_str() {
                            if t != "null" {
                                pmap.insert(k.clone(), t.to_ascii_lowercase());
                                break;
                            }
                        }
                    }
                }
            }
        }
        out.insert(name.to_string(), pmap);
    }
    out
}

/// Strip ONLY a single leading `\r\n`/`\n` and a single trailing `\r\n`/`\n` wrapper added by Qwen's
/// `<parameter=k>\nVALUE\n</parameter>` template — preserving ALL leading/trailing spaces & tabs!
#[inline]
fn strip_single_newline_wrap(s: &str) -> &str {
    let s = s.strip_prefix("\r\n").or_else(|| s.strip_prefix('\n')).unwrap_or(s);
    s.strip_suffix("\r\n").or_else(|| s.strip_suffix('\n')).unwrap_or(s)
}

fn parse_qwen_param_value(raw: &str, expected_type: Option<&str>) -> JsonValue {
    match expected_type {
        Some("string") => JsonValue::String(raw.to_string()),
        Some("integer") | Some("number") | Some("boolean") | Some("array") | Some("object") => {
            parse_hy41_tool_arg_value(raw)
        }
        _ => parse_hy41_tool_arg_value(raw),
    }
}

/// Find the next `<tag` followed by optional whitespace and `=` (e.g. `<function=foo>` or `<function = foo>`).
fn find_qwen_attr_tag(haystack: &str, tag_prefix: &str) -> Option<(usize, usize)> {
    let mut off = 0usize;
    while let Some(pos) = haystack[off..].find(tag_prefix) {
        let abs = off + pos;
        let after_prefix = abs + tag_prefix.len();
        let tail = &haystack[after_prefix..];
        let trimmed_start = tail.len() - tail.trim_start_matches([' ', '\t']).len();
        if tail.as_bytes().get(trimmed_start) == Some(&b'=') {
            return Some((abs, after_prefix + trimmed_start + 1));
        }
        off = after_prefix;
    }
    None
}

/// Check whether `s` starts with `<tag` followed by optional spaces/tabs and `'='`.
#[inline]
fn starts_with_qwen_attr_tag(s: &str, tag_prefix: &str) -> bool {
    let Some(tail) = s.strip_prefix(tag_prefix) else { return false; };
    tail.trim_start_matches([' ', '\t']).starts_with('=')
}

/// Nested-tag-safe closing `</tool_call>` scanner: skips literal `</tool_call>` inside code/XML
/// parameters by requiring the preceding non-whitespace text to end with `</function>` or `}`.
fn find_closing_tool_call_tag(after: &str) -> Option<usize> {
    let mut first: Option<usize> = None;
    let mut off = 0usize;
    while let Some(rel) = after[off..].find("</tool_call>") {
        let abs = off + rel;
        if first.is_none() {
            first = Some(abs);
        }
        let before = after[..abs].trim_end();
        if before.ends_with("</function>") || before.ends_with('}') {
            return Some(abs);
        }
        off = abs + 12;
    }
    first
}

/// Nested-tag-safe closing `</function>` scanner: skips literal `</function>` inside parameter values.
fn find_closing_function_tag(after_gt: &str) -> Option<usize> {
    let mut last: Option<usize> = None;
    let mut off = 0usize;
    while let Some(rel) = after_gt[off..].find("</function>") {
        let abs = off + rel;
        last = Some(abs);
        let tail = after_gt[abs + 11..].trim_start();
        if tail.is_empty()
            || starts_with_qwen_attr_tag(tail, "<function")
            || tail.starts_with("</tool_call>")
        {
            return Some(abs);
        }
        off = abs + 11;
    }
    last
}

/// Nested-tag-safe closing `</parameter>` scanner: skips literal `</parameter>` inside code/XML
/// parameter values by verifying the structural boundary that follows (`<parameter=...`, `</function>`, `</tool_call>`, or EOF).
fn find_closing_parameter_tag(pbody: &str) -> Option<usize> {
    let mut last: Option<usize> = None;
    let mut off = 0usize;
    while let Some(rel) = pbody[off..].find("</parameter>") {
        let abs = off + rel;
        last = Some(abs);
        let tail = pbody[abs + 12..].trim_start();
        if tail.is_empty()
            || starts_with_qwen_attr_tag(tail, "<parameter")
            || tail.starts_with("</function>")
            || tail.starts_with("</tool_call>")
        {
            return Some(abs);
        }
        off = abs + 12;
    }
    last
}

/// Parse Qwen3.8 native `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`
/// (and JSON fallback `<tool_call>{"name":...,"arguments":...}</tool_call>`) into structured calls
/// with strict indentation preservation, nested-tag safety, and JSON-schema type fidelity.
fn qwen_parse_tool_calls_parsed(
    text: &str,
    allowed_tools: &[String],
    param_schemas: &BTreeMap<String, BTreeMap<String, String>>,
) -> (String, Vec<ParsedHy41ToolCall>) {
    if allowed_tools.is_empty() || !text.contains("<tool_call>") {
        return (text.to_string(), Vec::new());
    }
    let resolve_allowed = |raw_name: &str| -> Option<String> {
        let name = raw_name.trim();
        if name.is_empty() || name.contains('<') || name.contains('>') || name.chars().any(|c| c.is_whitespace()) {
            return None;
        }
        if allowed_tools.iter().any(|a| a == name) {
            return Some(name.to_string());
        }
        if let Some(stripped) = name.strip_prefix("functions.") {
            if allowed_tools.iter().any(|a| a == stripped) {
                return Some(stripped.to_string());
            }
        }
        None
    };

    let mut calls: Vec<ParsedHy41ToolCall> = Vec::new();
    let mut visible = String::new();
    let mut rest = text;
    while let Some(s_pos) = rest.find("<tool_call>") {
        visible.push_str(&rest[..s_pos]);
        let after = &rest[s_pos + 11..];
        let Some(e_pos) = find_closing_tool_call_tag(after) else {
            // Incomplete / max_tokens-truncated <tool_call>: never emit a partial/corrupted command!
            rest = "";
            break;
        };
        let block = after[..e_pos].trim();
        rest = &after[e_pos + 12..];

        let mut parsed_many: Vec<(String, JsonValue)> = Vec::new();
        if find_qwen_attr_tag(block, "<function").is_some() {
            let mut f_rest = block;
            while let Some((_, eq_end)) = find_qwen_attr_tag(f_rest, "<function") {
                let fn_after = &f_rest[eq_end..];
                let Some(gt) = fn_after.find('>') else { break; };
                let fn_name_raw = fn_after[..gt].trim();
                let after_gt = &fn_after[gt + 1..];
                let (fn_body, next_f) = if let Some(fe) = find_closing_function_tag(after_gt) {
                    (&after_gt[..fe], &after_gt[fe + 11..])
                } else {
                    (after_gt, "")
                };
                f_rest = next_f;
                let Some(fn_name) = resolve_allowed(fn_name_raw) else { continue; };
                let pschema = param_schemas.get(&fn_name);
                let mut args_map = BTreeMap::new();
                let mut pre = fn_body;
                while let Some((_, peq_end)) = find_qwen_attr_tag(pre, "<parameter") {
                    let pa = &pre[peq_end..];
                    let Some(pgt) = pa.find('>') else { break; };
                    let pname = pa[..pgt].trim().to_string();
                    let pbody = &pa[pgt + 1..];
                    let Some(pe) = find_closing_parameter_tag(pbody) else { break; };
                    let raw_val = strip_single_newline_wrap(&pbody[..pe]);
                    let expected_ty = pschema.and_then(|m| m.get(&pname)).map(|s| s.as_str());
                    let jv = parse_qwen_param_value(raw_val, expected_ty);
                    if !pname.is_empty() {
                        args_map.insert(pname, jv);
                    }
                    pre = &pbody[pe + 12..];
                }
                parsed_many.push((fn_name, JsonValue::Object(args_map)));
            }
        } else if let Ok(jv) = JsonValue::parse(block) {
            if let Some(fn_name_raw) = jv.get("name").and_then(|x| x.as_str()) {
                if let Some(fn_name) = resolve_allowed(fn_name_raw) {
                    let args_obj = match jv.get("arguments") {
                        Some(JsonValue::String(s)) => JsonValue::parse(s).unwrap_or_else(|_| JsonValue::Object(BTreeMap::new())),
                        Some(JsonValue::Object(m)) => JsonValue::Object(m.clone()),
                        _ => JsonValue::Object(BTreeMap::new()),
                    };
                    parsed_many.push((fn_name, args_obj));
                }
            }
        }

        for (fn_name, args_obj) in parsed_many {
            let args_json = args_obj.to_json_string();
            calls.push(ParsedHy41ToolCall { name: fn_name, args_json, args_obj });
        }
    }
    visible.push_str(rest);
    (visible.trim().to_string(), calls)
}

fn qwen_tool_call_key(name: &str, args_json: &str) -> String {
    format!("{}\0{}", name, args_json)
}

fn qwen_apply_tool_loop_guard(
    vis: String,
    calls: Vec<ParsedHy41ToolCall>,
    blocked: &HashSet<String>,
) -> (String, Vec<ParsedHy41ToolCall>) {
    if blocked.is_empty() || calls.is_empty() {
        return (vis, calls);
    }
    if calls.iter().all(|c| blocked.contains(&qwen_tool_call_key(&c.name, &c.args_json))) {
        let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
        let out = if vis.trim().is_empty() {
            format!(
                "Detected a repeated tool-call loop on `{}` without new progress; stopped repeating the same command(s) to prevent unbounded context growth. Please review the latest tool output above or specify the next step.",
                names.join("`, `")
            )
        } else {
            vis
        };
        return (out, Vec::new());
    }
    (vis, calls)
}

fn qwen_parse_tool_calls(
    text: &str,
    allowed_tools: &[String],
    param_schemas: &BTreeMap<String, BTreeMap<String, String>>,
    blocked_loop_calls: &HashSet<String>,
) -> (String, Vec<JsonValue>) {
    let (vis, parsed) = qwen_parse_tool_calls_parsed(text, allowed_tools, param_schemas);
    let (vis, parsed) = qwen_apply_tool_loop_guard(vis, parsed, blocked_loop_calls);
    let calls = parsed
        .into_iter()
        .enumerate()
        .map(|(call_idx, tc)| {
            let mut fn_obj = BTreeMap::new();
            fn_obj.insert("name".into(), JsonValue::String(tc.name));
            fn_obj.insert("arguments".into(), JsonValue::String(tc.args_json));
            let mut tc_obj = BTreeMap::new();
            tc_obj.insert("id".into(), JsonValue::String(format!("call_qd_{}", call_idx)));
            tc_obj.insert("type".into(), JsonValue::String("function".into()));
            tc_obj.insert("function".into(), JsonValue::Object(fn_obj));
            JsonValue::Object(tc_obj)
        })
        .collect();
    (vis, calls)
}

fn qwen_resolve_effort(req: &JsonValue) -> String {
    let raw = req
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .or_else(|| req.get("output_config").and_then(|oc| oc.get("effort")).and_then(|v| v.as_str()))
        .or_else(|| req.get("chat_template_kwargs").and_then(|kw| kw.get("reasoning_effort")).and_then(|v| v.as_str()))
        .unwrap_or("medium")
        .trim()
        .to_ascii_lowercase();
    match raw.as_str() {
        "minimal" => "low".into(),
        "high" | "default" => "medium".into(),
        "max" => "xhigh".into(),
        _ => raw,
    }
}

fn qwen_thinking_budget(explicit_tb: usize, max_tokens: usize, long_artifact: bool) -> usize {
    if explicit_tb > 0 {
        return qd_spec::clamp_thinking_budget(explicit_tb, max_tokens);
    }
    if max_tokens <= 4 {
        return 1;
    }
    if long_artifact && max_tokens <= 4096 {
        return max_tokens.saturating_sub(2048).min(1536).max(256);
    }
    let reserve = (max_tokens / 10).clamp(64, 512).min(max_tokens - 1);
    max_tokens.saturating_sub(reserve).max(1)
}

fn qwen_inject_no_tools_runtime_note(msgs: &mut Vec<(String, String)>, explicit_empty_tools: bool) {
    let sys_mentions_tools = msgs.iter().any(|(r, c)| {
        if r != "system" {
            return false;
        }
        let low = c.to_ascii_lowercase();
        low.contains("pwsh")
            || low.contains("powershell")
            || low.contains("run_shell")
            || low.contains("tool_call")
            || low.contains("<tool")
            || low.contains("bash tool")
            || low.contains("shell tool")
            || low.contains("you have a tool")
            || low.contains("you have access to")
            || low.contains("available tool")
            || low.contains("call the tool")
            || low.contains("use the tool")
            || low.contains("execute command")
            || low.contains("run command")
            || low.contains("invoke tool")
            || low.contains("call function")
            || (low.contains("tool") && (low.contains("shell") || low.contains("bash") || low.contains("terminal") || low.contains("execute") || low.contains("command")))
            || c.contains("工具调用")
            || c.contains("调用工具")
            || c.contains("执行命令")
            || c.contains("终端工具")
    });
    if !explicit_empty_tools && !sys_mentions_tools {
        return;
    }
    const NOTE: &str = "\n\n[Runtime Note: No external tools or function-calling endpoints are attached to this session. Do NOT emit <tool_call> or XML tool markup, and do NOT claim to have executed any command or fabricate execution output. Clearly state that no executable tool is available in this session, and provide the command or script as plain text if helpful.]";
    if let Some((r, c)) = msgs.first_mut() {
        if r == "system" {
            c.push_str(NOTE);
            return;
        }
    }
    msgs.insert(0, ("system".into(), NOTE.trim_start().to_string()));
}

fn qwen_fnv1a_64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Unified Qwen3.8 message sanitizer, cross-turn tool-call loop guard (period 1/2/3), and system-prefix injector.
/// Shared by both OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`:
/// 1. Repairs interrupted/restarted streams (drops empty assistant stubs, closes unclosed `<think>`,
///    closes orphaned `<tool_call>` without `<tool_response>`, aligns `<think>\n\n</think>\n\n` on tool turns).
/// 2. Detects cross-turn tool-call cycles (`A->A`, `A->B->A->B`, `A->B->C->A->B->C`) without invalidating
///    earlier prefix-cache turns (appends `[Loop Guard]` strictly to the tail message) and returns the
///    canonical blocked call keys as a hard output safety backstop.
#[allow(clippy::too_many_arguments)]
fn qwen_prepare_messages(
    msgs: &mut Vec<(String, String)>,
    enable_thinking: bool,
    effort_str: &str,
    tools_json: &[String],
    tool_hint: Option<String>,
    rf_hint: Option<String>,
    explicit_empty_tools: bool,
    allowed_tools: &[String],
    param_schemas: &BTreeMap<String, BTreeMap<String, String>>,
) -> HashSet<String> {
    let has_tools = !tools_json.is_empty();

    // 1. Sanitize interrupted/resumed multi-turn history
    let orig = std::mem::take(msgs);
    let mut clean: Vec<(String, String)> = Vec::with_capacity(orig.len() + 2);
    for (idx, (role, raw_content)) in orig.iter().enumerate() {
        let mut content = raw_content.clone();
        if role == "assistant" {
            if content.trim().is_empty() {
                continue; // Drop empty aborted assistant stub from interrupted stream
            }
            if content.contains("<think>") && !content.contains("</think>") {
                if let Some(tc_pos) = content.find("<tool_call>") {
                    content.insert_str(tc_pos, "\n</think>\n\n");
                } else {
                    content.push_str("\n</think>");
                }
            }
            let has_tc = content.contains("<tool_call>");
            if has_tc && !content.contains("<think>") {
                content = format!("<think>\n\n</think>\n\n{}", content);
            }
            clean.push((role.clone(), content));
            if has_tc {
                let next_is_tool = orig.get(idx + 1).map(|(r, _)| r.as_str()) == Some("tool");
                if !next_is_tool {
                    clean.push((
                        "tool".into(),
                        "[Tool call interrupted before returning output. Check current state once if needed or proceed directly.]".into(),
                    ));
                }
            }
        } else {
            clean.push((role.clone(), content.clone()));
        }
    }
    *msgs = clean;

    // 2. Cross-turn tool-call cycle detection (period 1, 2, 3) on trailing tool turns
    let mut blocked_loop_calls = HashSet::new();
    if has_tools {
        let mut turns: Vec<(Vec<String>, u64)> = Vec::new();
        let mut i = 0usize;
        while i < msgs.len() {
            if msgs[i].0 == "assistant" && msgs[i].1.contains("<tool_call>") {
                let (_, parsed) = qwen_parse_tool_calls_parsed(&msgs[i].1, allowed_tools, param_schemas);
                let keys: Vec<String> = parsed.iter().map(|c| qwen_tool_call_key(&c.name, &c.args_json)).collect();
                let mut res_acc = String::new();
                let mut j = i + 1;
                while j < msgs.len() && msgs[j].0 == "tool" {
                    if !res_acc.is_empty() { res_acc.push('\0'); }
                    res_acc.push_str(msgs[j].1.trim());
                    j += 1;
                }
                if !keys.is_empty() {
                    turns.push((keys, qwen_fnv1a_64(&res_acc)));
                }
                i = j;
            } else {
                if msgs[i].0 == "assistant" {
                    turns.clear(); // Previous turn completed without tool calls; start fresh cycle window
                }
                i += 1;
            }
        }

        let n = turns.len();
        let mut cycle_p = 0usize;
        if n >= 2 && turns[n - 1].0 == turns[n - 2].0 && turns[n - 1].1 == turns[n - 2].1 {
            cycle_p = 1;
        } else if n >= 3 && turns[n - 1].0 == turns[n - 2].0 && turns[n - 2].0 == turns[n - 3].0 {
            cycle_p = 1;
        } else {
            for p in 2..=3 {
                if n >= 2 * p && (0..p).all(|k| turns[n - p + k].0 == turns[n - 2 * p + k].0) {
                    cycle_p = p;
                    break;
                }
            }
        }
        if cycle_p > 0 {
            for t in &turns[n - cycle_p..n] {
                for k in &t.0 {
                    blocked_loop_calls.insert(k.clone());
                }
            }
            if let Some((_, last_c)) = msgs.last_mut() {
                last_c.push_str(
                    "\n\n[Loop Guard: The recent tool-call sequence has repeated without progress. Do NOT invoke the same command(s) again. Use the outputs already collected above to take a genuinely different next step, or stop calling tools and report the result/blocker directly to the user.]",
                );
            }
        }
    }

    // 3. Inject Qwen3.8 effort instruction, # Tools block, response_format hint, or no-tools safety note
    let mut sys_prefix = String::new();
    if enable_thinking {
        if effort_str == "low" {
            sys_prefix.push_str("Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.");
        } else if effort_str == "xhigh" {
            sys_prefix.push_str("Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.");
        }
    }
    if has_tools {
        if !sys_prefix.is_empty() { sys_prefix.push_str("\n\n"); }
        sys_prefix.push_str(&qwen_render_tools_block(tools_json));
        if let Some(hint) = tool_hint {
            sys_prefix.push_str("\n\n");
            sys_prefix.push_str(&hint);
        }
    }
    if let Some(hint) = rf_hint {
        if !sys_prefix.is_empty() { sys_prefix.push_str("\n\n"); }
        sys_prefix.push_str(&hint);
    }
    if !sys_prefix.is_empty() {
        if msgs.first().map(|(r, _)| r.as_str()) == Some("system") {
            let old = msgs[0].1.trim().to_string();
            msgs[0].1 = if old.is_empty() { sys_prefix } else { format!("{}\n\n{}", sys_prefix, old) };
        } else {
            msgs.insert(0, ("system".into(), sys_prefix));
        }
    }
    if !has_tools {
        qwen_inject_no_tools_runtime_note(msgs, explicit_empty_tools);
    }
    blocked_loop_calls
}

fn qwen_format_tool_call_xml(fname: &str, args_val: Option<&JsonValue>) -> String {
    let mut s = format!("<tool_call>\n<function={}>\n", fname);
    let parsed_owned = args_val.and_then(|v| v.as_str()).and_then(|st| JsonValue::parse(st).ok());
    let target = parsed_owned.as_ref().or(args_val);
    if let Some(JsonValue::Object(map)) = target {
        for (k, v) in map {
            let vs = match v {
                JsonValue::String(st) => st.clone(),
                other => other.to_json_string(),
            };
            s.push_str(&format!("<parameter={}>\n{}\n</parameter>\n", k, vs));
        }
    }
    s.push_str("</function>\n</tool_call>");
    s
}

/// Parse Anthropic `/v1/messages` request into Qwen `(role, content)` messages + extracted `RgbImage`s,
/// preserving `thinking`, `tool_use` (as Qwen `<tool_call>`), and multimodal `tool_result` (text + screenshots!).
fn parse_anthropic_qwen_messages(req: &JsonValue, raw_images: &mut Vec<RgbImage>) -> Result<Vec<(String, String)>, String> {
    let mut msgs = Vec::new();
    if let Some(sys_val) = req.get("system") {
        if let Some(sys_str) = sys_val.as_str() {
            if !sys_str.is_empty() {
                msgs.push(("system".into(), sys_str.replace(IMAGE_PLACEHOLDER, "")));
            }
        } else if let Some(sys_arr) = sys_val.as_array() {
            let mut joined = String::new();
            for blk in sys_arr {
                if let Some(t) = blk.get("text").and_then(|x| x.as_str()) {
                    if !joined.is_empty() { joined.push('\n'); }
                    joined.push_str(&t.replace(IMAGE_PLACEHOLDER, ""));
                }
            }
            if !joined.is_empty() {
                msgs.push(("system".into(), joined));
            }
        }
    }
    if let Some(arr) = req.get("messages").and_then(|x| x.as_array()) {
        for item in arr {
            let role = item.get("role").and_then(|x| x.as_str()).unwrap_or("user").to_string();
            if let Some(blocks) = item.get("content").and_then(|v| v.as_array()) {
                let mut thinking_parts = String::new();
                let mut text_parts = String::new();
                let mut tool_calls_xml: Vec<String> = Vec::new();
                let mut tool_results: Vec<String> = Vec::new();
                for blk in blocks {
                    let btype = blk.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match btype {
                        "text" | "input_text" => {
                            if let Some(t) = blk.get("text").and_then(|v| v.as_str()) {
                                text_parts.push_str(&t.replace(IMAGE_PLACEHOLDER, ""));
                            }
                        }
                        "image" | "image_url" | "input_image" => {
                            let one = parse_content_multimodal(Some(&JsonValue::Array(vec![blk.clone()])), raw_images)?;
                            text_parts.push_str(&one);
                        }
                        "thinking" => {
                            if let Some(t) = blk.get("thinking").and_then(|v| v.as_str()) {
                                if !thinking_parts.is_empty() { thinking_parts.push('\n'); }
                                thinking_parts.push_str(t);
                            }
                        }
                        "tool_use" => {
                            let fname = blk.get("name").and_then(|v| v.as_str()).unwrap_or("");
                            if !fname.is_empty() {
                                tool_calls_xml.push(qwen_format_tool_call_xml(fname, blk.get("input")));
                            }
                        }
                        "tool_result" => {
                            let mut ctext = parse_content_multimodal(blk.get("content"), raw_images)?;
                            if blk.get("is_error").and_then(|v| v.as_bool()) == Some(true)
                                && !ctext.starts_with("[Tool Error]")
                            {
                                ctext = format!("[Tool Error]\n{}", ctext);
                            }
                            tool_results.push(ctext);
                        }
                        _ => {}
                    }
                }
                for tr in tool_results {
                    msgs.push(("tool".into(), tr));
                }
                if role == "assistant" {
                    let mut formatted = if !thinking_parts.trim().is_empty() {
                        format!("<think>\n{}\n</think>\n\n{}", thinking_parts.trim(), text_parts)
                    } else {
                        text_parts
                    };
                    for (ti, xml) in tool_calls_xml.into_iter().enumerate() {
                        if ti == 0 {
                            if !formatted.trim().is_empty() { formatted.push_str("\n\n"); }
                        } else {
                            formatted.push('\n');
                        }
                        formatted.push_str(&xml);
                    }
                    if !formatted.is_empty() {
                        msgs.push((role, formatted));
                    }
                } else if !text_parts.is_empty() {
                    msgs.push((role, text_parts));
                }
            } else {
                let content = parse_content_multimodal(item.get("content"), raw_images)?;
                msgs.push((role, content));
            }
        }
    }
    Ok(msgs)
}

fn qwen_is_long_artifact_prompt(msgs: &[(String, String)]) -> bool {
    let Some((_, last_user)) = msgs.iter().rev().find(|(r, _)| r == "user") else {
        return false;
    };
    let lc = last_user.to_ascii_lowercase();
    lc.contains("<svg")
        || lc.contains("svg")
        || lc.contains("pelican")
        || lc.contains("html")
        || lc.contains("webpage")
        || lc.contains("website")
        || lc.contains("canvas")
        || lc.contains("diagram")
        || last_user.contains("矢量图")
        || last_user.contains("网页")
}

fn extract_response_format_hint(req: &JsonValue) -> Option<String> {
    let rf = req.get("response_format")?;
    let rtype = rf.get("type").and_then(|v| v.as_str())?;
    match rtype {
        "json_object" => Some("You MUST output ONLY a single valid JSON object with no markdown code fences or extra text.".into()),
        "json_schema" => {
            let schema_str = rf
                .get("json_schema")
                .and_then(|js| js.get("schema").or(Some(js)))
                .map(|s| s.to_json_string())
                .unwrap_or_default();
            if schema_str.is_empty() {
                Some("You MUST output ONLY a single valid JSON object matching the requested schema with no markdown code fences or extra text.".into())
            } else {
                Some(format!(
                    "You MUST output ONLY valid JSON strictly conforming to this JSON Schema (no markdown code fences or extra text):\n{}",
                    schema_str
                ))
            }
        }
        _ => None,
    }
}

fn handle_openai_chat(stream: &mut TcpStream, body_str: &str, h: &ServerHandle) -> std::io::Result<()> {
    if h.pressure.is_emergency() {
        return write_json_retry_after(stream, 503, 2, &json_err("Server host memory pressure critical; retry shortly"));
    }
    let Ok(req) = JsonValue::parse(body_str) else {
        return write_json(stream, 400, &json_err("Invalid JSON body"));
    };
    let is_stream = req.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let include_usage = req
        .get("stream_options")
        .and_then(|so| so.get("include_usage"))
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let mut params = SamplingParams::default();
    let live_cv = f32::from_bits(h.cv_scale_bits.load(Ordering::Relaxed));
    let (resp_model, dual_cv) = resolve_dual_model_cv(
        req.get("model").and_then(|x| x.as_str()),
        &h.model_name,
        live_cv,
    );
    params.control_vector_scale = dual_cv;
    if let Some(t) = req.get("temperature").and_then(|x| x.as_f64()) { params.temperature = t as f32; }
    if let Some(p) = req.get("top_p").and_then(|x| x.as_f64()) { params.top_p = p as f32; }
    if let Some(k) = req.get("top_k").and_then(|x| x.as_u64()) { params.top_k = k as usize; }
    match extract_optional_max_tokens(&req) {
        Ok(Some(m)) => params.max_tokens = m,
        Ok(None) => {}
        Err(msg) => return write_json(stream, 400, &json_err(msg)),
    }
    params.seed = req.get("seed").and_then(|x| x.as_u64()).unwrap_or_else(next_request_seed);
    if let Some(cv) = req.get("control_vector_scale").and_then(|x| x.as_f64()) {
        params.control_vector_scale = Some(cv as f32);
    }

    let effort_str = qwen_resolve_effort(&req);
    let enable_thinking = hy41_resolve_enable_thinking(&req);
    let explicit_tb = req
        .get("thinking_budget")
        .and_then(|x| x.as_u64())
        .or_else(|| req.get("chat_template_kwargs").and_then(|kw| kw.get("thinking_budget")).and_then(|x| x.as_u64()))
        .or_else(|| req.get("thinking").and_then(|th| th.get("budget_tokens")).and_then(|x| x.as_u64()))
        .unwrap_or(0) as usize;
    params.stop_strings = parse_stop_strings(req.get("stop"));

    let (tools_json, tool_hint) = extract_openai_tools_json(&req);
    let has_tools = !tools_json.is_empty();
    let allowed_tools = extract_tool_names_from_json(&tools_json);
    let param_schemas = extract_tool_param_schemas(&tools_json);
    let explicit_empty_tools = req.get("tool_choice").and_then(|v| v.as_str()) == Some("none")
        || req.get("tools").and_then(|v| v.as_array()).map(|a| a.is_empty()).unwrap_or(false);

    let mut msgs: Vec<(String, String)> = Vec::new();
    let mut raw_images = Vec::new();
    if let Some(arr) = req.get("messages").and_then(|x| x.as_array()) {
        for item in arr {
            let raw_role = item.get("role").and_then(|x| x.as_str()).unwrap_or("user");
            // OpenAI Codex / Agents SDK / Cursor send `"developer"` — normalize to `"system"` per Qwen3.8 GGUF template
            let role = if raw_role == "developer" { "system".to_string() } else { raw_role.to_string() };
            let mut content = match parse_content_multimodal(item.get("content"), &mut raw_images) {
                Ok(c) => c,
                Err(e) => return write_json(stream, 400, &json_err(&e)),
            };
            if role == "assistant" {
                let rc = item
                    .get("reasoning_content")
                    .or_else(|| item.get("reasoning"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .trim();
                let mut formatted = if !rc.is_empty() {
                    format!("<think>\n{}\n</think>\n\n{}", rc, content)
                } else {
                    content
                };
                if let Some(tc_arr) = item.get("tool_calls").and_then(|x| x.as_array()) {
                    let mut emitted = 0usize;
                    for tc in tc_arr {
                        let fobj = tc.get("function").unwrap_or(tc);
                        let fname = fobj.get("name").and_then(|x| x.as_str()).unwrap_or("");
                        if fname.is_empty() { continue; }
                        if emitted == 0 {
                            if !formatted.trim().is_empty() { formatted.push_str("\n\n"); }
                        } else {
                            formatted.push('\n');
                        }
                        formatted.push_str(&qwen_format_tool_call_xml(fname, fobj.get("arguments")));
                        emitted += 1;
                    }
                }
                content = formatted;
            }
            if role == "system" && msgs.last().map(|(r, _)| r.as_str()) == Some("system") {
                let prev = &mut msgs.last_mut().unwrap().1;
                if !content.trim().is_empty() {
                    if !prev.trim().is_empty() { prev.push('\n'); }
                    prev.push_str(&content);
                }
            } else {
                msgs.push((role, content));
            }
        }
    }
    if msgs.is_empty() {
        return write_json(stream, 400, &json_err("messages must be a non-empty array"));
    }
    let long_artifact = qwen_is_long_artifact_prompt(&msgs);
    if !enable_thinking {
        params.thinking_budget = 0;
    } else {
        params.thinking_budget = qwen_thinking_budget(explicit_tb, params.max_tokens, long_artifact);
    }

    // Instant fast-400 reject on multi-MB over-context text prompts (avoids multi-second BPE)
    let total_text_bytes: usize = msgs.iter().map(|(_, c)| c.len()).sum();
    if raw_images.is_empty() && total_text_bytes > h.max_ctx.saturating_mul(48) {
        let est_toks = (total_text_bytes / 4).max(h.max_ctx + 1);
        return write_json(
            stream,
            400,
            &json_err(&format!(
                "Prompt length ~{} tokens ({} bytes) exceeds context limit {}",
                est_toks, total_text_bytes, h.max_ctx
            )),
        );
    }

    let blocked_loop_calls = qwen_prepare_messages(
        &mut msgs,
        enable_thinking,
        &effort_str,
        &tools_json,
        tool_hint,
        extract_response_format_hint(&req),
        explicit_empty_tools,
        &allowed_tools,
        &param_schemas,
    );

    let _guard = ActiveReqGuard::enter(&h.metrics);
    let req_max_tokens = params.max_tokens;
    let (tx, rx) = mpsc::channel();
    if h.req_tx.send(BatchRequest {
        prompt_tokens: Vec::new(),
        chat_messages: Some(msgs),
        raw_images,
        image_embeds: None,
        enable_thinking,
        mrope_pos_thw: None,
        mrope_pos_delta: 0,
        params,
        reply_tx: tx,
    }).is_err() {
        h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
        return write_json(stream, 503, &json_err("Scheduler unavailable"));
    }

    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let req_id = format!("chatcmpl-qd-{}", now);
    let first_ev = match rx.recv() {
        Ok(BatchStreamEvent::Error(e)) => {
            h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
            let code = if e.contains("Context") || e.contains("Prompt") || e.contains("exceed") || e.contains("Vision") || e.contains("Image") {
                400
            } else {
                500
            };
            return write_json(stream, code, &json_err(&e));
        }
        Ok(ev) => ev,
        Err(_) => {
            h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
            return write_json(stream, 503, &json_err("Scheduler closed channel"));
        }
    };
    if is_stream {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        stream.write_all(hdr.as_bytes())?;
        stream.flush()?;

        let mut in_think = enable_thinking;
        let mut trim_after_think = false;
        let mut pending_buf = String::new();
        let mut tc_buf = String::new();
        let mut in_tool_buf = false;
        let mut emitted_tool_calls = false;
        let mut sent_role = false;
        let emit_delta_obj = |st: &mut TcpStream, mut delta: BTreeMap<String, JsonValue>, role_flag: &mut bool| -> bool {
            if !*role_flag {
                delta.insert("role".into(), JsonValue::String("assistant".into()));
                *role_flag = true;
            }
            let mut choice = BTreeMap::new();
            choice.insert("index".into(), JsonValue::Number(0.0));
            choice.insert("delta".into(), JsonValue::Object(delta));
            choice.insert("finish_reason".into(), JsonValue::Null);
            let mut root = BTreeMap::new();
            root.insert("id".into(), JsonValue::String(req_id.clone()));
            root.insert("object".into(), JsonValue::String("chat.completion.chunk".into()));
            root.insert("created".into(), JsonValue::Number(now as f64));
            root.insert("model".into(), JsonValue::String(resp_model.clone()));
            root.insert("choices".into(), JsonValue::Array(vec![JsonValue::Object(choice)]));
            let line = format!("data: {}\n\n", JsonValue::Object(root).to_json_string());
            st.write_all(line.as_bytes()).is_ok() && st.flush().is_ok()
        };
        let emit_delta = |st: &mut TcpStream, field: &str, txt: &str, role_flag: &mut bool| -> bool {
            if txt.is_empty() { return true; }
            let mut delta = BTreeMap::new();
            delta.insert(field.into(), JsonValue::String(txt.to_string()));
            emit_delta_obj(st, delta, role_flag)
        };
        let mut push_content_piece = |st: &mut TcpStream, txt: &str, role_flag: &mut bool| -> bool {
            if txt.is_empty() { return true; }
            if !has_tools {
                return emit_delta(st, "content", txt, role_flag);
            }
            tc_buf.push_str(txt);
            if !in_tool_buf {
                if let Some(pos) = tc_buf.find("<tool_call>") {
                    let pre = tc_buf[..pos].trim_end_matches(['\r', '\n']).to_string();
                    tc_buf.drain(..pos);
                    in_tool_buf = true;
                    if !emit_delta(st, "content", &pre, role_flag) { return false; }
                } else if tc_buf.len() > 11 {
                    let mut cut = tc_buf.len() - 11;
                    while cut > 0 && !tc_buf.is_char_boundary(cut) { cut -= 1; }
                    if cut > 0 {
                        let safe: String = tc_buf.drain(..cut).collect();
                        if !emit_delta(st, "content", &safe, role_flag) { return false; }
                    }
                }
            }
            true
        };

        for ev in std::iter::once(first_ev).chain(rx.into_iter()) {
            match ev {
                BatchStreamEvent::Admitted => {}
                BatchStreamEvent::Token(chunk) => {
                    if in_think {
                        pending_buf.push_str(&chunk);
                        if let Some(end_idx) = pending_buf.find("</think>") {
                            let r_part = pending_buf[..end_idx].to_string();
                            let c_part = pending_buf[end_idx + 8..].trim_start_matches(['\r', '\n']).to_string();
                            pending_buf.clear();
                            in_think = false;
                            trim_after_think = c_part.is_empty();
                            if !emit_delta(stream, "reasoning_content", &r_part, &mut sent_role) { return Ok(()); }
                            if !push_content_piece(stream, &c_part, &mut sent_role) { return Ok(()); }
                        } else if pending_buf.len() > 8 {
                            let mut cut = pending_buf.len() - 8;
                            while cut > 0 && !pending_buf.is_char_boundary(cut) { cut -= 1; }
                            if cut > 0 {
                                let flush_r: String = pending_buf.drain(..cut).collect();
                                if !emit_delta(stream, "reasoning_content", &flush_r, &mut sent_role) { return Ok(()); }
                            }
                        }
                    } else {
                        let out = if trim_after_think {
                            let trimmed = chunk.trim_start_matches(['\r', '\n']);
                            if !trimmed.is_empty() { trim_after_think = false; }
                            trimmed
                        } else {
                            chunk.as_str()
                        };
                        if !push_content_piece(stream, out, &mut sent_role) { return Ok(()); }
                    }
                }
                BatchStreamEvent::Done(st) => {
                    if !pending_buf.is_empty() {
                        if in_think {
                            let _ = emit_delta(stream, "reasoning_content", &pending_buf, &mut sent_role);
                        } else {
                            let _ = push_content_piece(stream, &pending_buf, &mut sent_role);
                        }
                        pending_buf.clear();
                    }
                    if has_tools && !tc_buf.is_empty() {
                        let (vis, calls) = qwen_parse_tool_calls(&tc_buf, &allowed_tools, &param_schemas, &blocked_loop_calls);
                        if !vis.is_empty() {
                            let _ = emit_delta(stream, "content", &vis, &mut sent_role);
                        }
                        if !calls.is_empty() {
                            emitted_tool_calls = true;
                            for (idx, tc) in calls.into_iter().enumerate() {
                                if let JsonValue::Object(mut m) = tc {
                                    m.insert("index".into(), JsonValue::Number(idx as f64));
                                    let mut delta = BTreeMap::new();
                                    delta.insert("tool_calls".into(), JsonValue::Array(vec![JsonValue::Object(m)]));
                                    let _ = emit_delta_obj(stream, delta, &mut sent_role);
                                }
                            }
                        }
                        tc_buf.clear();
                    }
                    h.metrics.prompt_tokens_total.fetch_add(st.prompt_tokens as u64, Ordering::Relaxed);
                    h.metrics.generation_tokens_total.fetch_add(st.generated_tokens as u64, Ordering::Relaxed);
                    let reason = if emitted_tool_calls {
                        "tool_calls"
                    } else if st.generated_tokens >= req_max_tokens {
                        "length"
                    } else {
                        "stop"
                    };
                    let mut choice = BTreeMap::new();
                    choice.insert("index".into(), JsonValue::Number(0.0));
                    choice.insert("delta".into(), JsonValue::Object(BTreeMap::new()));
                    choice.insert("finish_reason".into(), JsonValue::String(reason.into()));
                    let mut root = BTreeMap::new();
                    root.insert("id".into(), JsonValue::String(req_id.clone()));
                    root.insert("object".into(), JsonValue::String("chat.completion.chunk".into()));
                    root.insert("created".into(), JsonValue::Number(now as f64));
                    root.insert("model".into(), JsonValue::String(resp_model.clone()));
                    root.insert("choices".into(), JsonValue::Array(vec![JsonValue::Object(choice)]));
                    if include_usage {
                        let mut usage = BTreeMap::new();
                        usage.insert("prompt_tokens".into(), JsonValue::Number(st.prompt_tokens as f64));
                        usage.insert("completion_tokens".into(), JsonValue::Number(st.generated_tokens as f64));
                        usage.insert("total_tokens".into(), JsonValue::Number((st.prompt_tokens + st.generated_tokens) as f64));
                        root.insert("usage".into(), JsonValue::Object(usage));
                    }
                    let fin_line = format!("data: {}\n\ndata: [DONE]\n\n", JsonValue::Object(root).to_json_string());
                    let _ = stream.write_all(fin_line.as_bytes());
                    let _ = stream.flush();
                    break;
                }
                BatchStreamEvent::Error(e) => {
                    h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
                    let err_line = format!("data: {}\n\ndata: [DONE]\n\n", json_err(&e));
                    let _ = stream.write_all(err_line.as_bytes());
                    let _ = stream.flush();
                    break;
                }
            }
        }
        Ok(())
    } else {
        let mut full_text = String::new();
        let mut prompt_toks = 0usize;
        let mut gen_toks = 0usize;
        for ev in std::iter::once(first_ev).chain(rx.into_iter()) {
            match ev {
                BatchStreamEvent::Admitted => {}
                BatchStreamEvent::Token(s) => full_text.push_str(&s),
                BatchStreamEvent::Done(st) => {
                    prompt_toks = st.prompt_tokens;
                    gen_toks = st.generated_tokens;
                    h.metrics.prompt_tokens_total.fetch_add(prompt_toks as u64, Ordering::Relaxed);
                    h.metrics.generation_tokens_total.fetch_add(gen_toks as u64, Ordering::Relaxed);
                    break;
                }
                BatchStreamEvent::Error(e) => {
                    h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
                    return write_json(stream, 500, &json_err(&e));
                }
            }
        }
        let (reasoning_opt, raw_content) = qwen_split_thinking(&full_text, enable_thinking);
        let (clean_content, tool_calls) = qwen_parse_tool_calls(&raw_content, &allowed_tools, &param_schemas, &blocked_loop_calls);
        let reason = if !tool_calls.is_empty() {
            "tool_calls"
        } else if gen_toks >= req_max_tokens {
            "length"
        } else {
            "stop"
        };
        let mut msg = BTreeMap::new();
        msg.insert("role".into(), JsonValue::String("assistant".into()));
        if !tool_calls.is_empty() && clean_content.is_empty() {
            msg.insert("content".into(), JsonValue::Null);
        } else {
            msg.insert("content".into(), JsonValue::String(clean_content));
        }
        if let Some(rc) = reasoning_opt {
            msg.insert("reasoning_content".into(), JsonValue::String(rc));
        }
        if !tool_calls.is_empty() {
            msg.insert("tool_calls".into(), JsonValue::Array(tool_calls));
        }
        let mut choice = BTreeMap::new();
        choice.insert("index".into(), JsonValue::Number(0.0));
        choice.insert("message".into(), JsonValue::Object(msg));
        choice.insert("finish_reason".into(), JsonValue::String(reason.into()));
        let mut usage = BTreeMap::new();
        usage.insert("prompt_tokens".into(), JsonValue::Number(prompt_toks as f64));
        usage.insert("completion_tokens".into(), JsonValue::Number(gen_toks as f64));
        usage.insert("total_tokens".into(), JsonValue::Number((prompt_toks + gen_toks) as f64));
        let mut root = BTreeMap::new();
        root.insert("id".into(), JsonValue::String(req_id));
        root.insert("object".into(), JsonValue::String("chat.completion".into()));
        root.insert("created".into(), JsonValue::Number(now as f64));
        root.insert("model".into(), JsonValue::String(resp_model));
        root.insert("choices".into(), JsonValue::Array(vec![JsonValue::Object(choice)]));
        root.insert("usage".into(), JsonValue::Object(usage));
        write_json(stream, 200, &JsonValue::Object(root).to_json_string())
    }
}

fn handle_anthropic_messages(stream: &mut TcpStream, body_str: &str, h: &ServerHandle) -> std::io::Result<()> {
    if h.pressure.is_emergency() {
        return write_json_retry_after(stream, 503, 2, &json_err("Server host memory pressure critical; retry shortly"));
    }
    let Ok(req) = JsonValue::parse(body_str) else {
        return write_json(stream, 400, &json_err("Invalid JSON body"));
    };
    let is_stream = req.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let mut params = SamplingParams::default();
    let live_cv = f32::from_bits(h.cv_scale_bits.load(Ordering::Relaxed));
    let (resp_model, dual_cv) = resolve_dual_model_cv(
        req.get("model").and_then(|x| x.as_str()),
        &h.model_name,
        live_cv,
    );
    params.control_vector_scale = dual_cv;
    if let Some(t) = req.get("temperature").and_then(|x| x.as_f64()) { params.temperature = t as f32; }
    if let Some(p) = req.get("top_p").and_then(|x| x.as_f64()) { params.top_p = p as f32; }
    if let Some(k) = req.get("top_k").and_then(|x| x.as_u64()) { params.top_k = k as usize; }
    params.seed = req.get("seed").and_then(|x| x.as_u64()).unwrap_or_else(next_request_seed);
    if let Some(m) = req.get("max_tokens").and_then(|x| x.as_u64()) {
        if m == 0 {
            return write_json(stream, 400, &json_err("max_tokens must be >= 1"));
        }
        params.max_tokens = m as usize;
    }
    let effort_str = qwen_resolve_effort(&req);
    let enable_thinking = hy41_resolve_enable_thinking(&req);
    let explicit_tb = req
        .get("thinking")
        .and_then(|th| th.get("budget_tokens"))
        .and_then(|x| x.as_u64())
        .or_else(|| req.get("thinking_budget").and_then(|x| x.as_u64()))
        .or_else(|| req.get("chat_template_kwargs").and_then(|kw| kw.get("thinking_budget")).and_then(|x| x.as_u64()))
        .unwrap_or(0) as usize;
    params.stop_strings = parse_stop_strings(req.get("stop_sequences"));

    let (tools_json, tool_hint) = extract_anthropic_tools_json(&req);
    let has_tools = !tools_json.is_empty();
    let allowed_tools = extract_tool_names_from_json(&tools_json);
    let param_schemas = extract_tool_param_schemas(&tools_json);
    let explicit_empty_tools = req
        .get("tool_choice")
        .and_then(|tc| tc.get("type").and_then(|t| t.as_str()).or_else(|| tc.as_str()))
        == Some("none")
        || req.get("tools").and_then(|v| v.as_array()).map(|a| a.is_empty()).unwrap_or(false);

    let mut raw_images = Vec::new();
    let mut msgs = match parse_anthropic_qwen_messages(&req, &mut raw_images) {
        Ok(m) => m,
        Err(e) => return write_json(stream, 400, &json_err(&e)),
    };
    if msgs.is_empty() {
        return write_json(stream, 400, &json_err("messages must be a non-empty array"));
    }
    let long_artifact = qwen_is_long_artifact_prompt(&msgs);
    if !enable_thinking {
        params.thinking_budget = 0;
    } else {
        params.thinking_budget = qwen_thinking_budget(explicit_tb, params.max_tokens, long_artifact);
    }

    let blocked_loop_calls = qwen_prepare_messages(
        &mut msgs,
        enable_thinking,
        &effort_str,
        &tools_json,
        tool_hint,
        extract_response_format_hint(&req),
        explicit_empty_tools,
        &allowed_tools,
        &param_schemas,
    );
    let total_text_bytes: usize = msgs.iter().map(|(_, c)| c.len()).sum();
    if raw_images.is_empty() && total_text_bytes > h.max_ctx.saturating_mul(48) {
        let est_toks = (total_text_bytes / 4).max(h.max_ctx + 1);
        return write_json(
            stream,
            400,
            &json_err(&format!(
                "Prompt length ~{} tokens ({} bytes) exceeds context limit {}",
                est_toks, total_text_bytes, h.max_ctx
            )),
        );
    }

    let _guard = ActiveReqGuard::enter(&h.metrics);
    let req_max_tokens = params.max_tokens;
    let (tx, rx) = mpsc::channel();
    if h.req_tx.send(BatchRequest {
        prompt_tokens: Vec::new(),
        chat_messages: Some(msgs),
        raw_images,
        image_embeds: None,
        enable_thinking,
        mrope_pos_thw: None,
        mrope_pos_delta: 0,
        params,
        reply_tx: tx,
    }).is_err() {
        h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
        return write_json(stream, 503, &json_err("Scheduler unavailable"));
    }

    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let msg_id = format!("msg_qd_{}", now);
    let first_ev = match rx.recv() {
        Ok(BatchStreamEvent::Error(e)) => {
            h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
            let code = if e.contains("Context") || e.contains("Prompt") || e.contains("exceed") || e.contains("Vision") || e.contains("Image") {
                400
            } else {
                500
            };
            return write_json(stream, code, &json_err(&e));
        }
        Ok(ev) => ev,
        Err(_) => {
            h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
            return write_json(stream, 503, &json_err("Scheduler closed channel"));
        }
    };
    if is_stream {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        stream.write_all(hdr.as_bytes())?;
        let start_ev = format!(
            "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[],\"stop_reason\":null,\"usage\":{{\"input_tokens\":0,\"output_tokens\":0}}}}}}\n\n",
            JsonValue::String(msg_id).to_json_string(),
            JsonValue::String(resp_model.clone()).to_json_string()
        );
        stream.write_all(start_ev.as_bytes())?;
        stream.flush()?;

        let mut in_think = enable_thinking;
        let mut block_idx: usize = 0;
        let mut active_block: Option<&'static str> = None; // Some("thinking") | Some("text")
        let mut trim_after_think = false;
        let mut pending_buf = String::new();
        let mut tc_buf = String::new();
        let mut in_tool_buf = false;
        let mut emitted_tool_calls = false;

        let ensure_block = |st: &mut TcpStream, kind: &'static str, cur: &mut Option<&'static str>, idx: &mut usize| -> bool {
            if *cur == Some(kind) {
                return true;
            }
            if cur.is_some() {
                let stop_s = format!(
                    "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{}}}\n\n",
                    *idx
                );
                if st.write_all(stop_s.as_bytes()).is_err() { return false; }
                *idx += 1;
            }
            let blk_json = if kind == "thinking" {
                r#"{"type":"thinking","thinking":""}"#
            } else {
                r#"{"type":"text","text":""}"#
            };
            let start_s = format!(
                "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{}}}\n\n",
                *idx, blk_json
            );
            if st.write_all(start_s.as_bytes()).is_err() || st.flush().is_err() { return false; }
            *cur = Some(kind);
            true
        };
        let emit_anth_delta = |st: &mut TcpStream, kind: &'static str, dtype: &str, key: &str, txt: &str, cur: &mut Option<&'static str>, idx: &mut usize| -> bool {
            if txt.is_empty() { return true; }
            if !ensure_block(st, kind, cur, idx) { return false; }
            let mut delta = BTreeMap::new();
            delta.insert("type".into(), JsonValue::String(dtype.into()));
            delta.insert(key.into(), JsonValue::String(txt.to_string()));
            let mut root = BTreeMap::new();
            root.insert("type".into(), JsonValue::String("content_block_delta".into()));
            root.insert("index".into(), JsonValue::Number(*idx as f64));
            root.insert("delta".into(), JsonValue::Object(delta));
            let line = format!("event: content_block_delta\ndata: {}\n\n", JsonValue::Object(root).to_json_string());
            st.write_all(line.as_bytes()).is_ok() && st.flush().is_ok()
        };
        let mut push_anth_text = |st: &mut TcpStream, txt: &str, cur: &mut Option<&'static str>, idx: &mut usize| -> bool {
            if txt.is_empty() { return true; }
            if !has_tools {
                return emit_anth_delta(st, "text", "text_delta", "text", txt, cur, idx);
            }
            tc_buf.push_str(txt);
            if !in_tool_buf {
                if let Some(pos) = tc_buf.find("<tool_call>") {
                    let pre = tc_buf[..pos].trim_end_matches(['\r', '\n']).to_string();
                    tc_buf.drain(..pos);
                    in_tool_buf = true;
                    if !emit_anth_delta(st, "text", "text_delta", "text", &pre, cur, idx) { return false; }
                } else if tc_buf.len() > 11 {
                    let mut cut = tc_buf.len() - 11;
                    while cut > 0 && !tc_buf.is_char_boundary(cut) { cut -= 1; }
                    if cut > 0 {
                        let safe: String = tc_buf.drain(..cut).collect();
                        if !emit_anth_delta(st, "text", "text_delta", "text", &safe, cur, idx) { return false; }
                    }
                }
            }
            true
        };

        for ev in std::iter::once(first_ev).chain(rx.into_iter()) {
            match ev {
                BatchStreamEvent::Admitted => {}
                BatchStreamEvent::Token(chunk) => {
                    if in_think {
                        pending_buf.push_str(&chunk);
                        if let Some(end_idx) = pending_buf.find("</think>") {
                            let r_part = pending_buf[..end_idx].to_string();
                            let c_part = pending_buf[end_idx + 8..].trim_start_matches(['\r', '\n']).to_string();
                            pending_buf.clear();
                            if !emit_anth_delta(stream, "thinking", "thinking_delta", "thinking", &r_part, &mut active_block, &mut block_idx) { return Ok(()); }
                            in_think = false;
                            trim_after_think = c_part.is_empty();
                            if !push_anth_text(stream, &c_part, &mut active_block, &mut block_idx) { return Ok(()); }
                        } else if pending_buf.len() > 8 {
                            let mut cut = pending_buf.len() - 8;
                            while cut > 0 && !pending_buf.is_char_boundary(cut) { cut -= 1; }
                            if cut > 0 {
                                let flush_r: String = pending_buf.drain(..cut).collect();
                                if !emit_anth_delta(stream, "thinking", "thinking_delta", "thinking", &flush_r, &mut active_block, &mut block_idx) { return Ok(()); }
                            }
                        }
                    } else {
                        let out = if trim_after_think {
                            let trimmed = chunk.trim_start_matches(['\r', '\n']);
                            if !trimmed.is_empty() { trim_after_think = false; }
                            trimmed
                        } else {
                            chunk.as_str()
                        };
                        if !push_anth_text(stream, out, &mut active_block, &mut block_idx) { return Ok(()); }
                    }
                }
                BatchStreamEvent::Done(st) => {
                    if !pending_buf.is_empty() {
                        if in_think {
                            let _ = emit_anth_delta(stream, "thinking", "thinking_delta", "thinking", &pending_buf, &mut active_block, &mut block_idx);
                        } else {
                            let _ = push_anth_text(stream, &pending_buf, &mut active_block, &mut block_idx);
                        }
                        pending_buf.clear();
                    }
                    let mut parsed_calls = Vec::new();
                    if has_tools && !tc_buf.is_empty() {
                        let (vis, calls) = qwen_parse_tool_calls_parsed(&tc_buf, &allowed_tools, &param_schemas);
                        let (vis, calls) = qwen_apply_tool_loop_guard(vis, calls, &blocked_loop_calls);
                        if !vis.is_empty() {
                            let _ = emit_anth_delta(stream, "text", "text_delta", "text", &vis, &mut active_block, &mut block_idx);
                        }
                        parsed_calls = calls;
                        tc_buf.clear();
                    }
                    if active_block.is_some() {
                        let stop_s = format!(
                            "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{}}}\n\n",
                            block_idx
                        );
                        let _ = stream.write_all(stop_s.as_bytes());
                        block_idx += 1;
                    }
                    if !parsed_calls.is_empty() {
                        emitted_tool_calls = true;
                        for (ti, tc) in parsed_calls.iter().enumerate() {
                            let tid = format!("toolu_qd_{}_{}", now, ti);
                            let ev_s = format!(
                                "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{{}}}}}}\n\nevent: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}\n\nevent: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{}}}\n\n",
                                block_idx,
                                JsonValue::String(tid).to_json_string(),
                                JsonValue::String(tc.name.clone()).to_json_string(),
                                block_idx,
                                JsonValue::String(tc.args_json.clone()).to_json_string(),
                                block_idx,
                            );
                            let _ = stream.write_all(ev_s.as_bytes());
                            block_idx += 1;
                        }
                    }
                    h.metrics.prompt_tokens_total.fetch_add(st.prompt_tokens as u64, Ordering::Relaxed);
                    h.metrics.generation_tokens_total.fetch_add(st.generated_tokens as u64, Ordering::Relaxed);
                    let stop_reason = if emitted_tool_calls {
                        "tool_use"
                    } else if st.generated_tokens >= req_max_tokens {
                        "max_tokens"
                    } else {
                        "end_turn"
                    };
                    let fin = format!(
                        "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{}\"}},\"usage\":{{\"input_tokens\":{},\"output_tokens\":{}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
                        stop_reason, st.prompt_tokens, st.generated_tokens
                    );
                    let _ = stream.write_all(fin.as_bytes());
                    let _ = stream.flush();
                    break;
                }
                BatchStreamEvent::Error(e) => {
                    h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
                    let err_ev = format!("event: error\ndata: {}\n\n", json_err(&e));
                    let _ = stream.write_all(err_ev.as_bytes());
                    let _ = stream.flush();
                    break;
                }
            }
        }
        return Ok(());
    }

    let mut full_text = String::new();
    let mut prompt_toks = 0usize;
    let mut gen_toks = 0usize;
    for ev in std::iter::once(first_ev).chain(rx.into_iter()) {
        match ev {
            BatchStreamEvent::Admitted => {}
            BatchStreamEvent::Token(s) => full_text.push_str(&s),
            BatchStreamEvent::Done(st) => {
                prompt_toks = st.prompt_tokens;
                gen_toks = st.generated_tokens;
                h.metrics.prompt_tokens_total.fetch_add(prompt_toks as u64, Ordering::Relaxed);
                h.metrics.generation_tokens_total.fetch_add(gen_toks as u64, Ordering::Relaxed);
                break;
            }
            BatchStreamEvent::Error(e) => {
                h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
                return write_json(stream, 500, &json_err(&e));
            }
        }
    }

    let (reasoning_opt, raw_text) = qwen_split_thinking(&full_text, enable_thinking);
    let (clean_text, parsed_calls) = if has_tools {
        let (vis, calls) = qwen_parse_tool_calls_parsed(&raw_text, &allowed_tools, &param_schemas);
        qwen_apply_tool_loop_guard(vis, calls, &blocked_loop_calls)
    } else {
        (raw_text, Vec::new())
    };
    let stop_reason = if !parsed_calls.is_empty() {
        "tool_use"
    } else if gen_toks >= req_max_tokens {
        "max_tokens"
    } else {
        "end_turn"
    };
    let mut blocks = Vec::new();
    if let Some(rc) = reasoning_opt {
        let mut tblk = BTreeMap::new();
        tblk.insert("type".into(), JsonValue::String("thinking".into()));
        tblk.insert("thinking".into(), JsonValue::String(rc));
        blocks.push(JsonValue::Object(tblk));
    }
    if !clean_text.is_empty() || (parsed_calls.is_empty() && blocks.is_empty()) {
        let mut blk = BTreeMap::new();
        blk.insert("type".into(), JsonValue::String("text".into()));
        blk.insert("text".into(), JsonValue::String(clean_text));
        blocks.push(JsonValue::Object(blk));
    }
    for (ti, tc) in parsed_calls.iter().enumerate() {
        let mut blk = BTreeMap::new();
        blk.insert("type".into(), JsonValue::String("tool_use".into()));
        blk.insert("id".into(), JsonValue::String(format!("toolu_qd_{}_{}", now, ti)));
        blk.insert("name".into(), JsonValue::String(tc.name.clone()));
        blk.insert("input".into(), tc.args_obj.clone());
        blocks.push(JsonValue::Object(blk));
    }
    let mut usage = BTreeMap::new();
    usage.insert("input_tokens".into(), JsonValue::Number(prompt_toks as f64));
    usage.insert("output_tokens".into(), JsonValue::Number(gen_toks as f64));
    let mut root = BTreeMap::new();
    root.insert("id".into(), JsonValue::String(msg_id));
    root.insert("type".into(), JsonValue::String("message".into()));
    root.insert("role".into(), JsonValue::String("assistant".into()));
    root.insert("model".into(), JsonValue::String(resp_model));
    root.insert("content".into(), JsonValue::Array(blocks));
    root.insert("stop_reason".into(), JsonValue::String(stop_reason.into()));
    root.insert("usage".into(), JsonValue::Object(usage));
    write_json(stream, 200, &JsonValue::Object(root).to_json_string())
}

fn write_json_retry_after(stream: &mut TcpStream, status: u16, retry_secs: u64, body: &str) -> std::io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {} Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nRetry-After: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{}",
        status, body.len(), retry_secs, body
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn write_json(stream: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        414 => "URI Too Long",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let resp = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{}",
        status, reason, body.len(), body
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

enum Hy41SchedEvent {
    Admitted,
    Token(u32, String),
    Done(usize, usize, bool), // (prompt_tokens, generated_tokens, hit_length)
    Error(String),
}

struct Hy41SchedRequest {
    messages: Vec<Hy41ChatMessage>,
    tools_json: Vec<String>,
    images: Vec<RgbImage>,
    enable_thinking: bool,
    think_budget: usize,
    params: SamplingParams,
    reply_tx: Sender<Hy41SchedEvent>,
}

#[derive(Debug, Clone, PartialEq)]
struct ParsedHy41ToolCall {
    name: String,
    args_json: String,
    args_obj: JsonValue,
}

fn parse_hy41_tool_arg_value(raw: &str) -> JsonValue {
    let trimmed = raw.trim();
    if trimmed == "true" {
        return JsonValue::Bool(true);
    }
    if trimmed == "false" {
        return JsonValue::Bool(false);
    }
    if trimmed == "null" {
        return JsonValue::Null;
    }
    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (!trimmed.is_empty() && (trimmed.as_bytes()[0].is_ascii_digit() || trimmed.as_bytes()[0] == b'-'))
    {
        if let Ok(v) = JsonValue::parse(trimmed) {
            return v;
        }
    }
    JsonValue::String(raw.to_string())
}

fn parse_hy41_tool_calls_checked(raw: &str, allowed_names: Option<&[String]>) -> (String, Vec<ParsedHy41ToolCall>) {
    const TCS_OPEN: &str = "<tool_calls:opensource>";
    const TCS_CLOSE: &str = "</tool_calls:opensource>";
    const TC_OPEN: &str = "<tool_call:opensource>";
    const TC_CLOSE: &str = "</tool_call:opensource>";
    const AK_OPEN: &str = "<arg_key:opensource>";
    const AK_CLOSE: &str = "</arg_key:opensource>";
    const AV_OPEN: &str = "<arg_value:opensource>";
    const AV_CLOSE: &str = "</arg_value:opensource>";

    // Never parse/emit tool calls if an explicit empty allowlist was provided!
    if matches!(allowed_names, Some(list) if list.is_empty()) {
        return (raw.to_string(), Vec::new());
    }

    let first_tag = match (raw.find(TCS_OPEN), raw.find(TC_OPEN)) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let Some(start_idx) = first_tag else {
        return (raw.to_string(), Vec::new());
    };
    let prefix = raw[..start_idx].trim_end().to_string();
    let mut rest = &raw[start_idx..];
    if let Some(stripped) = rest.strip_prefix(TCS_OPEN) {
        rest = stripped;
    }
    if let Some(end_outer) = rest.find(TCS_CLOSE) {
        rest = &rest[..end_outer];
    }

    let mut calls = Vec::new();
    let mut cursor = rest;
    while let Some(ci) = cursor.find(TC_OPEN) {
        cursor = &cursor[ci + TC_OPEN.len()..];
        let Some(ei) = cursor.find(TC_CLOSE) else {
            // Incomplete / max_tokens-truncated tool call: NEVER emit a half-written command!
            break;
        };
        let body = &cursor[..ei];
        cursor = &cursor[ei + TC_CLOSE.len()..];
        let (name_raw, mut kv_rest) = if let Some(aki) = body.find(AK_OPEN) {
            (&body[..aki], &body[aki..])
        } else {
            (body, "")
        };
        let mut name = name_raw.trim().to_string();
        if name.is_empty() || name.contains('<') || name.contains('>') || name.chars().any(|c| c.is_whitespace()) {
            continue;
        }
        if let Some(allow) = allowed_names {
            if !allow.iter().any(|a| a == &name) {
                if let Some(stripped) = name.strip_prefix("functions.") {
                    if allow.iter().any(|a| a == stripped) {
                        name = stripped.to_string();
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
            }
        }
        let mut map = BTreeMap::new();
        while let Some(ks) = kv_rest.find(AK_OPEN) {
            kv_rest = &kv_rest[ks + AK_OPEN.len()..];
            let Some(ke) = kv_rest.find(AK_CLOSE) else { break; };
            let key = kv_rest[..ke].trim().to_string();
            kv_rest = &kv_rest[ke + AK_CLOSE.len()..];
            let Some(vs) = kv_rest.find(AV_OPEN) else { break; };
            kv_rest = &kv_rest[vs + AV_OPEN.len()..];
            let (val_str, next_rest) = if let Some(ve) = kv_rest.find(AV_CLOSE) {
                (&kv_rest[..ve], &kv_rest[ve + AV_CLOSE.len()..])
            } else {
                (kv_rest, "")
            };
            kv_rest = next_rest;
            if !key.is_empty() {
                map.insert(key, parse_hy41_tool_arg_value(val_str));
            }
        }
        let args_obj = JsonValue::Object(map);
        let args_json = args_obj.to_json_string();
        calls.push(ParsedHy41ToolCall { name, args_json, args_obj });
    }
    (prefix, calls)
}

fn extract_tool_names_from_json(tools_json: &[String]) -> Vec<String> {
    let mut names = Vec::with_capacity(tools_json.len());
    for tj in tools_json {
        if let Ok(v) = JsonValue::parse(tj) {
            if let Some(n) = v.get("name").and_then(|x| x.as_str()) {
                if !n.is_empty() {
                    names.push(n.to_string());
                }
            }
        }
    }
    names
}

fn json_tool_args_to_pairs(val: Option<&JsonValue>) -> Vec<(String, String)> {
    let Some(v) = val else { return Vec::new(); };
    let owned: Option<JsonValue> = if let Some(s) = v.as_str() {
        JsonValue::parse(s).ok()
    } else {
        None
    };
    let target = owned.as_ref().unwrap_or(v);
    let mut out = Vec::new();
    if let Some(obj) = target.as_object() {
        for (k, av) in obj {
            let s = match av {
                JsonValue::String(st) => st.clone(),
                other => other.to_json_string(),
            };
            out.push((k.clone(), s));
        }
    }
    out
}

fn extract_openai_tools_json(jv: &JsonValue) -> (Vec<String>, Option<String>) {
    let mut forced_hint: Option<String> = None;
    if let Some(tc) = jv.get("tool_choice") {
        if tc.as_str() == Some("none") {
            return (Vec::new(), None);
        } else if tc.as_str() == Some("required") {
            forced_hint = Some("You must call at least one provided tool to answer this request.".into());
        } else if let Some(fname) = tc
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str())
        {
            forced_hint = Some(format!("You must call the function `{}` to answer this request.", fname));
        }
    }
    let mut out = Vec::new();
    if let Some(arr) = jv.get("tools").and_then(|v| v.as_array()) {
        for tool in arr {
            let func = tool.get("function").unwrap_or(tool);
            if let Some(obj) = func.as_object() {
                let mut filtered = BTreeMap::new();
                for (k, v) in obj {
                    if k != "defer_loading" && k != "strict" {
                        filtered.insert(k.clone(), v.clone());
                    }
                }
                out.push(JsonValue::Object(filtered).to_json_string());
            }
        }
    }
    (out, forced_hint)
}

fn extract_anthropic_tools_json(jv: &JsonValue) -> (Vec<String>, Option<String>) {
    let mut forced_hint: Option<String> = None;
    if let Some(tc) = jv.get("tool_choice") {
        match tc.get("type").and_then(|v| v.as_str()) {
            Some("none") => return (Vec::new(), None),
            Some("any") => forced_hint = Some("You must call at least one provided tool to answer this request.".into()),
            Some("tool") => {
                if let Some(name) = tc.get("name").and_then(|v| v.as_str()) {
                    forced_hint = Some(format!("You must call the function `{}` to answer this request.", name));
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    if let Some(arr) = jv.get("tools").and_then(|v| v.as_array()) {
        for tool in arr {
            let Some(obj) = tool.as_object() else { continue; };
            let mut m = BTreeMap::new();
            if let Some(n) = obj.get("name") { m.insert("name".into(), n.clone()); }
            if let Some(d) = obj.get("description") { m.insert("description".into(), d.clone()); }
            if let Some(p) = obj.get("input_schema").or_else(|| obj.get("parameters")) {
                m.insert("parameters".into(), p.clone());
            }
            out.push(JsonValue::Object(m).to_json_string());
        }
    }
    (out, forced_hint)
}

fn parse_openai_hy41_messages(arr: &[JsonValue], raw_images: &mut Vec<RgbImage>) -> Result<Vec<Hy41ChatMessage>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
        let content = parse_content_multimodal(item.get("content"), raw_images)?;
        let reasoning = item
            .get("reasoning_content")
            .or_else(|| item.get("reasoning"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let tool_call_id = item.get("tool_call_id").and_then(|v| v.as_str()).map(|s| s.to_string());
        let mut tool_calls = Vec::new();
        if let Some(tcs) = item.get("tool_calls").and_then(|v| v.as_array()) {
            for (idx, tc) in tcs.iter().enumerate() {
                let id = tc.get("id").and_then(|v| v.as_str()).map(|s| s.to_string()).unwrap_or_else(|| format!("call_{}", idx));
                let func = tc.get("function").unwrap_or(tc);
                let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let args = json_tool_args_to_pairs(func.get("arguments"));
                if !name.is_empty() {
                    tool_calls.push(Hy41ChatToolCall { id, name, args });
                }
            }
        }
        out.push(Hy41ChatMessage { role, content, reasoning, tool_calls, tool_call_id });
    }
    Ok(out)
}

fn parse_anthropic_hy41_messages(jv: &JsonValue, raw_images: &mut Vec<RgbImage>) -> Result<Vec<Hy41ChatMessage>, String> {
    let mut out = Vec::new();
    if let Some(sys_val) = jv.get("system") {
        if let Some(sys_str) = sys_val.as_str() {
            if !sys_str.is_empty() {
                out.push(Hy41ChatMessage {
                    role: "system".into(),
                    content: sys_str.replace(IMAGE_PLACEHOLDER, ""),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                });
            }
        } else if let Some(sys_arr) = sys_val.as_array() {
            let mut joined = String::new();
            for blk in sys_arr {
                if let Some(t) = blk.get("text").and_then(|x| x.as_str()) {
                    if !joined.is_empty() { joined.push('\n'); }
                    joined.push_str(&t.replace(IMAGE_PLACEHOLDER, ""));
                }
            }
            if !joined.is_empty() {
                out.push(Hy41ChatMessage {
                    role: "system".into(),
                    content: joined,
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                });
            }
        }
    }
    if let Some(arr) = jv.get("messages").and_then(|v| v.as_array()) {
        for item in arr {
            let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
            if let Some(blocks) = item.get("content").and_then(|v| v.as_array()) {
                let mut text_parts = String::new();
                let mut tool_calls = Vec::new();
                let mut tool_results: Vec<Hy41ChatMessage> = Vec::new();
                for (bidx, blk) in blocks.iter().enumerate() {
                    let btype = blk.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match btype {
                        "text" => {
                            if let Some(t) = blk.get("text").and_then(|v| v.as_str()) {
                                text_parts.push_str(&t.replace(IMAGE_PLACEHOLDER, ""));
                            }
                        }
                        "image" | "image_url" => {
                            let one = parse_content_multimodal(Some(&JsonValue::Array(vec![blk.clone()])), raw_images)?;
                            text_parts.push_str(&one);
                        }
                        "tool_use" => {
                            let id = blk.get("id").and_then(|v| v.as_str()).map(|s| s.to_string()).unwrap_or_else(|| format!("toolu_{}", bidx));
                            let name = blk.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                            let args = json_tool_args_to_pairs(blk.get("input"));
                            if !name.is_empty() {
                                tool_calls.push(Hy41ChatToolCall { id, name, args });
                            }
                        }
                        "tool_result" => {
                            let cid = blk.get("tool_use_id").and_then(|v| v.as_str()).map(|s| s.to_string());
                            let ctext = parse_content_multimodal(blk.get("content"), raw_images)?;
                            tool_results.push(Hy41ChatMessage {
                                role: "tool".into(),
                                content: ctext,
                                reasoning: None,
                                tool_calls: Vec::new(),
                                tool_call_id: cid,
                            });
                        }
                        _ => {}
                    }
                }
                for tr in tool_results {
                    out.push(tr);
                }
                if !text_parts.is_empty() || !tool_calls.is_empty() {
                    out.push(Hy41ChatMessage {
                        role,
                        content: text_parts,
                        reasoning: None,
                        tool_calls,
                        tool_call_id: None,
                    });
                }
            } else {
                let content = parse_content_multimodal(item.get("content"), raw_images)?;
                out.push(Hy41ChatMessage {
                    role,
                    content,
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                });
            }
        }
    }
    Ok(out)
}

fn hy41_inject_no_tools_runtime_note(messages: &mut Vec<Hy41ChatMessage>, explicit_empty_tools: bool) {
    let sys_mentions_tools = messages.iter().any(|m| {
        if m.role != "system" {
            return false;
        }
        let low = m.content.to_ascii_lowercase();
        low.contains("pwsh")
            || low.contains("powershell")
            || low.contains("run_shell")
            || low.contains("tool_call")
            || low.contains("<tool")
            || low.contains("dsml")
            || low.contains("bash tool")
            || low.contains("shell tool")
            || low.contains("you have a tool")
            || low.contains("you have access to")
            || low.contains("available tool")
            || low.contains("call the tool")
            || low.contains("use the tool")
            || low.contains("use tool")
            || low.contains("execute command")
            || low.contains("run command")
            || low.contains("invoke tool")
            || low.contains("call function")
            || (low.contains("tool") && (low.contains("shell") || low.contains("bash") || low.contains("terminal") || low.contains("execute") || low.contains("command")))
            || m.content.contains("工具调用")
            || m.content.contains("调用工具")
            || m.content.contains("执行命令")
            || m.content.contains("终端工具")
    });
    if !explicit_empty_tools && !sys_mentions_tools {
        return;
    }
    const NOTE: &str = "\n\n[Runtime Note: No external tools or function-calling endpoints are attached to this session. Do NOT emit <tool_call> or DSML/XML markup, and do NOT claim to have executed any command or fabricate execution output. Clearly state that no executable tool is available in this session, and provide the command or script as plain text if helpful.]";
    if let Some(first) = messages.first_mut() {
        if first.role == "system" {
            first.content.push_str(NOTE);
            return;
        }
    }
    messages.insert(0, Hy41ChatMessage {
        role: "system".into(),
        content: NOTE.trim_start().to_string(),
        reasoning: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    });
}

fn inject_tool_choice_hint(messages: &mut Vec<Hy41ChatMessage>, hint: Option<String>) {
    let Some(h) = hint else { return; };
    if let Some(first) = messages.first_mut() {
        if first.role == "system" {
            if !first.content.is_empty() { first.content.push('\n'); }
            first.content.push_str(&h);
            return;
        }
    }
    messages.insert(0, Hy41ChatMessage {
        role: "system".into(),
        content: h,
        reasoning: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    });
}

struct Hy41ActiveSlot {
    slot_id: usize,
    pos: usize,
    next_tok: u32,
    prompt_tokens: usize,
    generated: usize,
    params: SamplingParams,
    rng: u64,
    utf8: StreamUtf8Decoder,
    stop_buf: String,
    guard: ThinkingGuard,
    think_fence_open: bool,
    think_fence_tail: String,
    think_markup_tail: String,
    skip_spec_once: bool,
    reply_tx: Sender<Hy41SchedEvent>,
}

/// Detect prompts requesting a long visual/markup artifact (SVG/HTML/webpage/canvas/diagram)
/// whose final deliverable needs ~3,000 tokens after `</think>` at `max_tokens <= 4096`.
fn hy41_is_long_artifact_prompt(messages: &[Hy41ChatMessage]) -> bool {
    let Some(last_user) = messages.iter().rev().find(|m| m.role == "user") else {
        return false;
    };
    let low = last_user.content.to_ascii_lowercase();
    let has_word = |w: &str| -> bool {
        let bytes = low.as_bytes();
        let wb = w.as_bytes();
        let mut i = 0usize;
        while i + wb.len() <= bytes.len() {
            if &bytes[i..i + wb.len()] == wb {
                let left_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
                let right_ok = i + wb.len() == bytes.len() || !bytes[i + wb.len()].is_ascii_alphanumeric();
                if left_ok && right_ok {
                    return true;
                }
            }
            i += 1;
        }
        false
    };
    has_word("svg")
        || has_word("html")
        || has_word("webpage")
        || has_word("website")
        || has_word("canvas")
        || low.contains("single html")
        || low.contains("complete html")
        || low.contains("矢量图")
        || low.contains("网页")
}

/// Dynamic in-think safety net: if a `<= 4096` request begins drafting `<svg` or `<!doctype html`
/// inside `<think:opensource>`, tighten `think_budget` to `1024` so the full markup never truncates!
fn hy41_check_in_think_markup(guard: &mut ThinkingGuard, tail: &mut String, piece: &str, max_tokens: usize) {
    if !guard.in_think || max_tokens > 4096 || guard.think_budget <= 1024 || piece.is_empty() {
        return;
    }
    tail.push_str(&piece.to_ascii_lowercase());
    if tail.contains("<svg") || tail.contains("<!doctype") || tail.contains("<html") {
        guard.think_budget = guard.think_budget.min(1024);
    }
    if tail.len() > 24 {
        let mut cut = tail.len() - 16;
        while cut < tail.len() && !tail.is_char_boundary(cut) {
            cut += 1;
        }
        tail.drain(..cut);
    }
}

/// Update markdown triple-backtick fence parity while streaming `<think:opensource>` text so
/// graceful budget-forcing can close any half-written scratchpad code fence before `</think:opensource>`.
fn hy41_update_fence_parity(open: &mut bool, tail: &mut String, piece: &str) {
    if piece.is_empty() { return; }
    tail.push_str(piece);
    while let Some(idx) = tail.find("```") {
        *open = !*open;
        tail.drain(..idx + 3);
    }
    if tail.len() > 2 {
        let mut cut = tail.len() - 2;
        while cut < tail.len() && !tail.is_char_boundary(cut) {
            cut += 1;
        }
        tail.drain(..cut);
    }
}

/// Graceful Thinking Budget Forcing: instead of slamming a bare `</think:opensource>` mid-expression
/// (which causes Hy4.1 to ignore the tag and keep thinking in `content`), inject a short in-distribution
/// wrap-up cue + exact `</think:opensource>` token in one fast `<20ms` chunk and sample the clean first answer token!
fn hy41_graceful_close_think(
    engine: &mut Hy41Engine,
    slot_id: usize,
    cut_pos: usize,
    end_id: u32,
    fence_open: bool,
    params: &SamplingParams,
    rng: &mut u64,
) -> qd_core::Result<(usize, u32)> {
    let cue = if fence_open {
        "\n```\n\nI have finished planning and will now write the complete, concise final answer.\n"
    } else {
        "\n\nI have finished planning and will now write the complete, concise final answer.\n"
    };
    let mut close_toks = engine.tokenizer.encode(cue);
    close_toks.push(end_id);
    if cut_pos + close_toks.len() + 2 >= engine.slot_ctx {
        close_toks.clear();
        close_toks.push(end_id);
    }
    engine.inject_tokens_slot(slot_id, cut_pos, &close_toks)?;
    let next_ans = engine.sample_from_logits_slot(0, params, rng)?;
    Ok((cut_pos + close_toks.len(), next_ans))
}

struct Hy41ServerHandle {
    req_tx: Mutex<Sender<Hy41SchedRequest>>,
    model_name: String,
    slot_ctx: usize,
    num_slots: usize,
    hot_pct: f64,
    metrics: Arc<ServerMetrics>,
    dfly2_proposed: Arc<AtomicU64>,
    dfly2_accepted: Arc<AtomicU64>,
}

fn hy41_resolve_thinking_config(jv: &JsonValue, max_tokens: usize, long_artifact: bool) -> (bool, usize) {
    let effort = jv
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .or_else(|| jv.get("chat_template_kwargs").and_then(|kw| kw.get("reasoning_effort")).and_then(|v| v.as_str()))
        .unwrap_or("high")
        .trim()
        .to_ascii_lowercase();
    let enable = hy41_resolve_enable_thinking(jv);
    if !enable {
        return (false, 0);
    }
    let explicit = jv
        .get("thinking_budget")
        .and_then(|v| v.as_u64())
        .or_else(|| jv.get("chat_template_kwargs").and_then(|kw| kw.get("thinking_budget")).and_then(|v| v.as_u64()))
        .or_else(|| jv.get("thinking").and_then(|th| th.get("budget_tokens")).and_then(|v| v.as_u64()))
        .unwrap_or(0) as usize;
    (true, resolve_hy41_thinking_budget_ex(explicit, max_tokens, &effort, long_artifact))
}

fn hy41_parse_thinking_val(v: &JsonValue) -> Option<bool> {
    if let Some(b) = v.as_bool() {
        return Some(b);
    }
    if let Some(t) = v.get("type").and_then(|x| x.as_str()) {
        return match t {
            "disabled" | "off" | "none" => Some(false),
            "enabled" | "adaptive" | "on" => Some(true),
            _ => None,
        };
    }
    None
}

fn hy41_resolve_enable_thinking(jv: &JsonValue) -> bool {
    if let Some(effort) = jv
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .or_else(|| jv.get("output_config").and_then(|oc| oc.get("effort")).and_then(|v| v.as_str()))
    {
        let e = effort.trim().to_ascii_lowercase();
        if e == "off" || e == "no_think" || e == "none" || e == "disabled" {
            return false;
        }
    }
    if let Some(kw) = jv.get("chat_template_kwargs") {
        if let Some(b) = kw.get("enable_thinking").and_then(|v| v.as_bool()) {
            return b;
        }
        if let Some(b) = kw.get("thinking").and_then(hy41_parse_thinking_val) {
            return b;
        }
        if let Some(e) = kw.get("reasoning_effort").and_then(|v| v.as_str()) {
            let el = e.trim().to_ascii_lowercase();
            if el == "off" || el == "no_think" || el == "none" || el == "disabled" {
                return false;
            }
        }
    }
    if let Some(b) = jv.get("enable_thinking").and_then(|v| v.as_bool()) {
        return b;
    }
    if let Some(b) = jv.get("thinking").and_then(hy41_parse_thinking_val) {
        return b;
    }
    true
}

fn hy41_apply_stop_strings(acc: &mut String, piece: &str, stops: &[String]) -> (String, bool) {
    if stops.is_empty() || piece.is_empty() {
        return (piece.to_string(), false);
    }
    let prev_len = acc.len();
    acc.push_str(piece);
    let mut earliest: Option<usize> = None;
    for st in stops {
        if st.is_empty() { continue; }
        if let Some(idx) = acc.find(st.as_str()) {
            earliest = Some(match earliest {
                Some(cur) => cur.min(idx),
                None => idx,
            });
        }
    }
    if let Some(stop_idx) = earliest {
        let keep = stop_idx.saturating_sub(prev_len).min(piece.len());
        return (piece[..keep].to_string(), true);
    }
    let max_stop = stops.iter().map(|s| s.len()).max().unwrap_or(0);
    if max_stop > 1 && acc.len() > max_stop {
        let mut cut = acc.len() - (max_stop - 1);
        while cut < acc.len() && !acc.is_char_boundary(cut) {
            cut += 1;
        }
        acc.drain(..cut);
    }
    (piece.to_string(), false)
}

fn format_hy41_prometheus_metrics(h: &Hy41ServerHandle) -> String {
    let pt = h.metrics.prompt_tokens_total.load(Ordering::Relaxed);
    let gt = h.metrics.generation_tokens_total.load(Ordering::Relaxed);
    let rt = h.metrics.requests_total.load(Ordering::Relaxed);
    let et = h.metrics.requests_error_total.load(Ordering::Relaxed);
    let ar = h.metrics.active_requests.load(Ordering::Relaxed);
    let dp = h.dfly2_proposed.load(Ordering::Relaxed);
    let da = h.dfly2_accepted.load(Ordering::Relaxed);
    format!(
        "# HELP qiangdong_prompt_tokens_total Total prefilled prompt tokens\n\
         # TYPE qiangdong_prompt_tokens_total counter\n\
         qiangdong_prompt_tokens_total {}\n\
         # HELP qiangdong_generated_tokens_total Total generated tokens\n\
         # TYPE qiangdong_generated_tokens_total counter\n\
         qiangdong_generated_tokens_total {}\n\
         # HELP qiangdong_requests_total Total chat/messages requests\n\
         # TYPE qiangdong_requests_total counter\n\
         qiangdong_requests_total {}\n\
         # HELP qiangdong_requests_error_total Total failed requests\n\
         # TYPE qiangdong_requests_error_total counter\n\
         qiangdong_requests_error_total {}\n\
         # HELP qiangdong_active_requests Currently in-flight requests\n\
         # TYPE qiangdong_active_requests gauge\n\
         qiangdong_active_requests {}\n\
         # HELP qiangdong_max_slots Configured concurrent KV slots\n\
         # TYPE qiangdong_max_slots gauge\n\
         qiangdong_max_slots {}\n\
         # HELP qiangdong_slot_ctx Configured context length per slot\n\
         # TYPE qiangdong_slot_ctx gauge\n\
         qiangdong_slot_ctx {}\n\
         # HELP qiangdong_hot_expert_pct Percentage of MoE experts resident in HBM2 VRAM\n\
         # TYPE qiangdong_hot_expert_pct gauge\n\
         qiangdong_hot_expert_pct {:.2}\n\
         # HELP qiangdong_dfly2_proposed_total Total DFly2.1/PLD proposed draft tokens\n\
         # TYPE qiangdong_dfly2_proposed_total counter\n\
         qiangdong_dfly2_proposed_total {}\n\
         # HELP qiangdong_dfly2_accepted_total Total DFly2.1/PLD accepted draft tokens\n\
         # TYPE qiangdong_dfly2_accepted_total counter\n\
         qiangdong_dfly2_accepted_total {}\n",
        pt, gt, rt, et, ar, h.num_slots, h.slot_ctx, h.hot_pct, dp, da
    )
}

/// OpenAI & Anthropic-compatible Continuous-Batching HTTP/1.1 + SSE Server for `QiangDong v1.0.0 (Hy4.1-flash)`.
/// Optimized for C1..C4: Sub-Chunked Layer-Major `2048` MoE Prefill + 4-Slot Prefix KV Reuse + Prefill-Decode Interleaving +
/// Closed-Form Dinkelbach + Online PAV Cost Calibrator + 6-Gram `propose_after` + `Q4_0_SOA` Draft LM-Head + `Q8_0` DSA KV!
pub fn run_hy41_server(mut engine: Hy41Engine, bind_addr: &str) -> std::io::Result<()> {
    let listener = TcpListener::bind(bind_addr)?;
    let model_name = engine.cfg.name.clone();
    let max_ctx = engine.slot_ctx;
    let num_slots = engine.num_slots;
    let hot_pct = engine.hot_expert_pct;
    let has_dfly = engine.dfly2.is_some();
    let has_vis = engine.vision.is_some();
    let dsa_q8 = engine.dsa_kv_q8;
    println!(
        "[QiangDong v1.0.0 Hy4.1] Listening on http://{} | Model={} | slots={}x{} | DSA-KV={} | TP2-MLA+EP2 Hot={:.1}% | Batched-DFly2.1={} | Vision={}",
        bind_addr, model_name, num_slots, max_ctx,
        if engine.host_dsa_kv { "1M-HostRAM-Q8_0" } else if dsa_q8 { "Q8_0+Top2048" } else { "FP16+Top2048" },
        hot_pct,
        if has_dfly { "ON (C1..C4 Dinkelbach+TVD0)" } else { "OFF" },
        if has_vis { "SigLIP2-2048+3D-MRoPE" } else { "OFF" }
    );

    let (req_tx, req_rx) = mpsc::channel::<Hy41SchedRequest>();
    let metrics = Arc::new(ServerMetrics::new());
    let dfly2_proposed = Arc::new(AtomicU64::new(0));
    let dfly2_accepted = Arc::new(AtomicU64::new(0));
    let dp_sched = Arc::clone(&dfly2_proposed);
    let da_sched = Arc::clone(&dfly2_accepted);

    // Dedicated GPU Continuous-Batching Scheduler Thread (pinned to NUMA 0 for zero-QPI GPU 0 control!)
    std::thread::spawn(move || {
        if engine.hot_expert_pct >= 99.9 && std::env::var("QD_NO_NUMA_PIN").map(|v| v != "1").unwrap_or(true) {
            let _ = engine.rt.pin_current_thread_to_gpu(0);
        }
        struct Hy41PrefillingSlot {
            slot_id: usize,
            prompt_ids: Vec<u32>,
            vis_emb: Option<Vec<f32>>,
            vis_cur: usize,
            pos: usize,
            req: Hy41SchedRequest,
            rng: u64,
        }

        let mut pending: std::collections::VecDeque<Hy41SchedRequest> = std::collections::VecDeque::new();
        let mut active: Vec<Hy41ActiveSlot> = Vec::new();
        let mut prefilling: Option<Hy41PrefillingSlot> = None;
        let mut free_slots: Vec<usize> = (0..engine.num_slots).rev().collect();
        let interleave_steps = std::env::var("QD_PREFILL_INTERLEAVE")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8);
        let mut decode_budget_before_prefill = 0usize;
        let eos_id = engine.cfg.eos_token_id;
        let eot_id = 120_008u32;

        loop {
            // Drain newly arrived requests
            if active.is_empty() && pending.is_empty() && prefilling.is_none() {
                match req_rx.recv() {
                    Ok(r) => pending.push_back(r),
                    Err(_) => break,
                }
            }
            while let Ok(r) = req_rx.try_recv() {
                pending.push_back(r);
            }

            // v17.0 Admit pending requests with 4-Slot Prefix KV Reuse + Chunked Prefill-Decode Interleaving!
            while decode_budget_before_prefill == 0 && (prefilling.is_some() || (!pending.is_empty() && !free_slots.is_empty())) {
                if prefilling.is_none() {
                    let req = pending.pop_front().unwrap();
                    let encoded = if req.images.is_empty() {
                        Ok((engine.tokenizer.encode_hy41_chat_rich(&req.messages, &req.tools_json, true, req.enable_thinking), None))
                    } else {
                        encode_hy41_multimodal_chat_mrope(
                            &engine.tokenizer, &engine.rt, engine.vision.as_ref(),
                            &req.messages, &req.tools_json, &req.images, req.enable_thinking,
                        )
                    };
                    let (prompt_ids, mm_payload) = match encoded {
                        Ok(v) => v,
                        Err(e) => {
                            let _ = req.reply_tx.send(Hy41SchedEvent::Error(format!("{}", e)));
                            continue;
                        }
                    };
                    let (vis_emb, mrope_pos, rope_delta) = match mm_payload {
                        Some(p) => (Some(p.vis_embeds), Some(p.mrope_pos), p.rope_delta),
                        None => (None, None, 0),
                    };
                    let n_prompt = prompt_ids.len();
                    if n_prompt == 0 || n_prompt + 8 >= engine.slot_ctx {
                        let _ = req.reply_tx.send(Hy41SchedEvent::Error(format!(
                            "Prompt length {} exceeds slot context limit {}", n_prompt, engine.slot_ctx
                        )));
                        continue;
                    }
                    let vis_hash = compute_vis_hash(vis_emb.as_deref());
                    let (sid, resume_pos) = engine.find_best_prefix_slot(&free_slots, &prompt_ids, vis_hash);
                    if let Some(pos_in_free) = free_slots.iter().position(|&x| x == sid) {
                        free_slots.remove(pos_in_free);
                    }
                    let vis_cur = engine.prepare_slot_for_prefill_mrope(
                        sid, &prompt_ids, vis_hash, resume_pos, mrope_pos.as_deref(), rope_delta,
                    );
                    let rng = req.params.seed.max(1);
                    prefilling = Some(Hy41PrefillingSlot {
                        slot_id: sid,
                        prompt_ids,
                        vis_emb,
                        vis_cur,
                        pos: resume_pos,
                        req,
                        rng,
                    });
                }

                let mut pf = prefilling.take().unwrap();
                // Full Layer-Major 2048 chunk when solo; 512 chunk when active users are waiting for interleaved decode!
                let chunk_budget = if active.is_empty() { engine.moe_chunk } else { 512 };
                match engine.prefill_slot_step(
                    pf.slot_id, &pf.prompt_ids, pf.pos, chunk_budget,
                    pf.vis_emb.as_deref(), &mut pf.vis_cur,
                ) {
                    Ok((new_pos, false)) => {
                        pf.pos = new_pos;
                        prefilling = Some(pf);
                        while let Ok(r) = req_rx.try_recv() {
                            pending.push_back(r);
                        }
                        if !active.is_empty() && interleave_steps > 0 {
                            decode_budget_before_prefill = interleave_steps;
                            break;
                        }
                    }
                    Ok((_, true)) => {
                        let n_prompt = pf.prompt_ids.len();
                        let sid = pf.slot_id;
                        let mut rng = pf.rng;
                        let req = pf.req;
                        let first_tok = match engine.sample_from_logits_slot(0, &req.params, &mut rng) {
                            Ok(t) => t,
                            Err(e) => {
                                let _ = req.reply_tx.send(Hy41SchedEvent::Error(format!("{}", e)));
                                free_slots.push(sid);
                                continue;
                            }
                        };
                        if req.reply_tx.send(Hy41SchedEvent::Admitted).is_err() {
                            free_slots.push(sid);
                            continue;
                        }
                        if first_tok == eos_id || first_tok == eot_id {
                            let _ = req.reply_tx.send(Hy41SchedEvent::Done(n_prompt, 0, false));
                            free_slots.push(sid);
                            continue;
                        }
                        let mut utf8 = StreamUtf8Decoder::default();
                        let mut stop_buf = String::new();
                        let avail_ctx = engine.slot_ctx.saturating_sub(n_prompt + 16);
                        let eff_think_budget = if req.think_budget > 0 && avail_ctx > 1 {
                            let ctx_reserve = (avail_ctx / 4).clamp(64, 512).min(avail_ctx - 1);
                            req.think_budget.min(avail_ctx.saturating_sub(ctx_reserve).max(1))
                        } else {
                            req.think_budget
                        };
                        let mut guard = ThinkingGuard::new_active(
                            req.enable_thinking,
                            eff_think_budget,
                            16,
                            Some(120_029),
                            Some(120_030),
                        );
                        let mut emit_tok = first_tok;
                        let mut cur_pos = n_prompt;
                        let mut think_fence_open = false;
                        let mut think_fence_tail = String::new();
                        let mut think_markup_tail = String::new();
                        let mut skip_spec_once = false;
                        match guard.observe(first_tok) {
                            GuardAction::ForceCloseThink(end_id) => {
                                let end_txt = utf8.push_bytes(&engine.tokenizer.decode_token_bytes(end_id));
                                let _ = req.reply_tx.send(Hy41SchedEvent::Token(end_id, end_txt));
                                match hy41_graceful_close_think(&mut engine, sid, n_prompt, end_id, false, &req.params, &mut rng) {
                                    Ok((np, ans_tok)) => {
                                        cur_pos = np;
                                        emit_tok = ans_tok;
                                    }
                                    Err(_) => {
                                        emit_tok = end_id;
                                        skip_spec_once = true;
                                    }
                                }
                            }
                            GuardAction::ForceStopLoop => {
                                let _ = req.reply_tx.send(Hy41SchedEvent::Done(n_prompt, 0, false));
                                free_slots.push(sid);
                                continue;
                            }
                            GuardAction::Continue => {}
                        }
                        if emit_tok == eos_id || emit_tok == eot_id {
                            let _ = req.reply_tx.send(Hy41SchedEvent::Done(n_prompt, 1, false));
                            free_slots.push(sid);
                            continue;
                        }
                        let raw_piece = utf8.push_bytes(&engine.tokenizer.decode_token_bytes(emit_tok));
                        if guard.in_think {
                            hy41_update_fence_parity(&mut think_fence_open, &mut think_fence_tail, &raw_piece);
                            hy41_check_in_think_markup(&mut guard, &mut think_markup_tail, &raw_piece, req.params.max_tokens);
                        }
                        let (piece, hit_stop) = hy41_apply_stop_strings(&mut stop_buf, &raw_piece, &req.params.stop_strings);
                        let send_ok = if !piece.is_empty() || !hit_stop {
                            req.reply_tx.send(Hy41SchedEvent::Token(emit_tok, piece)).is_ok()
                        } else {
                            true
                        };
                        if !send_ok || hit_stop || req.params.max_tokens <= 1 {
                            let hit_len = !hit_stop && req.params.max_tokens <= 1;
                            let _ = req.reply_tx.send(Hy41SchedEvent::Done(n_prompt, 1, hit_len));
                            free_slots.push(sid);
                            continue;
                        }
                        active.push(Hy41ActiveSlot {
                            slot_id: sid,
                            pos: cur_pos,
                            next_tok: emit_tok,
                            prompt_tokens: n_prompt,
                            generated: 1,
                            params: req.params,
                            rng,
                            utf8,
                            stop_buf,
                            guard,
                            think_fence_open,
                            think_fence_tail,
                            think_markup_tail,
                            skip_spec_once,
                            reply_tx: req.reply_tx,
                        });
                        while let Ok(r) = req_rx.try_recv() {
                            pending.push_back(r);
                        }
                    }
                    Err(e) => {
                        let _ = pf.req.reply_tx.send(Hy41SchedEvent::Error(format!("{}", e)));
                        free_slots.push(pf.slot_id);
                    }
                }
            }

            if active.is_empty() {
                decode_budget_before_prefill = 0;
                continue;
            }
            if decode_budget_before_prefill > 0 {
                decode_budget_before_prefill -= 1;
            }

            // v17.0 Auto Dinkelbach + 6-Gram propose_after Superblock + Strict TVD=0 T>=0 Speculative Rejection Sampling!
            if !active.is_empty()
                && active.len() <= 4
                && engine.dfly2.is_some()
                && active.iter().all(|a| !a.skip_spec_once && a.pos + 12 < engine.slot_ctx)
            {
                let slot_ids: Vec<usize> = active.iter().map(|a| a.slot_id).collect();
                let toks: Vec<u32> = active.iter().map(|a| a.next_tok).collect();
                let positions: Vec<usize> = active.iter().map(|a| a.pos).collect();
                let param_refs: Vec<&SamplingParams> = active.iter().map(|a| &a.params).collect();
                let mut rngs: Vec<u64> = active.iter().map(|a| a.rng).collect();
                let c4_k = std::env::var("QD_C4_DFLY2_K").ok().and_then(|s| s.parse::<usize>().ok());
                let allow_spec = c4_k.map(|v| v > 0).unwrap_or(true);
                let k_draft = c4_k.unwrap_or(0);
                if allow_spec {
                    if let Ok(Some((per_user, prop, acc))) = engine.step_batch_dfly2_ex(
                        &slot_ids, &toks, &positions, k_draft, &param_refs, &mut rngs,
                    ) {
                        for (a, r) in active.iter_mut().zip(rngs.into_iter()) {
                            a.rng = r;
                        }
                        dp_sched.fetch_add(prop as u64, Ordering::Relaxed);
                        da_sched.fetch_add(acc as u64, Ordering::Relaxed);
                        let mut next_active = Vec::with_capacity(active.len());
                        for (mut a, (acc_drafts, bonus_tok)) in active.into_iter().zip(per_user.into_iter()) {
                            let orig_pos = a.pos;
                            a.pos = orig_pos + 1 + acc_drafts.len();
                            let mut done = false;
                            let mut hit_length = false;
                            let mut forced_close_mid = false;
                            for (d_idx, &t) in acc_drafts.iter().enumerate() {
                                if t == eos_id || t == eot_id { done = true; break; }
                                let was_in_think = a.guard.in_think;
                                let act = a.guard.observe(t);
                                if act == GuardAction::ForceStopLoop { done = true; break; }
                                a.generated += 1;
                                let raw_p = a.utf8.push_bytes(&engine.tokenizer.decode_token_bytes(t));
                                if was_in_think {
                                    hy41_update_fence_parity(&mut a.think_fence_open, &mut a.think_fence_tail, &raw_p);
                                    hy41_check_in_think_markup(&mut a.guard, &mut a.think_markup_tail, &raw_p, a.params.max_tokens);
                                }
                                let (p, hit_stop) = hy41_apply_stop_strings(&mut a.stop_buf, &raw_p, &a.params.stop_strings);
                                if (!p.is_empty() || !hit_stop) && a.reply_tx.send(Hy41SchedEvent::Token(t, p)).is_err() {
                                    done = true; break;
                                }
                                if hit_stop { done = true; break; }
                                if a.generated >= a.params.max_tokens {
                                    hit_length = true; done = true; break;
                                }
                                if let GuardAction::ForceCloseThink(end_id) = act {
                                    // Gracefully close any open code fence + conclude thought + inject </think:opensource>!
                                    let cut_pos = orig_pos + 1 + d_idx + 1;
                                    let end_txt = a.utf8.push_bytes(&engine.tokenizer.decode_token_bytes(end_id));
                                    if a.reply_tx.send(Hy41SchedEvent::Token(end_id, end_txt)).is_err() {
                                        done = true; break;
                                    }
                                    match hy41_graceful_close_think(
                                        &mut engine, a.slot_id, cut_pos, end_id, a.think_fence_open, &a.params, &mut a.rng,
                                    ) {
                                        Ok((new_pos, ans_tok)) => {
                                            a.pos = new_pos;
                                            if ans_tok == eos_id || ans_tok == eot_id {
                                                done = true;
                                            } else {
                                                a.generated += 1;
                                                let rp = a.utf8.push_bytes(&engine.tokenizer.decode_token_bytes(ans_tok));
                                                let (ap, hs) = hy41_apply_stop_strings(&mut a.stop_buf, &rp, &a.params.stop_strings);
                                                if (!ap.is_empty() || !hs) && a.reply_tx.send(Hy41SchedEvent::Token(ans_tok, ap)).is_err() {
                                                    done = true;
                                                } else if hs {
                                                    done = true;
                                                } else if a.generated >= a.params.max_tokens {
                                                    hit_length = true; done = true;
                                                }
                                                a.next_tok = ans_tok;
                                            }
                                        }
                                        Err(_) => {
                                            a.pos = cut_pos;
                                            engine.kv_slots[a.slot_id].seq_tokens.truncate(cut_pos);
                                            engine.kv_slots[a.slot_id].cached_tokens.truncate(cut_pos);
                                            a.generated += 1;
                                            a.next_tok = end_id;
                                            a.skip_spec_once = true;
                                        }
                                    }
                                    forced_close_mid = true;
                                    break;
                                }
                            }
                            if !done && !forced_close_mid {
                                if bonus_tok == eos_id || bonus_tok == eot_id {
                                    done = true;
                                } else {
                                    let was_in_think = a.guard.in_think;
                                    let mut emit_b = bonus_tok;
                                    match a.guard.observe(bonus_tok) {
                                        GuardAction::ForceCloseThink(end_id) => {
                                            let cut_pos = a.pos;
                                            let end_txt = a.utf8.push_bytes(&engine.tokenizer.decode_token_bytes(end_id));
                                            if a.reply_tx.send(Hy41SchedEvent::Token(end_id, end_txt)).is_err() {
                                                done = true;
                                            } else {
                                                match hy41_graceful_close_think(
                                                    &mut engine, a.slot_id, cut_pos, end_id, a.think_fence_open, &a.params, &mut a.rng,
                                                ) {
                                                    Ok((new_pos, ans_tok)) => {
                                                        a.pos = new_pos;
                                                        if ans_tok == eos_id || ans_tok == eot_id {
                                                            done = true;
                                                        } else {
                                                            emit_b = ans_tok;
                                                        }
                                                    }
                                                    Err(_) => {
                                                        emit_b = end_id;
                                                        a.skip_spec_once = true;
                                                    }
                                                }
                                            }
                                        }
                                        GuardAction::ForceStopLoop => {
                                            done = true;
                                        }
                                        GuardAction::Continue => {}
                                    }
                                    if !done {
                                        a.generated += 1;
                                        let raw_p = a.utf8.push_bytes(&engine.tokenizer.decode_token_bytes(emit_b));
                                        if was_in_think && a.guard.in_think {
                                            hy41_update_fence_parity(&mut a.think_fence_open, &mut a.think_fence_tail, &raw_p);
                                            hy41_check_in_think_markup(&mut a.guard, &mut a.think_markup_tail, &raw_p, a.params.max_tokens);
                                        }
                                        let (p, hit_stop) = hy41_apply_stop_strings(&mut a.stop_buf, &raw_p, &a.params.stop_strings);
                                        if (!p.is_empty() || !hit_stop) && a.reply_tx.send(Hy41SchedEvent::Token(emit_b, p)).is_err() {
                                            done = true;
                                        } else if hit_stop {
                                            done = true;
                                        } else if a.generated >= a.params.max_tokens {
                                            hit_length = true;
                                            done = true;
                                        }
                                        a.next_tok = emit_b;
                                    }
                                }
                            }
                            if done || a.pos + 8 >= engine.slot_ctx {
                                if !done && a.pos + 8 >= engine.slot_ctx { hit_length = true; }
                                let _ = a.reply_tx.send(Hy41SchedEvent::Done(a.prompt_tokens, a.generated, hit_length));
                                free_slots.push(a.slot_id);
                            } else {
                                next_active.push(a);
                            }
                        }
                        active = next_active;
                        continue;
                    }
                }
            }

            // Continuous-Batching Multi-Slot Decode Step (B = 1..8 active users simultaneously!)
            let slot_ids: Vec<usize> = active.iter().map(|a| a.slot_id).collect();
            let toks: Vec<u32> = active.iter().map(|a| a.next_tok).collect();
            let positions: Vec<usize> = active.iter().map(|a| a.pos).collect();

            if let Err(e) = engine.forward_batch_decode(&slot_ids, &toks, &positions) {
                let msg = format!("{}", e);
                for a in active.drain(..) {
                    let _ = a.reply_tx.send(Hy41SchedEvent::Error(msg.clone()));
                    free_slots.push(a.slot_id);
                }
                continue;
            }

            // Sample next token for ALL active users BEFORE any graceful </think> KV injection can touch d_logits[0]
            let sampled_toks: Vec<qd_core::Result<u32>> = active
                .iter_mut()
                .enumerate()
                .map(|(bi, a)| engine.sample_from_logits_slot(bi, &a.params, &mut a.rng))
                .collect();
            let mut next_active = Vec::with_capacity(active.len());
            for (mut a, tok_res) in active.into_iter().zip(sampled_toks.into_iter()) {
                a.pos += 1;
                a.skip_spec_once = false;
                let tok = match tok_res {
                    Ok(t) => t,
                    Err(e) => {
                        let _ = a.reply_tx.send(Hy41SchedEvent::Error(format!("{}", e)));
                        free_slots.push(a.slot_id);
                        continue;
                    }
                };
                if tok == eos_id || tok == eot_id {
                    let _ = a.reply_tx.send(Hy41SchedEvent::Done(a.prompt_tokens, a.generated, false));
                    free_slots.push(a.slot_id);
                    continue;
                }
                let was_in_think = a.guard.in_think;
                let mut emit_t = tok;
                match a.guard.observe(tok) {
                    GuardAction::ForceCloseThink(end_id) => {
                        let cut_pos = a.pos;
                        let end_txt = a.utf8.push_bytes(&engine.tokenizer.decode_token_bytes(end_id));
                        if a.reply_tx.send(Hy41SchedEvent::Token(end_id, end_txt)).is_err() {
                            free_slots.push(a.slot_id);
                            continue;
                        }
                        match hy41_graceful_close_think(
                            &mut engine, a.slot_id, cut_pos, end_id, a.think_fence_open, &a.params, &mut a.rng,
                        ) {
                            Ok((new_pos, ans_tok)) => {
                                a.pos = new_pos;
                                if ans_tok == eos_id || ans_tok == eot_id {
                                    let _ = a.reply_tx.send(Hy41SchedEvent::Done(a.prompt_tokens, a.generated, false));
                                    free_slots.push(a.slot_id);
                                    continue;
                                }
                                emit_t = ans_tok;
                            }
                            Err(_) => {
                                emit_t = end_id;
                                a.skip_spec_once = true;
                            }
                        }
                    }
                    GuardAction::ForceStopLoop => {
                        let _ = a.reply_tx.send(Hy41SchedEvent::Done(a.prompt_tokens, a.generated, false));
                        free_slots.push(a.slot_id);
                        continue;
                    }
                    GuardAction::Continue => {}
                }
                a.generated += 1;
                let raw_piece = a.utf8.push_bytes(&engine.tokenizer.decode_token_bytes(emit_t));
                if was_in_think && a.guard.in_think {
                    hy41_update_fence_parity(&mut a.think_fence_open, &mut a.think_fence_tail, &raw_piece);
                    hy41_check_in_think_markup(&mut a.guard, &mut a.think_markup_tail, &raw_piece, a.params.max_tokens);
                }
                let (piece, hit_stop) = hy41_apply_stop_strings(&mut a.stop_buf, &raw_piece, &a.params.stop_strings);
                let closed = if !piece.is_empty() || !hit_stop {
                    a.reply_tx.send(Hy41SchedEvent::Token(emit_t, piece)).is_err()
                } else {
                    false
                };
                let hit_len = !hit_stop && (a.generated >= a.params.max_tokens || a.pos + 2 >= engine.slot_ctx);
                if closed || hit_stop || hit_len {
                    let _ = a.reply_tx.send(Hy41SchedEvent::Done(a.prompt_tokens, a.generated, hit_len));
                    free_slots.push(a.slot_id);
                } else {
                    a.next_tok = emit_t;
                    next_active.push(a);
                }
            }
            active = next_active;
        }
    });

    let handle = Arc::new(Hy41ServerHandle {
        req_tx: Mutex::new(req_tx),
        model_name,
        slot_ctx: max_ctx,
        num_slots,
        hot_pct,
        metrics,
        dfly2_proposed,
        dfly2_accepted,
    });
    for stream in listener.incoming().flatten() {
        let _ = stream.set_nodelay(true);
        let h = Arc::clone(&handle);
        std::thread::spawn(move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = handle_hy41_conn(stream, h);
            }));
        });
    }
    Ok(())
}

fn handle_hy41_conn(mut stream: TcpStream, h: Arc<Hy41ServerHandle>) -> std::io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(300)));
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    if req_line.len() > 8192 {
        return write_json(&mut stream, 414, &json_err("Request-URI too long"));
    }
    let parts: Vec<&str> = req_line.trim().split_whitespace().collect();
    if parts.len() < 2 {
        return write_json(&mut stream, 400, &json_err("Bad request line"));
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);
    let ph = match parse_headers_rfc9112(&mut reader) {
        Ok(hdrs) => hdrs,
        Err((code, msg)) => return write_json(&mut stream, code, &json_err(msg)),
    };
    let body = if ph.is_chunked {
        match read_chunked_body(&mut reader) {
            Ok(b) => b,
            Err((code, msg)) => return write_json(&mut stream, code, &json_err(msg)),
        }
    } else if let Some(cl) = ph.content_len {
        let mut b = vec![0u8; cl];
        if cl > 0 && reader.read_exact(&mut b).is_err() {
            return write_json(&mut stream, 400, &json_err("Truncated request body"));
        }
        b
    } else {
        Vec::new()
    };
    let _ = stream.set_read_timeout(None);

    if method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        stream.write_all(resp.as_bytes())?;
        return stream.flush();
    }
    if method == "GET" && path == "/health" {
        return write_json(
            &mut stream,
            200,
            &format!(
                r#"{{"status":"ok","engine":"QiangDong-v1.0.0","model":"{}","slots":{},"slot_ctx":{},"hot_expert_pct":{:.1}}}"#,
                h.model_name, h.num_slots, h.slot_ctx, h.hot_pct
            ),
        );
    }
    if method == "GET" && path == "/metrics" {
        let body_txt = format_hy41_prometheus_metrics(&h);
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{}",
            body_txt.len(), body_txt
        );
        stream.write_all(resp.as_bytes())?;
        return stream.flush();
    }
    if method == "GET" && path == "/v1/models" {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
        return write_json(
            &mut stream,
            200,
            &format!(
                r#"{{"object":"list","data":[{{"id":"{}","object":"model","created":{},"owned_by":"qiangdong"}}]}}"#,
                h.model_name, now
            ),
        );
    }
    if method == "POST" && path == "/v1/chat/completions" {
        let body_str = String::from_utf8_lossy(&body);
        return handle_hy41_openai_chat(&mut stream, &body_str, &h);
    }
    if method == "POST" && path == "/v1/messages" {
        let body_str = String::from_utf8_lossy(&body);
        return handle_hy41_anthropic_messages(&mut stream, &body_str, &h);
    }
    write_json(&mut stream, 404, &json_err("Not found"))
}

fn handle_hy41_openai_chat(stream: &mut TcpStream, body_str: &str, h: &Hy41ServerHandle) -> std::io::Result<()> {
    let jv = match JsonValue::parse(body_str) {
        Ok(v) => v,
        Err(_) => return write_json(stream, 400, &json_err("Invalid JSON body")),
    };
    let is_stream = jv.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = jv
        .get("stream_options")
        .and_then(|so| so.get("include_usage"))
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let mut sp = SamplingParams::default();
    sp.temperature = jv.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    sp.top_p = jv.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    if let Some(k) = jv.get("top_k").and_then(|v| v.as_u64()) { sp.top_k = k as usize; }
    if let Some(s) = jv.get("seed").and_then(|v| v.as_u64()) { sp.seed = s; }
    sp.max_tokens = match extract_optional_max_tokens(&jv) {
        Ok(Some(m)) => m,
        Ok(None) => 8192,
        Err(msg) => return write_json(stream, 400, &json_err(msg)),
    };
    sp.stop_strings = parse_stop_strings(jv.get("stop"));

    let (tools_json, tool_hint) = extract_openai_tools_json(&jv);
    let has_tools = !tools_json.is_empty();
    let explicit_empty_tools = !has_tools && (jv.get("tools").is_some() || jv.get("tool_choice").and_then(|v| v.as_str()) == Some("none"));
    let allowed_tools = extract_tool_names_from_json(&tools_json);
    sp.ban_tool_tokens = !has_tools;
    let mut raw_images: Vec<RgbImage> = Vec::new();
    let mut messages = match jv.get("messages").and_then(|v| v.as_array()) {
        Some(arr) => match parse_openai_hy41_messages(arr, &mut raw_images) {
            Ok(m) => m,
            Err(e) => return write_json(stream, 400, &json_err(&e)),
        },
        None => Vec::new(),
    };
    if messages.is_empty() {
        return write_json(stream, 400, &json_err("messages must be a non-empty array"));
    }
    let long_artifact = hy41_is_long_artifact_prompt(&messages);
    let (enable_thinking, think_budget) = hy41_resolve_thinking_config(&jv, sp.max_tokens, long_artifact);
    let total_text_bytes: usize = messages.iter().map(|m| m.content.len()).sum();
    if raw_images.is_empty() && total_text_bytes > h.slot_ctx.saturating_mul(48) {
        let est_toks = (total_text_bytes / 4).max(h.slot_ctx + 1);
        return write_json(
            stream,
            400,
            &json_err(&format!(
                "Prompt length ~{} tokens ({} bytes) exceeds slot context limit {}",
                est_toks, total_text_bytes, h.slot_ctx
            )),
        );
    }
    if has_tools {
        inject_tool_choice_hint(&mut messages, tool_hint);
    } else {
        hy41_inject_no_tools_runtime_note(&mut messages, explicit_empty_tools);
    }

    let _guard = ActiveReqGuard::enter(&h.metrics);
    let (reply_tx, reply_rx) = mpsc::channel();
    let req = Hy41SchedRequest { messages, tools_json, images: raw_images, enable_thinking, think_budget, params: sp, reply_tx };
    if h.req_tx.lock().map(|g| g.send(req)).unwrap_or(Err(mpsc::SendError(Hy41SchedRequest {
        messages: vec![], tools_json: vec![], images: vec![], enable_thinking: false, think_budget: 0, params: SamplingParams::default(), reply_tx: mpsc::channel().0,
    }))).is_err() {
        h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
        return write_json(stream, 503, &json_err("Scheduler unavailable"));
    }

    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let req_id = format!("chatcmpl-qd-{}", now);
    let first_ev = match reply_rx.recv() {
        Ok(Hy41SchedEvent::Error(e)) => {
            h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
            let code = if e.contains("Context") || e.contains("Prompt") || e.contains("exceed") || e.contains("Vision") || e.contains("Image") {
                400
            } else {
                500
            };
            return write_json(stream, code, &json_err(&e));
        }
        Ok(ev) => ev,
        Err(_) => {
            h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
            return write_json(stream, 503, &json_err("Scheduler closed channel"));
        }
    };

    if is_stream {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
        stream.write_all(hdr.as_bytes())?;
        stream.flush()?;
        let mut in_think = enable_thinking;
        let mut in_tool_buf = false;
        let mut tool_buf = String::new();
        let mut prompt_toks = 0usize;
        let mut gen_toks = 0usize;
        let mut finish_reason = "stop";
        for ev in std::iter::once(first_ev).chain(reply_rx.into_iter()) {
            match ev {
                Hy41SchedEvent::Admitted => {}
                Hy41SchedEvent::Token(tok_id, text) => {
                    if tok_id == 120_030 || text == "</think:opensource>" { in_think = false; continue; }
                    if tok_id == 120_029 || text == "<think:opensource>" { in_think = true; continue; }
                    if text.is_empty() { continue; }
                    if has_tools && !in_think {
                        if in_tool_buf {
                            tool_buf.push_str(&text);
                            continue;
                        }
                        if tok_id == 120_035 || tok_id == 120_033 || text.contains("<tool_calls:opensource>") || text.contains("<tool_call:opensource>") {
                            in_tool_buf = true;
                            tool_buf.push_str(&text);
                            continue;
                        }
                    }
                    let field = if in_think { "reasoning_content" } else { "content" };
                    let esc = JsonValue::String(text).to_json_string();
                    let chunk = format!(
                        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"{}\":{}}},\"finish_reason\":null}}]}}\n\n",
                        req_id, now, h.model_name, field, esc
                    );
                    if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                        return Ok(());
                    }
                }
                Hy41SchedEvent::Done(pt, gt, hit_len) => {
                    prompt_toks = pt;
                    gen_toks = gt;
                    finish_reason = if hit_len { "length" } else { "stop" };
                    h.metrics.prompt_tokens_total.fetch_add(pt as u64, Ordering::Relaxed);
                    h.metrics.generation_tokens_total.fetch_add(gt as u64, Ordering::Relaxed);
                    break;
                }
                Hy41SchedEvent::Error(e) => {
                    h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
                    let line = format!("data: {}\n\ndata: [DONE]\n\n", json_err(&e));
                    let _ = stream.write_all(line.as_bytes());
                    let _ = stream.flush();
                    return Ok(());
                }
            }
        }
        if has_tools && !tool_buf.is_empty() {
            let (prefix, calls) = parse_hy41_tool_calls_checked(&tool_buf, Some(&allowed_tools));
            if !prefix.is_empty() {
                let esc = JsonValue::String(prefix).to_json_string();
                let chunk = format!(
                    "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                    req_id, now, h.model_name, esc
                );
                let _ = stream.write_all(chunk.as_bytes());
            }
            if !calls.is_empty() {
                finish_reason = "tool_calls";
                for (idx, tc) in calls.iter().enumerate() {
                    let cid = format!("call_qd_{}_{}", now, idx);
                    let chunk = format!(
                        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}},\"finish_reason\":null}}]}}\n\n",
                        req_id, now, h.model_name, idx,
                        JsonValue::String(cid).to_json_string(),
                        JsonValue::String(tc.name.clone()).to_json_string(),
                        JsonValue::String(tc.args_json.clone()).to_json_string(),
                    );
                    let _ = stream.write_all(chunk.as_bytes());
                }
            }
        }
        let end_chunk = format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}]}}\n\n",
            req_id, now, h.model_name, finish_reason
        );
        let _ = stream.write_all(end_chunk.as_bytes());
        if include_usage {
            let u_chunk = format!(
                "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\n",
                req_id, now, h.model_name, prompt_toks, gen_toks, prompt_toks + gen_toks
            );
            let _ = stream.write_all(u_chunk.as_bytes());
        }
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();
        Ok(())
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut in_think = enable_thinking;
        let mut prompt_toks = 0usize;
        let mut gen_toks = 0usize;
        let mut finish_reason = "stop";
        for ev in std::iter::once(first_ev).chain(reply_rx.into_iter()) {
            match ev {
                Hy41SchedEvent::Admitted => {}
                Hy41SchedEvent::Token(tok_id, text) => {
                    if tok_id == 120_030 || text == "</think:opensource>" { in_think = false; continue; }
                    if tok_id == 120_029 || text == "<think:opensource>" { in_think = true; continue; }
                    if in_think { reasoning.push_str(&text); } else { content.push_str(&text); }
                }
                Hy41SchedEvent::Done(pt, gt, hit_len) => {
                    prompt_toks = pt;
                    gen_toks = gt;
                    finish_reason = if hit_len { "length" } else { "stop" };
                    h.metrics.prompt_tokens_total.fetch_add(pt as u64, Ordering::Relaxed);
                    h.metrics.generation_tokens_total.fetch_add(gt as u64, Ordering::Relaxed);
                    break;
                }
                Hy41SchedEvent::Error(e) => {
                    h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
                    return write_json(stream, 500, &json_err(&e));
                }
            }
        }
        let (clean_content, tool_calls) = if has_tools {
            parse_hy41_tool_calls_checked(&content, Some(&allowed_tools))
        } else {
            (content, Vec::new())
        };
        let mut msg_map = BTreeMap::new();
        msg_map.insert("role".into(), JsonValue::String("assistant".into()));
        if !reasoning.is_empty() {
            msg_map.insert("reasoning_content".into(), JsonValue::String(reasoning));
        }
        if !tool_calls.is_empty() {
            finish_reason = "tool_calls";
            msg_map.insert(
                "content".into(),
                if clean_content.is_empty() { JsonValue::Null } else { JsonValue::String(clean_content) },
            );
            let tc_arr: Vec<JsonValue> = tool_calls
                .iter()
                .enumerate()
                .map(|(idx, tc)| {
                    let mut fn_m = BTreeMap::new();
                    fn_m.insert("name".into(), JsonValue::String(tc.name.clone()));
                    fn_m.insert("arguments".into(), JsonValue::String(tc.args_json.clone()));
                    let mut m = BTreeMap::new();
                    m.insert("id".into(), JsonValue::String(format!("call_qd_{}_{}", now, idx)));
                    m.insert("type".into(), JsonValue::String("function".into()));
                    m.insert("function".into(), JsonValue::Object(fn_m));
                    JsonValue::Object(m)
                })
                .collect();
            msg_map.insert("tool_calls".into(), JsonValue::Array(tc_arr));
        } else {
            msg_map.insert("content".into(), JsonValue::String(clean_content));
        }
        let msg_json = JsonValue::Object(msg_map).to_json_string();
        let resp = format!(
            r#"{{"id":"{}","object":"chat.completion","created":{},"model":"{}","choices":[{{"index":0,"message":{},"finish_reason":"{}"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
            req_id, now, h.model_name, msg_json, finish_reason,
            prompt_toks, gen_toks, prompt_toks + gen_toks
        );
        write_json(stream, 200, &resp)
    }
}

fn handle_hy41_anthropic_messages(stream: &mut TcpStream, body_str: &str, h: &Hy41ServerHandle) -> std::io::Result<()> {
    let jv = match JsonValue::parse(body_str) {
        Ok(v) => v,
        Err(_) => return write_json(stream, 400, &json_err("Invalid JSON body")),
    };
    let is_stream = jv.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let mut sp = SamplingParams::default();
    sp.temperature = jv.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    sp.top_p = jv.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    if let Some(k) = jv.get("top_k").and_then(|v| v.as_u64()) { sp.top_k = k as usize; }
    if let Some(m) = jv.get("max_tokens").and_then(|v| v.as_u64()) {
        if m == 0 {
            return write_json(stream, 400, &json_err("max_tokens must be >= 1"));
        }
        sp.max_tokens = m as usize;
    } else {
        sp.max_tokens = 8192;
    }
    sp.stop_strings = parse_stop_strings(jv.get("stop_sequences"));
    let enable_thinking = jv
        .get("thinking")
        .and_then(|th| th.get("type"))
        .and_then(|v| v.as_str())
        .map(|s| s == "enabled")
        .unwrap_or(false);

    let (tools_json, tool_hint) = extract_anthropic_tools_json(&jv);
    let has_tools = !tools_json.is_empty();
    let explicit_empty_tools = !has_tools && (jv.get("tools").is_some() || jv.get("tool_choice").and_then(|v| v.get("type")).and_then(|x| x.as_str()) == Some("none"));
    let allowed_tools = extract_tool_names_from_json(&tools_json);
    sp.ban_tool_tokens = !has_tools;
    let mut raw_images: Vec<RgbImage> = Vec::new();
    let mut messages = match parse_anthropic_hy41_messages(&jv, &mut raw_images) {
        Ok(m) => m,
        Err(e) => return write_json(stream, 400, &json_err(&e)),
    };
    if messages.is_empty() {
        return write_json(stream, 400, &json_err("messages must be a non-empty array"));
    }
    let long_artifact = hy41_is_long_artifact_prompt(&messages);
    let think_budget = if enable_thinking {
        let explicit = jv
            .get("thinking")
            .and_then(|th| th.get("budget_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        resolve_hy41_thinking_budget_ex(explicit, sp.max_tokens, "high", long_artifact)
    } else {
        0
    };
    let total_text_bytes: usize = messages.iter().map(|m| m.content.len()).sum();
    if raw_images.is_empty() && total_text_bytes > h.slot_ctx.saturating_mul(48) {
        let est_toks = (total_text_bytes / 4).max(h.slot_ctx + 1);
        return write_json(
            stream,
            400,
            &json_err(&format!(
                "Prompt length ~{} tokens ({} bytes) exceeds slot context limit {}",
                est_toks, total_text_bytes, h.slot_ctx
            )),
        );
    }
    if has_tools {
        inject_tool_choice_hint(&mut messages, tool_hint);
    } else {
        hy41_inject_no_tools_runtime_note(&mut messages, explicit_empty_tools);
    }

    let _guard = ActiveReqGuard::enter(&h.metrics);
    let (reply_tx, reply_rx) = mpsc::channel();
    let req = Hy41SchedRequest { messages, tools_json, images: raw_images, enable_thinking, think_budget, params: sp, reply_tx };
    if h.req_tx.lock().map(|g| g.send(req)).unwrap_or(Err(mpsc::SendError(Hy41SchedRequest {
        messages: vec![], tools_json: vec![], images: vec![], enable_thinking: false, think_budget: 0, params: SamplingParams::default(), reply_tx: mpsc::channel().0,
    }))).is_err() {
        h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
        return write_json(stream, 503, &json_err("Scheduler unavailable"));
    }

    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let msg_id = format!("msg_qd_{}", now);
    let first_ev = match reply_rx.recv() {
        Ok(Hy41SchedEvent::Error(e)) => {
            h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
            let code = if e.contains("Context") || e.contains("Prompt") || e.contains("exceed") || e.contains("Vision") || e.contains("Image") {
                400
            } else {
                500
            };
            return write_json(stream, code, &json_err(&e));
        }
        Ok(ev) => ev,
        Err(_) => {
            h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
            return write_json(stream, 503, &json_err("Scheduler closed channel"));
        }
    };

    if is_stream {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        stream.write_all(hdr.as_bytes())?;
        let start_ev = format!(
            "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[],\"stop_reason\":null,\"usage\":{{\"input_tokens\":0,\"output_tokens\":0}}}}}}\n\n",
            JsonValue::String(msg_id).to_json_string(),
            JsonValue::String(h.model_name.clone()).to_json_string()
        );
        stream.write_all(start_ev.as_bytes())?;
        stream.flush()?;
        let mut in_think = enable_thinking;
        let mut blk_idx = 0usize;
        let mut open_kind: Option<&'static str> = None;
        let mut in_tool_buf = false;
        let mut tool_buf = String::new();
        let mut prompt_toks = 0usize;
        let mut gen_toks = 0usize;
        let mut stop_reason = "end_turn";
        for ev in std::iter::once(first_ev).chain(reply_rx.into_iter()) {
            match ev {
                Hy41SchedEvent::Admitted => {}
                Hy41SchedEvent::Token(tok_id, text) => {
                    if tok_id == 120_030 || text == "</think:opensource>" {
                        in_think = false;
                        if open_kind == Some("thinking") {
                            let s = format!("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{}}}\n\n", blk_idx);
                            let _ = stream.write_all(s.as_bytes());
                            blk_idx += 1;
                            open_kind = None;
                        }
                        continue;
                    }
                    if tok_id == 120_029 || text == "<think:opensource>" {
                        in_think = true;
                        continue;
                    }
                    if text.is_empty() { continue; }
                    if has_tools && !in_think {
                        if in_tool_buf {
                            tool_buf.push_str(&text);
                            continue;
                        }
                        if tok_id == 120_035 || tok_id == 120_033 || text.contains("<tool_calls:opensource>") || text.contains("<tool_call:opensource>") {
                            in_tool_buf = true;
                            tool_buf.push_str(&text);
                            continue;
                        }
                    }
                    let want = if in_think { "thinking" } else { "text" };
                    if open_kind != Some(want) {
                        if open_kind.is_some() {
                            let s = format!("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{}}}\n\n", blk_idx);
                            if stream.write_all(s.as_bytes()).is_err() { return Ok(()); }
                            blk_idx += 1;
                        }
                        let start_blk = if want == "thinking" {
                            format!("event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n", blk_idx)
                        } else {
                            format!("event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n", blk_idx)
                        };
                        if stream.write_all(start_blk.as_bytes()).is_err() { return Ok(()); }
                        open_kind = Some(want);
                    }
                    let mut delta = BTreeMap::new();
                    if want == "thinking" {
                        delta.insert("type".into(), JsonValue::String("thinking_delta".into()));
                        delta.insert("thinking".into(), JsonValue::String(text));
                    } else {
                        delta.insert("type".into(), JsonValue::String("text_delta".into()));
                        delta.insert("text".into(), JsonValue::String(text));
                    }
                    let mut root = BTreeMap::new();
                    root.insert("type".into(), JsonValue::String("content_block_delta".into()));
                    root.insert("index".into(), JsonValue::Number(blk_idx as f64));
                    root.insert("delta".into(), JsonValue::Object(delta));
                    let line = format!("event: content_block_delta\ndata: {}\n\n", JsonValue::Object(root).to_json_string());
                    if stream.write_all(line.as_bytes()).is_err() || stream.flush().is_err() {
                        return Ok(());
                    }
                }
                Hy41SchedEvent::Done(pt, gt, hit_len) => {
                    prompt_toks = pt;
                    gen_toks = gt;
                    stop_reason = if hit_len { "max_tokens" } else { "end_turn" };
                    h.metrics.prompt_tokens_total.fetch_add(pt as u64, Ordering::Relaxed);
                    h.metrics.generation_tokens_total.fetch_add(gt as u64, Ordering::Relaxed);
                    break;
                }
                Hy41SchedEvent::Error(e) => {
                    h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
                    let err_ev = format!("event: error\ndata: {}\n\n", json_err(&e));
                    let _ = stream.write_all(err_ev.as_bytes());
                    let _ = stream.flush();
                    return Ok(());
                }
            }
        }
        if open_kind.is_some() {
            let s = format!("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{}}}\n\n", blk_idx);
            let _ = stream.write_all(s.as_bytes());
            blk_idx += 1;
        }
        if has_tools && !tool_buf.is_empty() {
            let (prefix, calls) = parse_hy41_tool_calls_checked(&tool_buf, Some(&allowed_tools));
            if !prefix.is_empty() {
                let ps = format!(
                    "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\nevent: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}\n\nevent: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{}}}\n\n",
                    blk_idx, blk_idx, JsonValue::String(prefix).to_json_string(), blk_idx
                );
                let _ = stream.write_all(ps.as_bytes());
                blk_idx += 1;
            }
            if !calls.is_empty() {
                stop_reason = "tool_use";
                for (i, tc) in calls.iter().enumerate() {
                    let tid = format!("toolu_qd_{}_{}", now, i);
                    let ev_s = format!(
                        "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{{}}}}}}\n\nevent: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}\n\nevent: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{}}}\n\n",
                        blk_idx,
                        JsonValue::String(tid).to_json_string(),
                        JsonValue::String(tc.name.clone()).to_json_string(),
                        blk_idx,
                        JsonValue::String(tc.args_json.clone()).to_json_string(),
                        blk_idx,
                    );
                    let _ = stream.write_all(ev_s.as_bytes());
                    blk_idx += 1;
                }
            }
        }
        let fin = format!(
            "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{}\"}},\"usage\":{{\"input_tokens\":{},\"output_tokens\":{}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
            stop_reason, prompt_toks, gen_toks
        );
        let _ = stream.write_all(fin.as_bytes());
        let _ = stream.flush();
        Ok(())
    } else {
        let mut reasoning = String::new();
        let mut full_text = String::new();
        let mut in_think = enable_thinking;
        let mut prompt_toks = 0usize;
        let mut gen_toks = 0usize;
        let mut stop_reason = "end_turn";
        for ev in std::iter::once(first_ev).chain(reply_rx.into_iter()) {
            match ev {
                Hy41SchedEvent::Admitted => {}
                Hy41SchedEvent::Token(tok_id, text) => {
                    if tok_id == 120_030 || text == "</think:opensource>" { in_think = false; continue; }
                    if tok_id == 120_029 || text == "<think:opensource>" { in_think = true; continue; }
                    if in_think { reasoning.push_str(&text); } else { full_text.push_str(&text); }
                }
                Hy41SchedEvent::Done(pt, gt, hit_len) => {
                    prompt_toks = pt;
                    gen_toks = gt;
                    stop_reason = if hit_len { "max_tokens" } else { "end_turn" };
                    h.metrics.prompt_tokens_total.fetch_add(pt as u64, Ordering::Relaxed);
                    h.metrics.generation_tokens_total.fetch_add(gt as u64, Ordering::Relaxed);
                    break;
                }
                Hy41SchedEvent::Error(e) => {
                    h.metrics.requests_error_total.fetch_add(1, Ordering::Relaxed);
                    return write_json(stream, 500, &json_err(&e));
                }
            }
        }
        let (clean_text, calls) = if has_tools {
            parse_hy41_tool_calls_checked(&full_text, Some(&allowed_tools))
        } else {
            (full_text, Vec::new())
        };
        let mut content_blocks = Vec::new();
        if !reasoning.is_empty() {
            let mut blk = BTreeMap::new();
            blk.insert("type".into(), JsonValue::String("thinking".into()));
            blk.insert("thinking".into(), JsonValue::String(reasoning));
            content_blocks.push(JsonValue::Object(blk));
        }
        if !clean_text.is_empty() || (calls.is_empty() && content_blocks.is_empty()) {
            let mut blk = BTreeMap::new();
            blk.insert("type".into(), JsonValue::String("text".into()));
            blk.insert("text".into(), JsonValue::String(clean_text));
            content_blocks.push(JsonValue::Object(blk));
        }
        if !calls.is_empty() {
            stop_reason = "tool_use";
            for (i, tc) in calls.iter().enumerate() {
                let mut blk = BTreeMap::new();
                blk.insert("type".into(), JsonValue::String("tool_use".into()));
                blk.insert("id".into(), JsonValue::String(format!("toolu_qd_{}_{}", now, i)));
                blk.insert("name".into(), JsonValue::String(tc.name.clone()));
                blk.insert("input".into(), tc.args_obj.clone());
                content_blocks.push(JsonValue::Object(blk));
            }
        }
        let mut usage = BTreeMap::new();
        usage.insert("input_tokens".into(), JsonValue::Number(prompt_toks as f64));
        usage.insert("output_tokens".into(), JsonValue::Number(gen_toks as f64));
        let mut root = BTreeMap::new();
        root.insert("id".into(), JsonValue::String(msg_id));
        root.insert("type".into(), JsonValue::String("message".into()));
        root.insert("role".into(), JsonValue::String("assistant".into()));
        root.insert("model".into(), JsonValue::String(h.model_name.clone()));
        root.insert("content".into(), JsonValue::Array(content_blocks));
        root.insert("stop_reason".into(), JsonValue::String(stop_reason.into()));
        root.insert("usage".into(), JsonValue::Object(usage));
        write_json(stream, 200, &JsonValue::Object(root).to_json_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_hy41_native_tool_call_parsing_and_schemas() {
        let raw = "Let me check that.<tool_calls:opensource><tool_call:opensource>run_shell<arg_key:opensource>command</arg_key:opensource><arg_value:opensource>ls -la</arg_value:opensource><arg_key:opensource>timeout</arg_key:opensource><arg_value:opensource>30</arg_value:opensource><arg_key:opensource>strict</arg_key:opensource><arg_value:opensource>true</arg_value:opensource></tool_call:opensource><tool_call:opensource>browser_click<arg_key:opensource>selector</arg_key:opensource><arg_value:opensource>#retry-btn</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let (prefix, calls) = parse_hy41_tool_calls_checked(raw, None);
        assert_eq!(prefix, "Let me check that.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "run_shell");
        assert_eq!(calls[0].args_obj.get("command").and_then(|v| v.as_str()), Some("ls -la"));
        assert_eq!(calls[0].args_obj.get("timeout").and_then(|v| v.as_u64()), Some(30));
        assert_eq!(calls[0].args_obj.get("strict").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(calls[1].name, "browser_click");
        assert_eq!(calls[1].args_obj.get("selector").and_then(|v| v.as_str()), Some("#retry-btn"));

        let anth = JsonValue::parse(r#"{"tools":[{"name":"browser_open","description":"Open URL","input_schema":{"type":"object","properties":{"url":{"type":"string"}}}}],"tool_choice":{"type":"tool","name":"browser_open"}}"#).unwrap();
        let (tjs, hint) = extract_anthropic_tools_json(&anth);
        assert_eq!(tjs.len(), 1);
        assert!(tjs[0].contains("\"parameters\""));
        assert!(hint.unwrap().contains("browser_open"));

        // Safety: max_tokens-truncated incomplete tool_call must NOT emit corrupted half-command!
        let trunc = "<tool_calls:opensource><tool_call:opensource>run_shell<arg_key:opensource>command</arg_key:opensource><arg_value:opensource>rm -rf /tmp/unfin";
        let (_, tcalls) = parse_hy41_tool_calls_checked(trunc, None);
        assert!(tcalls.is_empty());

        // Safety: malformed tool name containing tags & empty allowlist must NEVER emit tool_calls!
        let bad = "<tool_calls:opensource><tool_call:opensource>functions.pwsh</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let (_, bad_calls) = parse_hy41_tool_calls_checked(bad, Some(&["pwsh".to_string()]));
        assert!(bad_calls.is_empty());
        let (_, empty_calls) = parse_hy41_tool_calls_checked(raw, Some(&[]));
        assert!(empty_calls.is_empty());
    }

    #[test]
    fn test_hy41_stop_strings_and_thinking_flags() {
        let mut acc = String::new();
        let stops = vec!["END".to_string(), "\n\n".to_string()];
        let (p1, h1) = hy41_apply_stop_strings(&mut acc, "Hello E", &stops);
        assert_eq!(p1, "Hello E");
        assert!(!h1);
        let (p2, h2) = hy41_apply_stop_strings(&mut acc, "ND world", &stops);
        assert_eq!(p2, "");
        assert!(h2);

        let mut acc2 = String::new();
        let (p3, h3) = hy41_apply_stop_strings(&mut acc2, "val=1610END!", &stops);
        assert_eq!(p3, "val=1610");
        assert!(h3);

        let j1 = JsonValue::parse(r#"{"chat_template_kwargs":{"enable_thinking":false}}"#).unwrap();
        assert!(!hy41_resolve_enable_thinking(&j1));
        let j2 = JsonValue::parse(r#"{"reasoning_effort":"none","enable_thinking":true}"#).unwrap();
        assert!(!hy41_resolve_enable_thinking(&j2));
        let j2b = JsonValue::parse(r#"{"reasoning_effort":"off"}"#).unwrap();
        assert!(!hy41_resolve_enable_thinking(&j2b));
        let j2c = JsonValue::parse(r#"{"thinking":false}"#).unwrap();
        assert!(!hy41_resolve_enable_thinking(&j2c));
        let j2d = JsonValue::parse(r#"{"chat_template_kwargs":{"thinking":false}}"#).unwrap();
        assert!(!hy41_resolve_enable_thinking(&j2d));
        let j3 = JsonValue::parse(r#"{"chat_template_kwargs":{"enable_thinking":null},"enable_thinking":false}"#).unwrap();
        assert!(!hy41_resolve_enable_thinking(&j3));
        let j4 = JsonValue::parse(r#"{}"#).unwrap();
        assert!(hy41_resolve_enable_thinking(&j4));
    }

    #[test]
    fn test_rfc9112_header_smuggling_rejected() {
        // Space before colon
        let mut r = Cursor::new(b"Content-Length : 5\r\n\r\n");
        assert_eq!(parse_headers_rfc9112(&mut r).unwrap_err().0, 400);

        // obs-fold leading space
        let mut r = Cursor::new(b"X-Test: a\r\n b\r\n\r\n");
        assert_eq!(parse_headers_rfc9112(&mut r).unwrap_err().0, 400);

        // Duplicate Content-Length
        let mut r = Cursor::new(b"Content-Length: 5\r\nContent-Length: 5\r\n\r\n");
        assert_eq!(parse_headers_rfc9112(&mut r).unwrap_err().0, 400);

        // Invalid non-numeric Content-Length -> 400 (not 413!)
        let mut r = Cursor::new(b"Content-Length: abc\r\n\r\n");
        assert_eq!(parse_headers_rfc9112(&mut r).unwrap_err().0, 400);

        // Conflicting CL + TE
        let mut r = Cursor::new(b"Content-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n");
        assert_eq!(parse_headers_rfc9112(&mut r).unwrap_err().0, 400);

        // Valid chunked
        let mut r = Cursor::new(b"Host: localhost\r\nTransfer-Encoding: chunked\r\n\r\n");
        let ph = parse_headers_rfc9112(&mut r).unwrap();
        assert!(ph.is_chunked && ph.content_len.is_none());
    }

    #[test]
    fn test_chunked_body_and_trailer_validation() {
        let mut r = Cursor::new(b"5\r\nhello\r\n6\r\n world\r\n0\r\nX-Check: ok\r\n\r\n");
        assert_eq!(read_chunked_body(&mut r).unwrap(), b"hello world");

        let mut bad_trailer = Cursor::new(b"0\r\nBad Trailer : 1\r\n\r\n");
        assert_eq!(read_chunked_body(&mut bad_trailer).unwrap_err().0, 400);
    }

    #[test]
    fn test_null_max_tokens_alias_fallback() {
        let req = JsonValue::parse(r#"{"max_completion_tokens": null, "max_tokens": 128}"#).unwrap();
        assert_eq!(extract_optional_max_tokens(&req).unwrap(), Some(128));

        let req2 = JsonValue::parse(r#"{"max_completion_tokens": 64, "max_tokens": 128}"#).unwrap();
        assert_eq!(extract_optional_max_tokens(&req2).unwrap(), Some(64));

        let req3 = JsonValue::parse(r#"{"max_tokens": 0}"#).unwrap();
        assert!(extract_optional_max_tokens(&req3).is_err());
    }

    #[test]
    fn test_dual_model_zero_vram_routing() {
        assert_eq!(
            resolve_dual_model_cv(Some("qwen-stock"), "qwen", 1.2),
            ("qwen-stock".into(), Some(0.0))
        );
        assert_eq!(
            resolve_dual_model_cv(Some("qwen-steered"), "qwen", 1.2),
            ("qwen-steered".into(), Some(1.2))
        );
        assert_eq!(
            resolve_dual_model_cv(Some("qwen"), "qwen", 1.2),
            ("qwen".into(), None)
        );
        assert_eq!(
            resolve_dual_model_cv(None, "qwen", 0.0),
            ("qwen".into(), None)
        );
    }

    #[test]
    fn test_qwen_thinking_split_and_xml_tool_calls() {
        let (r, c) = qwen_split_thinking("step 1\n</think>\n\n391", true);
        assert_eq!(r.as_deref(), Some("step 1"));
        assert_eq!(c, "391");

        let (r2, c2) = qwen_split_thinking("Direct answer", false);
        assert!(r2.is_none());
        assert_eq!(c2, "Direct answer");

        let raw_tc = "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>";
        let allowed = vec!["get_weather".to_string(), "get_time".to_string()];
        let empty_schemas = BTreeMap::new();
        let (vis, calls) = qwen_parse_tool_calls(raw_tc, &allowed, &empty_schemas, &HashSet::new());
        assert!(vis.is_empty());
        assert_eq!(calls.len(), 1);
        let f = calls[0].get("function").unwrap();
        assert_eq!(f.get("name").and_then(|x| x.as_str()), Some("get_weather"));
        assert_eq!(f.get("arguments").and_then(|x| x.as_str()), Some(r#"{"city":"Tokyo"}"#));

        // Multi-function inside one <tool_call> block
        let multi_tc = "<tool_call>\n<function=get_weather>\n<parameter=city>\nLondon\n</parameter>\n</function>\n<function=get_time>\n<parameter=timezone>\nUTC\n</parameter>\n</function>\n</tool_call>";
        let (vis2, calls2) = qwen_parse_tool_calls(multi_tc, &allowed, &empty_schemas, &HashSet::new());
        assert!(vis2.is_empty());
        assert_eq!(calls2.len(), 2);
        assert_eq!(calls2[1].get("function").unwrap().get("name").and_then(|x| x.as_str()), Some("get_time"));
    }

    #[test]
    fn test_qwen_tool_indentation_strict_schema_and_anthropic_roundtrip() {
        let tools_req = JsonValue::parse(r#"{
            "tools": [
                {
                    "name": "edit_file",
                    "description": "Patch file",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "old_string": {"type": "string"},
                            "port_str": {"type": "string"},
                            "flag_str": {"type": "string"},
                            "line": {"type": "integer"}
                        }
                    }
                },
                {
                    "name": "computer",
                    "description": "Desktop control",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string"},
                            "coordinate": {"type": "array"}
                        }
                    }
                }
            ]
        }"#).unwrap();
        let (tjs, _) = extract_anthropic_tools_json(&tools_req);
        let allowed = extract_tool_names_from_json(&tjs);
        let schemas = extract_tool_param_schemas(&tjs);

        // 4-space Python indentation + string-typed numeric/bool values + functions. prefix + whitespace around '='
        let raw = "<tool_call>\n<function = functions.edit_file>\n<parameter=path>\napp.py\n</parameter>\n<parameter=old_string>\n    def add(a, b):\n        return a + b\n</parameter>\n<parameter=port_str>\n8080\n</parameter>\n<parameter=flag_str>\ntrue\n</parameter>\n<parameter=line>\n42\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=computer>\n<parameter=action>\nleft_click\n</parameter>\n<parameter=coordinate>\n[640, 480]\n</parameter>\n</function>\n</tool_call>";
        let (vis, parsed) = qwen_parse_tool_calls_parsed(raw, &allowed, &schemas);
        assert!(vis.is_empty());
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].name, "edit_file");
        assert_eq!(
            parsed[0].args_obj.get("old_string").and_then(|v| v.as_str()),
            Some("    def add(a, b):\n        return a + b")
        );
        // Strict schema: port_str & flag_str MUST remain JSON strings, while line is integer!
        assert_eq!(parsed[0].args_obj.get("port_str").and_then(|v| v.as_str()), Some("8080"));
        assert_eq!(parsed[0].args_obj.get("flag_str").and_then(|v| v.as_str()), Some("true"));
        assert_eq!(parsed[0].args_obj.get("line").and_then(|v| v.as_u64()), Some(42));
        // Computer-Use coordinate MUST remain JSON array!
        assert_eq!(parsed[1].name, "computer");
        let coords = parsed[1].args_obj.get("coordinate").and_then(|v| v.as_array()).unwrap();
        assert_eq!(coords.len(), 2);
        assert_eq!(coords[0].as_u64(), Some(640));
        assert_eq!(coords[1].as_u64(), Some(480));

        // Unclosed <tool_call> MUST NOT emit partial/broken call
        let partial = "Thinking done.\n<tool_call>\n<function=edit_file>\n<parameter=path>\ntrunc";
        let (pvis, pcalls) = qwen_parse_tool_calls_parsed(partial, &allowed, &schemas);
        assert_eq!(pvis, "Thinking done.");
        assert!(pcalls.is_empty());

        // Anthropic multi-turn tool_use + tool_result parsing for Qwen
        let anth_req = JsonValue::parse(r#"{
            "system": "You are a desktop agent.",
            "messages": [
                {"role": "user", "content": "Click Terminal"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Find Terminal icon"},
                    {"type": "tool_use", "id": "toolu_1", "name": "computer", "input": {"action": "left_click", "coordinate": [120, 80]}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "Clicked (120, 80)"}]}
                ]}
            ]
        }"#).unwrap();
        let mut imgs = Vec::new();
        let msgs = parse_anthropic_qwen_messages(&anth_req, &mut imgs).unwrap();
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[2].0, "assistant");
        assert!(msgs[2].1.contains("<think>\nFind Terminal icon\n</think>"));
        assert!(msgs[2].1.contains("<function=computer>"));
        assert!(msgs[2].1.contains("[120,80]"));
        assert_eq!(msgs[3].0, "tool");
        assert_eq!(msgs[3].1, "Clicked (120, 80)");
    }

    #[test]
    fn test_real_user_ux_helpers() {
        // Unique per-request seed when omitted
        let s1 = next_request_seed();
        let s2 = next_request_seed();
        assert_ne!(s1, s2);
        assert_ne!(s1, 0);

        // Expect: 100-continue parsed cleanly without rejecting
        let mut r = Cursor::new(b"Host: localhost\r\nContent-Length: 10\r\nExpect: 100-continue\r\n\r\n");
        let ph = parse_headers_rfc9112(&mut r).unwrap();
        assert!(ph.expect_continue);
        assert_eq!(ph.content_len, Some(10));

        // response_format json_object & json_schema
        let j_obj = JsonValue::parse(r#"{"response_format":{"type":"json_object"}}"#).unwrap();
        assert!(extract_response_format_hint(&j_obj).unwrap().contains("JSON object"));
        let j_sch = JsonValue::parse(r#"{"response_format":{"type":"json_schema","json_schema":{"name":"u","schema":{"type":"object","properties":{"ok":{"type":"boolean"}}}}}}"#).unwrap();
        assert!(extract_response_format_hint(&j_sch).unwrap().contains("\"boolean\""));
    }

    #[test]
    fn test_nested_xml_tool_call_and_pressure_monitor() {
        // Writing code containing literal </parameter>, </function>, </tool_call> MUST NOT truncate!
        let allowed = vec!["write_file".to_string()];
        let mut schemas = BTreeMap::new();
        let mut wf = BTreeMap::new();
        wf.insert("path".into(), "string".into());
        wf.insert("content".into(), "string".into());
        schemas.insert("write_file".into(), wf);

        let code = "fn parse(s: &str) {\n    let a = \"</parameter>\";\n    let b = \"</function>\";\n    let c = \"</tool_call>\";\n}";
        let raw = format!(
            "<tool_call>\n<function=write_file>\n<parameter=path>\nparser.rs\n</parameter>\n<parameter=content>\n{}\n</parameter>\n</function>\n</tool_call>",
            code
        );
        let (vis, parsed) = qwen_parse_tool_calls_parsed(&raw, &allowed, &schemas);
        assert!(vis.is_empty());
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "write_file");
        assert_eq!(parsed[0].args_obj.get("path").and_then(|v| v.as_str()), Some("parser.rs"));
        assert_eq!(parsed[0].args_obj.get("content").and_then(|v| v.as_str()), Some(code));

        // PressureMonitor /proc/meminfo parsing + hysteresis state transitions
        let sample = "MemTotal:       263842000 kB\nMemFree:        12000000 kB\nMemAvailable:   3072000 kB\n";
        assert_eq!(PressureMonitor::parse_proc_meminfo_avail_mb(sample), Some(3000));
        // Enters Emergency (< 4096 MiB)
        let lv = PressureMonitor::next_level_with_hysteresis(0, 3000);
        assert_eq!(lv, 4);
        // Stays Emergency at 5000 MiB (hysteresis exit is 6144 MiB)
        assert_eq!(PressureMonitor::next_level_with_hysteresis(4, 5000), 4);
        // Recovers to Critical/High at 6500 MiB
        assert_eq!(PressureMonitor::next_level_with_hysteresis(4, 6500), 3);
        // Nominal at 64 GiB
        assert_eq!(PressureMonitor::next_level_with_hysteresis(0, 65536), 0);
    }

    #[test]
    fn test_qwen_interrupted_history_and_tool_loop_guard() {
        let allowed = vec!["run_shell".to_string(), "read_file".to_string()];
        let schemas = BTreeMap::new();
        let tools_json = vec![r#"{"type":"function","function":{"name":"run_shell"}}"#.to_string()];
        let tc_a = "<tool_call>\n<function=run_shell>\n<parameter=command>\npsi\n</parameter>\n</function>\n</tool_call>";
        let tc_b = "<tool_call>\n<function=read_file>\n<parameter=path>\na.log\n</parameter>\n</function>\n</tool_call>";

        // 1. Interrupted stream sanitization: empty stub dropped, unclosed <think> closed, orphan tool_call closed
        let mut interrupted = vec![
            ("user".into(), "Check status".into()),
            ("assistant".into(), "   ".into()),
            ("assistant".into(), format!("<think>\npartial thought{}", tc_a)),
            ("user".into(), "continue".into()),
        ];
        let blk0 = qwen_prepare_messages(&mut interrupted, true, "medium", &tools_json, None, None, false, &allowed, &schemas);
        assert!(blk0.is_empty());
        assert_eq!(interrupted.len(), 5); // system + user + assistant + synthetic tool + user
        assert!(interrupted[2].1.contains("</think>"));
        assert_eq!(interrupted[3].0, "tool");
        assert!(interrupted[3].1.contains("interrupted"));

        // 2. Period-2 alternating ping-pong (A, B, A, B) triggers Loop Guard & blocks repeating A or B, while allowing new C
        let mut pp = vec![
            ("user".into(), "Fix build".into()),
            ("assistant".into(), tc_a.into()),
            ("tool".into(), "out_a".into()),
            ("assistant".into(), tc_b.into()),
            ("tool".into(), "out_b".into()),
            ("assistant".into(), tc_a.into()),
            ("tool".into(), "out_a".into()),
            ("assistant".into(), tc_b.into()),
            ("tool".into(), "out_b".into()),
        ];
        let blk2 = qwen_prepare_messages(&mut pp, true, "medium", &tools_json, None, None, false, &allowed, &schemas);
        assert_eq!(blk2.len(), 2);
        assert!(pp.last().unwrap().1.contains("[Loop Guard:"));
        // Prefix turns before the tail stay clean for prefix cache reuse
        assert!(!pp[3].1.contains("[Loop Guard:"));
        let (vis_rep, calls_rep) = qwen_parse_tool_calls(tc_a, &allowed, &schemas, &blk2);
        assert!(calls_rep.is_empty());
        assert!(vis_rep.contains("repeated tool-call loop"));
        let tc_c = "<tool_call>\n<function=run_shell>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>";
        let (_, calls_new) = qwen_parse_tool_calls(tc_c, &allowed, &schemas, &blk2);
        assert_eq!(calls_new.len(), 1);
    }
}
