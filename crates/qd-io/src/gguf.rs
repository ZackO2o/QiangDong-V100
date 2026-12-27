//! Zero-dependency GGUF v2/v3 parser supporting:
//! - Multi-shard GGUF sets (`-00001-of-00004.gguf` ..)
//! - Split `native.gguf` + `ple.gguf` (Strata / Qwen4Exp layout)
//! - 47-Direction Uncensored Control Vector `.gguf` (`direction.L` tensors)

use crate::mmap::MappedFile;
use qd_core::{Hy41Config, QdError, Qwen4ExpConfig, Result, TensorDType};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub enum GgufMetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrayBool(Vec<bool>),
    ArrayU32(Vec<u32>),
    ArrayI32(Vec<i32>),
    ArrayU64(Vec<u64>),
    ArrayF32(Vec<f32>),
    ArrayStr(Vec<String>),
    SkippedArray { elem_type: u32, len: usize },
}

impl GgufMetaValue {
    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::U8(v) => Some(v as usize),
            Self::U16(v) => Some(v as usize),
            Self::U32(v) => Some(v as usize),
            Self::U64(v) => Some(v as usize),
            Self::I32(v) if v >= 0 => Some(v as usize),
            Self::I64(v) if v >= 0 => Some(v as usize),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: TensorDType,
    pub shard_idx: usize,
    pub data_offset: usize,
    pub byte_size: usize,
}

pub struct GgufArchive {
    pub shards: Vec<MappedFile>,
    pub shard_paths: Vec<PathBuf>,
    pub kv: HashMap<String, GgufMetaValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub tensor_order: Vec<String>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| QdError::Format("GGUF cursor overflow".into()))?;
        if end > self.buf.len() {
            return Err(QdError::Format(format!(
                "GGUF unexpected EOF at {} (need {}, len {})",
                self.pos, n, self.buf.len()
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> { Ok(self.read_bytes(1)?[0]) }
    fn i8(&mut self) -> Result<i8> { Ok(self.read_bytes(1)?[0] as i8) }
    fn u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap())) }
    fn i16(&mut self) -> Result<i16> { Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap())) }
    fn i32(&mut self) -> Result<i32> { Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap())) }
    fn i64(&mut self) -> Result<i64> { Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap())) }
    fn f32(&mut self) -> Result<f32> { Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap())) }
    fn f64(&mut self) -> Result<f64> { Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap())) }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        let b = self.read_bytes(n)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
    fn skip_string(&mut self) -> Result<()> {
        let n = self.u64()? as usize;
        let _ = self.read_bytes(n)?;
        Ok(())
    }

    fn read_value(&mut self, vtype: u32, load_large_arrays: bool) -> Result<GgufMetaValue> {
        Ok(match vtype {
            0 => GgufMetaValue::U8(self.u8()?),
            1 => GgufMetaValue::I8(self.i8()?),
            2 => GgufMetaValue::U16(self.u16()?),
            3 => GgufMetaValue::I16(self.i16()?),
            4 => GgufMetaValue::U32(self.u32()?),
            5 => GgufMetaValue::I32(self.i32()?),
            6 => GgufMetaValue::F32(self.f32()?),
            7 => GgufMetaValue::Bool(self.u8()? != 0),
            8 => GgufMetaValue::Str(self.string()?),
            10 => GgufMetaValue::U64(self.u64()?),
            11 => GgufMetaValue::I64(self.i64()?),
            12 => GgufMetaValue::F64(self.f64()?),
            9 => {
                let et = self.u32()?;
                let cnt = self.u64()? as usize;
                if !load_large_arrays && cnt > 1024 {
                    self.skip_array_elems(et, cnt)?;
                    return Ok(GgufMetaValue::SkippedArray { elem_type: et, len: cnt });
                }
                match et {
                    7 => {
                        let mut v = Vec::with_capacity(cnt);
                        for _ in 0..cnt { v.push(self.u8()? != 0); }
                        GgufMetaValue::ArrayBool(v)
                    }
                    4 => {
                        let mut v = Vec::with_capacity(cnt);
                        for _ in 0..cnt { v.push(self.u32()?); }
                        GgufMetaValue::ArrayU32(v)
                    }
                    5 => {
                        let mut v = Vec::with_capacity(cnt);
                        for _ in 0..cnt { v.push(self.i32()?); }
                        GgufMetaValue::ArrayI32(v)
                    }
                    10 => {
                        let mut v = Vec::with_capacity(cnt);
                        for _ in 0..cnt { v.push(self.u64()?); }
                        GgufMetaValue::ArrayU64(v)
                    }
                    6 => {
                        let mut v = Vec::with_capacity(cnt);
                        for _ in 0..cnt { v.push(self.f32()?); }
                        GgufMetaValue::ArrayF32(v)
                    }
                    8 => {
                        let mut v = Vec::with_capacity(cnt);
                        for _ in 0..cnt { v.push(self.string()?); }
                        GgufMetaValue::ArrayStr(v)
                    }
                    _ => {
                        self.skip_array_elems(et, cnt)?;
                        GgufMetaValue::SkippedArray { elem_type: et, len: cnt }
                    }
                }
            }
            _ => return Err(QdError::Format(format!("Unknown GGUF value type {}", vtype))),
        })
    }

    fn skip_array_elems(&mut self, et: u32, cnt: usize) -> Result<()> {
        let elem_sz = match et {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4 | 5 | 6 => 4,
            10 | 11 | 12 => 8,
            8 => {
                for _ in 0..cnt {
                    self.skip_string()?;
                }
                return Ok(());
            }
            _ => return Err(QdError::Format(format!("Unsupported GGUF array elem type {}", et))),
        };
        let _ = self.read_bytes(cnt * elem_sz)?;
        Ok(())
    }
}

impl GgufArchive {
    /// Open one or more GGUF files (e.g. `native.gguf` + `ple.gguf`, or 4-shard directory).
    pub fn open_paths<P: AsRef<Path>>(paths: &[P], load_tokenizer_arrays: bool) -> Result<Self> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut shard_paths = Vec::with_capacity(paths.len());
        let mut kv = HashMap::new();
        let mut tensors = HashMap::new();
        let mut tensor_order = Vec::new();

        for (shard_idx, p) in paths.iter().enumerate() {
            let pb = p.as_ref().to_path_buf();
            let mf = MappedFile::open(&pb)?;
            let mut cur = Cursor {
                buf: mf.as_slice(),
                pos: 0,
            };
            let magic = cur.read_bytes(4)?;
            if magic != b"GGUF" {
                return Err(QdError::Format(format!(
                    "{} is not a GGUF file (magic={:?})",
                    pb.display(),
                    magic
                )));
            }
            let version = cur.u32()?;
            if version < 2 || version > 3 {
                return Err(QdError::Format(format!("Unsupported GGUF version {}", version)));
            }
            let n_tensors = cur.u64()? as usize;
            let n_kv = cur.u64()? as usize;

            let mut alignment: usize = 32;
            for _ in 0..n_kv {
                let key = cur.string()?;
                let vtype = cur.u32()?;
                let want_large = key.ends_with(".engram.token_map")
                    || (load_tokenizer_arrays
                        && matches!(
                            key.as_str(),
                            "tokenizer.ggml.tokens"
                                | "tokenizer.ggml.merges"
                                | "tokenizer.ggml.token_type"
                        ));
                let val = cur.read_value(vtype, want_large)?;
                if key == "general.alignment" {
                    if let Some(a) = val.as_usize() {
                        alignment = a.max(1);
                    }
                }
                if shard_idx == 0 || !kv.contains_key(&key) {
                    kv.insert(key, val);
                }
            }

            let mut raw_tensors = Vec::with_capacity(n_tensors);
            for _ in 0..n_tensors {
                let name = cur.string()?;
                let ndims = cur.u32()? as usize;
                let mut dims = Vec::with_capacity(ndims);
                for _ in 0..ndims {
                    dims.push(cur.u64()?);
                }
                let raw_dt = cur.u32()?;
                let dtype = TensorDType::from_ggml_u32(raw_dt)
                    .ok_or_else(|| QdError::Format(format!("Unknown GGML dtype {} for {}", raw_dt, name)))?;
                let rel_offset = cur.u64()? as usize;
                raw_tensors.push((name, dims, dtype, rel_offset));
            }

            let data_base = (cur.pos + alignment - 1) / alignment * alignment;
            for (name, dims, dtype, rel_offset) in raw_tensors {
                let byte_size = dtype.total_bytes(&dims) as usize;
                let data_offset = data_base + rel_offset;
                let info = GgufTensorInfo {
                    name: name.clone(),
                    dims,
                    dtype,
                    shard_idx,
                    data_offset,
                    byte_size,
                };
                if !tensors.contains_key(&name) {
                    tensor_order.push(name.clone());
                }
                tensors.insert(name, info);
            }

            shards.push(mf);
            shard_paths.push(pb);
        }

        Ok(Self {
            shards,
            shard_paths,
            kv,
            tensors,
            tensor_order,
        })
    }

    /// Auto-discover GGUF files inside a directory or single file path, plus optional extra shards (e.g. `--ple`).
    pub fn open_auto_with_extra<P: AsRef<Path>>(
        path: P,
        extra_shards: &[PathBuf],
        load_tokenizer_arrays: bool,
    ) -> Result<Self> {
        let p = path.as_ref();
        let mut list: Vec<PathBuf> = if p.is_file() {
            let mut l = vec![p.to_path_buf()];
            if let Some(parent) = p.parent() {
                if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                    if fname == "native.gguf" {
                        let ple = parent.join("ple.gguf");
                        if ple.is_file() {
                            l.push(ple);
                        }
                    } else if let Some(of_pos) = fname.rfind("-of-") {
                        let prefix_part = &fname[..of_pos];
                        if let Some(dash_pos) = prefix_part.rfind('-') {
                            let prefix = &fname[..dash_pos + 1];
                            let suffix = &fname[of_pos..];
                            let mut siblings = Vec::new();
                            if let Ok(rd) = std::fs::read_dir(parent) {
                                for ent in rd.flatten() {
                                    let ep = ent.path();
                                    if ep.is_file() {
                                        if let Some(s) = ep.file_name().and_then(|x| x.to_str()) {
                                            if s.starts_with(prefix) && s.ends_with(suffix) {
                                                siblings.push(ep);
                                            }
                                        }
                                    }
                                }
                            }
                            siblings.sort();
                            if siblings.len() > 1 {
                                l = siblings;
                            }
                        }
                    }
                }
            }
            l
        } else {
            let mut ggufs: Vec<PathBuf> = Vec::new();
            for entry in std::fs::read_dir(p)? {
                let entry = entry?;
                let ep = entry.path();
                if ep.is_file() {
                    if let Some(ext) = ep.extension().and_then(|s| s.to_str()) {
                        if ext.eq_ignore_ascii_case("gguf") {
                            let fname = ep.file_name().and_then(|s| s.to_str()).unwrap_or("");
                            let fl = fname.to_ascii_lowercase();
                            if !fl.starts_with("mmproj")
                                && !fl.contains("control-vector")
                                && !fl.contains("dfly")
                            {
                                ggufs.push(ep);
                            }
                        }
                    }
                }
            }
            ggufs.sort();
            if ggufs.is_empty() {
                return Err(QdError::Format(format!("No .gguf files found in {}", p.display())));
            }
            ggufs
        };

        for ex in extra_shards {
            if !list.iter().any(|x| x == ex) {
                list.push(ex.clone());
            }
        }
        Self::open_paths(&list, load_tokenizer_arrays)
    }

    /// Auto-discover GGUF files inside a directory or single file path (including multi-shard `-00001-of-0000N.gguf`!).
    pub fn open_auto<P: AsRef<Path>>(path: P, load_tokenizer_arrays: bool) -> Result<Self> {
        Self::open_auto_with_extra(path, &[], load_tokenizer_arrays)
    }

    pub fn architecture(&self) -> &str {
        self.kv
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen4exp")
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| QdError::Format(format!("Missing tensor '{}'", name)))?;
        self.shards[info.shard_idx].slice(info.data_offset, info.byte_size)
    }

    pub fn tensor_info(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.get(name)
    }

    pub fn extract_qwen4exp_config(&self) -> Qwen4ExpConfig {
        let mut c = Qwen4ExpConfig::default();
        if let Some(s) = self.kv.get("general.name").and_then(|v| v.as_str()) {
            c.name = s.to_string();
        }
        if let Some(s) = self.kv.get("general.architecture").and_then(|v| v.as_str()) {
            c.architecture = s.to_string();
        }
        let p = &c.architecture;
        let get_u = |k: &str| self.kv.get(&format!("{}.{}", p, k)).and_then(|v| v.as_usize());
        let get_f = |k: &str| self.kv.get(&format!("{}.{}", p, k)).and_then(|v| v.as_f32());

        if let Some(v) = get_u("block_count") { c.block_count = v; }
        if let Some(v) = get_u("context_length") { c.context_length = v; }
        if let Some(v) = get_u("embedding_length") { c.embedding_length = v; }
        if let Some(v) = get_u("attention.head_count") { c.head_count = v; }
        if let Some(v) = get_u("attention.head_count_kv") { c.head_count_kv = v; }
        if let Some(v) = get_u("attention.key_length") { c.key_length = v; }
        if let Some(v) = get_u("attention.value_length") { c.value_length = v; }
        if let Some(v) = get_u("rope.dimension_count") { c.rope_dim = v; }
        if let Some(v) = get_f("rope.freq_base") { c.rope_freq_base = v; }
        if let Some(v) = get_f("attention.layer_norm_rms_epsilon") { c.rms_norm_eps = v; }
        if let Some(v) = get_u("expert_count") { c.expert_count = v; }
        if let Some(v) = get_u("expert_used_count") { c.expert_used_count = v; }
        if let Some(v) = get_u("expert_feed_forward_length") { c.expert_ffn_len = v; }
        if let Some(v) = get_u("expert_shared_feed_forward_length") { c.shared_ffn_len = v; }
        if let Some(v) = get_u("ssm.conv_kernel") { c.ssm_conv_kernel = v; }
        if let Some(v) = get_u("ssm.state_size") { c.ssm_state_size = v; }
        if let Some(v) = get_u("ssm.group_count") { c.ssm_group_count = v; }
        if let Some(v) = get_u("ssm.time_step_rank") { c.ssm_time_step_rank = v; }
        if let Some(v) = get_u("ssm.inner_size") { c.ssm_inner_size = v; }
        if let Some(v) = get_u("full_attention_interval") { c.full_attention_interval = v; }
        if let Some(v) = get_u("hyper_connection.count") { c.hc_count = v; }
        if let Some(v) = get_u("hyper_connection.low_rank") { c.hc_low_rank = v; }
        if let Some(v) = get_u("attention.indexer.head_count") { c.indexer_heads = v; }
        if let Some(v) = get_u("attention.indexer.key_length") { c.indexer_key_len = v; }
        if let Some(v) = get_u("attention.indexer.top_k") { c.indexer_top_k = v; }
        if let Some(v) = get_u("ple.ngram_size") { c.ple_ngram_size = v; }
        if let Some(v) = get_u("ple.heads_per_ngram") { c.ple_heads_per_ngram = v; }
        if let Some(v) = get_u("ple.conv_kernel") { c.ple_conv_kernel = v; }
        if let Some(v) = get_u("embedding_length_per_layer_input") { c.ple_dim = v; }
        if let Some(v) = get_u("ple.eos_token_id") { c.ple_eos_token_id = v as u32; }
        if let Some(v) = get_u("ple.image_token_id") { c.ple_image_token_id = v as u32; }

        if let Some(GgufMetaValue::ArrayU32(arr)) = self.kv.get(&format!("{}.ple.layers", p)) {
            c.ple_layers = arr.iter().map(|&x| x as usize).collect();
        } else if let Some(GgufMetaValue::ArrayI32(arr)) = self.kv.get(&format!("{}.ple.layers", p)) {
            c.ple_layers = arr.iter().map(|&x| x as usize).collect();
        }
        if let Some(GgufMetaValue::ArrayU64(arr)) = self.kv.get(&format!("{}.ple.layer_multipliers", p)) {
            c.ple_multipliers = arr.clone();
        }
        if let Some(GgufMetaValue::ArrayU64(arr)) = self.kv.get(&format!("{}.ple.head_offsets", p)) {
            c.ple_head_offsets = arr.clone();
        }
        if let Some(GgufMetaValue::ArrayU64(arr)) = self.kv.get(&format!("{}.ple.head_vocab_sizes", p)) {
            c.ple_head_vocab_sizes = arr.clone();
        }

        if let Some(v) = self.kv.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_usize()) {
            c.eos_token_id = v as u32;
        }
        if let Some(v) = self.kv.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_usize()) {
            c.bos_token_id = v as u32;
        }
        if let Some(v) = self.kv.get("tokenizer.ggml.padding_token_id").and_then(|v| v.as_usize()) {
            c.pad_token_id = v as u32;
        }
        if let Some(info) = self.tensors.get("token_embd.weight") {
            if info.dims.len() >= 2 {
                c.vocab_size = info.dims[1] as usize;
            }
        }
        c
    }

    pub fn extract_hy41_config(&self) -> Hy41Config {
        let mut c = Hy41Config::default();
        if let Some(s) = self.kv.get("general.name").and_then(|v| v.as_str()) {
            c.name = s.to_string();
        }
        if let Some(s) = self.kv.get("general.architecture").and_then(|v| v.as_str()) {
            c.architecture = s.to_string();
        }
        let p = &c.architecture;
        let get_u = |k: &str| self.kv.get(&format!("{}.{}", p, k)).and_then(|v| v.as_usize());
        let get_f = |k: &str| self.kv.get(&format!("{}.{}", p, k)).and_then(|v| v.as_f32());
        let get_b = |k: &str| match self.kv.get(&format!("{}.{}", p, k)) {
            Some(GgufMetaValue::Bool(b)) => Some(*b),
            _ => None,
        };

        if let Some(v) = get_u("block_count") { c.block_count = v; }
        if let Some(v) = get_u("leading_dense_block_count") { c.leading_dense_blocks = v; }
        if let Some(v) = get_u("context_length") { c.context_length = v; }
        if let Some(v) = get_u("embedding_length") { c.embedding_length = v; }
        if let Some(v) = get_u("feed_forward_length") { c.feed_forward_length = v; }
        if let Some(v) = get_u("attention.q_lora_rank") { c.q_lora_rank = v; }
        if let Some(v) = get_u("attention.kv_lora_rank") { c.kv_lora_rank = v; }
        if let Some(v) = get_u("attention.key_length_mla") { c.key_length_mla = v; }
        if let Some(v) = get_u("attention.value_length_mla") { c.value_length_mla = v; }
        if let Some(v) = get_u("rope.dimension_count") { c.rope_dim = v; }
        if let Some(v) = get_f("rope.freq_base") { c.rope_freq_base = v; }
        if let Some(v) = get_f("rope.freq_base_swa") { c.rope_freq_base_swa = v; }
        if let Some(v) = get_f("attention.layer_norm_rms_epsilon") { c.rms_norm_eps = v; }
        if let Some(v) = get_u("attention.sliding_window") { c.sliding_window = v; }
        if let Some(v) = get_u("hyper_connection.count") { c.hc_count = v; }
        if let Some(v) = get_f("hyper_connection.epsilon") { c.hc_eps = v; }
        if let Some(v) = get_f("hyper_connection.magnitude") { c.hc_magnitude = v; }
        if let Some(v) = get_u("attention.indexer.head_count") { c.indexer_heads = v; }
        if let Some(v) = get_u("attention.indexer.key_length") { c.indexer_key_len = v; }
        if let Some(v) = get_u("attention.indexer.top_k") { c.indexer_top_k = v; }
        if let Some(v) = get_u("attention.indexer.kpool") { c.indexer_kpool = v; }
        if let Some(v) = get_b("attention.indexer.kpool_select_tail") { c.indexer_kpool_select_tail = v; }
        if let Some(v) = get_u("expert_count") { c.expert_count = v; }
        if let Some(v) = get_u("expert_used_count") { c.expert_used_count = v; }
        if let Some(v) = get_u("expert_feed_forward_length") { c.expert_ffn_len = v; }
        if let Some(v) = get_u("expert_latent_length") { c.expert_latent_len = v; }
        if let Some(v) = get_u("expert_shared_count") { c.expert_shared_count = v; }
        if let Some(v) = get_f("expert_weights_scale") { c.expert_weights_scale = v; }
        if let Some(v) = get_b("expert_weights_norm") { c.expert_weights_norm = v; }

        if let Some(GgufMetaValue::ArrayU32(arr)) = self.kv.get(&format!("{}.attention.head_count", p)) {
            c.head_count_per_layer = arr.iter().map(|&x| x as usize).collect();
        } else if let Some(GgufMetaValue::ArrayI32(arr)) = self.kv.get(&format!("{}.attention.head_count", p)) {
            c.head_count_per_layer = arr.iter().map(|&x| x as usize).collect();
        }
        if let Some(GgufMetaValue::ArrayBool(arr)) = self.kv.get(&format!("{}.attention.sliding_window_pattern", p)) {
            c.is_swa_layer = arr.clone();
        }
        if let Some(GgufMetaValue::ArrayBool(arr)) = self.kv.get(&format!("{}.attention.indexer.types", p)) {
            c.is_indexer_full = arr.clone();
        }
        if let Some(GgufMetaValue::ArrayF32(arr)) = self.kv.get(&format!("{}.swiglu_clamp_exp", p)) {
            if let Some(&v) = arr.first() { c.swiglu_clamp_exp = v; }
        } else if let Some(v) = get_f("swiglu_clamp_exp") {
            c.swiglu_clamp_exp = v;
        }
        if let Some(GgufMetaValue::ArrayU32(arr)) = self.kv.get(&format!("{}.rope.dimension_sections", p)) {
            for (i, &v) in arr.iter().take(4).enumerate() { c.rope_sections[i] = v; }
        } else if let Some(GgufMetaValue::ArrayI32(arr)) = self.kv.get(&format!("{}.rope.dimension_sections", p)) {
            for (i, &v) in arr.iter().take(4).enumerate() { c.rope_sections[i] = v as u32; }
        }

        // Engram / PLE metadata
        if let Some(GgufMetaValue::ArrayU32(arr)) = self.kv.get(&format!("{}.ple.layers", p)) {
            c.ple_layers = arr.iter().map(|&x| x as usize).collect();
        } else if let Some(GgufMetaValue::ArrayI32(arr)) = self.kv.get(&format!("{}.ple.layers", p)) {
            c.ple_layers = arr.iter().map(|&x| x as usize).collect();
        }
        if let Some(v) = get_u("ple.ngram_size") { c.ple_ngram_size = v; }
        if let Some(v) = get_u("ple.heads_per_ngram") { c.ple_heads_per_ngram = v; }
        if let Some(v) = get_u("embedding_length_per_layer_input") { c.ple_head_dim = v; }
        if let Some(GgufMetaValue::ArrayU64(arr)) = self.kv.get(&format!("{}.ple.layer_multipliers", p)) {
            c.ple_multipliers = arr.clone();
        }
        if let Some(GgufMetaValue::ArrayU32(arr)) = self.kv.get(&format!("{}.ple.head_offsets", p)) {
            c.ple_head_offsets = arr.clone();
        } else if let Some(GgufMetaValue::ArrayU64(arr)) = self.kv.get(&format!("{}.ple.head_offsets", p)) {
            c.ple_head_offsets = arr.iter().map(|&x| x as u32).collect();
        }
        if let Some(GgufMetaValue::ArrayU32(arr)) = self.kv.get(&format!("{}.ple.head_vocab_sizes", p)) {
            c.ple_head_vocab_sizes = arr.clone();
        } else if let Some(GgufMetaValue::ArrayU64(arr)) = self.kv.get(&format!("{}.ple.head_vocab_sizes", p)) {
            c.ple_head_vocab_sizes = arr.iter().map(|&x| x as u32).collect();
        }
        if let Some(v) = get_u("engram.pad_token_id") { c.engram_pad_id = v as u32; }
        if let Some(GgufMetaValue::ArrayI32(arr)) = self.kv.get(&format!("{}.engram.token_map", p)) {
            c.engram_token_map = arr.clone();
        }

        if let Some(v) = self.kv.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_usize()) {
            c.eos_token_id = v as u32;
        }
        if let Some(v) = self.kv.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_usize()) {
            c.bos_token_id = v as u32;
        }
        if let Some(v) = self.kv.get("tokenizer.ggml.padding_token_id").and_then(|v| v.as_usize()) {
            c.pad_token_id = v as u32;
        }
        if let Some(info) = self.tensors.get("token_embd.weight") {
            if info.dims.len() >= 2 {
                c.vocab_size = info.dims[1] as usize;
            }
        }
        c
    }
}

/// Loaded per-layer steering directions from the official 47-direction Control Vector `.gguf`.
#[derive(Debug, Clone)]
pub struct ControlVectorData {
    pub hidden_dim: usize,
    pub directions: HashMap<usize, Vec<f32>>,
}

impl ControlVectorData {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let arch = GgufArchive::open_paths(&[path], false)?;
        let mut directions = HashMap::new();
        let mut hidden_dim = 0usize;

        for name in &arch.tensor_order {
            if let Some(rest) = name.strip_prefix("direction.") {
                if let Ok(layer_idx) = rest.parse::<usize>() {
                    let info = &arch.tensors[name];
                    let raw = arch.tensor_bytes(name)?;
                    let vec_f32: Vec<f32> = match info.dtype {
                        TensorDType::F32 => raw
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                            .collect(),
                        TensorDType::F16 => raw
                            .chunks_exact(2)
                            .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                            .collect(),
                        TensorDType::BF16 => raw
                            .chunks_exact(2)
                            .map(|c| {
                                let bits = (u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16;
                                f32::from_bits(bits)
                            })
                            .collect(),
                        dt => {
                            return Err(QdError::Format(format!(
                                "Unsupported control vector dtype {:?} for {}",
                                dt, name
                            )));
                        }
                    };
                    if hidden_dim == 0 {
                        hidden_dim = vec_f32.len();
                    }
                    directions.insert(layer_idx, vec_f32);
                }
            }
        }
        if directions.is_empty() {
            return Err(QdError::Format("No direction.<L> tensors found in control vector GGUF".into()));
        }
        Ok(Self { hidden_dim, directions })
    }
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}
