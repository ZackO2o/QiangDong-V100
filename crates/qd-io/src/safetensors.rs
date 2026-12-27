//! Zero-copy Hugging Face `*.safetensors` reader (zero external crates).

use crate::mmap::MappedFile;
use qd_core::{JsonValue, QdError, Result};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct SafetensorsTensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data_start: usize,
    pub data_end: usize,
}

pub struct SafetensorsFile {
    mapped: MappedFile,
    data_base: usize,
    pub tensors: HashMap<String, SafetensorsTensorInfo>,
}

impl SafetensorsFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mapped = MappedFile::open(path)?;
        if mapped.len() < 8 {
            return Err(QdError::Format("Safetensors file too small".into()));
        }
        let hdr_len = u64::from_le_bytes(mapped.as_slice()[0..8].try_into().unwrap()) as usize;
        let data_base = 8 + hdr_len;
        if data_base > mapped.len() {
            return Err(QdError::Format("Safetensors header length exceeds file size".into()));
        }
        let hdr_str = std::str::from_utf8(&mapped.as_slice()[8..data_base])
            .map_err(|_| QdError::Format("Safetensors header is not UTF-8".into()))?;
        let root = JsonValue::parse(hdr_str)?;
        let obj = root
            .as_object()
            .ok_or_else(|| QdError::Format("Safetensors header is not a JSON object".into()))?;

        let mut tensors = HashMap::new();
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v
                .get("dtype")
                .and_then(|x| x.as_str())
                .unwrap_or("F16")
                .to_string();
            let shape: Vec<u64> = v
                .get("shape")
                .and_then(|x| x.as_array())
                .map(|a| a.iter().filter_map(|n| n.as_u64()).collect())
                .unwrap_or_default();
            let offs: Vec<u64> = v
                .get("data_offsets")
                .and_then(|x| x.as_array())
                .map(|a| a.iter().filter_map(|n| n.as_u64()).collect())
                .unwrap_or_default();
            if offs.len() == 2 {
                tensors.insert(
                    k.clone(),
                    SafetensorsTensorInfo {
                        name: k.clone(),
                        dtype,
                        shape,
                        data_start: offs[0] as usize,
                        data_end: offs[1] as usize,
                    },
                );
            }
        }

        Ok(Self {
            mapped,
            data_base,
            tensors,
        })
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| QdError::Format(format!("Missing safetensors tensor '{}'", name)))?;
        self.mapped
            .slice(self.data_base + info.data_start, info.data_end - info.data_start)
    }
}
