//! QiangDong Zero-Copy I/O — Multi-shard GGUF v3, split native/PLE, Control Vector GGUF,
//! and direct Safetensors loader with Linux mmap + THP + NUMA memory advisory.

pub mod gguf;
pub mod mmap;
pub mod safetensors;

pub use gguf::{f16_to_f32, ControlVectorData, GgufArchive, GgufMetaValue, GgufTensorInfo};
pub use mmap::MappedFile;
pub use safetensors::{SafetensorsFile, SafetensorsTensorInfo};
