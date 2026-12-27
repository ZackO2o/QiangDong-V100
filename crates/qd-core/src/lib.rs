//! QiangDong Core — Zero-dependency architectural types, GGML/Safetensors dtype math,
//! exclusive 2x V100 (64 GB HBM2) + 256 GB Dual-NUMA memory ledger, and RFC 8259 JSON.

pub mod config;
pub mod dtype;
pub mod json;
pub mod ledger;

pub use config::{ControlVectorConfig, Hy41Config, Qwen4ExpConfig, SamplingParams};
pub use dtype::TensorDType;
pub use json::JsonValue;
pub use ledger::{ExclusivePlan, HardwareProfile, LayerPlacement};

use std::fmt;

#[derive(Debug)]
pub enum QdError {
    Io(std::io::Error),
    Format(String),
    Cuda(i32, String),
    InvalidArg(String),
    ContextExceeded { requested: usize, limit: usize },
}

impl fmt::Display for QdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QdError::Io(e) => write!(f, "I/O error: {}", e),
            QdError::Format(s) => write!(f, "Format error: {}", s),
            QdError::Cuda(code, s) => write!(f, "CUDA error ({}): {}", code, s),
            QdError::InvalidArg(s) => write!(f, "Invalid argument: {}", s),
            QdError::ContextExceeded { requested, limit } => {
                write!(f, "Context length {} exceeds limit {}", requested, limit)
            }
        }
    }
}

impl std::error::Error for QdError {}

impl From<std::io::Error> for QdError {
    fn from(e: std::io::Error) -> Self {
        QdError::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, QdError>;
