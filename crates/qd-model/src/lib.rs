//! QiangDong Engine:
//! - 48-Layer `qwen4exp` Engine (`Swift-1.5-Qwen3.8-Flash-Next` + 47-dim Control Vector)
//! - 42-Layer `hy_v4_flash` Engine (`Hy4.1-flash` + 4-Layer Engram + Gated MLA + 512E LatentMoE + DFly2.1)
//! Engineered from first principles for 2× Tesla V100 PCIe 32GB (`sm_70`) + 256 GB Dual-NUMA X99.

pub mod batch_engine;
pub mod engine;
pub mod hy41_dfly2;
pub mod hy41_engram;
pub mod hy41_engine;
pub mod hy41_vision;
pub mod image;
pub mod mtp;
pub mod ple;
pub mod vision;

pub use batch_engine::{
    BatchRequest, BatchRequestStats, BatchStreamEvent, ConcurrentBenchReport, PipelineBatchEngine,
};
pub use engine::{BenchMetrics, GenerateStats, QiangDongEngine};
pub use hy41_dfly2::Hy41DFly2Drafter;
pub use hy41_engram::Hy41EngramTable;
pub use hy41_engine::{compute_vis_hash, Hy41BenchReport, Hy41Engine, Hy41GenerateStats};
pub use hy41_vision::{
    encode_hy41_multimodal_chat, encode_hy41_multimodal_chat_mrope, encode_hy41_multimodal_chat_rich,
    Hy41MultimodalPayload, Hy41VisionEncoder,
};
pub use image::{decode_base64, RgbImage};
pub use mtp::MtpDrafter;
pub use ple::PleNgramTable;
pub use vision::{
    encode_multimodal_chat, encode_multimodal_chat_mrope, Qwen3VlVisionEncoder, IMAGE_PLACEHOLDER,
};
