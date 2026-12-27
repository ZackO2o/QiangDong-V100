//! GGML & Safetensors quantized tensor layout definitions.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TensorDType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    IQ1M = 29,
    BF16 = 30,
    Q2_0 = 42,     // GGML 2-bit ternary (64 elems / 18 bytes)
    W4NL64 = 100,  // QiangDong native 64-group 4-bit nonlinear pack
    Q8_0Soa = 101, // QiangDong Volta 128-bit SOA prepacked Q8_0 (0 extra VRAM, __dp4a + LDG.E.128)
    Q4_0Soa = 102, // QiangDong Volta 128-bit SOA prepacked Q4_0 (4.5 bpw, __dp4a + LDG.E.128)
    Q6KSoa = 103,    // QiangDong Volta 64/128-bit SOA prepacked Q6_K (0 extra VRAM, bit-exact LDG.E.64)
    IQ2SSoa = 104,   // QiangDong Volta 0-byte-overhead coalesced SOA IQ2_S (2x LDG.E.U16 + shfl d!)
    IQ3XXSSoa = 105, // QiangDong Volta 0-byte-overhead coalesced SOA IQ3_XXS (LDG.E.U16 + LDG.E.32 + shfl d!)
    IQ3SSoa = 106,   // QiangDong Volta 0-byte-overhead coalesced SOA IQ3_S (coalesced qs/signs/qh + shfl d/sc!)
}

impl TensorDType {
    pub fn from_ggml_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            16 => Some(Self::IQ2XXS),
            17 => Some(Self::IQ2XS),
            18 => Some(Self::IQ3XXS),
            19 => Some(Self::IQ1S),
            20 => Some(Self::IQ4NL),
            21 => Some(Self::IQ3S),
            22 => Some(Self::IQ2S),
            23 => Some(Self::IQ4XS),
            29 => Some(Self::IQ1M),
            30 => Some(Self::BF16),
            42 => Some(Self::Q2_0),
            100 => Some(Self::W4NL64),
            101 => Some(Self::Q8_0Soa),
            102 => Some(Self::Q4_0Soa),
            103 => Some(Self::Q6KSoa),
            104 => Some(Self::IQ2SSoa),
            105 => Some(Self::IQ3XXSSoa),
            106 => Some(Self::IQ3SSoa),
            _ => None,
        }
    }

    /// Number of scalar elements per quantization block.
    pub fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 | Self::IQ4NL | Self::Q8_0Soa | Self::Q4_0Soa => 32,
            Self::W4NL64 | Self::Q2_0 => 64,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q6KSoa
            | Self::IQ2XXS | Self::IQ2XS | Self::IQ3XXS | Self::IQ3XXSSoa | Self::IQ1S
            | Self::IQ3S | Self::IQ3SSoa | Self::IQ2S | Self::IQ2SSoa | Self::IQ4XS | Self::IQ1M => 256,
        }
    }

    /// Exact byte size of one quantization block (matching GGML binary layout).
    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 | Self::Q4_0Soa => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 | Self::Q8_0Soa => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K | Self::Q6KSoa => 210,
            Self::IQ2XXS => 66,
            Self::IQ2XS => 74,
            Self::IQ3XXS | Self::IQ3XXSSoa => 98,
            Self::IQ1S => 50,
            Self::IQ4NL => 18,
            Self::IQ3S | Self::IQ3SSoa => 110,
            Self::IQ2S | Self::IQ2SSoa => 82,
            Self::IQ4XS => 136,
            Self::IQ1M => 56,
            Self::Q2_0 => 18,
            Self::W4NL64 => 34, // 2B FP16 scale + 32B 4-bit nibbles
        }
    }

    pub fn row_bytes(self, ne0: usize) -> usize {
        let be = self.block_elems();
        assert!(ne0 % be == 0, "ne0={} not divisible by block_elems={}", ne0, be);
        (ne0 / be) * self.block_bytes()
    }

    pub fn total_bytes(self, dims: &[u64]) -> u64 {
        if dims.is_empty() {
            return 0;
        }
        let ne0 = dims[0] as usize;
        let rows: u64 = dims[1..].iter().copied().product::<u64>().max(1);
        (self.row_bytes(ne0) as u64) * rows
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::IQ2XXS => "IQ2_XXS",
            Self::IQ2XS => "IQ2_XS",
            Self::IQ3XXS => "IQ3_XXS",
            Self::IQ1S => "IQ1_S",
            Self::IQ4NL => "IQ4_NL",
            Self::IQ3S => "IQ3_S",
            Self::IQ2S => "IQ2_S",
            Self::IQ4XS => "IQ4_XS",
            Self::IQ1M => "IQ1_M",
            Self::Q2_0 => "Q2_0",
            Self::W4NL64 => "W4NL64",
            Self::Q8_0Soa => "Q8_0_SOA",
            Self::Q4_0Soa => "Q4_0_SOA",
            Self::Q6KSoa => "Q6_K_SOA",
            Self::IQ2SSoa => "IQ2_S_SOA",
            Self::IQ3XXSSoa => "IQ3_XXS_SOA",
            Self::IQ3SSoa => "IQ3_S_SOA",
        }
    }
}
