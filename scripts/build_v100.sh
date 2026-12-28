#!/usr/bin/env bash
# QiangDong — One-Command Build + Strict sm_70 0-Spill SASS Audit
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
export PATH="/root/.cargo/bin:$PATH"

HOST_CXX="${HOST_CXX:-/usr/bin/g++-13}"
if [ ! -x "$HOST_CXX" ]; then
    HOST_CXX="$(command -v g++)"
fi
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
if [ ! -x "$NVCC" ]; then
    NVCC="$(command -v nvcc)"
fi

mkdir -p target/cuda_obj

echo "=== [1/4] Compiling QiangDong Native Volta (sm_70) CUDA Kernels ==="
echo "  NVCC     : $NVCC"
echo "  HOST_CXX : $HOST_CXX"

NVCC_FLAGS=(
    -O3
    -std=c++17
    -arch=sm_70
    -ccbin "$HOST_CXX"
    -Xcompiler "-fPIC,-O3,-mavx2,-mfma,-fopenmp"
    --use_fast_math
    --expt-relaxed-constexpr
    -Xptxas "-v,-warn-spills,-warn-lmem-usage"
    -Icsrc
)

for src in csrc/qd_kernels_quant.cu csrc/qd_kernels_iq.cu csrc/qd_kernels_cert_head.cu csrc/qd_kernels_prefill_hmma.cu csrc/qd_kernels_qwen4exp.cu csrc/qd_kernels_hy41.cu csrc/qd_kernels_vision.cu csrc/qd_kernels_tp2.cu csrc/qd_runtime.cu; do
    base="$(basename "$src" .cu)"
    echo "  -> $src"
    "$NVCC" "${NVCC_FLAGS[@]}" -c "$src" -o "target/cuda_obj/${base}.o"
done

echo "  -> csrc/qd_cpu_moe.cpp (24-core AVX2+FMA3+F16C OpenMP)"
"$HOST_CXX" -O3 -std=c++17 -fPIC -mavx2 -mfma -mf16c -fopenmp -Icsrc -c csrc/qd_cpu_moe.cpp -o target/cuda_obj/qd_cpu_moe.o

rm -f target/libqd_cuda.a
ar rcs target/libqd_cuda.a target/cuda_obj/*.o
echo "  [OK] Built target/libqd_cuda.a"

echo "=== [2/4] Strict sm_70 0-Spill SASS Audit ==="
bash scripts/audit_sass.sh target/libqd_cuda.a

echo "=== [3/4] Compiling Pure Rust Zero-Crate Workspace ==="
export QD_CUDA_LIB_DIR="$ROOT_DIR/target"
export CUDA_LIB_DIR="${CUDA_LIB_DIR:-/usr/lib/x86_64-linux-gnu}"
if [ -d /usr/local/cuda/lib64 ]; then
    export CUDA_LIB_DIR="/usr/local/cuda/lib64"
fi
export RUSTFLAGS="${RUSTFLAGS:--D warnings}"
cargo build --release --workspace

echo "=== [4/4] Running Workspace Unit Tests ==="
cargo test --release --workspace

echo "[SUCCESS] QiangDong binary ready: $ROOT_DIR/target/release/qiangdong"
