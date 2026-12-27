#!/usr/bin/env bash
# Download Uncensored 47-Direction Control Vector & Optional Swift-1.5-Qwen3.8-Flash-Next Assets
set -euo pipefail

VEC_DIR="${VEC_DIR:-/data/models/control-vectors}"
mkdir -p "$VEC_DIR"

echo "=== Downloading Official 47-Direction Uncensored Control Vector (473 KiB) ==="
curl -fL -C - -o "${VEC_DIR}/qwen3.8-flash-next-qwen4exp-2560-48-control-vector.gguf" \
  "https://codeberg.org/StillDeadcode/radiance/raw/branch/main/data/vectors/qwen3.8-flash-next-qwen4exp-2560-48-control-vector.gguf"

ls -lh "${VEC_DIR}/qwen3.8-flash-next-qwen4exp-2560-48-control-vector.gguf"
echo "[OK] Control Vector ready."
