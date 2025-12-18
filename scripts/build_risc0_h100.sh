#!/usr/bin/env bash
set -euo pipefail

# Build helper for RISC0 host/guest with CUDA (H100) or CPU.
# Usage: ./scripts/build_risc0_h100.sh [cpu|cuda]  (default: cuda)

MODE=${1:-cuda}
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/risc0"

export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$ROOT/target-h100"}
export PATH="${HOME}/.risc0/bin:${HOME}/.cargo/bin:${PATH}"

if [[ "$MODE" != "cpu" && "$MODE" != "cuda" ]]; then
  echo "Usage: $0 [cpu|cuda]" >&2
  exit 1
fi

FEATURES=()
if [[ "$MODE" == "cuda" ]]; then
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.2}
export PATH="$CUDA_HOME/bin:${PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="$CUDA_HOME/lib64:${LIBRARY_PATH:-}"
HOST_CC=${HOST_CC:-/usr/bin/gcc-12}
if [[ ! -x "$HOST_CC" ]]; then
  HOST_CC=/usr/bin/gcc
fi
export CC=${CC:-$HOST_CC}
export CXX=${CXX:-${HOST_CC/gcc/g++}}
export CUDA_HOST_COMPILER=${CUDA_HOST_COMPILER:-$HOST_CC}
  export RISC0_CUDA_ARCH=${RISC0_CUDA_ARCH:-90a}
  FEATURES+=(--features cuda)
  echo "[risc0] CUDA mode enabled (CUDA_HOME=${CUDA_HOME}, CC=${CC}, ARCH=${RISC0_CUDA_ARCH})"
else
  echo "[risc0] CPU mode build"
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "cargo not found; install Rust/rzup first." >&2
  exit 1
fi

cargo build --release -p zk-genguard-host "${FEATURES[@]}"
echo "[risc0] build complete -> host/target/release/zk-genguard-host"
