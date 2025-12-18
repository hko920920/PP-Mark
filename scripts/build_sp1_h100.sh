#!/usr/bin/env bash
set -euo pipefail

# Build helper for SP1 Turbo v4.0.0 on H100 (CUDA 12.2, gcc-12).
# Usage: ./scripts/build_sp1_h100.sh [cpu|cuda]  (default: cuda)

MODE=${1:-cuda}
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/sp1"

if [[ "$MODE" != "cpu" && "$MODE" != "cuda" ]]; then
  echo "Usage: $0 [cpu|cuda]" >&2
  exit 1
fi

export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$ROOT/target/sp1"}
export CC=${CC:-/usr/bin/gcc-12}
export CXX=${CXX:-/usr/bin/g++-12}
export RUSTFLAGS=${RUSTFLAGS:-"-C target-cpu=native"}
FEATURES=()
if [[ "$MODE" == "cuda" ]]; then
  FEATURES+=(--features cuda)
  echo "[sp1] CUDA mode enabled (CC=$CC)"
else
  echo "[sp1] CPU mode build"
fi

cargo build --release -p sp1-genguard-host "${FEATURES[@]}"
echo "[sp1] build complete -> ${CARGO_TARGET_DIR}/release/sp1-genguard-host"
