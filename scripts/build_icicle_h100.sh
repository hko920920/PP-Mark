#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ICICLE_ROOT="${REPO_ROOT}/icicle"
SRC_DIR="${ICICLE_ROOT}/icicle"
BUILD_DIR="${ICICLE_ROOT}/build/h100-sm90"
INSTALL_PREFIX="${BUILD_DIR}/install"
ARCH="${CUDA_ARCH:-90-real}"
BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"

if [ ! -d "${SRC_DIR}" ]; then
  echo "ICICLE sources not found at ${SRC_DIR}" >&2
  exit 1
fi

BACKEND_FLAG=()
if [ -d "${SRC_DIR}/backend/cuda" ]; then
  BACKEND_FLAG=(-DCUDA_BACKEND=local)
else
  echo "[warn] CUDA backend sources missing under ${SRC_DIR}/backend/cuda; build will be CPU-only."
  echo "       Drop the Ingonyama CUDA backend there or point ICICLE_BACKEND_INSTALL_DIR at a prebuilt backend before running Halo2."
fi

cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCH}" \
  -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
  -DBUILD_TESTS=ON \
  -DBUILD_SHARED_LIBS=ON \
  "${BACKEND_FLAG[@]}"

cmake --build "${BUILD_DIR}" --target install -- -j"$(nproc)"

if command -v cuobjdump >/dev/null 2>&1; then
  echo "Inspecting built libraries for sm_90 cubins..."
  SM90_FOUND=0
  while IFS= read -r lib; do
    if cuobjdump "${lib}" | grep -q "sm_90"; then
      echo "  sm_90 code present in ${lib}"
      SM90_FOUND=1
      break
    fi
  done < <(find "${INSTALL_PREFIX}/lib" -maxdepth 2 -name '*.so')
  if [ "${SM90_FOUND}" -eq 0 ]; then
    echo "[warn] sm_90 sections not found; confirm CMAKE_CUDA_ARCHITECTURES=${ARCH}" >&2
  fi
else
  echo "[warn] cuobjdump not found; skipping SASS check."
fi

echo "ICICLE install prefix: ${INSTALL_PREFIX}"
echo "To use ICICLE with Halo2 set:"
echo "  ICICLE_BACKEND=CUDA"
echo "  ICICLE_BACKEND_INSTALL_DIR=${INSTALL_PREFIX}/lib/backend"
echo "  LD_LIBRARY_PATH=${INSTALL_PREFIX}/lib:\${LD_LIBRARY_PATH}"
