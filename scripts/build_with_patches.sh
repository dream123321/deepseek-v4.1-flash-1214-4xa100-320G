#!/usr/bin/env bash
# Clone upstream canoziia/vllm-sm80 & LMCache v0.5.5 and apply our 4xA100 patches.
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/build_workspace}"
VLLM_SM80_COMMIT="${VLLM_SM80_COMMIT:-e9a12a2}"
LMCACHE_TAG="${LMCACHE_TAG:-v0.5.5}"

mkdir -p "$WORK_DIR"

echo "[1/3] Preparing canoziia/vllm-sm80 @ ${VLLM_SM80_COMMIT} ..."
if [ ! -d "$WORK_DIR/vllm-src/.git" ]; then
  git clone https://github.com/canoziia/vllm-sm80.git "$WORK_DIR/vllm-src"
fi
git -C "$WORK_DIR/vllm-src" checkout "$VLLM_SM80_COMMIT"
git -C "$WORK_DIR/vllm-src" apply --check "$REPO_ROOT/patches/vllm-sm80-all-in-one.patch"
git -C "$WORK_DIR/vllm-src" apply "$REPO_ROOT/patches/vllm-sm80-all-in-one.patch"
echo "[OK] Applied 4xA100 High-Cache / High-Prefill / High-Decode patches to vllm-src."

echo "[2/3] Preparing LMCache ${LMCACHE_TAG} ..."
if [ ! -d "$WORK_DIR/lmcache-src/.git" ]; then
  git clone --branch "$LMCACHE_TAG" --depth 1 https://github.com/LMCache/LMCache.git "$WORK_DIR/lmcache-src"
fi
echo "NOTE: Apply canoziia/vllm-sm80's patches/lmcache/0001..0014 series to $WORK_DIR/lmcache-src"
echo "      before running 'pip install --no-build-isolation -e $WORK_DIR/lmcache-src'."

echo "[3/3] Ready! Build native extensions in your CUDA 12.9 + PyTorch Python 3.12 env:"
echo "  pip install --no-build-isolation -e $WORK_DIR/vllm-src"
echo "  pip install --no-build-isolation -e $WORK_DIR/lmcache-src"
