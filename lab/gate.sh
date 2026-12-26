#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${BUILD_DIR:-$ROOT/build-exp}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
DEVS="${CUDA_VISIBLE_DEVICES:-0}"
OPS="${GATE_OPS:-MUL_MAT,GLU}"

echo "[1/3] Building targets in $BUILD ..."
cmake --build "$BUILD" --target ggml-cuda test-backend-ops llama-bench llama-completion -j"$(nproc)" | tail -n 15

echo "[2/3] Checking cuobjdump STACK:0 on CUDA objects ..."
BAD_STACK=0
while IFS= read -r obj; do
    [ -e "$obj" ] || continue
    if cuobjdump --dump-resource-usage "$obj" | grep "STACK:" | grep -qv "STACK:0"; then
        echo "FAIL: non-zero stack spill in ${obj#$BUILD/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/}"
        cuobjdump --dump-resource-usage "$obj" | grep -B1 "STACK:" | grep -v "STACK:0" || true
        BAD_STACK=1
    fi
done < <(find "$BUILD/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir" -name '*.cu.o')
if [ "$BAD_STACK" -ne 0 ]; then
    exit 1
fi
echo "OK: STACK:0 verified across compiled .cu.o files."

echo "[3/3] Checking GPU thermal/idle state & running test-backend-ops ($OPS) on CUDA_VISIBLE_DEVICES=$DEVS ..."
nvidia-smi --query-gpu=index,name,temperature.gpu,memory.used --format=csv,noheader
CUDA_VISIBLE_DEVICES="$DEVS" "$BUILD/bin/test-backend-ops" test -b CUDA0 -o "$OPS" | tail -n 15
echo "ALL GATES PASSED."
