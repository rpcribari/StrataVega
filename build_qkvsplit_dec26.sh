#!/bin/bash
# Lisa (Dec 26): build qkv_split_test + the strata engine with the attn_qkv split (branch rpdense-qkv-split-dec26).
set -euo pipefail
SRC="/home/rpcribari/platinum-7273/port-rp-0243"
BUILD=build-104
LOG="$SRC/build-qkvsplit-dec26.log"
exec >>"$LOG" 2>&1
echo "=== qkv-split build start $(date)"
mkdir -p ${HOME}/.ccache-bisect
docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
  --cpuset-cpus 16-31,48-63 \
  -v ${HOME}/.ccache-bisect:${HOME}/.ccache-bisect \
  -e CCACHE_DIR=${HOME}/.ccache-bisect -e CCACHE_MAXSIZE=40G \
  -v "$SRC:$SRC" \
  -w "$SRC" \
  -e ROCM_PATH=/opt/rocm -e HIP_PATH=/opt/rocm \
  -e LD_LIBRARY_PATH=/opt/rocm/core-10.1/lib/rocm_sysdeps/lib \
  strata-therock-104 bash -c "
    set -euo pipefail
    apt-get update -qq && apt-get install -y -qq ccache cmake ninja-build build-essential python3-dev libcurl4-openssl-dev >/dev/null
    cmake -S engine -B $BUILD -G Ninja
    cmake --build $BUILD -j 8 --target qkv_split_test strata
  "
sha256sum "$SRC/$BUILD/qkv_split_test" "$SRC/$BUILD/strata"
echo "=== qkv-split build done $(date)"
