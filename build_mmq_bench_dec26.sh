#!/bin/bash
# Lisa (Dec 26): incremental build of the dense_mmq_bench target in the existing build-104 tree.
# Same container/flags as build_rp_104.sh; only the bench target compiles (ccache-backed).
set -euo pipefail
SRC="/home/rpcribari/platinum-7273/port-rp-0243"
BUILD=build-104
LOG="$SRC/bench-mmq-dec26.log"
exec >>"$LOG" 2>&1
echo "=== dense_mmq_bench build start $(date)"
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
    cmake --build $BUILD -j 8 --target dense_mmq_bench
  "
sha256sum "$SRC/$BUILD/dense_mmq_bench"
echo "=== dense_mmq_bench build done $(date)"
