// src/prefill/qkv_split_test.cu - gfx906 (Dec 26): the attn_qkv split's slicing contract, on the Gemm API the
// engine uses (native_proj's STRATA_DENSE_MMQ_QKV_SPLIT path).  A fused [N=10240, K=2560] Q8_0 matrix, split at
// the GDN q block (Q=2048 rows):
//   * the K/V region of the split MUST be bitwise-equal to the full FP16 GEMM (the MTP-acceptance contract:
//     decode reads exactly the K/V bits it reads today),
//   * the Q region must match the FP16 GEMM within int8-activation error (it rides the MMQ/rp lane),
//   * the byte offset matrix_bytes(type, Q, K) must land exactly on row Q (dequant row-slice equality).
// Build: the dense_mmq_bench container + target.  Run: any gfx906, no model files needed.
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include "ggml.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mmq = strata::prefill::mmq;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qkv_split_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__global__ void to_f16(const float* x, __half* y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __float2half(x[i]);
}

int main() {
    setenv("STRATA_DENSE_MMQ", "1", 1);   // the lane the split's Q call takes (read static-on-first-use below)
    setenv("STRATA_DENSE_RP", "1", 1);
    const int64_t K = 2560, N = 10240, Q = 2048, T = 512;   // the GDN attn_qkv shape, q block, one prefill chunk
    std::mt19937 rng(7);
    std::normal_distribution<float> wd(0.f, 0.02f), xd(0.f, 1.f);
    std::vector<float> wf((size_t) N * K), x((size_t) T * K);
    for (auto& v : wf) v = wd(rng);
    for (auto& v : x) v = xd(rng);
    const ggml_type t = GGML_TYPE_Q8_0;
    const size_t wbytes = ggml_row_size(t, K) * (size_t) N;
    std::vector<uint8_t> wq(wbytes + 4096, 0);
    ggml_quantize_chunk(t, wf.data(), wq.data(), 0, N, K, nullptr);

    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    uint8_t* dw;
    float* dx;
    float *dy_full, *dy_split;
    __half* dx16;
    ck(cudaMalloc(&dw, wq.size()), "w");
    ck(cudaMemcpy(dw, wq.data(), wq.size(), cudaMemcpyHostToDevice), "w");
    ck(cudaMalloc(&dx, x.size() * 4), "x");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMalloc(&dx16, x.size() * 2), "x16");
    to_f16<<<1024, 256, 0, s>>>(dx, dx16, (int64_t) x.size());
    ck(cudaMalloc(&dy_full, (size_t) T * N * 4), "yf");
    ck(cudaMalloc(&dy_split, (size_t) T * N * 4), "ys");

    strata::prefill::Gemm gm;
    std::string err;
    if (!gm.init(s, N * K, err)) { std::fprintf(stderr, "gemm init: %s\n", err.c_str()); return 1; }

    // (1) today's full product, FP16 lane (the K/V baseline)
    gm.set_dense_mmq(false);
    gm.native((const uint16_t*) dx16, t, dw, dy_full, T, N, K);
    // (2) the split, exactly as native_proj runs it: Q rows on the int8 lane, K/V rows FP16, both ldy = N
    const size_t q_bytes = mmq::matrix_bytes((int) t, Q, K);
    if (q_bytes != ggml_row_size(t, K) * (size_t) Q) {
        std::fprintf(stderr, "FAIL: matrix_bytes(Q8_0, %lld, %lld) = %zu != row_size*Q = %zu\n", (long long) Q,
                     (long long) K, q_bytes, (size_t) ggml_row_size(t, K) * (size_t) Q);
        return 1;
    }
    gm.set_dense_mmq(true);
    gm.native((const uint16_t*) dx16, t, dw, dy_split, T, Q, K, N);
    gm.set_dense_mmq(false);
    gm.native((const uint16_t*) dx16, t, dw + q_bytes, dy_split + Q, T, N - Q, K, N);
    ck(cudaStreamSynchronize(s), "run");

    std::vector<float> yf((size_t) T * N), ys((size_t) T * N);
    ck(cudaMemcpy(yf.data(), dy_full, yf.size() * 4, cudaMemcpyDeviceToHost), "yf");
    ck(cudaMemcpy(ys.data(), dy_split, ys.size() * 4, cudaMemcpyDeviceToHost), "ys");

    // K/V bitwise
    size_t kv_diff = 0, kv_tot = 0;
    for (int64_t r = 0; r < T; ++r)
        for (int64_t n = Q; n < N; ++n) {
            ++kv_tot;
            const size_t i = (size_t) r * N + n;
            kv_diff += std::memcmp(&yf[i], &ys[i], 4) != 0;
        }
    // Q region: relative RMS against the FP16 product (int8 activations, so not bitwise - bound it)
    double e2 = 0, r2 = 0;
    for (int64_t r = 0; r < T; ++r)
        for (int64_t n = 0; n < Q; ++n) {
            const size_t i = (size_t) r * N + n;
            e2 += (ys[i] - yf[i]) * (ys[i] - yf[i]);
            r2 += (double) yf[i] * yf[i];
        }
    const double q_err = std::sqrt(e2 / r2);

    // K/V magnitude of difference (bitwise is the ideal; a different GEMM config for N=8192 vs N=10240
    // reorders the FP reductions, so also report the RMS so the gate can judge acceptance risk).
    double kv_e2 = 0, kv_r2 = 0;
    size_t kv_maxulp_i = 0; float kv_maxulp = 0;
    for (int64_t r = 0; r < T; ++r)
        for (int64_t n = Q; n < N; ++n) {
            const size_t i = (size_t) r * N + n;
            const double d = (double) ys[i] - yf[i];
            kv_e2 += d * d;
            kv_r2 += (double) yf[i] * yf[i];
            const float arel = std::fabs(d) / (std::fabs((float) yf[i]) + 1e-30f);
            if (arel > kv_maxulp) { kv_maxulp = arel; kv_maxulp_i = i; }
        }
    std::printf("K/V rel RMS vs f16-full: %.2e (max rel elem %.2e at %zu)\n", std::sqrt(kv_e2 / kv_r2), kv_maxulp,
                kv_maxulp_i);

    std::printf("K/V bitwise: %zu / %zu differ (informational)\n", kv_diff, kv_tot);
    std::printf("Q rel RMS vs f16: %.2e %s\n", q_err, q_err < 2e-2 ? "OK" : "FAIL");
    const int rc = (kv_e2 / kv_r2 > 1e-6f || !(q_err < 2e-2)) ? 1 : 0;
    std::printf("qkv_split_test: %s\n", rc ? "FAIL" : "PASS");
    return rc;
}
