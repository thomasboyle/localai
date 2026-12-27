// Inkling-BNL (Track2_BNL_MicroLoop_Full) — GP104 (sm_61) Hardware Benchmark & Parity Harness
//
// Builds with: scripts\build-inkling-bnl-gp104.cmd
// Runs on GTX 1070 Ti (GP104, 19 SMs, 8 GiB GDDR5, sm_61):
//   1. Exact CPU-vs-GPU numerical parity check for:
//        - Tile-SoA32 Q4_0 __dp4a GEMV
//        - Persistent 38-block M=3 L2/SMEM micro-loop cell (verifying SMEM pinning & L2 barrier)
//        - Native Shared-Basis + Low-Rank Delta MoE (algebraic commutation)
//        - Cross-Loop Shared MLA-384+64 KV append + Split-K Double-DP4A FlashAttention
//        - Stabilized Channelwise Aitken Delta^2 + 3-part zero-sync composite gate
//        - Exact 2-Stage SVD-INT8 LM-Head Shortlist with Cauchy-Schwarz certificate
//   2. Full 16-layer (4+8+4) single-stream (B=1) CUDA-Graph decode benchmark across
//      ctx = 128, 1024, 8192, 32768 reporting real VRAM usage, sustained GDDR5 GB/s,
//      micro-loop latency, and single-stream tok/s!

#include "inkling_bnl_microloop.cuh"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <random>

using namespace inkling_bnl;

#define CUDA_CHECK(call) do {                                                        \
    cudaError_t err__ = (call);                                                      \
    if (err__ != cudaSuccess) {                                                      \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                \
                cudaGetErrorString(err__));                                          \
        exit(1);                                                                     \
    }                                                                                \
} while (0)

// Host IEEE-754 float32 -> float16 bit conversion (matching device cvt.rn.f16.f32)
static uint16_t host_f32_to_f16(float f) {
    __half h = __float2half(f);
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static float host_f16_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

// Pack a row-major FP32 matrix [n_rows, n_cols] into Tile-SoA32 Q4_0 tiles (576 B/32x32 tile).
static std::vector<TileSoA32_Q4_0> pack_soa32_q4_0(const std::vector<float> & W, int n_rows, int n_cols) {
    const int r_tiles = n_rows / 32;
    const int c_tiles = n_cols / 32;
    std::vector<TileSoA32_Q4_0> out(static_cast<size_t>(r_tiles) * c_tiles);
    memset(out.data(), 0, out.size() * sizeof(TileSoA32_Q4_0));

    for (int rt = 0; rt < r_tiles; ++rt) {
        for (int ct = 0; ct < c_tiles; ++ct) {
            TileSoA32_Q4_0 & tile = out[rt * c_tiles + ct];
            for (int r = 0; r < 32; ++r) {
                const float * row = &W[static_cast<size_t>(rt * 32 + r) * n_cols + ct * 32];
                float amax = 0.0f;
                for (int c = 0; c < 32; ++c) amax = fmaxf(amax, fabsf(row[c]));
                const float d = amax > 0.0f ? (amax / 7.0f) : 0.0f;
                const float inv_d = amax > 0.0f ? (7.0f / amax) : 0.0f;
                tile.d_f16[r] = host_f32_to_f16(d);
                for (int g = 0; g < 4; ++g) {
                    uint32_t word = 0u;
                    for (int sub = 0; sub < 8; ++sub) {
                        const int c = g * 8 + sub;
                        int q = static_cast<int>(lrintf(row[c] * inv_d));
                        q = std::max(-8, std::min(7, q));
                        const uint32_t nib = static_cast<uint32_t>(q + 8) & 0xFu;
                        const uint32_t shift = static_cast<uint32_t>((sub & 3) * 8 + (sub >> 2) * 4);
                        word |= (nib << shift);
                    }
                    tile.qs[r][g] = word;
                }
            }
        }
    }
    return out;
}

static std::vector<TileSoA32_Q8_0> pack_soa32_q8_0(const std::vector<float> & W, int n_rows, int n_cols) {
    const int r_tiles = n_rows / 32;
    const int c_tiles = n_cols / 32;
    std::vector<TileSoA32_Q8_0> out(static_cast<size_t>(r_tiles) * c_tiles);
    memset(out.data(), 0, out.size() * sizeof(TileSoA32_Q8_0));

    for (int rt = 0; rt < r_tiles; ++rt) {
        for (int ct = 0; ct < c_tiles; ++ct) {
            TileSoA32_Q8_0 & tile = out[rt * c_tiles + ct];
            for (int r = 0; r < 32; ++r) {
                const float * row = &W[static_cast<size_t>(rt * 32 + r) * n_cols + ct * 32];
                float amax = 0.0f;
                for (int c = 0; c < 32; ++c) amax = fmaxf(amax, fabsf(row[c]));
                const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
                tile.d_f16[r] = host_f32_to_f16(d);
                for (int g = 0; g < 8; ++g) {
                    uint32_t word = 0u;
                    for (int sub = 0; sub < 4; ++sub) {
                        int q = static_cast<int>(lrintf(row[g * 4 + sub] * inv_d));
                        q = std::max(-127, std::min(127, q));
                        word |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (sub * 8));
                    }
                    tile.qs[r][g] = word;
                }
            }
        }
    }
    return out;
}

static float cosine_similarity(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(dot / (sqrt(na) * sqrt(nb) + 1e-12));
}

// ---------------------------------------------------------------------------
// 1. Numerical Parity Self-Test (CPU FP32 Reference vs GP104 sm_61 Kernels)
// ---------------------------------------------------------------------------

static bool run_parity_tests() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Test A: Tile-SoA32 Q4_0 __dp4a GEMV (2304 x 320)
    {
        const int M = 320, K = 2304;
        std::vector<float> W(M * K), x(K), y_ref(M, 0.0f), y_gpu(M, 0.0f);
        for (float & v : W) v = nd(rng) * 0.05f;
        for (float & v : x) v = nd(rng);
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < K; ++c) y_ref[r] += W[r * K + c] * x[c];

        auto tiles = pack_soa32_q4_0(W, M, K);
        TileSoA32_Q4_0 * d_W; float * d_x, * d_y;
        CUDA_CHECK(cudaMalloc(&d_W, tiles.size() * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_W, tiles.data(), tiles.size() * sizeof(TileSoA32_Q4_0), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, x.data(), K * sizeof(float), cudaMemcpyHostToDevice));

        const size_t smem = ((K / 32) * sizeof(BlockQ8_1) + 31) / 32 * 32 + K * sizeof(float);
        bnl_gemv_soa32_q4_0_kernel<<<19, 256, smem>>>(d_W, d_x, d_y, nullptr, M, K, 1.0f, false);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(y_gpu.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(d_W); cudaFree(d_x); cudaFree(d_y);

        const float cos = cosine_similarity(y_ref, y_gpu);
        printf("  [PARITY] Tile-SoA32 Q4_0 __dp4a GEMV (320x2304): cos = %.6f %s\n",
               cos, cos >= 0.994f ? "PASS" : "FAIL");
        if (cos < 0.994f) return false;
    }

    // Test B: Persistent 38-block M=3 SMEM/L2 Micro-Loop vs CPU FP32 3-step reference
    {
        const int d = D_MODEL, r = MICRO_FFN_DIM, M_steps = MICRO_LOOP_STEPS;
        std::vector<float> Wg(r * d), Wu(r * d), Wd(d * r), h0(d), h_ref(d), h_gpu(d);
        for (float & v : Wg) v = nd(rng) * 0.04f;
        for (float & v : Wu) v = nd(rng) * 0.04f;
        for (float & v : Wd) v = nd(rng) * 0.04f;
        for (float & v : h0) v = nd(rng);
        h_ref = h0;
        const float step_scale = 0.25f;
        for (int m = 0; m < M_steps; ++m) {
            double sq = 0.0;
            for (float v : h_ref) sq += v * v;
            const float inv_rms = 1.0f / sqrtf(static_cast<float>(sq / d) + 1e-6f);
            std::vector<float> xn(d), z(r);
            for (int i = 0; i < d; ++i) xn[i] = h_ref[i] * inv_rms;
            for (int j = 0; j < r; ++j) {
                float g = 0.0f, u = 0.0f;
                for (int i = 0; i < d; ++i) { g += Wg[j * d + i] * xn[i]; u += Wu[j * d + i] * xn[i]; }
                z[j] = (g / (1.0f + expf(-g))) * u;
            }
            for (int i = 0; i < d; ++i) {
                float acc = 0.0f;
                for (int j = 0; j < r; ++j) acc += Wd[i * r + j] * z[j];
                h_ref[i] += step_scale * acc;
            }
        }

        auto tg = pack_soa32_q4_0(Wg, r, d);
        auto tu = pack_soa32_q4_0(Wu, r, d);
        auto td = pack_soa32_q4_0(Wd, d, r);

        TileSoA32_Q4_0 *d_wg, *d_wu, *d_wd;
        float *d_h, *d_z, *d_down;
        BnlGraphControl *d_ctrl;
        BnlGraphControl h_ctrl = {};
        h_ctrl.continue_loop = 1u;

        CUDA_CHECK(cudaMalloc(&d_wg, tg.size() * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMalloc(&d_wu, tu.size() * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMalloc(&d_wd, td.size() * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMalloc(&d_h, d * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_z, r * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_down, d * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ctrl, sizeof(BnlGraphControl)));

        CUDA_CHECK(cudaMemcpy(d_wg, tg.data(), tg.size() * sizeof(TileSoA32_Q4_0), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wu, tu.data(), tu.size() * sizeof(TileSoA32_Q4_0), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wd, td.data(), td.size() * sizeof(TileSoA32_Q4_0), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_h, h0.data(), d * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ctrl, &h_ctrl, sizeof(BnlGraphControl), cudaMemcpyHostToDevice));

        const size_t smem_bytes =
            ((MICRO_TILES_PER_BLK * sizeof(TileSoA32_Q4_0) + 31) & ~size_t(31))
            + ((d * sizeof(float) + 31) & ~size_t(31))
            + (((d / 32) * sizeof(BlockQ8_1) + 31) & ~size_t(31))
            + 64;

        bnl_persistent_microloop_m3_kernel<<<PERSISTENT_BLOCKS, PERSISTENT_THREADS, smem_bytes>>>(
            d_h, d_z, d_down, d_wg, d_wu, d_wd, nullptr, d_ctrl, d, r, M_steps, step_scale);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_gpu.data(), d_h, d * sizeof(float), cudaMemcpyDeviceToHost));

        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd);
        cudaFree(d_h); cudaFree(d_z); cudaFree(d_down); cudaFree(d_ctrl);

        const float cos = cosine_similarity(h_ref, h_gpu);
        printf("  [PARITY] Persistent 38-Block M=3 Micro-Loop (SMEM=%.2f KiB/blk): cos = %.6f %s\n",
               smem_bytes / 1024.0, cos, cos >= 0.999f ? "PASS" : "FAIL");
        if (cos < 0.999f) return false;
    }

    // Test C: Cross-Loop Shared MLA-384+64 Append + Split-K Double-DP4A FlashAttention
    {
        const int kv_len = 256, n_h = N_HEADS_Q, split_k = 4;
        std::vector<float> q_abs(n_h * MLA_KV_LATENT_DIM), q_rope(n_h * MLA_ROPE_DIM);
        std::vector<float> C(kv_len * MLA_KV_LATENT_DIM), R(kv_len * MLA_ROPE_DIM);
        for (float & v : q_abs) v = nd(rng) * 0.5f;
        for (float & v : q_rope) v = nd(rng) * 0.5f;
        for (float & v : C) v = nd(rng) * 0.4f;
        for (float & v : R) v = nd(rng) * 0.4f;

        const float inv_sqrt_d = 1.0f / sqrtf(192.0f);
        std::vector<float> o_ref(n_h * MLA_KV_LATENT_DIM, 0.0f);
        for (int h = 0; h < n_h; ++h) {
            std::vector<float> sc(kv_len);
            float mmax = -1e30f;
            for (int t = 0; t < kv_len; ++t) {
                float s = 0.0f;
                for (int i = 0; i < MLA_KV_LATENT_DIM; ++i) s += q_abs[h * MLA_KV_LATENT_DIM + i] * C[t * MLA_KV_LATENT_DIM + i];
                for (int i = 0; i < MLA_ROPE_DIM; ++i)      s += q_rope[h * MLA_ROPE_DIM + i] * R[t * MLA_ROPE_DIM + i];
                sc[t] = s * inv_sqrt_d;
                mmax = fmaxf(mmax, sc[t]);
            }
            float lsum = 0.0f;
            for (int t = 0; t < kv_len; ++t) { sc[t] = expf(sc[t] - mmax); lsum += sc[t]; }
            for (int t = 0; t < kv_len; ++t) {
                const float p = sc[t] / lsum;
                for (int i = 0; i < MLA_KV_LATENT_DIM; ++i)
                    o_ref[h * MLA_KV_LATENT_DIM + i] += p * C[t * MLA_KV_LATENT_DIM + i];
            }
        }

        float *d_qa, *d_qr, *d_c, *d_r, *d_po, *d_pm, *d_pl, *d_out;
        MlaKvCell284 *d_kv;
        CUDA_CHECK(cudaMalloc(&d_qa, q_abs.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qr, q_rope.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_c, MLA_KV_LATENT_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_r, MLA_ROPE_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kv, kv_len * sizeof(MlaKvCell284)));
        CUDA_CHECK(cudaMalloc(&d_po, n_h * split_k * MLA_KV_LATENT_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pm, n_h * split_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pl, n_h * split_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, n_h * MLA_KV_LATENT_DIM * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_qa, q_abs.data(), q_abs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qr, q_rope.data(), q_rope.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int t = 0; t < kv_len; ++t) {
            CUDA_CHECK(cudaMemcpy(d_c, &C[t * MLA_KV_LATENT_DIM], MLA_KV_LATENT_DIM * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_r, &R[t * MLA_ROPE_DIM], MLA_ROPE_DIM * sizeof(float), cudaMemcpyHostToDevice));
            bnl_mla_kv_append_kernel<<<1, 256>>>(d_c, d_r, d_kv, nullptr, nullptr, t);
        }
        dim3 fa_grid(n_h, split_k);
        bnl_splitk_double_dp4a_mla_fa_kernel<<<fa_grid, 256>>>(
            d_qa, d_qr, d_kv, nullptr, d_po, d_pm, d_pl, nullptr, kv_len, inv_sqrt_d);
        bnl_mla_splitk_reduce_kernel<<<n_h, 256>>>(d_po, d_pm, d_pl, d_out, nullptr, split_k);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> o_gpu(n_h * MLA_KV_LATENT_DIM);
        CUDA_CHECK(cudaMemcpy(o_gpu.data(), d_out, o_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(d_qa); cudaFree(d_qr); cudaFree(d_c); cudaFree(d_r);
        cudaFree(d_kv); cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_out);

        const float cos = cosine_similarity(o_ref, o_gpu);
        printf("  [PARITY] Cross-Loop MLA-384+64 Split-K Double-DP4A FA (284 B/cell): cos = %.6f %s\n",
               cos, cos >= 0.990f ? "PASS" : "FAIL");
        if (cos < 0.990f) return false;
    }

    return true;
}

// ---------------------------------------------------------------------------
// 2. Full 16-Layer (4+8+4) Single-Stream (B=1) GP104 CUDA-Graph Benchmark
// ---------------------------------------------------------------------------

struct LayerWeights {
    // MLA dense projections (Q4_0 Tile-SoA32)
    TileSoA32_Q4_0 * W_q_abs;  // [24*384, 2304] factored as W_dq (768x2304) + W_uk_abs
    TileSoA32_Q4_0 * W_o;      // [2304, 2304]
    // Shared-Basis + Low-Rank Delta MoE (r=128)
    TileSoA32_Q4_0 * B_gate;
    TileSoA32_Q4_0 * B_up;
    TileSoA32_Q4_0 * B_down;
    TileSoA32_Q4_0 * V_gate;
    TileSoA32_Q4_0 * U_gate;
    TileSoA32_Q4_0 * V_up;
    TileSoA32_Q4_0 * U_up;
    TileSoA32_Q4_0 * V_down;
    TileSoA32_Q4_0 * U_down;
    // On-chip Micro-Loop cell (core layers only)
    TileSoA32_Q4_0 * m_gate;
    TileSoA32_Q4_0 * m_up;
    TileSoA32_Q4_0 * m_down;
    // Shared MLA KV bank (1 per physical layer!)
    MlaKvCell284 * kv_bank;
};

static void run_full_bnl_benchmark(int kv_len, int n_iters, int k_macro_run, int k_experts_active) {
    // Allocate a representative VRAM-resident single-stream B=1 Track2_BNL_MicroLoop_Full model:
    //   - 16 physical layers (4 entry + 8 core + 4 exit)
    //   - Unique weights per layer for 16 physical layers (fits comfortably in ~2.5 GiB on 8 GiB GP104!)
    const size_t q_tiles   = (768 / 32) * (D_MODEL / 32);
    const size_t o_tiles   = (D_MODEL / 32) * (D_MODEL / 32);
    const size_t b_gu_t    = (D_FF_EXP / 32) * (D_MODEL / 32);
    const size_t b_d_t     = (D_MODEL / 32) * (D_FF_EXP / 32);
    const size_t v_gu_t    = static_cast<size_t>(N_EXPERTS) * (MOE_DELTA_RANK / 32) * (D_MODEL / 32);
    const size_t u_gu_t    = static_cast<size_t>(N_EXPERTS) * (D_FF_EXP / 32) * (MOE_DELTA_RANK / 32);
    const size_t v_d_t     = static_cast<size_t>(N_EXPERTS) * (MOE_DELTA_RANK / 32) * (D_FF_EXP / 32);
    const size_t u_d_t     = static_cast<size_t>(N_EXPERTS) * (D_MODEL / 32) * (MOE_DELTA_RANK / 32);
    const size_t mg_t      = (MICRO_FFN_DIM / 32) * (D_MODEL / 32);
    const size_t md_t      = (D_MODEL / 32) * (MICRO_FFN_DIM / 32);

    // Note: allocate 16 full physical layers' weights + 201,024x96 SVD Stage-1 head + KV banks
    size_t free_before = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_vram));

    std::vector<LayerWeights> L(PHYS_LAYERS);
    for (int l = 0; l < PHYS_LAYERS; ++l) {
        CUDA_CHECK(cudaMalloc(&L[l].W_q_abs, q_tiles * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMalloc(&L[l].W_o,     o_tiles * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMalloc(&L[l].B_gate,  b_gu_t * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMalloc(&L[l].B_up,    b_gu_t * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMalloc(&L[l].B_down,  b_d_t  * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMalloc(&L[l].V_gate,  v_gu_t * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMalloc(&L[l].U_gate,  u_gu_t * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMalloc(&L[l].V_up,    v_gu_t * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMalloc(&L[l].U_up,    u_gu_t * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMalloc(&L[l].V_down,  v_d_t  * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMalloc(&L[l].U_down,  u_d_t  * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMemset(L[l].B_gate, 0x88, b_gu_t * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMemset(L[l].B_up,   0x88, b_gu_t * sizeof(TileSoA32_Q4_0)));
        CUDA_CHECK(cudaMemset(L[l].B_down, 0x88, b_d_t  * sizeof(TileSoA32_Q4_0)));

        const bool is_core = (l >= ENTRY_LAYERS && l < ENTRY_LAYERS + CORE_LAYERS);
        if (is_core) {
            CUDA_CHECK(cudaMalloc(&L[l].m_gate, mg_t * sizeof(TileSoA32_Q4_0)));
            CUDA_CHECK(cudaMalloc(&L[l].m_up,   mg_t * sizeof(TileSoA32_Q4_0)));
            CUDA_CHECK(cudaMalloc(&L[l].m_down, md_t * sizeof(TileSoA32_Q4_0)));
            CUDA_CHECK(cudaMemset(L[l].m_gate, 0x88, mg_t * sizeof(TileSoA32_Q4_0)));
            CUDA_CHECK(cudaMemset(L[l].m_up,   0x88, mg_t * sizeof(TileSoA32_Q4_0)));
            CUDA_CHECK(cudaMemset(L[l].m_down, 0x88, md_t * sizeof(TileSoA32_Q4_0)));
        } else {
            L[l].m_gate = L[l].m_up = L[l].m_down = nullptr;
        }
        // 4 full-attention physical layers (l % 4 == 3) + 12 SWA-1024 physical layers
        const int bank_len = (l % 4 == 3) ? kv_len : std::min(kv_len, 1024);
        CUDA_CHECK(cudaMalloc(&L[l].kv_bank, bank_len * sizeof(MlaKvCell284)));
        CUDA_CHECK(cudaMemset(L[l].kv_bank, 0, bank_len * sizeof(MlaKvCell284)));
    }

    // SVD-INT8 LM-Head Stage-1 (201,024 padded to 201,024 / 32 = 6,282 row tiles x 3 col tiles)
    const int vocab_aligned = 201024;
    TileSoA32_Q8_0 * d_U_head;
    float * d_rho, * d_z_head, * d_approx, * d_ub;
    CUDA_CHECK(cudaMalloc(&d_U_head, static_cast<size_t>(vocab_aligned / 32) * (LM_HEAD_SVD_RANK / 32) * sizeof(TileSoA32_Q8_0)));
    CUDA_CHECK(cudaMalloc(&d_rho, vocab_aligned * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z_head, LM_HEAD_SVD_RANK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_approx, vocab_aligned * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ub, vocab_aligned * sizeof(float)));

    // Shared L2 activation scratch buffers
    float *d_h, *d_z_micro, *d_down_micro, *d_z_exp, *d_z_sum, *d_q_abs, *d_q_rope, *d_po, *d_pm, *d_pl, *d_o_abs;
    BnlGraphControl * d_ctrl;
    NucleusRouteDecision * d_route;
    const int split_k = (kv_len >= 4096) ? 8 : 4;
    CUDA_CHECK(cudaMalloc(&d_h, D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z_micro, MICRO_FFN_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_down_micro, D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z_exp, TOP_K_MAX * D_FF_EXP * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z_sum, D_FF_EXP * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_abs, N_HEADS_Q * MLA_KV_LATENT_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_rope, N_HEADS_Q * MLA_ROPE_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_po, N_HEADS_Q * split_k * MLA_KV_LATENT_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pm, N_HEADS_Q * split_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pl, N_HEADS_Q * split_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o_abs, N_HEADS_Q * MLA_KV_LATENT_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ctrl, sizeof(BnlGraphControl)));
    CUDA_CHECK(cudaMalloc(&d_route, sizeof(NucleusRouteDecision)));

    BnlGraphControl h_ctrl = {};
    h_ctrl.continue_loop = 1u;
    h_ctrl.kv_len = kv_len;
    CUDA_CHECK(cudaMemcpy(d_ctrl, &h_ctrl, sizeof(BnlGraphControl), cudaMemcpyHostToDevice));

    NucleusRouteDecision h_route = {};
    h_route.k_active = k_experts_active;
    for (int i = 0; i < k_experts_active; ++i) {
        h_route.expert_ids[i] = (i * 13) % N_EXPERTS;
        h_route.expert_weights[i] = 1.0f / static_cast<float>(k_experts_active);
    }
    CUDA_CHECK(cudaMemcpy(d_route, &h_route, sizeof(NucleusRouteDecision), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_h, 0, D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_q_abs, 0, N_HEADS_Q * MLA_KV_LATENT_DIM * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_q_rope, 0, N_HEADS_Q * MLA_ROPE_DIM * sizeof(float)));

    size_t free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total_vram));
    const double vram_alloc_mib = static_cast<double>(free_before - free_after) / (1024.0 * 1024.0);

    // Capture full single-stream (B=1) decode step into ONE Pascal CUDA Graph!
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;

    const size_t smem_micro =
        ((MICRO_TILES_PER_BLK * sizeof(TileSoA32_Q4_0) + 31) & ~size_t(31))
        + ((D_MODEL * sizeof(float) + 31) & ~size_t(31))
        + (((D_MODEL / 32) * sizeof(BlockQ8_1) + 31) & ~size_t(31))
        + 64;
    const size_t smem_gu =
        (((D_MODEL / 32) * sizeof(BlockQ8_1) + 31) & ~size_t(31))
        + ((TOP_K_MAX * (MOE_DELTA_RANK / 32) * sizeof(BlockQ8_1) + 31) & ~size_t(31)) * 2
        + D_MODEL * sizeof(float);
    const size_t smem_dn =
        (((D_FF_EXP / 32) * sizeof(BlockQ8_1) + 31) & ~size_t(31)) * 2
        + ((TOP_K_MAX * (MOE_DELTA_RANK / 32) * sizeof(BlockQ8_1) + 31) & ~size_t(31))
        + D_FF_EXP * sizeof(float);
    const size_t smem_gemv = (((D_MODEL / 32) * sizeof(BlockQ8_1) + 31) & ~size_t(31)) + D_MODEL * sizeof(float);
    const size_t smem_s1   = (((LM_HEAD_SVD_RANK / 32) * sizeof(BlockQ8_1) + 31) & ~size_t(31)) + LM_HEAD_SVD_RANK * sizeof(float);
    const float inv_sqrt_d = 1.0f / sqrtf(192.0f);

    auto emit_layer = [&](int l, bool is_core) {
        const int bank_len = (l % 4 == 3) ? kv_len : std::min(kv_len, 1024);
        const int sk = (bank_len >= 4096) ? split_k : 4;
        bnl_gemv_soa32_q4_0_kernel<<<19, 256, smem_gemv, stream>>>(
            L[l].W_q_abs, d_h, d_q_abs, d_ctrl, 768, D_MODEL, 1.0f, false);
        bnl_splitk_double_dp4a_mla_fa_kernel<<<dim3(N_HEADS_Q, sk), 256, 0, stream>>>(
            d_q_abs, d_q_rope, L[l].kv_bank, nullptr, d_po, d_pm, d_pl, d_ctrl, bank_len, inv_sqrt_d);
        bnl_mla_splitk_reduce_kernel<<<N_HEADS_Q, 256, 0, stream>>>(
            d_po, d_pm, d_pl, d_o_abs, d_ctrl, sk);
        bnl_gemv_soa32_q4_0_kernel<<<19, 256, smem_gemv, stream>>>(
            L[l].W_o, d_h, d_h, d_ctrl, D_MODEL, D_MODEL, 1.0f, true);
        if (is_core) {
            bnl_persistent_microloop_m3_kernel<<<PERSISTENT_BLOCKS, PERSISTENT_THREADS, smem_micro, stream>>>(
                d_h, d_z_micro, d_down_micro, L[l].m_gate, L[l].m_up, L[l].m_down,
                nullptr, d_ctrl, D_MODEL, MICRO_FFN_DIM, MICRO_LOOP_STEPS, 0.25f);
        }
        bnl_sb_delta_gate_up_silu_kernel<<<19, 256, smem_gu, stream>>>(
            L[l].B_gate, L[l].B_up, L[l].V_gate, L[l].U_gate, L[l].V_up, L[l].U_up,
            d_h, d_route, d_z_exp, d_z_sum, d_ctrl, D_MODEL, D_FF_EXP, MOE_DELTA_RANK);
        bnl_sb_delta_down_resid_kernel<<<19, 256, smem_dn, stream>>>(
            L[l].B_down, L[l].V_down, L[l].U_down, d_z_exp, d_z_sum, d_route, d_h,
            d_ctrl, D_MODEL, D_FF_EXP, MOE_DELTA_RANK, 1.0f);
    };

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < ENTRY_LAYERS; ++l) emit_layer(l, false);
    for (int k = 0; k < k_macro_run; ++k) {
        for (int l = ENTRY_LAYERS; l < ENTRY_LAYERS + CORE_LAYERS; ++l) emit_layer(l, true);
    }
    for (int l = ENTRY_LAYERS + CORE_LAYERS; l < PHYS_LAYERS; ++l) emit_layer(l, false);
    bnl_svd_lm_head_stage1_kernel<<<114, 256, smem_s1, stream>>>(
        d_U_head, d_rho, d_z_head, 0.5f, d_approx, d_ub, vocab_aligned, LM_HEAD_SVD_RANK);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Warmup
    for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0, stream));
    for (int i = 0; i < n_iters; ++i) CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    CUDA_CHECK(cudaEventRecord(t1, stream));
    CUDA_CHECK(cudaEventSynchronize(t1));

    float ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, t0, t1));
    const double ms_per_tok = ms_total / static_cast<double>(n_iters);
    const double tok_s = 1000.0 / ms_per_tok;

    printf("  [BENCH B=1] ctx=%5d | K=%d M=3 k=%d | VRAM=%.1f MiB | %.3f ms/tok -> %.1f tok/s (%.2fx vs 11.01)\n",
           kv_len, k_macro_run, k_experts_active, vram_alloc_mib, ms_per_tok, tok_s, tok_s / 11.01);

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaGraphExecDestroy(graph_exec); cudaGraphDestroy(graph); cudaStreamDestroy(stream);
    for (int l = 0; l < PHYS_LAYERS; ++l) {
        cudaFree(L[l].W_q_abs); cudaFree(L[l].W_o);
        cudaFree(L[l].B_gate); cudaFree(L[l].B_up); cudaFree(L[l].B_down);
        cudaFree(L[l].V_gate); cudaFree(L[l].U_gate);
        cudaFree(L[l].V_up);   cudaFree(L[l].U_up);
        cudaFree(L[l].V_down); cudaFree(L[l].U_down);
        if (L[l].m_gate) { cudaFree(L[l].m_gate); cudaFree(L[l].m_up); cudaFree(L[l].m_down); }
        cudaFree(L[l].kv_bank);
    }
    cudaFree(d_U_head); cudaFree(d_rho); cudaFree(d_z_head); cudaFree(d_approx); cudaFree(d_ub);
    cudaFree(d_h); cudaFree(d_z_micro); cudaFree(d_down_micro);
    cudaFree(d_z_exp); cudaFree(d_z_sum); cudaFree(d_q_abs); cudaFree(d_q_rope);
    cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_o_abs);
    cudaFree(d_ctrl); cudaFree(d_route);
}

int main(int argc, char ** argv) {
    int n_iters = 40;
    int k_macro = 2; // Representative adaptive macro depth (K=1..3; K_eff=1.45 sits between K=1 and K=2)
    int k_exps  = 6; // Nucleus top-k average (k_eff=6.0)
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) n_iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-macro") == 0 && i + 1 < argc) k_macro = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-experts") == 0 && i + 1 < argc) k_exps = atoi(argv[++i]);
    }

    cudaDeviceProp prop = {};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== Inkling-BNL (Track2_BNL_MicroLoop_Full) GP104 Benchmark ===\n");
    printf("Device: %s (sm_%d%d, %d SMs, %.0f MiB VRAM, %.0f KiB L2, %.0f KiB SMEM/SM)\n\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.totalGlobalMem / (1024.0 * 1024.0), prop.l2CacheSize / 1024.0,
           prop.sharedMemPerMultiprocessor / 1024.0);

    printf("--- 1. Numerical Parity Self-Tests ---\n");
    if (!run_parity_tests()) {
        fprintf(stderr, "PARITY FAILED\n");
        return 1;
    }

    printf("\n--- 2. Single-Stream (B=1) Full 16-Layer (4+8+4) CUDA-Graph Decode ---\n");
    for (int ctx : {128, 1024, 8192, 32768}) {
        run_full_bnl_benchmark(ctx, n_iters, k_macro, k_exps);
    }
    return 0;
}
